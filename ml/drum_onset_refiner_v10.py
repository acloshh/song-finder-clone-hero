"""Phase 3 (V10): Two-Stage Onset-Centered Multi-Stem Contextual 8-Class Drum Refiner (DrumOnsetRefinerV10).

Combines the proven Stage-2 paradigm (STRUM SE-ResNet + HPSS + 2-Pass Neighbor Context + TomCQTNet)
with our unique 7-ch MDX23C-DrumSep + 3-ch TomCQT + 6-ch DrumSep envelope features.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import FPS, NUM_CLASSES

PRE_FRAMES = 8    # 80ms before onset
POST_FRAMES = 24  # 240ms after onset (captures full tom pitch decay + cymbal ring)
WIN_FRAMES = PRE_FRAMES + POST_FRAMES  # 32 frames @ 100 FPS = 320ms
MEL_POOLED_BINS = 64  # 128 -> 64 (2x freq avg pool for compact, fast patches)
CQT_BINS = 96
CTX_DIM = 96  # 24 DrumSep env stats + 8 base probs + 64 neighbor probs (4 prev + 4 next)


def extract_candidate_context(
    frames: np.ndarray,
    ds_envs: np.ndarray,
    p_base: np.ndarray,
    *,
    p_base_drop_prob: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Build (N, 96) acoustic + neighborhood context vector for N sorted candidate frames."""
    n = len(frames)
    ctx = np.zeros((n, CTX_DIM), dtype=np.float32)
    if n == 0:
        return ctx

    t_len = p_base.shape[0]
    n_env = min(6, ds_envs.shape[0])

    # 1. Local 6-stem DrumSep energy stats (24 dims: peak[-2:+4], sustain[+4:+18], pre[-8:-2], ratio peak/pre)
    for i, f0 in enumerate(frames):
        f = int(f0)
        s_pk = slice(max(0, f - 2), min(t_len, f + 4))
        s_su = slice(max(0, f + 4), min(t_len, f + 18))
        s_pr = slice(max(0, f - 8), max(1, f - 2))
        pk = ds_envs[:n_env, s_pk].max(axis=1) if s_pk.stop > s_pk.start else np.zeros(n_env, dtype=np.float32)
        su = ds_envs[:n_env, s_su].mean(axis=1) if s_su.stop > s_su.start else np.zeros(n_env, dtype=np.float32)
        pr = ds_envs[:n_env, s_pr].mean(axis=1) if s_pr.stop > s_pr.start else np.zeros(n_env, dtype=np.float32)
        ratio = np.clip((pk + 1e-3) / (pr + 1e-2), 0.0, 10.0) / 10.0
        ctx[i, 0:6] = np.clip(pk, 0.0, 2.0)
        ctx[i, 6:12] = np.clip(su, 0.0, 2.0)
        ctx[i, 12:18] = np.clip(pr, 0.0, 2.0)
        ctx[i, 18:24] = ratio

    # 2. Local max p_base at candidate (±2 frames) -> 8 dims (dropped randomly during training so audio is primary!)
    base_at = np.zeros((n, NUM_CLASSES), dtype=np.float32)
    for i, f0 in enumerate(frames):
        f = int(f0)
        a = max(0, f - 2)
        b = min(t_len, f + 3)
        if b > a:
            base_at[i] = p_base[a:b].max(axis=0)

    if p_base_drop_prob > 0.0 and rng is not None:
        keep_mask = (rng.random((n, 1)) >= p_base_drop_prob).astype(np.float32)
        ctx[:, 24:32] = base_at * keep_mask
    else:
        ctx[:, 24:32] = base_at

    # 3. Neighbor hit context: 4 prev + 4 next candidate hits within ±1.5s (64 dims)
    for i in range(n):
        f_i = int(frames[i])
        off = 32
        for j in (i - 4, i - 3, i - 2, i - 1, i + 1, i + 2, i + 3, i + 4):
            if 0 <= j < n and abs(int(frames[j]) - f_i) <= 150:
                dt_decay = float(np.exp(-abs(int(frames[j]) - f_i) / 80.0))
                ctx[i, off : off + 8] = base_at[j] * dt_decay
            off += 8

    return ctx


def extract_onset_patch(
    feat7: np.ndarray,
    tom_cqt3: np.ndarray,
    frame_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Slice centered [-8, +24) window around frame_idx -> (7, 32, 64) and (3, 32, 96) float32."""
    t_len = feat7.shape[1]
    st = int(frame_idx) - PRE_FRAMES
    en = int(frame_idx) + POST_FRAMES

    c0 = max(0, st)
    c1 = min(t_len, en)
    pl = max(0, -st)
    pr = max(0, en - t_len)

    f_sl = feat7[:, c0:c1, :].astype(np.float32, copy=False)
    q_sl = tom_cqt3[:, c0:c1, :].astype(np.float32, copy=False)
    if pl > 0 or pr > 0:
        f_sl = np.pad(f_sl, ((0, 0), (pl, pr), (0, 0)), mode="edge")
        q_sl = np.pad(q_sl, ((0, 0), (pl, pr), (0, 0)), mode="edge")
    # 2x frequency average pooling 128 -> 64 for compact, clean patches
    f64 = 0.5 * (f_sl[:, :, 0::2] + f_sl[:, :, 1::2])
    return np.ascontiguousarray(f64, dtype=np.float32), np.ascontiguousarray(q_sl, dtype=np.float32)


class _SEBlock(nn.Module):
    def __init__(self, ch: int, red: int = 4):
        super().__init__()
        mid = max(8, ch // red)
        self.fc = nn.Sequential(nn.Linear(ch, mid), nn.SiLU(), nn.Linear(mid, ch), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x.mean(dim=(-2, -1))).unsqueeze(-1).unsqueeze(-1)
        return x * w


class _SEResBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: tuple[int, int] = (1, 1)):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.se = _SEBlock(c_out)
        self.short = (
            nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm2d(c_out))
            if (stride != (1, 1) or c_in != c_out)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn1(self.conv1(x)))
        h = self.se(self.bn2(self.conv2(h)))
        return F.silu(h + self.short(x))


class DrumOnsetRefinerV10(nn.Module):
    """Dual-branch Multi-Stem SE-ResNet (7-ch DrumSep Mel + 3-ch TomCQT + 96-dim Acoustic/Neighbor Context)."""

    def __init__(self, dropout: float = 0.25):
        super().__init__()
        # Branch 1: 7-ch DrumSep Mel (B, 7, 32, 64)
        self.mel_branch = nn.Sequential(
            _SEResBlock(7, 48, stride=(1, 2)),    # (32, 32)
            _SEResBlock(48, 96, stride=(2, 2)),   # (16, 16)
            _SEResBlock(96, 160, stride=(2, 2)),  # (8, 8)
            _SEResBlock(160, 224, stride=(2, 2)), # (4, 4)
        )
        # Branch 2: 3-ch TomCQT harmonic pitch (B, 3, 32, 96) + explicit HPSS-like time/freq smoothing
        self.cqt_branch = nn.Sequential(
            _SEResBlock(3, 32, stride=(1, 2)),    # (32, 48)
            _SEResBlock(32, 64, stride=(2, 2)),   # (16, 24)
            _SEResBlock(64, 128, stride=(2, 2)),  # (8, 12)
            _SEResBlock(128, 160, stride=(2, 3)), # (4, 4)
        )
        # Branch 3: Acoustic DrumSep energy ratios + base ensemble + 2-pass neighbor hit context
        self.ctx_branch = nn.Sequential(
            nn.Linear(CTX_DIM, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )
        # Fusion head: global avg+max pool from both branches (224*2 + 160*2 + 128 = 896)
        self.head = nn.Sequential(
            nn.Linear(224 * 2 + 160 * 2 + 128, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(384, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(192, NUM_CLASSES),
        )

    def forward(self, mel_p: torch.Tensor, cqt_p: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        hm = self.mel_branch(mel_p)
        hq = self.cqt_branch(cqt_p)
        fm = torch.cat([hm.mean(dim=(-2, -1)), hm.amax(dim=(-2, -1))], dim=1)
        fq = torch.cat([hq.mean(dim=(-2, -1)), hq.amax(dim=(-2, -1))], dim=1)
        fc = self.ctx_branch(ctx)
        return self.head(torch.cat([fm, fq, fc], dim=1))  # (B, 8) logits


class DrumOnsetRefinerV10Inference(nn.Module):
    """ONNX wrapper normalizing mel_p & cqt_p internally and outputting (B, 8) probabilities."""

    def __init__(
        self,
        model: DrumOnsetRefinerV10,
        mel_mean: torch.Tensor,
        mel_std: torch.Tensor,
        cqt_mean: torch.Tensor,
        cqt_std: torch.Tensor,
    ):
        super().__init__()
        self.model = model
        self.register_buffer("mel_mean", mel_mean.view(1, 7, 1, 1))
        self.register_buffer("mel_std", mel_std.view(1, 7, 1, 1))
        self.register_buffer("cqt_mean", cqt_mean.view(1, 3, 1, 1))
        self.register_buffer("cqt_std", cqt_std.view(1, 3, 1, 1))

    def forward(self, mel_p: torch.Tensor, cqt_p: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        m = (mel_p - self.mel_mean) / (self.mel_std + 1e-5)
        q = (cqt_p - self.cqt_mean) / (self.cqt_std + 1e-5)
        return torch.sigmoid(self.model(m, q, ctx))


def refine_drum_probs_with_v10_refiner(
    probs: np.ndarray,
    feat7: np.ndarray,
    tom_cqt3: np.ndarray,
    ds_envs: np.ndarray,
    sess,
    *,
    class_weights: list[float] | tuple[float, ...],
    cand_min_prob: float = 0.22,
    fps: float = FPS,
    batch_size: int = 256,
) -> np.ndarray:
    """Two-pass onset-centered refinement of (T, 8) probabilities using DrumOnsetRefinerV10 ONNX."""
    t_len = min(len(probs), feat7.shape[1], tom_cqt3.shape[1], ds_envs.shape[1])
    if t_len < 16 or sess is None:
        return probs

    out = probs[:t_len].copy().astype(np.float32)
    w_arr = np.asarray(class_weights, dtype=np.float32)
    if np.all(w_arr <= 0.0):
        return out

    # Gather union of candidate peak frames across all 8 classes
    cand_set: set[int] = set()
    for c in range(NUM_CLASSES):
        pks, _ = find_peaks(out[:, c], height=cand_min_prob, distance=3)
        for pk in pks:
            cand_set.add(int(pk))
    if not cand_set:
        return out

    # Merge frames within 20ms (2 frames) keeping highest-energy peak
    sorted_raw = sorted(cand_set)
    cands: list[int] = []
    for f in sorted_raw:
        if cands and (f - cands[-1]) <= 2:
            if float(out[f].max()) > float(out[cands[-1]].max()):
                cands[-1] = f
        else:
            cands.append(f)
    cand_arr = np.asarray(cands, dtype=np.int32)
    n = len(cand_arr)

    mel_batch = np.empty((n, 7, WIN_FRAMES, MEL_POOLED_BINS), dtype=np.float32)
    cqt_batch = np.empty((n, 3, WIN_FRAMES, CQT_BINS), dtype=np.float32)
    for i, f in enumerate(cand_arr):
        mel_batch[i], cqt_batch[i] = extract_onset_patch(feat7, tom_cqt3, int(f))

    ctx = extract_candidate_context(cand_arr, ds_envs[:, :t_len], out)

    ref_probs = np.empty((n, NUM_CLASSES), dtype=np.float32)
    for st in range(0, n, batch_size):
        en = min(n, st + batch_size)
        ref_probs[st:en] = sess.run(
            ["probs"],
            {"mel_p": mel_batch[st:en], "cqt_p": cqt_batch[st:en], "ctx": ctx[st:en]},
        )[0]

    # Blend refined probabilities cleanly into ±2 frames around each candidate onset
    for i, f in enumerate(cand_arr):
        rp = ref_probs[i]
        a = max(0, int(f) - 2)
        b = min(t_len, int(f) + 3)
        for c in range(NUM_CLASSES):
            wc = float(w_arr[c])
            if wc <= 0.0:
                continue
            # Scale frame curve smoothly around peak so peak shape is preserved
            cur_pk = float(out[a:b, c].max())
            target_pk = (1.0 - wc) * cur_pk + wc * float(rp[c])
            if cur_pk > 1e-4:
                scale = target_pk / cur_pk
                out[a:b, c] = np.clip(out[a:b, c] * scale, 0.0, 1.0)
            elif target_pk > 0.15:
                # Rescue missed hit (e.g., Floor Tom or Ride) with sharp 3-frame pulse
                for df, g in ((-1, 0.65), (0, 1.0), (1, 0.65)):
                    fi = int(f) + df
                    if 0 <= fi < t_len:
                        out[fi, c] = max(out[fi, c], target_pk * g)
    return out
