"""Fase 3 (V11): DrumOnsetRefinerV11 — Song-Relative Tom-Kit Pitch Normalization + 2-Pass Contextual SE-ResNet.

Upgrades DrumOnsetRefinerV10 with:
  1. 6-ch TomCQT input (3-ch raw + 3-ch song-relative z-scored TomCQT -> adapts automatically to each drummer's tom tuning!).
  2. 108-dim acoustic/context vector (+12 song-level tom pitch rank & tom-vs-kick/snare ratio features).
  3. True 2-pass iterative neighborhood refinement during inference (pass 2 sees pass 1 predictions of ±4 neighbor hits!).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import FPS, NUM_CLASSES
from metrics import MIN_GAP_FRAMES

PRE_FRAMES = 8
POST_FRAMES = 24
WIN_FRAMES = PRE_FRAMES + POST_FRAMES  # 32 frames @ 100 FPS = 320ms
MEL_POOLED_BINS = 64
CQT_BINS = 96
CQT_IN_CH = 6  # 3 raw + 3 song-relative TomCQT!
CTX_DIM = 108  # 24 DrumSep env stats + 12 song-relative tom pitch/ratio stats + 8 base probs + 64 neighbor probs


def compute_song_tom_stats(
    tom_cqt3: np.ndarray,
    ds_envs: np.ndarray,
    frames: np.ndarray,
    p_base: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-song TomCQT baseline (3, 96) mean/std and per-candidate tom spectral centroid."""
    t_len = min(tom_cqt3.shape[1], ds_envs.shape[1], p_base.shape[0])
    n = len(frames)
    if n == 0 or t_len < 8:
        return (
            np.zeros((3, CQT_BINS), dtype=np.float32),
            np.ones((3, CQT_BINS), dtype=np.float32),
            np.zeros(n, dtype=np.float32),
        )

    # Identify active tom-like frames in this song to anchor the song's own kit tuning
    tom_env = ds_envs[2, :t_len]  # index 2 = "toms" in DS_TAGS
    p_tom_any = p_base[:t_len, [3, 5, 7]].max(axis=1)
    cand_f = np.clip(frames, 0, t_len - 1)
    tom_mask = (p_tom_any[cand_f] >= 0.18) | (tom_env[cand_f] >= float(np.percentile(tom_env, 85)))
    anchor_f = cand_f[tom_mask]
    if len(anchor_f) < 6:
        anchor_f = cand_f

    # Compute song-level CQT mean/std across anchor hits (+0..+6 frames attack/decay body)
    slices = []
    for f in anchor_f[:400]:
        en = min(t_len, int(f) + 6)
        slices.append(tom_cqt3[:, int(f) : en, :].mean(axis=1))  # (3, 96)
    arr = np.stack(slices, axis=0).astype(np.float32)  # (K, 3, 96)
    s_mean = arr.mean(axis=0)
    s_std = np.maximum(arr.std(axis=0), 0.35)

    # Compute pitch centroid on low-mid CQT bins (0..72 -> 36 Hz..450 Hz) for every candidate
    bins = np.linspace(0.0, 1.0, 72, dtype=np.float32)
    centroids = np.zeros(n, dtype=np.float32)
    for i, f0 in enumerate(cand_f):
        en = min(t_len, int(f0) + 6)
        spec = tom_cqt3[0, int(f0) : en, :72].astype(np.float32).mean(axis=0)  # ch0 = toms CQT
        # Softmax-like positive energy weighting over log-CQT
        s_shift = spec - float(spec.max())
        pwr = np.exp(np.clip(s_shift, -8.0, 0.0))
        centroids[i] = float((pwr * bins).sum() / max(1e-6, float(pwr.sum())))

    return s_mean.astype(np.float32), s_std.astype(np.float32), centroids


def extract_candidate_context_v11(
    frames: np.ndarray,
    ds_envs: np.ndarray,
    p_base: np.ndarray,
    centroids: np.ndarray,
    *,
    neighbor_probs: np.ndarray | None = None,
    p_base_drop_prob: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Build (N, 108) acoustic + song-relative tom pitch + neighborhood context vector."""
    n = len(frames)
    ctx = np.zeros((n, CTX_DIM), dtype=np.float32)
    if n == 0:
        return ctx

    t_len = p_base.shape[0]
    n_env = min(6, ds_envs.shape[0])

    # Song-level centroid quantiles across tom-active candidates
    p_tom_cand = np.array([float(p_base[min(t_len - 1, max(0, int(f))), [3, 5, 7]].max()) for f in frames], dtype=np.float32)
    tom_cents = centroids[p_tom_cand >= 0.18]
    if len(tom_cents) < 6:
        tom_cents = centroids
    q25, q50, q75 = np.percentile(tom_cents, [25.0, 50.0, 75.0]).astype(np.float32)
    iqr = max(0.04, float(q75 - q25))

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

        # +12 Song-relative tom pitch & stem-dominance ratios (indices 24..36)
        c_val = float(centroids[i])
        c_rank = float(np.mean(tom_cents <= c_val))  # 0.0 = lowest tom in song (Floor Tom), 1.0 = highest (Tom 1)!
        c_z = float(np.clip((c_val - float(q50)) / iqr, -3.0, 3.0)) / 3.0
        prev_c = float(centroids[i - 1]) if i > 0 and (f - int(frames[i - 1])) <= 60 else c_val
        next_c = float(centroids[i + 1]) if i + 1 < n and (int(frames[i + 1]) - f) <= 60 else c_val
        e_k, e_s, e_t, e_h, e_r, e_c = [float(pk[j]) for j in range(6)]
        ctx[i, 24] = c_val
        ctx[i, 25] = c_rank
        ctx[i, 26] = c_z
        ctx[i, 27] = float(np.clip((c_val - prev_c) * 4.0, -1.0, 1.0))  # pitch step from prev hit (tom fill descent!)
        ctx[i, 28] = float(np.clip((next_c - c_val) * 4.0, -1.0, 1.0))  # pitch step to next hit
        ctx[i, 29] = float(e_t / (e_t + e_k + 0.05))   # tom vs kick dominance
        ctx[i, 30] = float(e_t / (e_t + e_s + 0.05))   # tom vs snare dominance
        ctx[i, 31] = float(e_r / (e_r + e_h + 0.05))   # ride vs hihat dominance
        ctx[i, 32] = float(e_c / (e_c + e_r + e_h + 0.05))  # crash dominance
        ctx[i, 33] = float(su[2] / (pk[2] + 0.05))     # tom ring sustain ratio (floor tom rings longer!)
        ctx[i, 34] = float(su[4] / (pk[4] + 0.05))     # ride sustain ratio
        ctx[i, 35] = float(su[5] / (pk[5] + 0.05))     # crash sustain ratio

    # Local max p_base at candidate (±2 frames) -> indices 36..44
    base_at = np.zeros((n, NUM_CLASSES), dtype=np.float32)
    for i, f0 in enumerate(frames):
        f = int(f0)
        a, b = max(0, f - 2), min(t_len, f + 3)
        if b > a:
            base_at[i] = p_base[a:b].max(axis=0)

    if p_base_drop_prob > 0.0 and rng is not None:
        keep_mask = (rng.random((n, 1)) >= p_base_drop_prob).astype(np.float32)
        ctx[:, 36:44] = base_at * keep_mask
    else:
        ctx[:, 36:44] = base_at

    # Neighbor hit context: 4 prev + 4 next hits (indices 44..108)
    nb_src = neighbor_probs if neighbor_probs is not None else base_at
    for i in range(n):
        f_i = int(frames[i])
        off = 44
        for j in (i - 4, i - 3, i - 2, i - 1, i + 1, i + 2, i + 3, i + 4):
            if 0 <= j < n and abs(int(frames[j]) - f_i) <= 150:
                dt_decay = float(np.exp(-abs(int(frames[j]) - f_i) / 80.0))
                ctx[i, off : off + 8] = nb_src[j] * dt_decay
            off += 8

    return ctx


def extract_onset_patch_v11(
    feat7: np.ndarray,
    tom_cqt3: np.ndarray,
    song_cqt_mean: np.ndarray,
    song_cqt_std: np.ndarray,
    frame_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Slice centered [-8, +24) patch -> (7, 32, 64) mel and (6, 32, 96) [raw + song-relative] CQT."""
    t_len = feat7.shape[1]
    st = int(frame_idx) - PRE_FRAMES
    en = int(frame_idx) + POST_FRAMES
    c0, c1 = max(0, st), min(t_len, en)
    pl, pr = max(0, -st), max(0, en - t_len)

    f_sl = feat7[:, c0:c1, :].astype(np.float32, copy=False)
    q_sl = tom_cqt3[:, c0:c1, :].astype(np.float32, copy=False)
    if pl > 0 or pr > 0:
        f_sl = np.pad(f_sl, ((0, 0), (pl, pr), (0, 0)), mode="edge")
        q_sl = np.pad(q_sl, ((0, 0), (pl, pr), (0, 0)), mode="edge")

    f64 = 0.5 * (f_sl[:, :, 0::2] + f_sl[:, :, 1::2])
    q_rel = np.clip((q_sl - song_cqt_mean[:, None, :]) / song_cqt_std[:, None, :], -4.0, 4.0)
    q6 = np.concatenate([q_sl, q_rel], axis=0)  # (6, 32, 96)
    return np.ascontiguousarray(f64, dtype=np.float32), np.ascontiguousarray(q6, dtype=np.float32)


class _SEBlock(nn.Module):
    def __init__(self, ch: int, red: int = 4):
        super().__init__()
        mid = max(8, ch // red)
        self.fc = nn.Sequential(nn.Linear(ch, mid), nn.SiLU(), nn.Linear(mid, ch), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x.mean(dim=(-2, -1))).unsqueeze(-1).unsqueeze(-1)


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


class DrumOnsetRefinerV11(nn.Module):
    """V11 Stage-2 SE-ResNet: 7-ch DrumSep Mel + 6-ch Song-Relative TomCQT + 108-dim Acoustic/Neighbor Context."""

    def __init__(self, dropout: float = 0.25):
        super().__init__()
        self.mel_branch = nn.Sequential(
            _SEResBlock(7, 48, stride=(1, 2)),
            _SEResBlock(48, 96, stride=(2, 2)),
            _SEResBlock(96, 160, stride=(2, 2)),
            _SEResBlock(160, 224, stride=(2, 2)),
        )
        self.cqt_branch = nn.Sequential(
            _SEResBlock(CQT_IN_CH, 40, stride=(1, 2)),
            _SEResBlock(40, 80, stride=(2, 2)),
            _SEResBlock(80, 144, stride=(2, 2)),
            _SEResBlock(144, 192, stride=(2, 3)),
        )
        self.ctx_branch = nn.Sequential(
            nn.Linear(CTX_DIM, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(160, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(224 * 2 + 192 * 2 + 160, 448),
            nn.LayerNorm(448),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(448, 224),
            nn.LayerNorm(224),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(224, NUM_CLASSES),
        )

    def forward(self, mel_p: torch.Tensor, cqt_p: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        hm = self.mel_branch(mel_p)
        hq = self.cqt_branch(cqt_p)
        fm = torch.cat([hm.mean(dim=(-2, -1)), hm.amax(dim=(-2, -1))], dim=1)
        fq = torch.cat([hq.mean(dim=(-2, -1)), hq.amax(dim=(-2, -1))], dim=1)
        fc = self.ctx_branch(ctx)
        return self.head(torch.cat([fm, fq, fc], dim=1))


class DrumOnsetRefinerV11Inference(nn.Module):
    def __init__(
        self,
        model: DrumOnsetRefinerV11,
        mel_mean: torch.Tensor,
        mel_std: torch.Tensor,
        cqt_mean: torch.Tensor,
        cqt_std: torch.Tensor,
    ):
        super().__init__()
        self.model = model
        self.register_buffer("mel_mean", mel_mean.view(1, 7, 1, 1))
        self.register_buffer("mel_std", mel_std.view(1, 7, 1, 1))
        self.register_buffer("cqt_mean", cqt_mean.view(1, CQT_IN_CH, 1, 1))
        self.register_buffer("cqt_std", cqt_std.view(1, CQT_IN_CH, 1, 1))

    def forward(self, mel_p: torch.Tensor, cqt_p: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        m = (mel_p - self.mel_mean) / (self.mel_std + 1e-5)
        q = (cqt_p - self.cqt_mean) / (self.cqt_std + 1e-5)
        return torch.sigmoid(self.model(m, q, ctx))


def refine_drum_probs_with_v11_refiner(
    probs: np.ndarray,
    feat7: np.ndarray,
    tom_cqt3: np.ndarray,
    ds_envs: np.ndarray,
    sess,
    *,
    class_weights: list[float] | tuple[float, ...],
    cand_min_prob: float = 0.20,
    two_pass: bool = True,
    fps: float = FPS,
    batch_size: int = 256,
    device: str = "cpu",
) -> np.ndarray:
    """Two-pass song-relative onset-centered refinement of (T, 8) probabilities using DrumOnsetRefinerV11 (ONNX or PyTorch)."""
    t_len = min(len(probs), feat7.shape[1], tom_cqt3.shape[1], ds_envs.shape[1])
    if t_len < 16 or sess is None:
        return probs

    out = probs[:t_len].copy().astype(np.float32)
    w_arr = np.asarray(class_weights, dtype=np.float32)
    if np.all(w_arr <= 0.0):
        return out

    cand_set: set[int] = set()
    for c in range(NUM_CLASSES):
        dist = max(2, int(MIN_GAP_FRAMES[c]))
        pks, _ = find_peaks(out[:, c], height=cand_min_prob, distance=dist)
        for pk in pks:
            cand_set.add(int(pk))
    if not cand_set:
        return out

    sorted_raw = sorted(cand_set)
    cands: list[int] = []
    for f in sorted_raw:
        if cands and (f - cands[-1]) <= 1:
            if float(out[f].max()) > float(out[cands[-1]].max()):
                cands[-1] = f
        else:
            cands.append(f)
    cand_arr = np.asarray(cands, dtype=np.int32)
    n = len(cand_arr)

    s_mean, s_std, centroids = compute_song_tom_stats(tom_cqt3, ds_envs, cand_arr, out)
    mel_batch = np.empty((n, 7, WIN_FRAMES, MEL_POOLED_BINS), dtype=np.float32)
    cqt_batch = np.empty((n, CQT_IN_CH, WIN_FRAMES, CQT_BINS), dtype=np.float32)
    for i, f in enumerate(cand_arr):
        mel_batch[i], cqt_batch[i] = extract_onset_patch_v11(feat7, tom_cqt3, s_mean, s_std, int(f))

    is_torch_module = isinstance(sess, nn.Module)

    def _run_sess(ctx_mat: np.ndarray) -> np.ndarray:
        res = np.empty((n, NUM_CLASSES), dtype=np.float32)
        if is_torch_module:
            sess.eval()
            with torch.no_grad():
                for st in range(0, n, batch_size):
                    en = min(n, st + batch_size)
                    mp = torch.from_numpy(mel_batch[st:en]).to(device)
                    qp = torch.from_numpy(cqt_batch[st:en]).to(device)
                    cp = torch.from_numpy(ctx_mat[st:en]).to(device)
                    y_out = sess(mp, qp, cp)
                    if not isinstance(sess, DrumOnsetRefinerV11Inference):
                        y_out = torch.sigmoid(y_out)
                    res[st:en] = y_out.float().cpu().numpy()
        else:
            for st in range(0, n, batch_size):
                en = min(n, st + batch_size)
                res[st:en] = sess.run(
                    ["probs"],
                    {"mel_p": mel_batch[st:en], "cqt_p": cqt_batch[st:en], "ctx": ctx_mat[st:en]},
                )[0]
        return res

    ctx1 = extract_candidate_context_v11(cand_arr, ds_envs, out, centroids)
    pred = _run_sess(ctx1)

    if two_pass:
        # Pass 2: feed Pass-1 refined neighbor probabilities into ±4 neighbor slots for coherent fills & grooves!
        base_at = ctx1[:, 36:44]
        nb_blended = (0.5 * base_at + 0.5 * pred).astype(np.float32)
        ctx2 = extract_candidate_context_v11(cand_arr, ds_envs, out, centroids, neighbor_probs=nb_blended)
        pred = _run_sess(ctx2)

    # Splice refined probabilities back onto peak frames (±2 frames smooth Gaussian bump)
    for i, f0 in enumerate(cand_arr):
        f = int(f0)
        for c in range(NUM_CLASSES):
            w = float(w_arr[c])
            if w <= 0.0:
                continue
            p_ref = float(pred[i, c])
            for df, g in ((-2, 0.35), (-1, 0.75), (0, 1.0), (1, 0.75), (2, 0.35)):
                fi = f + df
                if 0 <= fi < t_len:
                    we = w * g
                    out[fi, c] = (1.0 - we) * out[fi, c] + we * p_ref

    return np.clip(out, 0.0, 1.0)

