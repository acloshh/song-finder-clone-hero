"""Dedicated CQT + Song-Relative Pitch Context Classifier for Pro Drums (not_tom / tom1 / tom2 / floor_tom)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from v8_utils import TOM_CQT_N_BINS

# Window around each candidate onset: [-6, +18] frames @ 100 fps -> 25 frames (250 ms)
TOM_PATCH_PRE = 6
TOM_PATCH_POST = 19
TOM_PATCH_T = TOM_PATCH_PRE + TOM_PATCH_POST  # 25
TOM_CQT_CH = 3  # [DrumSep toms, DrumSep kick, DrumSep snare]
# Context vector: 8 base drum probs + 6 DrumSep env values + 3 relative ratios + 5 song-relative pitch/energy stats = 22
TOM_CTX_DIM = 22
TOM_CLASSES = ("not_tom", "tom1", "tom2", "floor_tom")
TOM_NUM_CLASSES = 4


def extract_tom_patch(tom_cqt: np.ndarray, frame_idx: int) -> np.ndarray:
    """Extract (3, 25, 96) float32 CQT patch centered at frame_idx with edge/zero padding."""
    _, T, F = tom_cqt.shape
    patch = np.zeros((TOM_CQT_CH, TOM_PATCH_T, F), dtype=np.float32)
    f0 = int(frame_idx) - TOM_PATCH_PRE
    f1 = int(frame_idx) + TOM_PATCH_POST
    src0 = max(0, f0)
    src1 = min(T, f1)
    if src1 > src0:
        dst0 = src0 - f0
        dst1 = dst0 + (src1 - src0)
        patch[:, dst0:dst1, :] = tom_cqt[:, src0:src1, :].astype(np.float32, copy=False)
    # Per-patch normalization preserves spectral shape & relative inter-channel balance (toms vs kick vs snare)
    scale = float(np.percentile(patch, 98.0)) + 1e-4
    patch = np.clip(patch / max(0.35, scale), 0.0, 2.5)
    return patch


def compute_tom_cqt_pitch_stats(tom_cqt: np.ndarray, frames: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate per-candidate log-pitch centroid, low-band peak bin (45-350 Hz), and low-vs-mid energy ratio."""
    n = len(frames)
    if n == 0:
        z = np.zeros(0, dtype=np.float32)
        return z, z, z
    T = tom_cqt.shape[1]
    # Bins 0..78 cover 36.7 Hz -> 350 Hz (fundamental range of kick, floor tom, tom2, tom1, snare)
    bins = np.arange(TOM_CQT_N_BINS, dtype=np.float32)
    fund_sl = slice(4, 72)  # ~41 Hz to ~294 Hz
    fund_bins = bins[fund_sl]
    centroids = np.zeros(n, dtype=np.float32)
    peaks = np.zeros(n, dtype=np.float32)
    low_ratios = np.zeros(n, dtype=np.float32)

    for i, f in enumerate(frames):
        fi = int(f)
        a = max(0, fi - 1)
        b = min(T, fi + 8)
        if b <= a:
            continue
        spec = np.mean(tom_cqt[0, a:b, :].astype(np.float32), axis=0)  # toms channel
        fund = np.maximum(0.0, spec[fund_sl])
        w = fund ** 2
        s_w = float(w.sum()) + 1e-6
        centroids[i] = float((w * fund_bins).sum() / s_w)
        peaks[i] = float(fund_bins[int(np.argmax(fund))]) if fund.size else 30.0
        e_low = float(np.mean(spec[4:30]))   # ~41-95 Hz (floor tom / kick body)
        e_mid = float(np.mean(spec[30:66]))  # ~95-260 Hz (tom2 / tom1 body)
        low_ratios[i] = e_low / (e_low + e_mid + 1e-4)
    return centroids, peaks, low_ratios


def build_song_tom_contexts(
    tom_cqt: np.ndarray,
    base_probs: np.ndarray,
    ds_envs: dict[str, np.ndarray] | np.ndarray,
    frames: np.ndarray,
) -> np.ndarray:
    """Build (N, 22) song-relative context features for candidate tom frames in a single song."""
    n = len(frames)
    if n == 0:
        return np.zeros((0, TOM_CTX_DIM), dtype=np.float32)

    T = base_probs.shape[0]
    if isinstance(ds_envs, dict):
        env_tags = ("kick", "snare", "toms", "hh", "ride", "crash")
        env_mat = np.stack([np.asarray(ds_envs[t], dtype=np.float32) for t in env_tags], axis=0)
    else:
        env_mat = np.asarray(ds_envs, dtype=np.float32)
    T_e = env_mat.shape[1]

    centroids, peaks, low_ratios = compute_tom_cqt_pitch_stats(tom_cqt, frames)

    # Song-relative pitch stats computed over high-confidence tom-like candidates in THIS song
    # (so z-score and rank cleanly separate highest tom1 -> mid tom2 -> lowest floor_tom regardless of kit tuning!)
    tom_p_max = np.array(
        [float(np.max(base_probs[max(0, int(f) - 1) : min(T, int(f) + 2), [3, 5, 7]])) for f in frames],
        dtype=np.float32,
    )
    toms_env_at = np.array(
        [float(np.max(env_mat[2, max(0, int(f) - 1) : min(T_e, int(f) + 2)])) for f in frames],
        dtype=np.float32,
    )
    ref_mask = (tom_p_max >= 0.30) | (toms_env_at >= 0.25)
    if int(ref_mask.sum()) < 4:
        ref_mask = np.ones(n, dtype=bool)
    ref_c = centroids[ref_mask]
    ref_p = peaks[ref_mask]
    c_med = float(np.median(ref_c))
    c_std = float(np.std(ref_c)) + 2.5
    p_med = float(np.median(ref_p))
    p_std = float(np.std(ref_p)) + 2.5

    ctx = np.zeros((n, TOM_CTX_DIM), dtype=np.float32)
    for i, f in enumerate(frames):
        fi = int(f)
        lo_p, hi_p = max(0, fi - 1), min(T, fi + 2)
        p8 = np.max(base_probs[lo_p:hi_p], axis=0) if hi_p > lo_p else np.zeros(8, dtype=np.float32)
        lo_e, hi_e = max(0, fi - 1), min(T_e, fi + 2)
        e6 = np.max(env_mat[:, lo_e:hi_e], axis=1) if hi_e > lo_e else np.zeros(6, dtype=np.float32)

        e_k, e_s, e_t, e_hh, e_rd, e_cr = [float(x) for x in e6]
        e_cym = max(e_hh, e_rd, e_cr)
        r_tk = e_t / (e_t + e_k + 1e-4)
        r_ts = e_t / (e_t + e_s + 1e-4)
        r_tc = e_t / (e_t + e_cym + 1e-4)

        c_z = float(np.clip((centroids[i] - c_med) / c_std, -3.0, 3.0))
        p_z = float(np.clip((peaks[i] - p_med) / p_std, -3.0, 3.0))
        # Empirical quantile of this hit's centroid within the song's tom distribution (0=lowest floor_tom, 1=highest tom1)
        c_q = float(np.mean(ref_c <= centroids[i]))
        c_abs = float((centroids[i] - 36.0) / 24.0)  # normalized absolute pitch

        ctx[i, 0:8] = p8
        ctx[i, 8:14] = e6
        ctx[i, 14] = r_tk
        ctx[i, 15] = r_ts
        ctx[i, 16] = r_tc
        ctx[i, 17] = c_z
        ctx[i, 18] = p_z
        ctx[i, 19] = c_q
        ctx[i, 20] = c_abs
        ctx[i, 21] = float(low_ratios[i])
    return ctx


class TomCQTNetV8(nn.Module):
    """Compact 2D-CNN on (3, 25, 96) CQT patch + Song-Relative Pitch Context MLP -> 4-way logits."""

    def __init__(self, in_ch: int = TOM_CQT_CH, ctx_dim: int = TOM_CTX_DIM, n_classes: int = TOM_NUM_CLASSES, dropout: float = 0.25):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(in_ch, 24, kernel_size=3, padding=1),
            nn.BatchNorm2d(24),
            nn.GELU(),
            nn.MaxPool2d((2, 2)),  # (12, 48)
            nn.Conv2d(24, 48, kernel_size=3, padding=1),
            nn.BatchNorm2d(48),
            nn.GELU(),
            nn.MaxPool2d((2, 2)),  # (6, 24)
            nn.Conv2d(48, 96, kernel_size=3, padding=1),
            nn.BatchNorm2d(96),
            nn.GELU(),
            nn.MaxPool2d((2, 2)),  # (3, 12)
            nn.Conv2d(96, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
        )
        # Preserve frequency axis summary + global pool (critical for distinguishing tom pitch height!)
        self.freq_proj = nn.Conv1d(128, 32, kernel_size=1)
        self.ctx_mlp = nn.Sequential(
            nn.Linear(ctx_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, 64),
            nn.GELU(),
        )
        # 128 (avg pool) + 128 (max pool) + 32*12 (freq profile) + 64 (ctx) = 704
        self.head = nn.Sequential(
            nn.Linear(128 + 128 + 32 * 12 + 64, 160),
            nn.LayerNorm(160),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(160, n_classes),
        )

    def forward(self, patch: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        h = self.cnn(patch)  # (B, 128, 3, 12)
        h_avg = h.mean(dim=(2, 3))
        h_max = h.amax(dim=(2, 3))
        h_freq = self.freq_proj(h.mean(dim=2)).flatten(1)  # (B, 32*12)
        c = self.ctx_mlp(ctx)
        return self.head(torch.cat([h_avg, h_max, h_freq, c], dim=1))


class TomCQTNetV8Inference(nn.Module):
    """ONNX-safe softmax wrapper for TomCQTNetV8."""

    def __init__(self, model: TomCQTNetV8):
        super().__init__()
        self.model = model

    def forward(self, patch: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.model(patch, ctx), dim=-1)


def refine_probs_with_tom_cqt(
    probs: np.ndarray,
    tom_cqt: np.ndarray | None,
    ds_envs: dict[str, np.ndarray] | np.ndarray | None,
    tom_sess,
    *,
    fps: float = 100.0,
    cand_prob_th: float = 0.20,
    cand_env_th: float = 0.28,
    alpha_cqt: float = 0.55,
    suppress_w: float = 0.65,
    ft_rescue_boost: float = 0.12,
) -> np.ndarray:
    """Refine (T, 8) Pro Drums tom probabilities (tom1=3, tom2=5, floor_tom=7) using TomCQTNetV8 ONNX."""
    if tom_sess is None or tom_cqt is None or ds_envs is None or len(probs) == 0:
        return probs

    from metrics import pick_peaks

    T = probs.shape[0]
    tom_max = np.max(probs[:, [3, 5, 7]], axis=1)
    if isinstance(ds_envs, dict):
        env_t = np.asarray(ds_envs["toms"], dtype=np.float32)
    else:
        env_t = np.asarray(ds_envs[2], dtype=np.float32)

    pks_p = pick_peaks(tom_max, threshold=cand_prob_th, min_gap_frames=5, fps=fps)
    pks_e = pick_peaks(env_t, threshold=cand_env_th, min_gap_frames=5, fps=fps)
    cand_set = {int(round(t * fps)) for t in pks_p}
    for t in pks_e:
        fi = int(round(t * fps))
        if 0 <= fi < T and float(tom_max[max(0, fi - 1) : min(T, fi + 2)].max()) >= 0.12:
            cand_set.add(fi)
    frames = np.asarray(sorted(f for f in cand_set if 0 <= f < T), dtype=np.int32)
    if len(frames) == 0:
        return probs

    ctx = build_song_tom_contexts(tom_cqt, probs, ds_envs, frames)
    patches = np.stack([extract_tom_patch(tom_cqt, int(f)) for f in frames], axis=0)

    # Batched ONNX inference
    q_list = []
    for i0 in range(0, len(frames), 256):
        q_b = tom_sess.run(
            ["probs"],
            {
                "patch": patches[i0 : i0 + 256].astype(np.float32, copy=False),
                "ctx": ctx[i0 : i0 + 256].astype(np.float32, copy=False),
            },
        )[0]
        q_list.append(q_b)
    q = np.concatenate(q_list, axis=0)  # (N, 4): [not_tom, tom1, tom2, floor_tom]

    out = probs.copy().astype(np.float32)
    tom_cols = (3, 5, 7)
    for idx, fi in enumerate(frames):
        lo, hi = max(0, int(fi) - 1), min(T, int(fi) + 2)
        q_nt, q_t1, q_t2, q_ft = [float(x) for x in q[idx]]
        q_toms = (q_t1, q_t2, q_ft)
        q_sum = q_t1 + q_t2 + q_ft

        # Local base tom mass
        base_local = np.max(out[lo:hi, tom_cols], axis=0)
        base_max = float(np.max(base_local))

        if q_nt >= 0.55:
            # Strong anti-bleed suppression (kick/snare/cymbal mistaken for tom)
            scale = max(0.05, 1.0 - suppress_w * q_nt)
            out[lo:hi, 3] *= scale
            out[lo:hi, 5] *= scale
            out[lo:hi, 7] *= scale
        else:
            # Blend base probability mass with CQT tom-class distribution
            for k, c_idx in enumerate(tom_cols):
                target_p = q_toms[k] * (0.65 + 0.35 * max(base_max, q_sum))
                if c_idx == 7 and q_ft >= max(q_t1, q_t2) and q_ft >= 0.42:
                    target_p = min(0.98, target_p + ft_rescue_boost * q_ft)
                # Preserve exact peak timing inside [lo:hi]
                peak_rel = int(np.argmax(out[lo:hi, c_idx]))
                blended_peak = (1.0 - alpha_cqt) * float(out[lo + peak_rel, c_idx]) + alpha_cqt * target_p
                out[lo + peak_rel, c_idx] = float(np.clip(blended_peak, 0.0, 0.99))
                # Dampen competing wrong tom classes when CQT strongly picks a different tom
                if q_toms[k] < 0.15 and q_sum >= 0.55:
                    out[lo:hi, c_idx] *= max(0.20, 1.0 - 0.65 * alpha_cqt)
    return out
