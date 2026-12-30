"""Pro Drums V12 Core: Realistic Bleed Augmentation, Soft SpecAugment, Mild Tom Pitch-Shift,
Asymmetric / Focal Multi-Task Losses, Tom & Fast-Song Oversampling, and Per-Class Temperature Scaling.

Designed for the clean 2-model Pro Drums V12 pipeline:
  1. DrumsConformerV11 (V12-upgraded backbone, 7-ch DrumSep Mel + 3-ch TomCQT)
  2. DrumOnsetRefinerV11 (2-pass song-relative onset refiner)
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, WeightedRandomSampler

from config import CHECKPOINTS_DIR, DRUM_CLASSES, NUM_CLASSES, SAMPLE_RATE

log = logging.getLogger("drums_v12_core")

V12_CONF_CKPT = CHECKPOINTS_DIR / "drums_conformer_v12_best.pt"
V12_REFINER_ONNX = CHECKPOINTS_DIR / "drum_onset_refiner_v12.onnx"

# Emphasize Toms, Floor Tom, Ride & Hi-Hat while keeping Kick/Snare strong
V12_CLASS_LOSS_WEIGHTS = (1.00, 1.15, 1.35, 2.35, 1.85, 2.45, 1.45, 2.90)
V12_CLASS_POS_WEIGHTS = (1.8, 2.0, 2.0, 3.4, 2.5, 3.6, 2.4, 4.0)

TOM_CLASS_INDICES = (3, 5, 7)  # tom1, tom2, floor_tom
FLOOR_TOM_IDX = 7
FAST_SONG_BPM_THRESHOLD = 165.0
BLEED_RATIO_RANGE = (0.05, 0.18)

# TomCQT uses 24 bins/octave -> 2.0 bins per semitone
TOM_CQT_BINS_PER_SEMITONE = 2.0


# ---------------------------------------------------------------------------
# 1. Realistic Data Augmentation (Synthetic Bleed + Soft SpecAugment + Tom Pitch-Shift)
# ---------------------------------------------------------------------------

def _as_rng(rng: np.random.Generator | None) -> np.random.Generator:
    return rng if rng is not None else np.random.default_rng()


def apply_random_eq_waveform(
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply a smooth random multi-band EQ curve in the FFT domain to simulate realistic bleed coloring."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        return arr.copy()
    g = _as_rng(rng)

    is_1d = arr.ndim == 1
    x = arr[None, :] if is_1d else arr
    n = x.shape[-1]
    if n < 16:
        return arr.copy()

    # Use scipy.fft with next_fast_len + 512-knot smooth EQ curve interpolation (max_diff < 7e-4, 1.6x faster)
    from scipy.fft import irfft, next_fast_len, rfft

    n_fft = int(next_fast_len(n, real=True))
    n_bins = n_fft // 2 + 1
    n_knots = min(512, n_bins)
    k_freqs = np.linspace(0.0, float(sr) * 0.5, n_knots, dtype=np.float32)
    log_f = np.log2(np.maximum(k_freqs, 20.0))

    # Random spectral tilt + 2 parametric peaking bands + optional gentle HP/LP rolloff
    tilt_db = float(g.uniform(-5.0, 5.0))
    tilt_pivot = float(np.log2(1000.0))
    eq_db = tilt_db * (log_f - tilt_pivot) / 4.0

    for _ in range(2):
        center_log = float(g.uniform(np.log2(140.0), np.log2(6500.0)))
        width_oct = float(g.uniform(0.45, 1.4))
        gain_db = float(g.uniform(-9.0, 7.0))
        eq_db = eq_db + gain_db * np.exp(-0.5 * ((log_f - center_log) / width_oct) ** 2)

    # Mild low-cut / high-cut simulating separation residual concentrating in guitar/vocal bands
    hp_hz = float(g.uniform(60.0, 320.0))
    lp_hz = float(g.uniform(4500.0, 14000.0))
    hp_atten = np.where(k_freqs < hp_hz, -12.0 * np.clip((hp_hz - k_freqs) / max(hp_hz, 1.0), 0.0, 1.0), 0.0)
    lp_atten = np.where(k_freqs > lp_hz, -10.0 * np.clip((k_freqs - lp_hz) / max(sr * 0.5 - lp_hz, 1.0), 0.0, 1.0), 0.0)
    eq_db = np.clip(eq_db + hp_atten + lp_atten, -18.0, 12.0)

    gain_k = (10.0 ** (eq_db / 20.0)).astype(np.float32)
    if n_knots == n_bins:
        gain_lin = gain_k
    else:
        gain_lin = np.interp(
            np.linspace(0.0, float(n_knots - 1), n_bins, dtype=np.float32),
            np.arange(n_knots, dtype=np.float32),
            gain_k,
        ).astype(np.float32)
    spec = rfft(x, n=n_fft, axis=-1, workers=1)
    y = irfft(spec * gain_lin[None, :], n=n_fft, axis=-1, workers=1)[..., :n].astype(np.float32)
    return y[0] if is_1d else y


def inject_synthetic_bleed_waveform(
    drums_audio: np.ndarray,
    bleed_audio: np.ndarray,
    *,
    ratio_range: tuple[float, float] = BLEED_RATIO_RANGE,
    sr: int = SAMPLE_RATE,
    rng: np.random.Generator | None = None,
    return_info: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, float]]:
    """Mix 5%-18% of random-EQ'd guitar/full_mix residual bleed into clean RB/RBN drums waveform."""
    drums = np.asarray(drums_audio, dtype=np.float32)
    bleed = np.asarray(bleed_audio, dtype=np.float32)
    g = _as_rng(rng)

    if drums.size == 0 or bleed.size == 0:
        info = {"ratio": 0.0, "applied": 0.0}
        return (drums.copy(), info) if return_info else drums.copy()

    # Align channel layout (mono <-> stereo)
    if drums.ndim == 2 and bleed.ndim == 1:
        bleed = np.stack([bleed, bleed], axis=0)
    elif drums.ndim == 1 and bleed.ndim == 2:
        bleed = bleed.mean(axis=0)
    elif drums.ndim == 2 and bleed.ndim == 2 and drums.shape[0] != bleed.shape[0]:
        bleed = np.repeat(bleed.mean(axis=0, keepdims=True), drums.shape[0], axis=0)

    target_len = drums.shape[-1]
    bleed_len = bleed.shape[-1]
    if bleed_len >= target_len:
        start = int(g.integers(0, bleed_len - target_len + 1))
        bleed_seg = bleed[..., start : start + target_len]
    else:
        reps = (target_len + bleed_len - 1) // max(1, bleed_len)
        bleed_seg = np.tile(bleed, (1, reps) if bleed.ndim == 2 else reps)[..., :target_len]

    bleed_eq = apply_random_eq_waveform(bleed_seg, sr=sr, rng=g)

    drums_rms = float(np.sqrt(np.mean(drums * drums))) + 1e-6
    bleed_rms = float(np.sqrt(np.mean(bleed_eq * bleed_eq))) + 1e-6

    lo, hi = float(ratio_range[0]), float(ratio_range[1])
    ratio = float(g.uniform(lo, hi))
    scaled_bleed = bleed_eq * (drums_rms / bleed_rms) * ratio

    mixed = (drums + scaled_bleed).astype(np.float32)
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.99:
        mixed = mixed * (0.99 / peak)

    if return_info:
        return mixed, {"ratio": ratio, "drums_rms": drums_rms, "bleed_rms": bleed_rms, "applied": 1.0}
    return mixed


def apply_random_eq_mel(
    mel_ft: np.ndarray,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply a smooth random EQ curve in log-mel domain on a (F, T) spectrogram."""
    mel = np.asarray(mel_ft, dtype=np.float32)
    if mel.size == 0:
        return mel.copy()
    g = _as_rng(rng)
    n_mels = mel.shape[0]
    bins = np.linspace(0.0, 1.0, n_mels, dtype=np.float32)

    # Smooth tilt + 2 Gaussian EQ bumps in natural-log power space
    tilt = float(g.uniform(-1.2, 1.2))
    curve = tilt * (bins - 0.5)
    for _ in range(2):
        mu = float(g.uniform(0.12, 0.88))
        sigma = float(g.uniform(0.06, 0.22))
        amp = float(g.uniform(-1.6, 1.4))
        curve = curve + amp * np.exp(-0.5 * ((bins - mu) / sigma) ** 2)
    return (mel + curve[:, None]).astype(np.float32)


def inject_synthetic_bleed_features(
    f7_ft: np.ndarray,
    bleed_mel_ft: np.ndarray | None = None,
    *,
    ratio_range: tuple[float, float] = BLEED_RATIO_RANGE,
    rng: np.random.Generator | None = None,
    return_info: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, float]]:
    """Inject 5%-18% random-EQ'd guitar/full_mix bleed directly in 7-ch Log-Mel (7, 128, T) space.

    Channel layout of f7_ft: [0: mix, 1: kick, 2: snare, 3: toms, 4: hh, 5: ride, 6: crash].
    """
    x = np.asarray(f7_ft, dtype=np.float32).copy()
    g = _as_rng(rng)
    if x.ndim != 3 or x.shape[0] < 1 or x.shape[2] == 0:
        info = {"ratio": 0.0, "applied": 0.0}
        return (x, info) if return_info else x

    n_ch, n_mels, t_len = x.shape
    lo, hi = float(ratio_range[0]), float(ratio_range[1])
    ratio = float(g.uniform(lo, hi))

    if bleed_mel_ft is not None and bleed_mel_ft.size > 0:
        bm = np.asarray(bleed_mel_ft, dtype=np.float32)
        if bm.ndim == 2 and bm.shape[0] != n_mels and bm.shape[1] == n_mels:
            bm = bm.T
        if bm.shape[1] >= t_len:
            st = int(g.integers(0, bm.shape[1] - t_len + 1))
            bm_seg = bm[:, st : st + t_len]
        else:
            reps = (t_len + bm.shape[1] - 1) // max(1, bm.shape[1])
            bm_seg = np.tile(bm, (1, reps))[:, :t_len]
        bleed_eq = apply_random_eq_mel(bm_seg, rng=g)
    else:
        # Fallback structured harmonic-like bleed in log-mel domain when no external stem is passed
        base_floor = float(np.percentile(x[0], 20))
        bins = np.linspace(0.0, 1.0, n_mels, dtype=np.float32)
        center = float(g.uniform(0.22, 0.72))
        env_t = np.clip(0.5 + 0.5 * np.sin(np.linspace(0.0, float(g.uniform(4.0, 16.0)), t_len, dtype=np.float32)), 0.1, 1.0)
        spec_f = np.exp(-0.5 * ((bins - center) / float(g.uniform(0.10, 0.28))) ** 2)
        bleed_eq = base_floor + np.log(np.maximum(1e-4, spec_f[:, None] * env_t[None, :])) * 2.0
        bleed_eq = apply_random_eq_mel(bleed_eq.astype(np.float32), rng=g)

    # Energy-matched linear-power mixing so 5%-18% bleed ratio is physically accurate
    mix_pwr = np.exp(np.clip(x[0], -14.0, 14.0))
    bleed_pwr = np.exp(np.clip(bleed_eq, -14.0, 14.0))
    mean_mix = float(np.mean(mix_pwr)) + 1e-6
    mean_bleed = float(np.mean(bleed_pwr)) + 1e-6
    bleed_pwr_matched = bleed_pwr * (mean_mix / mean_bleed)

    # Mix channel gets full bleed ratio; DrumSep sub-stems get realistic stem-specific leakage
    # [mix, kick, snare, toms, hh, ride, crash]
    stem_leak_factors = (1.0, 0.25, 0.55, 0.60, 0.65, 0.70, 0.60)
    eps_floor = 1e-6
    for ch in range(min(n_ch, len(stem_leak_factors))):
        ch_ratio = ratio * stem_leak_factors[ch]
        ch_pwr = np.exp(np.clip(x[ch], -14.0, 14.0))
        blended_pwr = ch_pwr + ch_ratio * bleed_pwr_matched
        x[ch] = np.log(np.maximum(eps_floor, blended_pwr)).astype(np.float32)

    if return_info:
        return x, {"ratio": ratio, "applied": 1.0}
    return x


def apply_soft_spec_augment(
    f7_ft: np.ndarray,
    cqt3_ft: np.ndarray | None = None,
    *,
    freq_mask_prob: float = 0.45,
    time_mask_prob: float = 0.35,
    max_freq_width: int = 8,
    max_time_width: int = 5,
    mask_strength_range: tuple[float, float] = (0.55, 0.85),
    gain_jitter_prob: float = 0.65,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Apply gentle SpecAugment (soft frequency/time attenuation + per-stem gain jitter) on (7, 128, T)."""
    g = _as_rng(rng)
    x = np.asarray(f7_ft, dtype=np.float32).copy()
    q = None if cqt3_ft is None else np.asarray(cqt3_ft, dtype=np.float32).copy()
    _, n_mels, t_len = x.shape

    # Global & per-stem gain jitter
    if g.random() < gain_jitter_prob:
        dj = float(g.uniform(-0.30, 0.30))
        x += dj
        if q is not None:
            q += dj * 0.5
    if g.random() < gain_jitter_prob and x.shape[0] > 1:
        for ch in range(1, x.shape[0]):
            x[ch] += float(g.uniform(-0.22, 0.22))

    # Soft frequency masking (1-2 narrow bands)
    if g.random() < freq_mask_prob and n_mels > 4:
        n_masks = int(g.integers(1, 3))
        for _ in range(n_masks):
            bw = int(g.integers(3, max(4, min(max_freq_width + 1, n_mels // 4))))
            f0 = int(g.integers(0, n_mels - bw + 1))
            alpha = float(g.uniform(mask_strength_range[0], mask_strength_range[1]))
            fill = x[:, f0 : f0 + bw, :].mean(axis=(1, 2), keepdims=True)
            x[:, f0 : f0 + bw, :] = (1.0 - alpha) * x[:, f0 : f0 + bw, :] + alpha * fill

    # Soft narrow time masking (20-50ms, soft blend so rapid fills are never fully erased)
    if g.random() < time_mask_prob and t_len > 12:
        n_masks = int(g.integers(1, 3))
        for _ in range(n_masks):
            tw = int(g.integers(2, max(3, min(max_time_width + 1, t_len // 8))))
            t0 = int(g.integers(0, t_len - tw + 1))
            alpha = float(g.uniform(mask_strength_range[0] * 0.8, mask_strength_range[1] * 0.85))
            fill_x = x[:, :, t0 : t0 + tw].mean(axis=2, keepdims=True)
            x[:, :, t0 : t0 + tw] = (1.0 - alpha) * x[:, :, t0 : t0 + tw] + alpha * fill_x
            if q is not None and q.shape[-1] == t_len:
                fill_q = q[:, :, t0 : t0 + tw].mean(axis=2, keepdims=True)
                q[:, :, t0 : t0 + tw] = (1.0 - alpha) * q[:, :, t0 : t0 + tw] + alpha * fill_q

    return x, q


def _shift_freq_axis_1d(arr_ft: np.ndarray, shift_bins: float) -> np.ndarray:
    """Shift a (F, T) spectrogram along its frequency axis by fractional `shift_bins` with edge clamping."""
    if abs(shift_bins) < 1e-4 or arr_ft.size == 0:
        return arr_ft.copy()
    n_f, _ = arr_ft.shape
    src_idx = np.clip(np.arange(n_f, dtype=np.float32) - float(shift_bins), 0.0, float(n_f - 1))
    lo = np.floor(src_idx).astype(np.int32)
    hi = np.minimum(n_f - 1, lo + 1)
    frac = (src_idx - lo).astype(np.float32)[:, None]
    return ((1.0 - frac) * arr_ft[lo] + frac * arr_ft[hi]).astype(np.float32)


def apply_mild_tom_pitch_shift(
    f7_ft: np.ndarray,
    cqt3_ft: np.ndarray,
    *,
    max_semitones: float = 1.0,
    prob: float = 0.55,
    rng: np.random.Generator | None = None,
    return_shift: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, float]:
    """Mild pitch-shift on toms (±max_semitones, default ±1.0 st = ±2 CQT bins) to diversify kit tunings."""
    g = _as_rng(rng)
    x = np.asarray(f7_ft, dtype=np.float32).copy()
    q = np.asarray(cqt3_ft, dtype=np.float32).copy()

    if max_semitones <= 0.0 or g.random() >= prob:
        return (x, q, 0.0) if return_shift else (x, q)

    # Avoid tiny no-op shifts near 0 when triggered
    semi = float(g.uniform(-max_semitones, max_semitones))
    if abs(semi) < 0.15:
        semi = 0.25 if semi >= 0.0 else -0.25

    # TomCQT ch0 = toms stem (24 bins/oct -> 2.0 bins/semitone)
    cqt_shift = semi * TOM_CQT_BINS_PER_SEMITONE
    if q.ndim == 3 and q.shape[0] >= 1:
        q[0] = _shift_freq_axis_1d(q[0], cqt_shift)

    # Corresponding mild vertical shift on DrumSep toms Mel channel (f7[3])
    # ~1.35 Mel bins per semitone in the tom fundamental region (60-450 Hz)
    if x.ndim == 3 and x.shape[0] > 3:
        x[3] = _shift_freq_axis_1d(x[3], semi * 1.35)

    return (x, q, semi) if return_shift else (x, q)


def build_soft_drum_targets(
    event_frames: np.ndarray,
    event_classes: np.ndarray,
    t_len: int,
    neighbor_val: float = 0.35,
) -> tuple[np.ndarray, np.ndarray]:
    """Build (T, 8) soft and hard frame-level onset targets from event frame/class arrays."""
    y_soft = np.zeros((t_len, NUM_CLASSES), dtype=np.float32)
    y_hard = np.zeros((t_len, NUM_CLASSES), dtype=np.float32)
    for f, c in zip(event_frames, event_classes):
        fi, ci = int(f), int(c)
        if not (0 <= fi < t_len and 0 <= ci < NUM_CLASSES):
            continue
        y_hard[fi, ci] = 1.0
        y_soft[fi, ci] = 1.0
        if neighbor_val > 0.0:
            if fi - 1 >= 0:
                y_soft[fi - 1, ci] = max(y_soft[fi - 1, ci], neighbor_val)
            if fi + 1 < t_len:
                y_soft[fi + 1, ci] = max(y_soft[fi + 1, ci], neighbor_val)
    return y_soft, y_hard


class DrumsV12Dataset(Dataset):
    """V12 Pro Drums Dataset with on-the-fly bleed injection, soft SpecAugment, and mild tom pitch-shift.

    Each item in `records` may contain either in-memory arrays (`feat`, `tom_cqt`, `event_frames`,
    `event_classes`, optional `bleed_mel`) or a `path` pointing to an `.npz` cache file, plus optional
    metadata (`bpm`, `is_clean_stem`, `tom_focus_prob`).
    """

    def __init__(
        self,
        records: Sequence[dict[str, Any]],
        *,
        seg_frames: int = 1024,
        augment: bool = True,
        bleed_bank_mels: Sequence[np.ndarray] | None = None,
        clean_bleed_prob: float = 0.85,
        sep_bleed_prob: float = 0.20,
        bleed_ratio_range: tuple[float, float] = BLEED_RATIO_RANGE,
        tom_pitch_prob: float = 0.55,
        tom_pitch_max_semitones: float = 1.0,
        tom_crop_prob: float = 0.55,
        seed: int = 1201,
    ):
        self.records = list(records)
        self.seg_frames = int(seg_frames)
        self.augment = bool(augment)
        self.bleed_bank_mels = list(bleed_bank_mels) if bleed_bank_mels else []
        self.clean_bleed_prob = float(clean_bleed_prob)
        self.sep_bleed_prob = float(sep_bleed_prob)
        self.bleed_ratio_range = (float(bleed_ratio_range[0]), float(bleed_ratio_range[1]))
        self.tom_pitch_prob = float(tom_pitch_prob)
        self.tom_pitch_max_semitones = float(tom_pitch_max_semitones)
        self.tom_crop_prob = float(tom_crop_prob)
        self.seed = int(seed)
        self._rng: np.random.Generator | None = None

    def _get_rng(self) -> np.random.Generator:
        if self._rng is None:
            info = torch.utils.data.get_worker_info()
            offset = (info.id * 1009) if info is not None else 0
            self._rng = np.random.default_rng(self.seed + offset)
        return self._rng

    def __len__(self) -> int:
        return len(self.records)

    def _load_record_raw(
        self, rec: dict[str, Any]
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray, np.ndarray | None]:
        """Load song arrays keeping native float16 layout (avoids full-song float32 cast/transpose)."""
        if "feat" in rec:
            feat = np.asarray(rec["feat"])
            cqt = None if rec.get("tom_cqt") is None else np.asarray(rec["tom_cqt"])
            ev_f = np.asarray(rec["event_frames"], dtype=np.int32)
            ev_c = np.asarray(rec["event_classes"], dtype=np.uint8)
            bleed_mel = None if rec.get("bleed_mel") is None else np.asarray(rec["bleed_mel"])
        else:
            p = Path(rec["path"])
            with np.load(p) as z:
                feat = z["feat"]
                cqt = z["tom_cqt"] if "tom_cqt" in z.files else None
                ev_f = z["event_frames"].astype(np.int32)
                ev_c = z["event_classes"].astype(np.uint8)
                bleed_mel = z["bleed_mel"] if "bleed_mel" in z.files else None
        return feat, cqt, ev_f, ev_c, bleed_mel

    def _load_record(self, rec: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray, np.ndarray | None]:
        feat, cqt, ev_f, ev_c, bleed_mel = self._load_record_raw(rec)
        feat = feat.astype(np.float32, copy=False)
        cqt = None if cqt is None else cqt.astype(np.float32, copy=False)
        bleed_mel = None if bleed_mel is None else bleed_mel.astype(np.float32, copy=False)
        # Normalize layout to (C, F, T)
        if feat.ndim == 3 and feat.shape[2] == 128 and feat.shape[1] != 128:
            feat = np.transpose(feat, (0, 2, 1))
        if cqt is not None and cqt.ndim == 3 and cqt.shape[2] == 96 and cqt.shape[1] != 96:
            cqt = np.transpose(cqt, (0, 2, 1))
        return feat, cqt, ev_f, ev_c, bleed_mel

    def extract_crop_from_raw(
        self,
        rec: dict[str, Any],
        feat: np.ndarray,
        cqt: np.ndarray | None,
        ev_f: np.ndarray,
        ev_c: np.ndarray,
        bleed_mel: np.ndarray | None,
        g: np.random.Generator,
    ) -> dict[str, torch.Tensor]:
        """Slice a single seg_frames crop directly from native-layout float16/float32 song arrays and augment."""
        feat_is_tf = feat.ndim == 3 and feat.shape[2] == 128 and feat.shape[1] != 128
        t_len = int(feat.shape[1] if feat_is_tf else feat.shape[2])
        cqt_is_tf = cqt is not None and cqt.ndim == 3 and cqt.shape[2] == 96 and cqt.shape[1] != 96
        has_q = cqt is not None and (int(cqt.shape[1] if cqt_is_tf else cqt.shape[2]) > 0)
        if has_q and cqt is not None:
            t_q = int(cqt.shape[1] if cqt_is_tf else cqt.shape[2])
            t_len = min(t_len, t_q)

        # Bias crop center toward tom hits (tom1/tom2/floor_tom) or dense regions
        if t_len <= self.seg_frames:
            st = 0
        else:
            tom_frames = ev_f[(ev_c == 3) | (ev_c == 5) | (ev_c == 7)]
            if self.augment and len(tom_frames) > 0 and g.random() < self.tom_crop_prob:
                center = int(tom_frames[int(g.integers(0, len(tom_frames)))])
                jitter = int(g.integers(-self.seg_frames // 3, max(1, self.seg_frames // 3)))
                st = max(0, min(t_len - self.seg_frames, center - self.seg_frames // 2 + jitter))
            elif self.augment:
                st = int(g.integers(0, t_len - self.seg_frames + 1))
            else:
                st = 0
        en = min(t_len, st + self.seg_frames)
        crop_len = en - st

        # Slice ONLY [st:en] before transposing and casting to float32 (~25x less memory work)
        if feat_is_tf:
            seg_f = np.transpose(feat[:, st:en, :], (0, 2, 1)).astype(np.float32, copy=True)
        else:
            seg_f = feat[:, :, st:en].astype(np.float32, copy=True)

        if has_q and cqt is not None:
            if cqt_is_tf:
                seg_q = np.transpose(cqt[:, st:en, :], (0, 2, 1)).astype(np.float32, copy=True)
            else:
                seg_q = cqt[:, :, st:en].astype(np.float32, copy=True)
        else:
            seg_q = np.zeros((3, 96, crop_len), dtype=np.float32)

        # Build targets only for the cropped window (preserving neighbor_val across st/en edges)
        seg_ys = np.zeros((crop_len, NUM_CLASSES), dtype=np.float32)
        seg_yh = np.zeros((crop_len, NUM_CLASSES), dtype=np.float32)
        if len(ev_f):
            m_ev = (ev_f >= st - 1) & (ev_f <= en)
            for f_raw, c_raw in zip(ev_f[m_ev], ev_c[m_ev]):
                fi = int(f_raw) - st
                ci = int(c_raw)
                if not (0 <= ci < NUM_CLASSES):
                    continue
                if 0 <= fi < crop_len:
                    seg_yh[fi, ci] = 1.0
                    seg_ys[fi, ci] = 1.0
                if 0 <= fi - 1 < crop_len:
                    if seg_ys[fi - 1, ci] < 0.35:
                        seg_ys[fi - 1, ci] = 0.35
                if 0 <= fi + 1 < crop_len:
                    if seg_ys[fi + 1, ci] < 0.35:
                        seg_ys[fi + 1, ci] = 0.35

        if seg_f.shape[-1] < self.seg_frames:
            pad = self.seg_frames - seg_f.shape[-1]
            seg_f = np.pad(seg_f, ((0, 0), (0, 0), (0, pad)), mode="edge")
            seg_q = np.pad(seg_q, ((0, 0), (0, 0), (0, pad)), mode="edge" if has_q else "constant")
            seg_ys = np.pad(seg_ys, ((0, pad), (0, 0)), mode="constant")
            seg_yh = np.pad(seg_yh, ((0, pad), (0, 0)), mode="constant")

        if self.augment:
            is_clean = bool(rec.get("is_clean_stem", True))
            b_prob = self.clean_bleed_prob if is_clean else self.sep_bleed_prob
            if g.random() < b_prob:
                src_bleed = bleed_mel
                if src_bleed is None and self.bleed_bank_mels:
                    src_bleed = self.bleed_bank_mels[int(g.integers(0, len(self.bleed_bank_mels)))]
                if src_bleed is not None and src_bleed.ndim == 2 and src_bleed.size > 0:
                    # Pre-slice bleed_mel window in float16 before float32 cast
                    bm_tf = (src_bleed.shape[0] != 128 and src_bleed.shape[1] == 128)
                    tb = int(src_bleed.shape[0] if bm_tf else src_bleed.shape[1])
                    if tb >= self.seg_frames:
                        bs = int(g.integers(0, tb - self.seg_frames + 1))
                        bm_sl = src_bleed[bs : bs + self.seg_frames, :].T if bm_tf else src_bleed[:, bs : bs + self.seg_frames]
                        src_bleed = bm_sl.astype(np.float32, copy=False)
                    else:
                        src_bleed = (src_bleed.T if bm_tf else src_bleed).astype(np.float32, copy=False)
                seg_f = inject_synthetic_bleed_features(
                    seg_f,
                    src_bleed,
                    ratio_range=self.bleed_ratio_range,
                    rng=g,
                )
            seg_f, seg_q_aug = apply_soft_spec_augment(seg_f, seg_q if has_q else None, rng=g)
            if seg_q_aug is not None:
                seg_q = seg_q_aug
            if has_q:
                seg_f, seg_q = apply_mild_tom_pitch_shift(
                    seg_f,
                    seg_q,
                    max_semitones=self.tom_pitch_max_semitones,
                    prob=self.tom_pitch_prob,
                    rng=g,
                )

        return {
            "f7": torch.from_numpy(np.ascontiguousarray(seg_f, dtype=np.float32)),
            "cqt3": torch.from_numpy(np.ascontiguousarray(seg_q, dtype=np.float32)),
            "has_cqt": torch.tensor(1.0 if has_q else 0.0, dtype=torch.float32),
            "y_soft": torch.from_numpy(np.ascontiguousarray(seg_ys, dtype=np.float32)),
            "y_hard": torch.from_numpy(np.ascontiguousarray(seg_yh, dtype=np.float32)),
        }

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rec = self.records[idx]
        g = self._get_rng()
        feat, cqt, ev_f, ev_c, bleed_mel = self._load_record_raw(rec)
        return self.extract_crop_from_raw(rec, feat, cqt, ev_f, ev_c, bleed_mel, g)


# ---------------------------------------------------------------------------
# 2. Asymmetric Loss, Focal Loss & Multi-Task V12 Loss
# ---------------------------------------------------------------------------

class AsymmetricDrumLoss(nn.Module):
    """Multi-label Asymmetric Loss (ASL, Ridnik et al.) adapted for sparse drum onset detection.

    Down-weights easy negatives aggressively (`gamma_neg`, `clip`) while keeping sharp positive
    gradients for rare hits (toms, floor tom, ride) with per-class weighting.
    """

    def __init__(
        self,
        gamma_pos: float = 0.0,
        gamma_neg: float = 3.0,
        clip: float = 0.05,
        class_weights: Sequence[float] | None = V12_CLASS_LOSS_WEIGHTS,
        pos_weights: Sequence[float] | None = V12_CLASS_POS_WEIGHTS,
        eps: float = 1e-6,
        detach_focusing: bool = True,
    ):
        super().__init__()
        self.gamma_pos = float(gamma_pos)
        self.gamma_neg = float(gamma_neg)
        self.clip = float(clip)
        self.eps = float(eps)
        self.detach_focusing = bool(detach_focusing)

        cw = torch.tensor(class_weights, dtype=torch.float32) if class_weights is not None else torch.ones(NUM_CLASSES)
        pw = torch.tensor(pos_weights, dtype=torch.float32) if pos_weights is not None else torch.ones(NUM_CLASSES)
        self.register_buffer("class_weights", cw)
        self.register_buffer("pos_weights", pw)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        lg = logits.float()
        y = targets.float().clamp(0.0, 1.0)
        probs = torch.sigmoid(lg)

        xs_pos = probs
        xs_neg = 1.0 - probs
        if self.clip > 0.0:
            xs_neg = (xs_neg + self.clip).clamp(max=1.0)

        # Basic log-likelihood terms
        los_pos = y * torch.log(xs_pos.clamp(min=self.eps))
        los_neg = (1.0 - y) * torch.log(xs_neg.clamp(min=self.eps))

        view_shape = [1] * (lg.ndim - 1) + [lg.shape[-1]]
        pw = self.pos_weights.to(lg.device).view(*view_shape)
        cw = self.class_weights.to(lg.device).view(*view_shape)

        loss = -(los_pos * pw + los_neg)

        if self.gamma_neg > 0.0 or self.gamma_pos > 0.0:
            pt = xs_pos * y + xs_neg * (1.0 - y)
            one_sided_gamma = self.gamma_pos * y + self.gamma_neg * (1.0 - y)
            one_sided_w = torch.pow((1.0 - pt).clamp(min=self.eps), one_sided_gamma)
            if self.detach_focusing:
                one_sided_w = one_sided_w.detach()
            loss = loss * one_sided_w

        return (loss * cw).mean()


class FocalDrumLoss(nn.Module):
    """Multi-label Focal BCE Loss with per-class and positive weighting for drum onset detection."""

    def __init__(
        self,
        gamma: float = 1.5,
        class_weights: Sequence[float] | None = V12_CLASS_LOSS_WEIGHTS,
        pos_weights: Sequence[float] | None = V12_CLASS_POS_WEIGHTS,
        eps: float = 1e-4,
    ):
        super().__init__()
        self.gamma = float(gamma)
        self.eps = float(eps)
        cw = torch.tensor(class_weights, dtype=torch.float32) if class_weights is not None else torch.ones(NUM_CLASSES)
        pw = torch.tensor(pos_weights, dtype=torch.float32) if pos_weights is not None else torch.ones(NUM_CLASSES)
        self.register_buffer("class_weights", cw)
        self.register_buffer("pos_weights", pw)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        lg = logits.float()
        y = targets.float().clamp(0.0, 1.0)
        probs = torch.sigmoid(lg)
        bce = F.binary_cross_entropy_with_logits(lg, y, reduction="none")
        pt = torch.where(y >= 0.5, probs, 1.0 - probs)
        focal_w = torch.pow((1.0 - pt).clamp(min=self.eps), self.gamma)

        view_shape = [1] * (lg.ndim - 1) + [lg.shape[-1]]
        pw = self.pos_weights.to(lg.device).view(*view_shape)
        cw = self.class_weights.to(lg.device).view(*view_shape)
        eff_pw = torch.where(y >= 0.5, pw, torch.ones_like(y))
        return (focal_w * bce * eff_pw * cw).mean()


class DrumsV12MultiTaskLoss(nn.Module):
    """Unified V12 training loss for DrumsConformerV11 (mc_onset + onset + class heads)."""

    def __init__(
        self,
        mode: str = "asl",
        *,
        gamma_pos: float = 0.0,
        gamma_neg: float = 3.0,
        asl_clip: float = 0.05,
        focal_gamma: float = 1.5,
        onset_weight: float = 0.25,
        class_weight: float = 0.15,
        class_weights: Sequence[float] = V12_CLASS_LOSS_WEIGHTS,
        pos_weights: Sequence[float] = V12_CLASS_POS_WEIGHTS,
    ):
        super().__init__()
        if mode not in ("asl", "focal", "asl+focal"):
            raise ValueError(f"Unsupported loss mode: {mode!r}")
        self.mode = mode
        self.onset_weight = float(onset_weight)
        self.class_weight = float(class_weight)
        self.asl = AsymmetricDrumLoss(
            gamma_pos=gamma_pos,
            gamma_neg=gamma_neg,
            clip=asl_clip,
            class_weights=class_weights,
            pos_weights=pos_weights,
        )
        self.focal = FocalDrumLoss(
            gamma=focal_gamma,
            class_weights=class_weights,
            pos_weights=pos_weights,
        )

    def _primary_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.mode == "asl":
            return self.asl(logits, targets)
        if self.mode == "focal":
            return self.focal(logits, targets)
        return 0.65 * self.asl(logits, targets) + 0.35 * self.focal(logits, targets)

    def forward(
        self,
        out: dict[str, torch.Tensor],
        y_soft: torch.Tensor,
        y_hard: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        loss_mc = self._primary_loss(out["mc_onset_logits"], y_soft)

        y_any = y_soft.amax(dim=-1, keepdim=True)
        on_lg = out["onset_logits"].float()
        on_bce = F.binary_cross_entropy_with_logits(on_lg, y_any, reduction="none")
        on_p = torch.sigmoid(on_lg)
        on_pt = torch.where(y_any >= 0.5, on_p, 1.0 - on_p)
        on_pw = torch.where(y_any >= 0.5, torch.full_like(y_any, 2.5), torch.ones_like(y_any))
        loss_on = (((1.0 - on_pt).clamp(min=1e-4) ** 1.5) * on_bce * on_pw).mean()

        cls_target = y_hard if y_hard is not None else y_soft
        loss_cls = self._primary_loss(out["class_logits"], cls_target)

        total = loss_mc + self.onset_weight * loss_on + self.class_weight * loss_cls
        return {
            "loss": total,
            "loss_mc": loss_mc.detach(),
            "loss_onset": loss_on.detach(),
            "loss_class": loss_cls.detach(),
        }


# ---------------------------------------------------------------------------
# 3. Tom & Fast-Song (>165 BPM) Oversampling Sampler
# ---------------------------------------------------------------------------

def compute_segment_sampling_weights(
    segments: Sequence[dict[str, Any]],
    *,
    tom_boost: float = 2.5,
    floor_tom_boost: float = 3.0,
    fast_bpm_threshold: float = FAST_SONG_BPM_THRESHOLD,
    fast_bpm_boost: float = 2.2,
    max_weight: float = 6.0,
) -> np.ndarray:
    """Compute oversampling weights for training segments/songs.

    Oversamples:
      - Segments containing `tom1`, `tom2`, or `floor_tom` hits (extra priority for `floor_tom`)
      - Songs / segments faster than `fast_bpm_threshold` (>165 BPM)
    """
    n = len(segments)
    weights = np.ones(n, dtype=np.float64)
    for i, seg in enumerate(segments):
        w = 1.0

        # Detect tom presence from explicit counts, `drum_counts`, `event_classes`, or boolean flags
        counts = seg.get("drum_counts") or seg.get("counts") or {}
        t1 = int(seg.get("tom1_count", counts.get("tom1", 0)))
        t2 = int(seg.get("tom2_count", counts.get("tom2", 0)))
        ft = int(seg.get("floor_tom_count", counts.get("floor_tom", 0)))

        if (t1 + t2 + ft) == 0 and "event_classes" in seg:
            ev_c = np.asarray(seg["event_classes"])
            t1 = int(np.sum(ev_c == 3))
            t2 = int(np.sum(ev_c == 5))
            ft = int(np.sum(ev_c == 7))

        has_toms = bool(seg.get("has_toms", False)) or (t1 + t2 + ft) > 0
        has_ft = bool(seg.get("has_floor_tom", False)) or ft > 0

        if has_ft:
            w *= float(floor_tom_boost)
        elif has_toms:
            w *= float(tom_boost)

        bpm = float(seg.get("bpm", seg.get("bpm_median", 0.0)) or 0.0)
        if bpm > float(fast_bpm_threshold):
            w *= float(fast_bpm_boost)

        weights[i] = min(float(max_weight), max(1e-3, w))
    return weights


def build_drums_v12_sampler(
    segments: Sequence[dict[str, Any]],
    *,
    num_samples: int | None = None,
    generator: torch.Generator | None = None,
    tom_boost: float = 2.5,
    floor_tom_boost: float = 3.0,
    fast_bpm_threshold: float = FAST_SONG_BPM_THRESHOLD,
    fast_bpm_boost: float = 2.2,
    max_weight: float = 6.0,
) -> WeightedRandomSampler:
    """Build a WeightedRandomSampler oversampling tom-rich segments and fast songs (>165 BPM)."""
    w = compute_segment_sampling_weights(
        segments,
        tom_boost=tom_boost,
        floor_tom_boost=floor_tom_boost,
        fast_bpm_threshold=fast_bpm_threshold,
        fast_bpm_boost=fast_bpm_boost,
        max_weight=max_weight,
    )
    return WeightedRandomSampler(
        weights=torch.from_numpy(w).double(),
        num_samples=int(num_samples) if num_samples is not None else len(segments),
        replacement=True,
        generator=generator,
    )


# ---------------------------------------------------------------------------
# 4. Per-Class Temperature Scaling Calibration
# ---------------------------------------------------------------------------

def compute_binary_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 15) -> float:
    """Compute binary Expected Calibration Error (ECE) on flat 1D predictions/targets."""
    p = np.asarray(probs, dtype=np.float64).ravel()
    y = np.asarray(targets, dtype=np.float64).ravel()
    if p.size == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(p.size)
    for b in range(n_bins):
        if b == n_bins - 1:
            mask = (p >= edges[b]) & (p <= edges[b + 1])
        else:
            mask = (p >= edges[b]) & (p < edges[b + 1])
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        ece += (cnt / n) * abs(float(np.mean(p[mask])) - float(np.mean(y[mask])))
    return float(ece)


def apply_temperature_scaling_logits_np(
    logits: np.ndarray,
    temperatures: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Apply per-class temperature scaling on (..., C) logits -> calibrated probabilities."""
    lg = np.asarray(logits, dtype=np.float32)
    temps = np.clip(np.asarray(temperatures, dtype=np.float32), 0.05, 20.0)
    scaled = np.clip(lg / temps, -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-scaled))).astype(np.float32)


def apply_temperature_scaling_probs_np(
    probs: np.ndarray,
    temperatures: Sequence[float] | np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """Apply per-class temperature scaling to already-sigmoid probabilities via logit transform."""
    p = np.clip(np.asarray(probs, dtype=np.float32), eps, 1.0 - eps)
    logits = np.log(p / (1.0 - p))
    return apply_temperature_scaling_logits_np(logits, temperatures)


class PerClassTemperatureScaler(nn.Module):
    """Per-class Temperature Scaling calibrator for 8-class Pro Drums logits.

    Calibrated on validation logits BEFORE feeding calibrated probabilities to DrumOnsetRefinerV11.
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        init_temps: Sequence[float] | None = None,
        min_temp: float = 0.25,
        max_temp: float = 5.0,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.min_temp = float(min_temp)
        self.max_temp = float(max_temp)
        if init_temps is not None:
            t0 = torch.tensor(list(init_temps), dtype=torch.float32).clamp(self.min_temp, self.max_temp)
        else:
            t0 = torch.ones(self.num_classes, dtype=torch.float32)
        self.log_temps = nn.Parameter(torch.log(t0))

    @property
    def temperatures(self) -> torch.Tensor:
        return torch.exp(self.log_temps).clamp(self.min_temp, self.max_temp)

    def temperatures_list(self) -> list[float]:
        return [round(float(x), 4) for x in self.temperatures.detach().cpu().tolist()]

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        temps = self.temperatures.to(logits.device)
        view_shape = [1] * (logits.ndim - 1) + [self.num_classes]
        return logits / temps.view(*view_shape)

    def predict_probs(self, logits: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(logits))

    def fit(
        self,
        val_logits: torch.Tensor | np.ndarray,
        val_targets: torch.Tensor | np.ndarray,
        *,
        max_iter: int = 80,
        lr: float = 0.25,
        pos_weight: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        """Calibrate per-class temperatures on validation logits/targets by minimizing BCE NLL."""
        lg = torch.as_tensor(val_logits, dtype=torch.float32).detach().reshape(-1, self.num_classes)
        yt = torch.as_tensor(val_targets, dtype=torch.float32).detach().reshape(-1, self.num_classes).clamp(0.0, 1.0)
        dev = self.log_temps.device
        lg = lg.to(dev)
        yt = yt.to(dev)

        pw_vec = None
        if pos_weight is not None:
            pw_vec = torch.tensor(list(pos_weight), dtype=torch.float32, device=dev)

        with torch.no_grad():
            raw_probs = torch.sigmoid(lg).cpu().numpy()
            yt_np = yt.cpu().numpy()
            nll_before = [
                float(
                    F.binary_cross_entropy_with_logits(
                        lg[:, c],
                        yt[:, c],
                        pos_weight=None if pw_vec is None else pw_vec[c],
                    ).item()
                )
                for c in range(self.num_classes)
            ]
            ece_before = [compute_binary_ece(raw_probs[:, c], (yt_np[:, c] >= 0.5).astype(np.float32)) for c in range(self.num_classes)]

        # Optimize each class scalar temperature independently for exact, fast convergence
        fitted_log_t = torch.zeros(self.num_classes, dtype=torch.float32, device=dev)
        min_lt = float(np.log(self.min_temp))
        max_lt = float(np.log(self.max_temp))

        for c in range(self.num_classes):
            lc = lg[:, c]
            yc = yt[:, c]
            pw_c = None if pw_vec is None else pw_vec[c]
            log_t = nn.Parameter(self.log_temps[c].detach().clone())
            opt = torch.optim.LBFGS([log_t], lr=lr, max_iter=max_iter, line_search_fn="strong_wolfe")

            def _closure() -> torch.Tensor:
                opt.zero_grad()
                t_val = torch.exp(log_t.clamp(min_lt, max_lt))
                loss = F.binary_cross_entropy_with_logits(lc / t_val, yc, pos_weight=pw_c)
                loss.backward()
                return loss

            opt.step(_closure)
            fitted_log_t[c] = log_t.detach().clamp(min_lt, max_lt)

        with torch.no_grad():
            self.log_temps.copy_(fitted_log_t)
            cal_lg = self.forward(lg)
            cal_probs = torch.sigmoid(cal_lg).cpu().numpy()
            nll_after = [
                float(
                    F.binary_cross_entropy_with_logits(
                        cal_lg[:, c],
                        yt[:, c],
                        pos_weight=None if pw_vec is None else pw_vec[c],
                    ).item()
                )
                for c in range(self.num_classes)
            ]
            ece_after = [compute_binary_ece(cal_probs[:, c], (yt_np[:, c] >= 0.5).astype(np.float32)) for c in range(self.num_classes)]

        return {
            "temperatures": self.temperatures_list(),
            "per_class": {
                DRUM_CLASSES[c]: {
                    "temperature": round(float(self.temperatures[c].item()), 4),
                    "nll_before": round(nll_before[c], 6),
                    "nll_after": round(nll_after[c], 6),
                    "ece_before": round(ece_before[c], 6),
                    "ece_after": round(ece_after[c], 6),
                }
                for c in range(self.num_classes)
            },
            "mean_nll_before": round(float(np.mean(nll_before)), 6),
            "mean_nll_after": round(float(np.mean(nll_after)), 6),
            "mean_ece_before": round(float(np.mean(ece_before)), 6),
            "mean_ece_after": round(float(np.mean(ece_after)), 6),
        }
