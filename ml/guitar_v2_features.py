"""Pitch-equivariant 3-channel (Fast Mel + 24-bin/oct Log-CQ + Positive Harmonic Flux) guitar v2 features."""
import math
import threading
import numpy as np
import torch
import torchaudio

from guitar_config import (
    GUITAR_FMAX,
    GUITAR_FMIN,
    GUITAR_HOP_LENGTH,
    GUITAR_LOG_EPS,
    GUITAR_N_FFT_FAST,
    GUITAR_N_MELS,
    GUITAR_SAMPLE_RATE,
)

V2_CQ_N_FFT = 8192
V2_CQ_BINS_PER_OCT = 24
V2_CQ_E2_HZ = 82.4068892282175
V2_CQ_N_LOW = 120   # 5 octaves (E2 .. D#7) at exact 24 bins/octave = 2 bins/semitone
V2_CQ_N_HIGH = 8    # 8 high-harmonic centers up to 8000 Hz -> total 128 bins
V2_IN_CH = 3

_LOCK = threading.Lock()
_CACHE: dict[int, tuple[torchaudio.transforms.MelSpectrogram, torchaudio.transforms.Spectrogram, np.ndarray]] = {}


def _build_cq_filterbank(sr: int, n_fft: int = V2_CQ_N_FFT) -> np.ndarray:
    """Build deterministic L1-normalized triangular filterbank of shape (128, n_fft//2 + 1)."""
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sr / 2.0, n_freqs, dtype=np.float64)

    low_centers = V2_CQ_E2_HZ * (2.0 ** (np.arange(V2_CQ_N_LOW, dtype=np.float64) / V2_CQ_BINS_PER_OCT))
    high_start = low_centers[-1] * (2.0 ** (1.0 / 12.0))
    high_centers = np.geomspace(high_start, GUITAR_FMAX, V2_CQ_N_HIGH + 1, endpoint=False)[:V2_CQ_N_HIGH]
    centers = np.concatenate([low_centers, high_centers])

    # Neighbor anchors for asymmetric triangular filters
    ext = np.empty(len(centers) + 2, dtype=np.float64)
    ext[1:-1] = centers
    ext[0] = centers[0] / (2.0 ** (1.0 / V2_CQ_BINS_PER_OCT))
    ext[-1] = min(sr / 2.0, centers[-1] * (centers[-1] / centers[-2]))

    fb = np.zeros((len(centers), n_freqs), dtype=np.float32)
    df = sr / float(n_fft)
    for m in range(len(centers)):
        f_l, f_c, f_r = ext[m], ext[m + 1], ext[m + 2]
        # Ensure minimum support of +-1 FFT bin so narrow low filters never go zero
        f_l = min(f_l, f_c - df)
        f_r = max(f_r, f_c + df)
        up = (fft_freqs - f_l) / max(1e-6, f_c - f_l)
        dn = (f_r - fft_freqs) / max(1e-6, f_r - f_c)
        w = np.maximum(0.0, np.minimum(up, dn))
        s = float(w.sum())
        if s > 0.0:
            w /= s
        fb[m] = w.astype(np.float32)
    return fb


def _get_transforms(sr: int):
    with _LOCK:
        item = _CACHE.get(sr)
        if item is None:
            t_fast = torchaudio.transforms.MelSpectrogram(
                sample_rate=sr,
                n_fft=GUITAR_N_FFT_FAST,
                hop_length=GUITAR_HOP_LENGTH,
                f_min=GUITAR_FMIN,
                f_max=GUITAR_FMAX,
                n_mels=GUITAR_N_MELS,
                power=2.0,
                center=True,
                pad_mode="reflect",
                norm="slaney",
                mel_scale="slaney",
            )
            t_spec = torchaudio.transforms.Spectrogram(
                n_fft=V2_CQ_N_FFT,
                hop_length=GUITAR_HOP_LENGTH,
                power=2.0,
                center=True,
                pad_mode="reflect",
            )
            t_fast.eval()
            t_spec.eval()
            fb = _build_cq_filterbank(sr, n_fft=V2_CQ_N_FFT)
            item = (t_fast, t_spec, fb)
            _CACHE[sr] = item
        return item


def compute_guitar_v2_features(waveform: np.ndarray, sr: int = GUITAR_SAMPLE_RATE) -> np.ndarray:
    """Compute 3-channel (Fast Mel, Pitch-Equivariant Log-CQ, Positive Harmonic Flux) -> (3, T, 128)."""
    if len(waveform) == 0:
        return np.zeros((V2_IN_CH, 0, GUITAR_N_MELS), dtype=np.float32)

    t_fast, t_spec, fb = _get_transforms(sr)
    wav_t = torch.from_numpy(np.ascontiguousarray(waveform, dtype=np.float32))
    with torch.no_grad():
        mel = t_fast(wav_t).numpy()
        spec = t_spec(wav_t).numpy()  # (4097, T)

    ch0 = np.log(mel + GUITAR_LOG_EPS).T
    cq = fb @ spec
    ch1 = np.log(cq + GUITAR_LOG_EPS).T
    ch2 = np.maximum(0.0, np.diff(ch1, axis=0, prepend=ch1[:1]))

    t_len = min(ch0.shape[0], ch1.shape[0], ch2.shape[0])
    return np.stack([ch0[:t_len], ch1[:t_len], ch2[:t_len]], axis=0).astype(np.float32, copy=False)
