"""Dual-resolution (fast attack + harmonic pitch) torchaudio Log-Mel extraction for guitar."""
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
    GUITAR_N_FFT_PITCH,
    GUITAR_N_MELS,
    GUITAR_SAMPLE_RATE,
)

_LOCK = threading.Lock()
_TRANSFORMS: dict[int, tuple[torchaudio.transforms.MelSpectrogram, torchaudio.transforms.MelSpectrogram]] = {}


def _get_transforms(sr: int):
    with _LOCK:
        pair = _TRANSFORMS.get(sr)
        if pair is None:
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
            t_pitch = torchaudio.transforms.MelSpectrogram(
                sample_rate=sr,
                n_fft=GUITAR_N_FFT_PITCH,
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
            t_fast.eval()
            t_pitch.eval()
            pair = (t_fast, t_pitch)
            _TRANSFORMS[sr] = pair
        return pair


def compute_guitar_mel(waveform: np.ndarray, sr: int = GUITAR_SAMPLE_RATE) -> np.ndarray:
    """Compute dual-channel Log-Mel spectrogram of shape (2, T, 128) in float32."""
    if len(waveform) == 0:
        return np.zeros((2, 0, GUITAR_N_MELS), dtype=np.float32)

    t_fast, t_pitch = _get_transforms(sr)
    wav_t = torch.from_numpy(np.ascontiguousarray(waveform, dtype=np.float32))
    with torch.no_grad():
        m1 = t_fast(wav_t).numpy()
        m2 = t_pitch(wav_t).numpy()
    l1 = np.log(m1 + GUITAR_LOG_EPS).T
    l2 = np.log(m2 + GUITAR_LOG_EPS).T
    t_len = min(l1.shape[0], l2.shape[0])
    return np.stack([l1[:t_len], l2[:t_len]], axis=0).astype(np.float32, copy=False)
