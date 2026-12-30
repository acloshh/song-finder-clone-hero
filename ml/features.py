"""Audio loading, stem mixing, and deterministic torchaudio Log-Mel feature extraction."""
from math import gcd
from pathlib import Path
import threading
import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch
import torchaudio

from config import FMAX, FMIN, HOP_LENGTH, LOG_EPS, N_FFT, N_MELS, SAMPLE_RATE

_MEL_LOCK = threading.Lock()
_MEL_TRANSFORMS: dict[int, torchaudio.transforms.MelSpectrogram] = {}


def _get_mel_transform(sr: int) -> torchaudio.transforms.MelSpectrogram:
    with _MEL_LOCK:
        tf = _MEL_TRANSFORMS.get(sr)
        if tf is None:
            tf = torchaudio.transforms.MelSpectrogram(
                sample_rate=sr,
                n_fft=N_FFT,
                hop_length=HOP_LENGTH,
                f_min=FMIN,
                f_max=FMAX,
                n_mels=N_MELS,
                power=2.0,
                center=True,
                pad_mode="reflect",
                norm="slaney",
                mel_scale="slaney",
            )
            tf.eval()
            _MEL_TRANSFORMS[sr] = tf
        return tf


def load_mono_audio(path: Path, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Load an audio file as float32 mono waveform resampled to target_sr."""
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    if sr != target_sr and len(mono) > 0:
        g = gcd(sr, target_sr)
        mono = resample_poly(mono, target_sr // g, sr // g).astype(np.float32, copy=False)
    return mono


def load_and_mix_drums(
    drum_paths: list[Path],
    target_sr: int = SAMPLE_RATE,
    stem_gains: list[float] | None = None,
    peak_norm: float = 0.95,
) -> np.ndarray:
    """Load Rock Band stems sequentially and mix to mono to minimize peak RAM usage."""
    if not drum_paths:
        raise ValueError("drum_paths must not be empty")

    mix: np.ndarray | None = None
    for idx, p in enumerate(drum_paths):
        stem = load_mono_audio(Path(p), target_sr=target_sr)
        if len(stem) == 0:
            continue
        gain = float(stem_gains[idx]) if stem_gains is not None and idx < len(stem_gains) else 1.0
        if gain != 1.0:
            stem = stem * gain

        if mix is None:
            mix = stem.copy()
        elif len(stem) > len(mix):
            new_mix = stem.copy()
            new_mix[: len(mix)] += mix
            mix = new_mix
        else:
            mix[: len(stem)] += stem

    if mix is None or len(mix) == 0:
        return np.zeros(0, dtype=np.float32)

    if peak_norm and peak_norm > 0.0:
        peak = float(np.max(np.abs(mix)))
        if peak > 1e-6:
            mix *= peak_norm / peak
    return mix


def compute_log_mel(waveform: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Compute deterministic Log-Mel spectrogram of shape (num_frames, N_MELS) in float32."""
    if len(waveform) == 0:
        return np.zeros((0, N_MELS), dtype=np.float32)

    mel_tf = _get_mel_transform(sr)
    wav_t = torch.from_numpy(np.ascontiguousarray(waveform, dtype=np.float32))
    with torch.no_grad():
        mel = mel_tf(wav_t).numpy()
    return np.log(mel + LOG_EPS).T.astype(np.float32, copy=False)
