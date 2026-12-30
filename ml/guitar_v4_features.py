"""Multimodal 5-channel Guitar v4 features: [FastMel, Log-CQ, HarmonicFlux, BasicPitch-Note, BasicPitch-Onset] -> (5, T, 128)."""
from __future__ import annotations

from typing import Optional

import numpy as np

from guitar_config import GUITAR_N_MELS, GUITAR_SAMPLE_RATE
from guitar_v2_features import compute_guitar_v2_features
from pitch_transcriber import extract_basic_pitch_pianoroll_128

V4_IN_CH = 5


def compute_guitar_v4_features(
    waveform: np.ndarray,
    sr: int = GUITAR_SAMPLE_RATE,
    bp_roll: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute aligned 5-ch audio + Basic Pitch piano-roll features -> (5, T, 128) float32."""
    feat3 = compute_guitar_v2_features(waveform, sr=sr)  # (3, T, 128)
    t_len = feat3.shape[1]
    if t_len == 0:
        return np.zeros((V4_IN_CH, 0, GUITAR_N_MELS), dtype=np.float32)

    if bp_roll is None:
        bp_roll = extract_basic_pitch_pianoroll_128(waveform, target_frames=t_len, sr=sr)
    else:
        bp_roll = np.asarray(bp_roll, dtype=np.float32)
        if bp_roll.shape[1] < t_len:
            pad = np.zeros((2, t_len - bp_roll.shape[1], GUITAR_N_MELS), dtype=np.float32)
            bp_roll = np.concatenate([bp_roll, pad], axis=1)
        elif bp_roll.shape[1] > t_len:
            bp_roll = bp_roll[:, :t_len, :]

    return np.concatenate([feat3, bp_roll[:2, :t_len, :]], axis=0).astype(np.float32, copy=False)
