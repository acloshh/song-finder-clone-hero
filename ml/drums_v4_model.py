"""DirectML-friendly DrumNetV4: native 7-ch (Mix + 6 DrumSep stems) CNN + 7-layer Dilated TCN + Context Gate."""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import FPS, NUM_CLASSES, SAMPLE_RATE
from features import compute_log_mel
from model import ResTCNBlock

DRUMS_V4_IN_CH = 7
DRUMS_V4_TAGS = ("kick", "snare", "toms", "hh", "ride", "crash")


def compute_drums_v4_features(
    drums_stereo: np.ndarray,
    drumsep_parts: Optional[dict[str, np.ndarray]] = None,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Compute globally-scaled 7-channel 100-fps Log-Mel features -> (7, T, 128) float32."""
    st = np.asarray(drums_stereo, dtype=np.float32)
    if st.ndim == 1:
        st = np.stack([st, st], axis=0)
    mix_mono = st.mean(axis=0).astype(np.float32)
    if len(mix_mono) == 0:
        return np.zeros((DRUMS_V4_IN_CH, 0, 128), dtype=np.float32)

    peak = float(np.max(np.abs(mix_mono)))
    scale = (0.95 / peak) if peak > 1e-6 else 1.0
    mix_norm = mix_mono * scale

    ch0 = compute_log_mel(mix_norm, sr=sr).astype(np.float32)
    n_frames = ch0.shape[0]
    channels = [ch0]

    for tag in DRUMS_V4_TAGS:
        arr = drumsep_parts.get(tag) if drumsep_parts else None
        if arr is None or arr.size == 0:
            # Silent sub-stem baseline with exact log floor
            p_norm = np.zeros_like(mix_norm)
        else:
            pm = arr.mean(axis=0).astype(np.float32) if arr.ndim == 2 else np.asarray(arr, dtype=np.float32)
            # CRITICAL: scale by the SAME global factor `scale`, never per-stem peak normalize!
            m_len = min(len(pm), len(mix_norm))
            p_norm = np.zeros_like(mix_norm)
            p_norm[:m_len] = pm[:m_len] * scale
        mel_k = compute_log_mel(p_norm, sr=sr).astype(np.float32)
        if mel_k.shape[0] >= n_frames:
            channels.append(mel_k[:n_frames])
        else:
            pad = np.repeat(mel_k[-1:], n_frames - mel_k.shape[0], axis=0) if len(mel_k) else np.zeros((n_frames, 128), dtype=np.float32)
            channels.append(np.concatenate([mel_k, pad], axis=0) if len(mel_k) else pad)

    return np.stack(channels, axis=0).astype(np.float32, copy=False)


class DrumNetV4(nn.Module):
    """7-channel 2D-CNN + 7-layer Dilated TCN + DML-safe Section Context Gate predicting 8 Pro Drums classes."""

    def __init__(
        self,
        in_ch: int = DRUMS_V4_IN_CH,
        n_classes: int = NUM_CLASSES,
        base_ch: int = 40,
        tcn_ch: int = 320,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64),
        dropout: float = 0.18,
    ):
        super().__init__()
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 3, base_ch * 4
        # Input: (B, 7, T, 128) -> (B, c4, T, 8)
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, c1, kernel_size=3, stride=(1, 2), padding=1),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c1, c2, kernel_size=3, stride=(1, 2), padding=1),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            nn.Conv2d(c2, c3, kernel_size=3, stride=(1, 2), padding=1),
            nn.BatchNorm2d(c3),
            nn.ReLU(inplace=True),
            nn.Conv2d(c3, c4, kernel_size=3, stride=(1, 2), padding=1),
            nn.BatchNorm2d(c4),
            nn.ReLU(inplace=True),
        )
        self.proj = nn.Sequential(
            nn.Conv1d(c4 * 8, tcn_ch, kernel_size=1),
            nn.BatchNorm1d(tcn_ch),
            nn.ReLU(inplace=True),
        )
        self.tcn = nn.Sequential(*[ResTCNBlock(tcn_ch, d, dropout=dropout) for d in dilations])
        self.ctx_gate = nn.Conv1d(tcn_ch, tcn_ch, kernel_size=1)
        self.head = nn.Conv1d(tcn_ch, n_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        b, c, t, f = h.shape
        h = h.permute(0, 1, 3, 2).reshape(b, c * f, t)
        h = self.tcn(self.proj(h))
        ctx = F.avg_pool1d(h, kernel_size=101, stride=1, padding=50)
        h = h * (0.5 + torch.sigmoid(self.ctx_gate(ctx)))
        return self.head(h).transpose(1, 2)  # (B, T, n_classes)


class DrumNetV4Inference(nn.Module):
    """ONNX wrapper standardizing 7-ch Log-Mel (B, 7, T, 128) -> (B, T, 8) probabilities."""

    def __init__(self, model: DrumNetV4, mean: torch.Tensor, std: torch.Tensor):
        super().__init__()
        self.model = model
        self.register_buffer("mean", mean.view(1, DRUMS_V4_IN_CH, 1, -1))
        self.register_buffer("std", std.view(1, DRUMS_V4_IN_CH, 1, -1))

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        x = (mel - self.mean) / (self.std + 1e-5)
        return torch.sigmoid(self.model(x))
