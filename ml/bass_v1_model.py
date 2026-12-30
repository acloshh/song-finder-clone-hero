"""Neural Bass v1: low-frequency 3-ch Log-Mel feature extractor + BassConformerV1 ONNX model."""
from __future__ import annotations

import librosa
import numpy as np
import torch
import torch.nn as nn

from config import FPS, HOP_LENGTH, SAMPLE_RATE

BASS_IN_CH = 3
BASS_N_MELS = 96
BASS_FMIN = 28.0
BASS_FMAX = 4000.0
BASS_NUM_OUTPUTS = 27  # [onset(1), sustain(1), chord_type(3), state15(15), dir7(7)]


def compute_bass_v1_features(bass_mono: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Compute (3, T, 96) float32 low-frequency bass features at 100 fps.

    Channels:
      0: wide-window Log-Mel (n_fft=4096 -> high pitch resolution down to 28 Hz / B0)
      1: tight-window Log-Mel (n_fft=2048 -> crisp pluck/attack timing)
      2: positive temporal onset flux of channel 1
    """
    y = np.asarray(bass_mono, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=0).astype(np.float32)
    if len(y) < HOP_LENGTH * 2:
        return np.zeros((BASS_IN_CH, 1, BASS_N_MELS), dtype=np.float32)
    pk = float(np.max(np.abs(y)))
    if pk > 1e-6:
        y = y * (0.95 / pk)

    m_wide = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=4096, hop_length=HOP_LENGTH, n_mels=BASS_N_MELS, fmin=BASS_FMIN, fmax=BASS_FMAX, power=2.0
    )
    m_tight = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=2048, hop_length=HOP_LENGTH, n_mels=BASS_N_MELS, fmin=BASS_FMIN, fmax=BASS_FMAX, power=2.0
    )
    t = min(m_wide.shape[1], m_tight.shape[1])
    c0 = np.log(np.maximum(m_wide[:, :t].T, 1e-6)).astype(np.float32)
    c1 = np.log(np.maximum(m_tight[:, :t].T, 1e-6)).astype(np.float32)
    c2 = np.maximum(0.0, np.diff(c1, axis=0, prepend=c1[:1])).astype(np.float32)
    return np.stack([c0, c1, c2], axis=0).astype(np.float32, copy=False)


class _ResConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, pool_f: int = 2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()
        self.pool = nn.MaxPool2d((1, pool_f)) if pool_f > 1 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.conv(x) + self.skip(x))


class BassConformerV1(nn.Module):
    """Lightweight CRNN + Transformer for 5-fret Clone Hero ExpertDoubleBass transcription."""

    def __init__(self, in_ch: int = BASS_IN_CH, d_model: int = 192, n_layers: int = 3):
        super().__init__()
        self.cnn = nn.Sequential(
            _ResConvBlock(in_ch, 32, pool_f=2),    # 96 -> 48
            _ResConvBlock(32, 64, pool_f=2),       # 48 -> 24
            _ResConvBlock(64, 96, pool_f=2),       # 24 -> 12
            _ResConvBlock(96, 128, pool_f=3),      # 12 -> 4
        )
        self.proj = nn.Sequential(
            nn.Linear(128 * 4, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.local_conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=7, padding=3, groups=d_model),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=1),
            nn.Dropout(0.10),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=6,
            dim_feedforward=d_model * 3,
            dropout=0.15,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.tf = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.tf_ds = nn.Conv1d(d_model, d_model, kernel_size=4, stride=4)
        self.tf_out = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.norm = nn.LayerNorm(d_model)

        self.h_on = nn.Linear(d_model, 1)
        self.h_su = nn.Linear(d_model, 1)
        self.h_ch = nn.Linear(d_model, 3)
        self.h_st = nn.Linear(d_model, 15)
        self.h_d7 = nn.Linear(d_model, 7)

    def forward(self, x: torch.Tensor):
        # x: (B, 3, T, 96)
        b, _, t, _ = x.shape
        h = self.cnn(x)                              # (B, 128, T, 4)
        h = h.permute(0, 2, 1, 3).reshape(b, t, -1)  # (B, T, 512)
        h = self.proj(h)                             # (B, T, D)
        h_c = h.transpose(1, 2)                      # (B, D, T)
        h_c = h_c + self.local_conv(h_c)

        h_pad = nn.functional.pad(h_c, (0, 3))
        z = self.tf_ds(h_pad).transpose(1, 2)        # (B, ceil(T/4), D)
        if torch.onnx.is_in_onnx_export():
            for layer in self.tf.layers:
                b_z, s_z, d_z = z.shape
                h1 = layer.norm1(z)
                sa = layer.self_attn
                qkv = nn.functional.linear(h1, sa.in_proj_weight, sa.in_proj_bias)
                q, k, v = qkv.chunk(3, dim=-1)
                nh = sa.num_heads
                hd = d_z // nh
                q = q.reshape(b_z, s_z, nh, hd).transpose(1, 2)
                k = k.reshape(b_z, s_z, nh, hd).transpose(1, 2)
                v = v.reshape(b_z, s_z, nh, hd).transpose(1, 2)
                attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * (hd ** -0.5), dim=-1)
                out = torch.matmul(attn, v).transpose(1, 2).reshape(b_z, s_z, d_z)
                z = z + sa.out_proj(out)
                z = z + layer.linear2(nn.functional.gelu(layer.linear1(layer.norm2(z))))
            z = z.transpose(1, 2)
        else:
            z = self.tf(z).transpose(1, 2)           # (B, D, ceil(T/4))
        z_up = z.unsqueeze(-1).expand(b, z.shape[1], z.shape[2], 4).reshape(b, z.shape[1], z.shape[2] * 4)[:, :, :t]
        h_f = self.norm((h_c + self.tf_out(z_up)).transpose(1, 2))  # (B, T, D)

        return (
            self.h_on(h_f).squeeze(-1),
            self.h_su(h_f).squeeze(-1),
            self.h_ch(h_f),
            self.h_st(h_f),
            self.h_d7(h_f),
        )


def heads_to_probs_bass(heads) -> torch.Tensor:
    l_on, l_su, l_ch, l_st, l_d7 = heads
    return torch.cat(
        [
            torch.sigmoid(l_on).unsqueeze(-1),
            torch.sigmoid(l_su).unsqueeze(-1),
            torch.softmax(l_ch, dim=-1),
            torch.softmax(l_st, dim=-1),
            torch.softmax(l_d7, dim=-1),
        ],
        dim=-1,
    )


class BassConformerV1Inference(nn.Module):
    """ONNX wrapper standardizing (B, 3, T, 96) -> (B, T, 27) probabilities."""

    def __init__(self, model: BassConformerV1, mean: torch.Tensor, std: torch.Tensor):
        super().__init__()
        self.model = model
        self.register_buffer("mean", mean.view(1, BASS_IN_CH, 1, -1))
        self.register_buffer("std", std.view(1, BASS_IN_CH, 1, -1))

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        x = (mel - self.mean) / (self.std + 1e-5)
        return heads_to_probs_bass(self.model(x))
