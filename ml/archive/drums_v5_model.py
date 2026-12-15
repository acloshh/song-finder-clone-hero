"""DirectML- & ONNX-safe DrumTransformerV5: 7-ch DrumSep CNN + TCN + Strided Temporal Transformer for Fill Context."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import NUM_CLASSES
from drums_v4_model import DRUMS_V4_IN_CH
from model import ResTCNBlock


def build_sinusoidal_pe(max_len: int, dim: int) -> torch.Tensor:
    pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe = torch.zeros(1, max_len, dim, dtype=torch.float32)
    pe[0, :, 0::2] = torch.sin(pos * div)
    pe[0, :, 1::2] = torch.cos(pos * div)
    return pe


class DMLMultiHeadAttention(nn.Module):
    """Explicit matmul+softmax Multi-Head Attention compatible with both DirectML and ONNX opset 17."""

    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.1, causal: bool = False):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.causal = causal
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        qkv = self.qkv(x).view(b, s, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if self.causal:
            idx = torch.arange(s, device=x.device)
            mask = (idx.unsqueeze(0) > idx.unsqueeze(1)).to(dtype=attn.dtype) * (-1e4)
            attn = attn + mask.unsqueeze(0).unsqueeze(0)
        probs = self.drop(torch.softmax(attn, dim=-1))
        out = torch.matmul(probs, v).transpose(1, 2).reshape(b, s, d)
        return self.proj(out)


class DMLTransformerBlock(nn.Module):
    """Pre-Norm Transformer Encoder/Decoder block using DMLMultiHeadAttention."""

    def __init__(self, dim: int = 256, num_heads: int = 4, ff_dim: int = 512, dropout: float = 0.12, causal: bool = False):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = DMLMultiHeadAttention(dim, num_heads=num_heads, dropout=dropout, causal=causal)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop1(self.attn(self.norm1(x)))
        x = x + self.ff(self.norm2(x))
        return x


class DrumTransformerV5(nn.Module):
    """7-ch 2D-CNN + 6-layer TCN + 25Hz Strided Temporal Transformer for cohesive fills & grooves."""

    def __init__(
        self,
        in_ch: int = DRUMS_V4_IN_CH,
        n_classes: int = NUM_CLASSES,
        base_ch: int = 40,
        tcn_ch: int = 320,
        tf_dim: int = 256,
        n_heads: int = 4,
        n_tf_layers: int = 3,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32),
        dropout: float = 0.16,
    ):
        super().__init__()
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 3, base_ch * 4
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

        # 4x Temporal Strided Transformer branch (100 fps -> 25 fps -> long multi-bar fill context)
        self.tf_dim = tf_dim
        self.tf_in = nn.Conv1d(tcn_ch, tf_dim, kernel_size=4, stride=4)
        self.register_buffer("pos_emb", build_sinusoidal_pe(1024, tf_dim))
        self.tf_blocks = nn.Sequential(
            *[DMLTransformerBlock(tf_dim, num_heads=n_heads, ff_dim=tf_dim * 2, dropout=dropout, causal=False) for _ in range(n_tf_layers)]
        )
        self.tf_norm = nn.LayerNorm(tf_dim)
        self.tf_out = nn.Conv1d(tf_dim, tcn_ch, kernel_size=1)
        self.head = nn.Conv1d(tcn_ch, n_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        b, c, t, f = h.shape
        h = h.permute(0, 1, 3, 2).reshape(b, c * f, t)
        h = self.tcn(self.proj(h))

        # Unconditional 3-frame tail pad guarantees Conv1d(k=4, s=4) output len = ceil(t/4) with zero tracing branches
        tail = h[:, :, -1:].expand(b, h.shape[1], 3)
        h_pad = torch.cat([h, tail], dim=2)
        z = self.tf_in(h_pad).transpose(1, 2)  # (B, T_ds, tf_dim)
        s = z.shape[1]
        z = z + self.pos_emb[:, :s, :]
        z = self.tf_norm(self.tf_blocks(z)).transpose(1, 2)  # (B, tf_dim, T_ds)
        tf_up = z.unsqueeze(-1).expand(b, self.tf_dim, s, 4).reshape(b, self.tf_dim, s * 4)[:, :, :t]

        h_fused = h + self.tf_out(tf_up)
        return self.head(h_fused).transpose(1, 2)  # (B, T, n_classes)


class DrumTransformerV5Inference(nn.Module):
    """ONNX wrapper standardizing 7-ch Log-Mel (B, 7, T, 128) -> (B, T, 8) probabilities."""

    def __init__(self, model: DrumTransformerV5, mean: torch.Tensor, std: torch.Tensor):
        super().__init__()
        self.model = model
        self.register_buffer("mean", mean.view(1, DRUMS_V4_IN_CH, 1, -1))
        self.register_buffer("std", std.view(1, DRUMS_V4_IN_CH, 1, -1))

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        x = (mel - self.mean) / (self.std + 1e-5)
        return torch.sigmoid(self.model(x))
