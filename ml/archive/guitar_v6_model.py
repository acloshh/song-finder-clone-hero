"""DirectML- & ONNX-safe GuitarConformerV6: 5-ch Multimodal CNN + 7-layer TCN + 25Hz Bidirectional Transformer."""
from __future__ import annotations

import torch
import torch.nn as nn

from drums_v5_model import DMLTransformerBlock, build_sinusoidal_pe
from guitar_v4_features import V4_IN_CH
from guitar_v4_model import GUITAR_V4_NUM_OUTPUTS, heads_to_probs_v4
from model import ResTCNBlock


class GuitarConformerV6(nn.Module):
    """5-ch Multimodal CNN + 7-layer Dilated TCN + 25Hz Strided Transformer + 7 output heads (29 probs)."""

    def __init__(
        self,
        in_ch: int = V4_IN_CH,
        n_outputs: int = GUITAR_V4_NUM_OUTPUTS,
        base_ch: int = 40,
        tcn_ch: int = 352,
        tf_dim: int = 256,
        n_heads: int = 4,
        n_tf_layers: int = 3,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64),
        dropout: float = 0.16,
    ):
        super().__init__()
        self.n_outputs = n_outputs
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 3, base_ch * 4
        # Input: (B, 5, T, 128) -> (B, c4, T, 8)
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

        # 4x Temporal Strided Transformer branch (100 fps -> 25 fps -> multi-bar riff/chord context)
        self.tf_dim = tf_dim
        self.tf_in = nn.Conv1d(tcn_ch, tf_dim, kernel_size=4, stride=4)
        self.register_buffer("pos_emb", build_sinusoidal_pe(2048, tf_dim))
        self.tf_blocks = nn.Sequential(
            *[DMLTransformerBlock(tf_dim, num_heads=n_heads, ff_dim=tf_dim * 2, dropout=dropout, causal=False) for _ in range(n_tf_layers)]
        )
        self.tf_norm = nn.LayerNorm(tf_dim)
        self.tf_out = nn.Conv1d(tf_dim, tcn_ch, kernel_size=1)

        self.h_on = nn.Conv1d(tcn_ch, 1, kernel_size=1)
        self.h_su = nn.Conv1d(tcn_ch, 1, kernel_size=1)
        self.h_ch = nn.Conv1d(tcn_ch, 3, kernel_size=1)
        self.h_st = nn.Conv1d(tcn_ch, 15, kernel_size=1)
        self.h_d7 = nn.Conv1d(tcn_ch, 7, kernel_size=1)
        self.h_hopo = nn.Conv1d(tcn_ch, 1, kernel_size=1)
        self.h_tap = nn.Conv1d(tcn_ch, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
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
        return (
            self.h_on(h_fused).squeeze(1),          # (B, T)
            self.h_su(h_fused).squeeze(1),          # (B, T)
            self.h_ch(h_fused).transpose(1, 2),     # (B, T, 3)
            self.h_st(h_fused).transpose(1, 2),     # (B, T, 15)
            self.h_d7(h_fused).transpose(1, 2),     # (B, T, 7)
            self.h_hopo(h_fused).squeeze(1),        # (B, T)
            self.h_tap(h_fused).squeeze(1),         # (B, T)
        )


class GuitarConformerV6Inference(nn.Module):
    """ONNX wrapper standardizing 5-ch multimodal features (B, 5, T, 128) -> (B, T, 29) probabilities."""

    def __init__(self, model: GuitarConformerV6, mean: torch.Tensor, std: torch.Tensor):
        super().__init__()
        self.model = model
        self.register_buffer("mean", mean.view(1, V4_IN_CH, 1, -1))
        self.register_buffer("std", std.view(1, V4_IN_CH, 1, -1))

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        x = (mel - self.mean) / (self.std + 1e-5)
        return heads_to_probs_v4(self.model(x))
