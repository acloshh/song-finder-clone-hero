"""DirectML- & ONNX-safe GuitarTransformerV5: Beat-Synchronous 1/16 AudioEncoder + Causal ChartDecoder."""
from __future__ import annotations

import torch
import torch.nn as nn

from beat_grid_utils import NUM_STYLES, VOCAB_SIZE
from drums_v5_model import DMLTransformerBlock, build_sinusoidal_pe
from guitar_v4_features import V4_IN_CH


class GuitarV5AudioEncoder(nn.Module):
    """Compresses 5-ch (Audio 3ch + BasicPitch 2ch) 1/16-pooled features + musical context across 32 bars."""

    def __init__(
        self,
        in_ch: int = V4_IN_CH,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.12,
    ):
        super().__init__()
        self.d_model = d_model
        # Input: (B, 5, S, 128) -> (B, 128, S, 2) -> flatten to (B, S, 256)
        self.spec_cnn = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=3, stride=(1, 2), padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=(1, 2), padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 96, kernel_size=(3, 5), stride=(1, 4), padding=(1, 2)),
            nn.BatchNorm2d(96),
            nn.GELU(),
            nn.Conv2d(96, 128, kernel_size=(3, 5), stride=(1, 4), padding=(1, 2)),
            nn.BatchNorm2d(128),
            nn.GELU(),
        )
        self.spec_proj = nn.Sequential(
            nn.Linear(256, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.metric_emb = nn.Embedding(16, d_model)
        self.phrase_emb = nn.Embedding(4, d_model)
        self.style_emb = nn.Embedding(NUM_STYLES, d_model)
        self.bpm_proj = nn.Linear(1, d_model)
        self.register_buffer("pos_emb", build_sinusoidal_pe(1024, d_model))
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.Sequential(
            *[DMLTransformerBlock(d_model, num_heads=n_heads, ff_dim=d_model * 2, dropout=dropout, causal=False) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        feat: torch.Tensor,
        pos_in_bar: torch.Tensor,
        bar_mod4: torch.Tensor,
        bpm_norm: torch.Tensor,
        style_id: torch.Tensor,
    ) -> torch.Tensor:
        h = self.spec_cnn(feat)  # (B, 128, S, 2)
        b, c, s, f = h.shape
        h = h.permute(0, 2, 1, 3).reshape(b, s, c * f)
        x = self.spec_proj(h)
        x = (
            x
            + self.metric_emb(pos_in_bar)
            + self.phrase_emb(bar_mod4)
            + self.style_emb(style_id).unsqueeze(1)
            + self.bpm_proj(bpm_norm.unsqueeze(-1))
            + self.pos_emb[:, :s, :]
        )
        x = self.norm(self.blocks(self.drop(x)))
        return x  # (B, S, d_model)


class GuitarV5ChartDecoder(nn.Module):
    """Causal Autoregressive Transformer predicting next 1/16 chart token + HOPO/Tap from audio & hand history."""

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 4,
        vocab_size: int = VOCAB_SIZE,
        dropout: float = 0.12,
    ):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.hand_emb = nn.Embedding(16, d_model)  # 0=none/start, 1..15=last active state15+1
        self.gap_emb = nn.Embedding(32, d_model)   # 0..31 clipped 1/16 steps since last onset
        self.register_buffer("pos_emb", build_sinusoidal_pe(1024, d_model))
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.Sequential(
            *[DMLTransformerBlock(d_model, num_heads=n_heads, ff_dim=d_model * 2, dropout=dropout, causal=True) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.head_tok = nn.Linear(d_model, vocab_size)
        self.head_hopo = nn.Linear(d_model, 1)
        self.head_tap = nn.Linear(d_model, 1)

    def forward(
        self,
        audio_enc: torch.Tensor,
        prev_tok: torch.Tensor,
        prev_fret: torch.Tensor,
        gap_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s = audio_enc.shape[1]
        x = (
            audio_enc
            + self.tok_emb(prev_tok)
            + self.hand_emb(prev_fret)
            + self.gap_emb(gap_idx)
            + self.pos_emb[:, :s, :]
        )
        h = self.norm(self.blocks(self.drop(x)))
        return (
            self.head_tok(h),               # (B, S, 17)
            self.head_hopo(h).squeeze(-1),  # (B, S)
            self.head_tap(h).squeeze(-1),   # (B, S)
        )


class GuitarTransformerV5(nn.Module):
    """Combined AudioEncoder + Autoregressive ChartDecoder for end-to-end training."""

    def __init__(self, d_model: int = 256, n_heads: int = 4):
        super().__init__()
        self.encoder = GuitarV5AudioEncoder(d_model=d_model, n_heads=n_heads, n_layers=2)
        self.decoder = GuitarV5ChartDecoder(d_model=d_model, n_heads=n_heads, n_layers=4)

    def forward(
        self,
        feat: torch.Tensor,
        pos_in_bar: torch.Tensor,
        bar_mod4: torch.Tensor,
        bpm_norm: torch.Tensor,
        style_id: torch.Tensor,
        prev_tok: torch.Tensor,
        prev_fret: torch.Tensor,
        gap_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        enc = self.encoder(feat, pos_in_bar, bar_mod4, bpm_norm, style_id)
        return self.decoder(enc, prev_tok, prev_fret, gap_idx)


class GuitarV5EncoderInference(nn.Module):
    """ONNX AudioEncoder wrapper baking (5, 128) channel mean/std standardization."""

    def __init__(self, encoder: GuitarV5AudioEncoder, mean: torch.Tensor, std: torch.Tensor):
        super().__init__()
        self.encoder = encoder
        self.register_buffer("mean", mean.view(1, V4_IN_CH, 1, -1))
        self.register_buffer("std", std.view(1, V4_IN_CH, 1, -1))

    def forward(
        self,
        feat: torch.Tensor,
        pos_in_bar: torch.Tensor,
        bar_mod4: torch.Tensor,
        bpm_norm: torch.Tensor,
        style_id: torch.Tensor,
    ) -> torch.Tensor:
        x = (feat - self.mean) / (self.std + 1e-5)
        return self.encoder(x, pos_in_bar, bar_mod4, bpm_norm, style_id)


class GuitarV5DecoderInference(nn.Module):
    """ONNX Causal Decoder wrapper returning softmax token probs + HOPO/Tap probs."""

    def __init__(self, decoder: GuitarV5ChartDecoder):
        super().__init__()
        self.decoder = decoder

    def forward(
        self,
        audio_enc: torch.Tensor,
        prev_tok: torch.Tensor,
        prev_fret: torch.Tensor,
        gap_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, h_log, t_log = self.decoder(audio_enc, prev_tok, prev_fret, gap_idx)
        return torch.softmax(logits, dim=-1), torch.sigmoid(h_log), torch.sigmoid(t_log)
