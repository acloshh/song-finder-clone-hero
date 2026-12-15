"""Fase 2 (V11): StrumDrumSepV11 — STRUM Phase 3 (42.2M BiLSTM+FlashAttn) + ControlNet Zero-Init 6-Stem DrumSep Adapter.

Preserves 100% of STRUM Phase 3's pretrained representations at step 0 while injecting
isolated MDX23C-DrumSep stems (kick, snare, toms, hh, ride, crash) at two CNN scales,
running natively at 100 FPS (10ms resolution) on RX 6600 ROCm.
"""
from __future__ import annotations

import gc
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from config import CHECKPOINTS_DIR, NUM_CLASSES
from device_utils import get_torch_device_str
from strum_drums import STRUM_DIR, _build_two_stage_model

V11_STRUM_CKPT = CHECKPOINTS_DIR / "strum_drumsep_v11_best.pt"


def _zero_conv2d(in_ch: int, out_ch: int) -> nn.Conv2d:
    conv = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=True)
    nn.init.zeros_(conv.weight)
    nn.init.zeros_(conv.bias)
    return conv


class DrumSepControlAdapter(nn.Module):
    """Two-scale ControlNet-style zero-init adapter processing 6 DrumSep log-mel stems."""

    def __init__(self, in_ch: int = 6, c1: int = 64, c2: int = 128):
        super().__init__()
        self.stem_norm = nn.BatchNorm2d(in_ch)
        self.block1 = nn.Sequential(
            nn.Conv2d(in_ch, c1, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c1, c1, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1)),  # (B, 64, 64, T)
        )
        self.zero1 = _zero_conv2d(c1, c1)

        self.block2 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(inplace=True),
            nn.Conv2d(c2, c2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1)),  # (B, 128, 32, T)
        )
        self.zero2 = _zero_conv2d(c2, c2)

    def forward(self, ds_6ch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # ds_6ch: (B, 6, 128, T)
        h0 = self.stem_norm(ds_6ch)
        h1 = self.block1(h0)
        h2 = self.block2(h1)
        return self.zero1(h1), self.zero2(h2)


class StrumDrumSepV11(nn.Module):
    """42.5M-param 7-channel 100-FPS Pro Drums model built on pretrained STRUM Phase 3 + DrumSep ControlNet."""

    def __init__(self, base_model: nn.Module, dropout: float = 0.25):
        super().__init__()
        self.base = base_model
        # Per-frequency affine adapter aligning 100-FPS librosa log-mel ch0 to STRUM mel scale
        self.ch0_scale = nn.Parameter(torch.ones(1, 1, 128, 1))
        self.ch0_bias = nn.Parameter(torch.zeros(1, 1, 128, 1))
        # Per-channel normalization buffers (filled during training & saved in checkpoint)
        self.register_buffer("f7_mean", torch.zeros(1, 7, 128, 1))
        self.register_buffer("f7_std", torch.ones(1, 7, 128, 1))
        self.drumsep_adapter = DrumSepControlAdapter(in_ch=6, c1=64, c2=128)
        # Ensure dropout matches training regime cleanly
        self.set_dropout(dropout)

    def set_dropout(self, p: float) -> None:
        for m in self.base.modules():
            if isinstance(m, nn.Dropout):
                m.p = float(p)
            elif isinstance(m, nn.LSTM):
                # Keep LSTM internal dropout=0.0 to avoid ROCm MIOpenDropoutHIP rocrand header bug;
                # regularization is handled by dropout_layer, self_attention, feature_proj & heads!
                m.dropout = 0.0
            elif hasattr(m, "dropout_p"):
                m.dropout_p = float(p)

    def set_backbone_frozen(self, frozen: bool) -> None:
        for name, param in self.base.named_parameters():
            # Always keep multiclass onset head & classifier trainable
            if any(k in name for k in ("multiclass_onset_detector", "classifier", "onset_detector", "feature_proj")):
                param.requires_grad = True
            else:
                param.requires_grad = not frozen

    def forward(self, f7_bf_t: torch.Tensor) -> dict[str, torch.Tensor]:
        """Forward pass on 7-channel Log-Mel tensor.

        Args:
            f7_bf_t: (B, 7, 128, T) float32 (channel 0 = full drums, channels 1..6 = DrumSep stems)
        Returns:
            dict with 'mc_onset_logits', 'mc_onset_probs', 'onset_logits', 'class_logits'
        """
        x_norm = (f7_bf_t - self.f7_mean) / (self.f7_std + 1e-5)
        x0 = x_norm[:, 0:1] * self.ch0_scale + self.ch0_bias  # (B, 1, 128, T)
        ds_6 = x_norm[:, 1:7]                                  # (B, 6, 128, T)

        c1_inj, c2_inj = self.drumsep_adapter(ds_6)

        h = self.base.conv_layers[0](x0) + c1_inj
        h = self.base.conv_layers[1](h) + c2_inj
        for conv_layer in self.base.conv_layers[2:]:
            h = conv_layer(h)

        h = self.base.subband_pool(h)       # (B, T, 1024)
        h, _ = self.base.lstm(h)            # (B, T, 1280)
        h = self.base.dropout_layer(h)
        h = h + self.base.self_attention(self.base.attn_norm(h))
        feat = self.base.feature_proj(h)    # (B, T, 640)

        onset_logits = self.base.onset_detector(feat)           # (B, T, 1)
        class_logits = self.base.classifier(feat)               # (B, T, 8)
        mc_logits = self.base.multiclass_onset_detector(feat)   # (B, T, 8)
        return {
            "onset_logits": onset_logits,
            "onset_probs": torch.sigmoid(onset_logits),
            "class_logits": class_logits,
            "class_probs": torch.sigmoid(class_logits),
            "mc_onset_logits": mc_logits,
            "mc_onset_probs": torch.sigmoid(mc_logits),
        }


def build_strum_drumsep_v11(
    pretrained_phase3_path: Path | None = None,
    dropout: float = 0.25,
) -> StrumDrumSepV11:
    p3_path = pretrained_phase3_path or (STRUM_DIR / "drums" / "drums_phase3" / "best.pt")
    ck = torch.load(p3_path, map_location="cpu", weights_only=False)
    base = _build_two_stage_model(ck, add_mc_head=True)
    return StrumDrumSepV11(base, dropout=dropout)


def load_strum_drumsep_v11(ckpt_path: Path = V11_STRUM_CKPT, device: str = "cpu") -> StrumDrumSepV11:
    model = build_strum_drumsep_v11(dropout=0.0)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["ema_state_dict"] if "ema_state_dict" in ck and ck.get("use_ema", True) else ck["model_state_dict"]
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    return model


def is_strum_drumsep_v11_available(ckpt_path: Path = V11_STRUM_CKPT) -> bool:
    return Path(ckpt_path).is_file()


@torch.no_grad()
def infer_strum_drumsep_v11_probs(
    f7_ctf: np.ndarray,
    *,
    ckpt_path: Path = V11_STRUM_CKPT,
    model: Optional[StrumDrumSepV11] = None,
    device: Optional[str] = None,
    seg_frames: int = 1024,
    overlap: float = 0.5,
) -> np.ndarray:
    """Overlap-windowed 100-FPS inference on (7, T, 128) f7 features -> (T, 8) float32 probs.

    When `model` is None, loads checkpoint on demand and unloads cleanly from GPU VRAM afterward.
    """
    dev = device or get_torch_device_str()
    total_t = int(f7_ctf.shape[1])
    if total_t == 0:
        return np.zeros((0, NUM_CLASSES), dtype=np.float32)

    own = model is None
    if own:
        model = load_strum_drumsep_v11(ckpt_path, device=dev)

    # Convert (7, T, 128) -> (7, 128, T)
    x_all = np.transpose(f7_ctf.astype(np.float32, copy=False), (0, 2, 1))
    hop = max(1, int(round(seg_frames * (1.0 - overlap))))
    acc = np.zeros((total_t, NUM_CLASSES), dtype=np.float32)
    w_sum = np.zeros(total_t, dtype=np.float32)

    # Smooth triangular/raised-cosine window to eliminate any boundary seam
    win = np.hanning(seg_frames).astype(np.float32)
    win = np.maximum(win, 0.15)

    starts = list(range(0, max(1, total_t - seg_frames + 1), hop))
    if not starts or starts[-1] + seg_frames < total_t:
        starts.append(max(0, total_t - seg_frames))

    try:
        for st in starts:
            en = min(total_t, st + seg_frames)
            seg = x_all[:, :, st:en]
            alen = seg.shape[-1]
            if alen < seg_frames:
                seg = np.pad(seg, ((0, 0), (0, 0), (0, seg_frames - alen)), mode="edge")
            inp = torch.from_numpy(np.ascontiguousarray(seg)).unsqueeze(0).to(dev)
            if dev == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = model(inp)
            else:
                out = model(inp)
            p_mc = out["mc_onset_probs"].squeeze(0).float().cpu().numpy()[:alen]
            w = win[:alen]
            if st == 0:
                w = np.ones(alen, dtype=np.float32) if total_t <= seg_frames else np.where(np.arange(alen) < seg_frames // 2, 1.0, w)
            if en == total_t and total_t > seg_frames:
                w = np.where(np.arange(alen) >= alen // 2, 1.0, w)
            acc[st:en] += p_mc * w[:, None]
            w_sum[st:en] += w
    finally:
        if own and model is not None:
            model.to("cpu")
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return (acc / np.maximum(w_sum[:, None], 1e-6)).astype(np.float32, copy=False)
