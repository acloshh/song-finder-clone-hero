"""Fase 2 (V11): DrumsConformerV11 — 24M-param 10-ch Multi-Stem SE-ResNet + SubBand Pooling + 8-Layer Conformer (100 FPS).

Processes BOTH 7-ch MDX23C-DrumSep Log-Mel AND 3-ch TomCQT harmonic pitch simultaneously,
with zero LSTM ops (pure FlashAttention + Depthwise Conv -> ultra-fast on AMD RX 6600 ROCm).
"""
from __future__ import annotations

import gc
import math
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import CHECKPOINTS_DIR, NUM_CLASSES
from device_utils import get_torch_device_str

V11_CONF_CKPT = CHECKPOINTS_DIR / "drums_conformer_v11_best.pt"
V12_CONF_CKPT = CHECKPOINTS_DIR / "drums_conformer_v12_best.pt"


class _SE2d(nn.Module):
    def __init__(self, ch: int, red: int = 8):
        super().__init__()
        mid = max(8, ch // red)
        self.fc = nn.Sequential(nn.Linear(ch, mid), nn.SiLU(), nn.Linear(mid, ch), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x.mean(dim=(-2, -1))).unsqueeze(-1).unsqueeze(-1)
        return x * w


class _ConvBlock2d(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        # Stride=(2, 1) on conv1 halves freq resolution immediately (2x less VRAM & 10x faster MIOpen bwd!)
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=(2, 1), padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.se = _SE2d(c_out)
        self.skip = nn.Sequential(
            nn.Conv2d(c_in, c_out, 1, stride=(2, 1), bias=False),
            nn.BatchNorm2d(c_out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn1(self.conv1(x)))
        h = self.se(self.bn2(self.conv2(h)))
        return F.silu(h + self.skip(x))


class _SubBandPool(nn.Module):
    """Perceptual 4-subband frequency pooling (explicitly separates kick/toms/snare/cymbals)."""

    def __init__(self, in_ch: int = 384, freq_dim: int = 8, num_subbands: int = 4, proj_dim: int = 128):
        super().__init__()
        self.sub_sz = freq_dim // num_subbands
        self.projs = nn.ModuleList([
            nn.Sequential(
                nn.Linear(in_ch * self.sub_sz, proj_dim),
                nn.LayerNorm(proj_dim),
                nn.SiLU(),
            )
            for _ in range(num_subbands)
        ])
        self.out_dim = num_subbands * proj_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, F, T) -> (B, T, out_dim)
        B, C, F_dim, T = x.shape
        x = x.permute(0, 3, 1, 2)  # (B, T, C, F)
        parts = []
        for i, proj in enumerate(self.projs):
            sb = x[:, :, :, i * self.sub_sz : (i + 1) * self.sub_sz].reshape(B, T, -1)
            parts.append(proj(sb))
        return torch.cat(parts, dim=-1)


class _SinusoidalPosEnc(nn.Module):
    def __init__(self, d_model: int, max_len: int = 2048):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class _ConformerBlock(nn.Module):
    """Macaron Conformer block: 0.5*FFN -> Multi-Head SDPA FlashAttn -> Depthwise Conv (k=15) -> 0.5*FFN."""

    def __init__(self, d_model: int = 512, n_heads: int = 8, ffn_dim: int = 1536, dw_kernel: int = 15, dropout: float = 0.2):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout_p = dropout

        self.ff1_norm = nn.LayerNorm(d_model)
        self.ff1 = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )

        self.attn_norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.attn_out = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)

        self.conv_norm = nn.LayerNorm(d_model)
        conv_mid = d_model // 2
        self.pw1 = nn.Conv1d(d_model, conv_mid * 2, kernel_size=1)
        # Standard groups=1 Conv1d (rocBLAS GEMM native -> 300x faster than groups=512 on AMD ROCm!)
        self.dw = nn.Conv1d(conv_mid, conv_mid, kernel_size=11, padding=5, groups=1, bias=False)
        self.conv_bn = nn.BatchNorm1d(conv_mid)
        self.pw2 = nn.Conv1d(conv_mid, d_model, kernel_size=1)
        self.conv_drop = nn.Dropout(dropout)

        self.ff2_norm = nn.LayerNorm(d_model)
        self.ff2 = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        x = x + 0.5 * self.ff1(self.ff1_norm(x))

        # SDPA FlashAttention
        h = self.attn_norm(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        dp = self.dropout_p if self.training else 0.0
        a = F.scaled_dot_product_attention(q, k, v, dropout_p=dp, is_causal=False)
        a = a.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.attn_drop(self.attn_out(a))

        # Conformer Convolution Module (GLU -> Depthwise Conv -> BN -> SiLU -> Pointwise)
        c = self.conv_norm(x).transpose(1, 2)  # (B, D, T)
        c = F.glu(self.pw1(c), dim=1)
        c = F.silu(self.conv_bn(self.dw(c)))
        c = self.conv_drop(self.pw2(c)).transpose(1, 2)
        x = x + c

        x = x + 0.5 * self.ff2(self.ff2_norm(x))
        return self.final_norm(x)


class DrumsConformerV11(nn.Module):
    """~23M-param 10-ch Multi-Stem Pro Drums Conformer (7-ch DrumSep Mel + 3-ch TomCQT) @ 100 FPS."""

    def __init__(
        self,
        d_model: int = 512,
        n_layers: int = 8,
        n_heads: int = 8,
        ffn_dim: int = 1536,
        dropout: float = 0.20,
    ):
        super().__init__()
        self.register_buffer("f7_mean", torch.zeros(1, 7, 128, 1))
        self.register_buffer("f7_std", torch.ones(1, 7, 128, 1))
        self.register_buffer("cqt_mean", torch.zeros(1, 3, 96, 1))
        self.register_buffer("cqt_std", torch.ones(1, 3, 96, 1))
        self.register_buffer("class_temperatures", torch.ones(NUM_CLASSES, dtype=torch.float32))

        # Branch 1: 7-ch DrumSep Log-Mel (128 -> 64 -> 32 -> 16 -> 8)
        self.mel_enc = nn.Sequential(
            _ConvBlock2d(7, 48),
            _ConvBlock2d(48, 96),
            _ConvBlock2d(96, 160),
            _ConvBlock2d(160, 224),
        )
        self.subband = _SubBandPool(in_ch=224, freq_dim=8, num_subbands=4, proj_dim=d_model // 4)

        # Branch 2: 3-ch TomCQT harmonic pitch (96 -> 48 -> 24 -> 12 -> 6) with zero-init residual fusion
        self.cqt_enc = nn.Sequential(
            _ConvBlock2d(3, 32),
            _ConvBlock2d(32, 64),
            _ConvBlock2d(64, 128),
            _ConvBlock2d(128, 128),
        )
        self.cqt_proj = nn.Linear(128 * 6, d_model)
        nn.init.zeros_(self.cqt_proj.weight)
        nn.init.zeros_(self.cqt_proj.bias)

        self.pos_enc = _SinusoidalPosEnc(d_model, max_len=2048)
        self.in_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            _ConformerBlock(d_model=d_model, n_heads=n_heads, ffn_dim=ffn_dim, dw_kernel=15, dropout=dropout)
            for _ in range(n_layers)
        ])

        # Local temporal refinement + Multi-task output heads (groups=1 GEMM native for ROCm speed)
        self.mc_conv = nn.Sequential(
            nn.Conv1d(d_model, d_model // 2, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(d_model // 2),
            nn.SiLU(),
            nn.Conv1d(d_model // 2, d_model, kernel_size=1),
            nn.SiLU(),
        )
        self.mc_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, NUM_CLASSES))
        self.onset_head = nn.Sequential(nn.Linear(d_model, 128), nn.SiLU(), nn.Dropout(dropout), nn.Linear(128, 1))
        self.class_head = nn.Sequential(nn.Linear(d_model, 256), nn.SiLU(), nn.Dropout(dropout), nn.Linear(256, NUM_CLASSES))

    def set_class_temperatures(self, temperatures: Sequence[float] | np.ndarray | torch.Tensor) -> None:
        """Set calibrated per-class Temperature Scaling values (clamped to [0.25, 5.0])."""
        t = torch.as_tensor(temperatures, dtype=torch.float32, device=self.class_temperatures.device).view(-1)
        if t.numel() != NUM_CLASSES:
            raise ValueError(f"Expected {NUM_CLASSES} class temperatures, got {t.numel()}")
        self.class_temperatures.copy_(t.clamp(0.25, 5.0))

    def forward(
        self,
        f7_bf_t: torch.Tensor,
        cqt3_bf_t: Optional[torch.Tensor] = None,
        has_cqt: Optional[torch.Tensor] = None,
        apply_temperature: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Forward pass.

        Args:
            f7_bf_t:   (B, 7, 128, T)
            cqt3_bf_t: (B, 3, 96, T) optional harmonic TomCQT
            has_cqt:   (B,) float mask (1.0 when real CQT is supplied, 0.0 for clips without CQT)
            apply_temperature: when True, scale `mc_onset_logits` by `class_temperatures` before sigmoid
        """
        xm = (f7_bf_t - self.f7_mean) / (self.f7_std + 1e-5)
        h = self.subband(self.mel_enc(xm))  # (B, T, D)

        if cqt3_bf_t is not None:
            xq = (cqt3_bf_t - self.cqt_mean) / (self.cqt_std + 1e-5)
            hq = self.cqt_enc(xq)  # (B, 128, 6, T)
            B, C, Fq, T = hq.shape
            hq = self.cqt_proj(hq.permute(0, 3, 1, 2).reshape(B, T, C * Fq))
            if has_cqt is not None:
                hq = hq * has_cqt.view(B, 1, 1)
            h = h + hq

        h = self.in_drop(self.pos_enc(h))
        for blk in self.blocks:
            h = blk(h)

        h_mc = h + self.mc_conv(h.transpose(1, 2)).transpose(1, 2)
        mc_logits = self.mc_head(h_mc)
        onset_logits = self.onset_head(h)
        class_logits = self.class_head(h)
        temps = self.class_temperatures.clamp(min=0.05).view(1, 1, -1)
        mc_probs = torch.sigmoid(mc_logits / temps) if apply_temperature else torch.sigmoid(mc_logits)
        return {
            "mc_onset_logits": mc_logits,
            "mc_onset_probs": mc_probs,
            "onset_logits": onset_logits,
            "onset_probs": torch.sigmoid(onset_logits),
            "class_logits": class_logits,
            "class_probs": torch.sigmoid(class_logits),
        }


DrumsConformerV12 = DrumsConformerV11


def resolve_drums_conformer_ckpt(prefer_v12: bool = True) -> Optional[Path]:
    """Return the preferred available DrumsConformer checkpoint (V12 -> V11)."""
    order = (V12_CONF_CKPT, V11_CONF_CKPT) if prefer_v12 else (V11_CONF_CKPT, V12_CONF_CKPT)
    for p in order:
        if Path(p).is_file():
            return Path(p)
    return None


def is_drums_conformer_v11_available(ckpt_path: Path = V11_CONF_CKPT) -> bool:
    return Path(ckpt_path).is_file()


def is_drums_conformer_v12_available(ckpt_path: Path = V12_CONF_CKPT) -> bool:
    return Path(ckpt_path).is_file()


def load_drums_conformer_v11(ckpt_path: Path = V11_CONF_CKPT, device: str = "cpu") -> DrumsConformerV11:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck.get("model_cfg") or {}
    model = DrumsConformerV11(
        d_model=int(cfg.get("d_model", 512)),
        n_layers=int(cfg.get("n_layers", 8)),
        n_heads=int(cfg.get("n_heads", 8)),
        ffn_dim=int(cfg.get("ffn_dim", 1536)),
        dropout=0.0,
    )
    sd = dict(ck["ema_state_dict"] if "ema_state_dict" in ck and ck.get("use_ema", True) else ck["model_state_dict"])
    if "class_temperatures" not in sd:
        raw_t = ck.get("class_temperatures") or ck.get("temperatures")
        if raw_t is not None:
            sd["class_temperatures"] = torch.as_tensor(raw_t, dtype=torch.float32).view(NUM_CLASSES).clamp(0.25, 5.0)
        else:
            sd["class_temperatures"] = torch.ones(NUM_CLASSES, dtype=torch.float32)
    model.load_state_dict(sd, strict=True)
    raw_ths = ck.get("val_thresholds")
    if isinstance(raw_ths, (list, tuple)) and len(raw_ths) == NUM_CLASSES:
        model.val_thresholds = [float(x) for x in raw_ths]
    else:
        model.val_thresholds = None
    model.to(device).eval()
    return model


@torch.no_grad()
def infer_drums_conformer_v11_probs(
    f7_ctf: np.ndarray,
    tom_cqt_ctf: Optional[np.ndarray] = None,
    *,
    ckpt_path: Path = V11_CONF_CKPT,
    model: Optional[DrumsConformerV11] = None,
    device: Optional[str] = None,
    seg_frames: int = 1024,
    overlap: float = 0.5,
    temperatures: Optional[Sequence[float] | np.ndarray] = None,
    apply_temperature: bool = True,
    return_logits: bool = False,
    window_batch_size: Optional[int] = None,
) -> np.ndarray:
    """Overlap-windowed 100-FPS inference on (7, T, 128) + optional (3, T, 96) -> (T, 8) float32 probs (or logits)."""
    dev = device or get_torch_device_str()
    total_t = int(f7_ctf.shape[1])
    if total_t == 0:
        return np.zeros((0, NUM_CLASSES), dtype=np.float32)

    own = model is None
    if own:
        model = load_drums_conformer_v11(ckpt_path, device=dev)

    x_all = np.transpose(f7_ctf.astype(np.float32, copy=False), (0, 2, 1))
    q_all = None
    if tom_cqt_ctf is not None and tom_cqt_ctf.shape[1] > 0:
        n_q = min(total_t, int(tom_cqt_ctf.shape[1]))
        q_all = np.transpose(tom_cqt_ctf[:, :n_q, :].astype(np.float32, copy=False), (0, 2, 1))
        if n_q < total_t:
            q_all = np.pad(q_all, ((0, 0), (0, 0), (0, total_t - n_q)), mode="edge")

    hop = max(1, int(round(seg_frames * (1.0 - overlap))))
    acc = np.zeros((total_t, NUM_CLASSES), dtype=np.float32)
    w_sum = np.zeros(total_t, dtype=np.float32)
    win = np.maximum(np.hanning(seg_frames).astype(np.float32), 0.15)

    starts = list(range(0, max(1, total_t - seg_frames + 1), hop))
    if not starts or starts[-1] + seg_frames < total_t:
        starts.append(max(0, total_t - seg_frames))

    t_override = None
    if temperatures is not None:
        t_override = torch.as_tensor(temperatures, dtype=torch.float32, device=dev).view(1, 1, NUM_CLASSES).clamp(min=0.05)

    if window_batch_size is None:
        if dev == "cuda":
            try:
                vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
                w_bs = 16 if vram_gb >= 16.0 else 8
            except Exception:
                w_bs = 4
        else:
            w_bs = 1
    else:
        w_bs = max(1, int(window_batch_size))

    try:
        for bi in range(0, len(starts), w_bs):
            b_starts = starts[bi : bi + w_bs]
            x_segs = []
            q_segs = [] if q_all is not None else None
            alens = []
            for st in b_starts:
                en = min(total_t, st + seg_frames)
                seg = x_all[:, :, st:en]
                alen = seg.shape[-1]
                alens.append(alen)
                if alen < seg_frames:
                    seg = np.pad(seg, ((0, 0), (0, 0), (0, seg_frames - alen)), mode="edge")
                x_segs.append(seg)
                if q_segs is not None:
                    qseg = q_all[:, :, st:en]
                    if qseg.shape[-1] < seg_frames:
                        qseg = np.pad(qseg, ((0, 0), (0, 0), (0, seg_frames - qseg.shape[-1])), mode="edge")
                    q_segs.append(qseg)

            inp = torch.from_numpy(np.ascontiguousarray(np.stack(x_segs, axis=0))).to(dev)
            q_inp = (
                torch.from_numpy(np.ascontiguousarray(np.stack(q_segs, axis=0))).to(dev)
                if q_segs is not None
                else None
            )

            if dev == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = model(inp, q_inp, apply_temperature=False)
            else:
                out = model(inp, q_inp, apply_temperature=False)

            lg = out["mc_onset_logits"].float()
            if return_logits:
                vals = lg.cpu().numpy()
            else:
                if t_override is not None:
                    p_t = torch.sigmoid(lg / t_override)
                elif apply_temperature and hasattr(model, "class_temperatures"):
                    tm = model.class_temperatures.to(lg.device).clamp(min=0.05).view(1, 1, NUM_CLASSES)
                    p_t = torch.sigmoid(lg / tm)
                else:
                    p_t = torch.sigmoid(lg)
                vals = p_t.cpu().numpy()

            for k, st in enumerate(b_starts):
                alen = alens[k]
                en = st + alen
                val = vals[k, :alen]
                w = win[:alen]
                if st == 0:
                    w = np.ones(alen, dtype=np.float32) if total_t <= seg_frames else np.where(np.arange(alen) < seg_frames // 2, 1.0, w)
                if en == total_t and total_t > seg_frames:
                    w = np.where(np.arange(alen) >= alen // 2, 1.0, w)
                acc[st:en] += val * w[:, None]
                w_sum[st:en] += w
    finally:
        if own and model is not None:
            model.to("cpu")
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return (acc / np.maximum(w_sum[:, None], 1e-6)).astype(np.float32, copy=False)

