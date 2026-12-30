"""MelSplitDrumsV1: ~5M-param WebGPU-native 2D U-Net + Freq-Band Mixer distilled from BS-RoFormer + DrumSep.

Takes a single raw 100-FPS Log-Mel spectrogram of EITHER a full mix (`is_iso=0.0`)
or an isolated drums stem (`is_iso=1.0`) -> `(B, 2, 128, T)` and predicts in one forward pass:
  - `feat7`:   `(B, 7, 128, T)` — 7-ch DrumSep Log-Mel [mix, kick, snare, toms, hh, ride, crash]
  - `tom_cqt`: `(B, 3,  96, T)` — 3-ch TomCQT [toms, kick, snare] (log1p, >= 0)
  - `ds_envs`: `(B, 6,   T)`    — 6-ch DrumSep transient envelopes in [0, 1]

Designed for:
  - 100% GroupNorm + SiLU + Conv2d + ConvTranspose2d (zero BatchNorm NaN risk on RX 6600 ROCm,
    zero unsupported ops in onnxruntime-web WebGPU FP16).
  - ~10 MB FP16 ONNX size, ~100ms per 5.12s (512-frame) chunk on browser WebGPU.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ResBlock2d(nn.Module):
    def __init__(self, c_in: int, c_out: int, dilation_t: int = 1, groups: int = 8):
        super().__init__()
        g1 = min(groups, c_out)
        while c_out % g1 != 0 and g1 > 1:
            g1 -= 1
        self.conv1 = nn.Conv2d(c_in, c_out, kernel_size=3, padding=(1, dilation_t), dilation=(1, dilation_t), bias=False)
        self.gn1 = nn.GroupNorm(g1, c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, kernel_size=3, padding=(1, dilation_t), dilation=(1, dilation_t), bias=False)
        self.gn2 = nn.GroupNorm(g1, c_out)
        self.skip = nn.Conv2d(c_in, c_out, kernel_size=1, bias=False) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.silu(h + self.skip(x))


class _FreqBandMixer(nn.Module):
    """Cross-frequency band interaction at the bottleneck (F=16) so kick/snare/toms/cymbals inform every band."""

    def __init__(self, ch: int, n_freq: int = 16):
        super().__init__()
        self.gn = nn.GroupNorm(8, ch)
        # Depthwise-like per-channel frequency mixing across all 16 subbands (16x16 linear along F)
        self.freq_mix = nn.Linear(n_freq, n_freq)
        self.ch_mix = nn.Conv2d(ch, ch, kernel_size=1, bias=False)
        self.gn2 = nn.GroupNorm(8, ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, F, T)
        h = self.gn(x).permute(0, 1, 3, 2)       # (B, C, T, F)
        h = F.silu(self.freq_mix(h)).permute(0, 1, 3, 2)  # (B, C, F, T)
        h = self.gn2(self.ch_mix(h))
        return F.silu(x + h)


class MelSplitDrumsV1(nn.Module):
    """WebGPU-native Mel-domain Drum + DrumSep + TomCQT separator (~5.1M params, ~10 MB FP16)."""

    def __init__(self, base_ch: int = 44):
        super().__init__()
        c1 = base_ch          # 44
        c2 = base_ch * 2      # 88
        c3 = base_ch * 3      # 132
        c4 = base_ch * 4      # 176

        # Input features constructed inside forward: [mix_mel_norm, pos_flux, is_isolated] -> 3 ch
        self.stem = nn.Sequential(
            nn.Conv2d(3, c1, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, c1),
            nn.SiLU(),
        )
        self.enc1 = _ResBlock2d(c1, c1, groups=4)
        self.down1 = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False)

        self.enc2 = _ResBlock2d(c2, c2, groups=8)
        self.down2 = nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1, bias=False)

        self.enc3 = _ResBlock2d(c3, c3, groups=4)
        self.down3 = nn.Conv2d(c3, c4, kernel_size=3, stride=2, padding=1, bias=False)

        # Bottleneck at (c4, F=16, T/8): multi-dilation temporal context + cross-frequency band mixing
        self.bot1 = _ResBlock2d(c4, c4, dilation_t=1, groups=8)
        self.fmix1 = _FreqBandMixer(c4, n_freq=16)
        self.bot2 = _ResBlock2d(c4, c4, dilation_t=2, groups=8)
        self.fmix2 = _FreqBandMixer(c4, n_freq=16)
        self.bot3 = _ResBlock2d(c4, c4, dilation_t=4, groups=8)

        # Decoder (exact 2x ConvTranspose2d -> works for any T divisible by 8)
        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=4, stride=2, padding=1, bias=False)
        self.dec3 = _ResBlock2d(c3 * 2, c3, groups=4)

        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=4, stride=2, padding=1, bias=False)
        self.dec2 = _ResBlock2d(c2 * 2, c2, groups=8)

        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=4, stride=2, padding=1, bias=False)
        self.dec1 = _ResBlock2d(c1 * 2, c1, groups=4)

        # Head 1: 7-ch DrumSep Log-Mel residual over input mix_mel
        self.mel_head = nn.Sequential(
            nn.Conv2d(c1, c1, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, c1),
            nn.SiLU(),
            nn.Conv2d(c1, 7, kernel_size=1),
        )
        # Initialize per-stem bias near physical residual log-mel means [mix, kick, snare, toms, hh, ride, crash]
        with torch.no_grad():
            self.mel_head[-1].bias.copy_(torch.tensor([-0.5, -4.0, -4.0, -5.5, -4.0, -5.0, -5.0]))

        # Head 2: 3-ch TomCQT (96 semitone bins covering 36..2000 Hz) via learned (64 mel -> 96 CQT) freq map
        self.cqt_freq_proj = nn.Linear(64, 96)
        self.cqt_head = nn.Sequential(
            nn.Conv2d(c1, 36, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, 36),
            nn.SiLU(),
            nn.Conv2d(36, 36, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, 36),
            nn.SiLU(),
            nn.Conv2d(36, 3, kernel_size=1),
        )

        # Head 3: 6-ch DrumSep transient envelopes [0, 1] from 4 frequency subbands
        self.env_head = nn.Sequential(
            nn.Conv1d(c1 * 4, 96, kernel_size=5, padding=2, bias=False),
            nn.GroupNorm(8, 96),
            nn.SiLU(),
            nn.Conv1d(96, 6, kernel_size=1),
        )

    def forward(self, mix_and_iso: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            mix_and_iso: (B, 2, 128, T) float32 where:
                ch 0 = raw Log-Mel `log(mel + 1e-6)` (128 bins, 100 FPS; T divisible by 8)
                ch 1 = `is_isolated` flag (0.0 for full mix, 1.0 for isolated drums stem)

        Returns:
            feat7:   (B, 7, 128, T) float32
            tom_cqt: (B, 3,  96, T) float32 (>= 0)
            ds_envs: (B, 6,   T)    float32 in [0, 1]
        """
        mix_mel = mix_and_iso[:, 0:1, :, :]  # (B, 1, 128, T)
        is_iso = mix_and_iso[:, 1:2, :, :]   # (B, 1, 128, T)

        # Standardize mix_mel + explicit positive temporal onset flux channel
        mix_norm = (mix_mel + 5.0) * 0.22
        prev = torch.cat([mix_mel[:, :, :, :1], mix_mel[:, :, :, :-1]], dim=-1)
        pos_flux = F.relu(mix_mel - prev).clamp(max=8.0) * 0.25
        x_in = torch.cat([mix_norm, pos_flux, is_iso], dim=1)  # (B, 3, 128, T)

        # U-Net Encoder
        s1 = self.enc1(self.stem(x_in))       # (B, c1, 128, T)
        s2 = self.enc2(self.down1(s1))        # (B, c2,  64, T/2)
        s3 = self.enc3(self.down2(s2))        # (B, c3,  32, T/4)
        b = self.down3(s3)                    # (B, c4,  16, T/8)

        # Bottleneck with temporal dilation + full-band frequency mixing
        b = self.fmix1(self.bot1(b))
        b = self.fmix2(self.bot2(b))
        b = self.bot3(b)

        # U-Net Decoder
        d3 = self.dec3(torch.cat([self.up3(b), s3], dim=1))   # (B, c3,  32, T/4)
        d2 = self.dec2(torch.cat([self.up2(d3), s2], dim=1))  # (B, c2,  64, T/2)
        d1 = self.dec1(torch.cat([self.up1(d2), s1], dim=1))  # (B, c1, 128, T)

        # Head 1: residual Log-Mel prediction clamped to valid log-mel physical range
        feat7 = (mix_mel + self.mel_head(d1)).clamp(-13.85, 8.5)

        # Head 2: low-mid mel bins (0..64 -> 30..2800 Hz) projected to 96 semitone TomCQT bins
        low_d1 = d1[:, :, :64, :].permute(0, 1, 3, 2)         # (B, c1, T, 64)
        cqt_feat = self.cqt_freq_proj(low_d1).permute(0, 1, 3, 2)  # (B, c1, 96, T)
        tom_cqt = F.softplus(self.cqt_head(cqt_feat)).clamp(max=6.5)

        # Head 3: 4-subband frequency pool -> 6 DrumSep transient envelopes in [0, 1]
        B, C, _, T = d1.shape
        sub4 = F.avg_pool2d(d1, kernel_size=(32, 1), stride=(32, 1)).reshape(B, C * 4, T)
        ds_envs = torch.sigmoid(self.env_head(sub4))

        return feat7, tom_cqt, ds_envs


if __name__ == "__main__":
    m = MelSplitDrumsV1()
    n_p = sum(p.numel() for p in m.parameters())
    x = torch.randn(1, 2, 128, 512)
    f7, q3, e6 = m(x)
    print(f"MelSplitDrumsV1 params={n_p/1e6:.2f}M (~{n_p*2/1e6:.1f} MB FP16) | out: f7={tuple(f7.shape)} q3={tuple(q3.shape)} e6={tuple(e6.shape)}")
