"""DirectML-friendly GuitarNetV4: 5-ch Multimodal CNN + 8-layer TCN (10.2s) + Dual-Scale Context Gate + HOPO/Tap heads."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from guitar_v2_model import heads_to_probs_v2
from guitar_v4_features import V4_IN_CH
from model import ResTCNBlock

GUITAR_V4_NUM_OUTPUTS = 29  # 27 from v2/v3 + hopo_prob (27) + tap_prob (28)


class GuitarNetV4(nn.Module):
    """5-ch Multimodal CNN + 8-layer Dilated TCN + Dual-Scale Riff/Section Gate + 7 heads."""

    def __init__(
        self,
        in_ch: int = V4_IN_CH,
        n_outputs: int = GUITAR_V4_NUM_OUTPUTS,
        base_ch: int = 36,
        tcn_ch: int = 352,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128),
        dropout: float = 0.15,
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
        # Dual-scale DML-safe temporal context gates: 1.01s riff context + 4.01s section phrasing context
        self.ctx_riff = nn.Conv1d(tcn_ch, tcn_ch, kernel_size=1)
        self.ctx_sec = nn.Conv1d(tcn_ch, tcn_ch, kernel_size=1)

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
        c_riff = F.avg_pool1d(h, kernel_size=101, stride=1, padding=50)
        c_sec = F.avg_pool1d(h, kernel_size=401, stride=1, padding=200)
        gate = 0.5 + 0.5 * torch.sigmoid(self.ctx_riff(c_riff)) + 0.5 * torch.sigmoid(self.ctx_sec(c_sec))
        h = h * gate
        return (
            self.h_on(h).squeeze(1),          # (B, T)
            self.h_su(h).squeeze(1),          # (B, T)
            self.h_ch(h).transpose(1, 2),     # (B, T, 3)
            self.h_st(h).transpose(1, 2),     # (B, T, 15)
            self.h_d7(h).transpose(1, 2),     # (B, T, 7)
            self.h_hopo(h).squeeze(1),        # (B, T)
            self.h_tap(h).squeeze(1),         # (B, T)
        )


def heads_to_probs_v4(outputs: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Convert raw GuitarNetV4 head logits -> calibrated (B, T, 29) probability tensor."""
    base27 = heads_to_probs_v2(outputs[:5])
    p_hopo = torch.sigmoid(outputs[5]).unsqueeze(-1)
    p_tap = torch.sigmoid(outputs[6]).unsqueeze(-1)
    return torch.cat([base27, p_hopo, p_tap], dim=-1)


class GuitarNetV4Inference(nn.Module):
    """ONNX wrapper standardizing 5-ch multimodal features (B, 5, T, 128) -> (B, T, 29) probabilities."""

    def __init__(self, model: GuitarNetV4, mean: torch.Tensor, std: torch.Tensor):
        super().__init__()
        self.model = model
        self.register_buffer("mean", mean.view(1, V4_IN_CH, 1, -1))
        self.register_buffer("std", std.view(1, V4_IN_CH, 1, -1))

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        x = (mel - self.mean) / (self.std + 1e-5)
        return heads_to_probs_v4(self.model(x))
