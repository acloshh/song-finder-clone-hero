"""DirectML-friendly 2D-CNN + Dilated Residual TCN for Expert Guitar transcription."""
import torch
import torch.nn as nn

from guitar_config import GUITAR_NUM_TARGETS
from model import ResTCNBlock


class GuitarTCN(nn.Module):
    """Dual-channel spectral stem + 7-layer dilated TCN (~5s receptive field) predicting 11 guitar targets."""

    def __init__(
        self,
        in_ch: int = 2,
        n_targets: int = GUITAR_NUM_TARGETS,
        base_ch: int = 32,
        tcn_ch: int = 256,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64),
        dropout: float = 0.15,
    ):
        super().__init__()
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 3, base_ch * 4
        # Input: (B, 2, T, 128) -> (B, c4, T, 8)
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
        self.head = nn.Conv1d(tcn_ch, n_targets, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 2, T, 128)
        h = self.stem(x)
        b, c, t, f = h.shape
        h = h.permute(0, 1, 3, 2).reshape(b, c * f, t)
        h = self.tcn(self.proj(h))
        return self.head(h).transpose(1, 2)  # (B, T, 11)


class GuitarTCNInference(nn.Module):
    """ONNX wrapper standardizing raw dual-channel Log-Mel (B, 2, T, 128) -> probabilities (B, T, 11)."""

    def __init__(self, model: GuitarTCN, mean: torch.Tensor, std: torch.Tensor):
        super().__init__()
        self.model = model
        # mean, std shape: (2, 128) -> (1, 2, 1, 128)
        self.register_buffer("mean", mean.view(1, 2, 1, -1))
        self.register_buffer("std", std.view(1, 2, 1, -1))

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        x = (mel - self.mean) / (self.std + 1e-5)
        return torch.sigmoid(self.model(x))
