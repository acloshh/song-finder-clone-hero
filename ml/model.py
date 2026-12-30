"""DirectML-friendly 2D-CNN + Dilated Residual TCN architecture for Pro Drums transcription."""
import torch
import torch.nn as nn

from config import NUM_CLASSES


def gpu_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pos_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Numerically stable BCEWithLogits using pure DML-native ops (avoids CPU fallback)."""
    if pos_weight is None:
        loss = torch.clamp(logits, min=0) - logits * targets + torch.log1p(torch.exp(-logits.abs()))
    else:
        log_weight = 1.0 + (pos_weight - 1.0) * targets
        loss = (1.0 - targets) * logits + log_weight * (
            torch.log1p(torch.exp(-logits.abs())) + torch.clamp(-logits, min=0)
        )
    return loss.mean()


class ResTCNBlock(nn.Module):
    """Residual dilated 1D temporal convolution block."""

    def __init__(self, ch: int, dilation: int, dropout: float = 0.15):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, kernel_size=3, padding=dilation, dilation=dilation),
            nn.BatchNorm1d(ch),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(ch, ch, kernel_size=3, padding=dilation, dilation=dilation),
            nn.BatchNorm1d(ch),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class DrumTCN(nn.Module):
    """2D spectral stem + dilated residual TCN predicting 8 Pro Drums classes at 100 fps."""

    def __init__(
        self,
        n_classes: int = NUM_CLASSES,
        base_ch: int = 32,
        tcn_ch: int = 256,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32),
        dropout: float = 0.15,
    ):
        super().__init__()
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 3, base_ch * 4
        # Input: (B, 1, T, 128) -> (B, c4, T, 8)
        self.stem = nn.Sequential(
            nn.Conv2d(1, c1, kernel_size=3, stride=(1, 2), padding=1),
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
        self.head = nn.Conv1d(tcn_ch, n_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, T, 128)
        h = self.stem(x)
        b, c, t, f = h.shape
        h = h.permute(0, 1, 3, 2).reshape(b, c * f, t)
        h = self.tcn(self.proj(h))
        return self.head(h).transpose(1, 2)  # (B, T, n_classes)


class DrumTCNInference(nn.Module):
    """ONNX export wrapper that standardizes raw Log-Mel (B, T, 128) and outputs probabilities (B, T, 8)."""

    def __init__(self, model: DrumTCN, mean: torch.Tensor, std: torch.Tensor):
        super().__init__()
        self.model = model
        self.register_buffer("mean", mean.view(1, 1, -1))
        self.register_buffer("std", std.view(1, 1, -1))

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        x = (mel - self.mean) / (self.std + 1e-5)
        logits = self.model(x.unsqueeze(1))
        return torch.sigmoid(logits)
