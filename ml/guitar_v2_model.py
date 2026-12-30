"""DirectML-friendly 3-ch Spectral Stem + Dilated TCN with 5 separate calibrated Guitar v2 heads."""
import torch
import torch.nn as nn

from model import ResTCNBlock

GUITAR_V2_NUM_OUTPUTS = 27
# Inference output slice layout (27 channels):
#   0:     onset (sigmoid)
#   1:     sustain (sigmoid)
#   2..4:  chord_type (softmax: 0=single, 1=2-chord, 2=triad)
#   5..19: state_15 (softmax over 15 canonical GUITAR_STATES)
#  20..26: delta_7 (softmax over quantized fret centroid deltas -3..+3)


class GuitarNetV2(nn.Module):
    """Pitch-equivariant 3-ch CNN stem + 7-layer dilated TCN with 5 separate DML-native heads."""

    def __init__(
        self,
        in_ch: int = 3,
        n_outputs: int = GUITAR_V2_NUM_OUTPUTS,
        base_ch: int = 32,
        tcn_ch: int = 256,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64),
        dropout: float = 0.15,
    ):
        super().__init__()
        self.n_outputs = n_outputs
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 3, base_ch * 4
        # Input: (B, 3, T, 128) -> (B, c4, T, 8)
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
        self.h_on = nn.Conv1d(tcn_ch, 1, kernel_size=1)
        self.h_su = nn.Conv1d(tcn_ch, 1, kernel_size=1)
        self.h_ch = nn.Conv1d(tcn_ch, 3, kernel_size=1)
        self.h_st = nn.Conv1d(tcn_ch, 15, kernel_size=1)
        self.h_d7 = nn.Conv1d(tcn_ch, 7, kernel_size=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        h = self.stem(x)
        b, c, t, f = h.shape
        h = h.permute(0, 1, 3, 2).reshape(b, c * f, t)
        h = self.tcn(self.proj(h))
        return (
            self.h_on(h).squeeze(1),          # (B, T)
            self.h_su(h).squeeze(1),          # (B, T)
            self.h_ch(h).transpose(1, 2),     # (B, T, 3)
            self.h_st(h).transpose(1, 2),     # (B, T, 15)
            self.h_d7(h).transpose(1, 2),     # (B, T, 7)
        )


def heads_to_probs_v2(heads: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Convert 5 raw logit head tensors -> single concatenated (B, T, 27) probabilities."""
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


class GuitarNetV2Inference(nn.Module):
    """ONNX wrapper standardizing raw 3-ch features (B, 3, T, 128) -> (B, T, 27) calibrated probs."""

    def __init__(self, model: GuitarNetV2, mean: torch.Tensor, std: torch.Tensor):
        super().__init__()
        self.model = model
        self.register_buffer("mean", mean.view(1, 3, 1, -1))
        self.register_buffer("std", std.view(1, 3, 1, -1))

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        x = (mel - self.mean) / (self.std + 1e-5)
        return heads_to_probs_v2(self.model(x))
