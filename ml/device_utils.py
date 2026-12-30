"""Cross-platform GPU/ONNX device helper (Linux ROCm/CUDA + Windows DirectML + CPU fallback)."""
from __future__ import annotations

import os
import torch


def get_torch_device() -> tuple[torch.device, str]:
    """Return the best available PyTorch accelerator across Linux ROCm, NVIDIA CUDA, and Windows DirectML."""
    if torch.cuda.is_available():
        try:
            name = torch.cuda.get_device_name(0)
        except Exception:
            name = "CUDA/ROCm GPU"
        backend = "ROCm" if getattr(torch.version, "hip", None) else "CUDA"
        return torch.device("cuda"), f"{name} ({backend})"

    if os.name == "nt":
        try:
            import torch_directml

            dev = torch_directml.device()
            raw = torch_directml.device_name(0).strip().replace("\x00", "")
            return dev, f"{raw} (DirectML)"
        except Exception:
            pass

    return torch.device("cpu"), "CPU"


def is_rocm() -> bool:
    """True when PyTorch is running on AMD ROCm (HIP backend)."""
    return bool(torch.cuda.is_available() and getattr(torch.version, "hip", None))


def get_torch_device_str() -> str:
    """Return 'cuda' when ROCm/CUDA is available, otherwise 'cpu'."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def supports_complex_gpu() -> bool:
    """True when GPU supports ComplexFloat STFT/iSTFT natively (ROCm/CUDA), False on DirectML/CPU."""
    return bool(torch.cuda.is_available())


def get_ort_providers() -> list[str]:
    """Return available ONNX Runtime execution providers in priority order."""
    import onnxruntime as ort

    avail = set(ort.get_available_providers())
    if is_rocm():
        avail.discard("CUDAExecutionProvider")
    order = (
        "ROCMExecutionProvider",
        "CUDAExecutionProvider",
        "DmlExecutionProvider",
        "CPUExecutionProvider",
    )
    out = [p for p in order if p in avail]
    return out or ["CPUExecutionProvider"]
