"""Strict CPU, RAM, and RX 6600 ROCm VRAM resource limiter to keep the desktop 100% crash-free."""
from __future__ import annotations

import gc
import os
import time


def apply_resource_limits(
    cpu_threads: int = 4,
    vram_fraction: float = 0.68,
    nice_delta: int = 15,
) -> None:
    """Cap CPU threads, process niceness, and PyTorch ROCm VRAM usage before heavy work."""
    t_str = str(max(1, int(cpu_threads)))
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = t_str

    # Keep HIP allocator fragmentation tight so freed VRAM returns quickly
    os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "garbage_collection_threshold:0.65,max_split_size_mb:128")

    # Lower OS scheduling priority so Ubuntu desktop, browser, and IDE never freeze
    try:
        os.nice(max(0, int(nice_delta)))
    except Exception:
        pass

    try:
        import torch

        torch.set_num_threads(max(1, int(cpu_threads)))
        try:
            torch.set_num_interop_threads(1)
        except Exception:
            pass
        if torch.cuda.is_available():
            try:
                torch.cuda.set_per_process_memory_fraction(float(vram_fraction), 0)
            except Exception:
                pass
    except Exception:
        pass


def make_safe_ort_session(model_path, providers: list[str], cpu_threads: int = 4):
    """Create an ONNX Runtime session with capped CPU threads and bounded memory arena."""
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = max(1, int(cpu_threads))
    so.inter_op_num_threads = 1
    so.enable_mem_pattern = False
    so.enable_cpu_mem_arena = False
    return ort.InferenceSession(str(model_path), sess_options=so, providers=providers)


def gpu_cooldown(pause_sec: float = 1.5) -> None:
    """Flush Python RAM, empty ROCm VRAM cache, and give the desktop GPU compositor a brief breather."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except Exception:
        pass
    if pause_sec > 0:
        time.sleep(float(pause_sec))
