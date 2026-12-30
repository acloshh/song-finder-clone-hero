"""Shared cloud-GPU training & caching utilities for CH Buscador IA V12 (CUDA bf16 / ROCm / CPU)."""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

log = logging.getLogger("cloud_utils")

AUDIO_EXTS = (".ogg", ".opus", ".flac", ".wav", ".mp3", ".m4a")


def _is_cuda_device(device: str | torch.device) -> bool:
    return str(device).startswith("cuda")


def configure_cuda_speed(device: str) -> dict[str, Any]:
    """Enable TF32 + cuDNN benchmark on CUDA and return runtime hardware summary."""
    info: dict[str, Any] = {
        "device": device,
        "cuda_available": bool(torch.cuda.is_available()),
        "bf16_supported": False,
        "gpu_name": "CPU",
        "vram_gb": 0.0,
        "tf32_enabled": False,
    }
    if _is_cuda_device(device) and torch.cuda.is_available():
        try:
            dev_idx = torch.device(device).index or 0
            props = torch.cuda.get_device_properties(dev_idx)
            info["gpu_name"] = str(props.name)
            info["vram_gb"] = round(float(props.total_memory) / (1024.0**3), 2)
        except Exception as exc:
            log.warning("Could not query CUDA device properties: %s", exc)
        try:
            info["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
        except Exception as exc:
            log.warning("Could not query bf16 support: %s", exc)
        if not getattr(torch.version, "hip", None):
            try:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
                torch.set_float32_matmul_precision("high")
                info["tf32_enabled"] = True
            except Exception as exc:
                log.warning("Could not enable TF32: %s", exc)
            torch.backends.cudnn.benchmark = True
        else:
            # On AMD ROCm/HIP, cudnn.benchmark=True triggers 30+ min MIOpen exhaustive searches on MDXC convs.
            torch.backends.cudnn.benchmark = False
    return info


def resolve_amp_config(device: str, precision: str = "bf16") -> tuple[torch.dtype, bool, bool]:
    """Return (autocast_dtype, use_autocast, use_grad_scaler) safely for CUDA/ROCm/CPU."""
    prec = str(precision or "bf16").lower()
    if not _is_cuda_device(device) or not torch.cuda.is_available():
        return torch.float32, False, False
    if prec == "fp32":
        return torch.float32, False, False
    if prec == "bf16":
        try:
            if torch.cuda.is_bf16_supported():
                return torch.bfloat16, True, False
        except Exception as exc:
            log.warning("bf16 capability check failed (%s); falling back to fp16", exc)
        log.warning("GPU does not support bf16; falling back to fp16 + GradScaler")
        return torch.float16, True, True
    if prec == "fp16":
        return torch.float16, True, True
    raise ValueError(f"Unsupported precision: {precision!r} (expected bf16, fp16, or fp32)")


def auto_num_workers(requested: int | None = None, *, device: str = "cuda", max_workers: int = 12) -> int:
    """Resolve DataLoader num_workers automatically based on CPU count and target device."""
    if requested is not None and int(requested) >= 0:
        return int(requested)
    if not _is_cuda_device(device):
        return 0
    cpus = os.cpu_count() or 4
    return int(max(2, min(max_workers, cpus - 2)))


def unwrap_model(model: nn.Module) -> nn.Module:
    """Return the underlying nn.Module even when wrapped by torch.compile (_orig_mod) or DDP."""
    m: Any = model
    while hasattr(m, "_orig_mod") or hasattr(m, "module"):
        if hasattr(m, "_orig_mod"):
            m = m._orig_mod
        elif hasattr(m, "module"):
            m = m.module
        else:
            break
    return m


def strip_compiled_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Strip any `_orig_mod.` or `module.` prefixes and detach tensors onto CPU."""
    cleaned: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        nk = str(k)
        for prefix in ("_orig_mod.", "module."):
            while nk.startswith(prefix):
                nk = nk[len(prefix) :]
        cleaned[nk] = v.detach().cpu() if isinstance(v, torch.Tensor) else v
    return cleaned


def maybe_compile_model(
    model: nn.Module,
    *,
    enabled: bool = True,
    device: str = "cuda",
    mode: str = "default",
) -> tuple[nn.Module, bool]:
    """Attempt torch.compile with a guaranteed safe fallback to eager mode."""
    if not enabled or not _is_cuda_device(device) or not hasattr(torch, "compile"):
        return model, False
    if getattr(torch.version, "hip", None):
        log.info("Skipping torch.compile on ROCm/HIP; using eager mode")
        return model, False
    try:
        compiled = torch.compile(model, mode=mode)
        log.info("torch.compile enabled (mode=%s)", mode)
        return compiled, True
    except Exception as exc:
        log.warning("torch.compile unavailable or failed (%s); falling back to eager mode", exc)
        return model, False


class ModelEMA:
    """Exponential Moving Average of model weights kept in fp32 for stable inference checkpoints."""

    def __init__(self, model: nn.Module, decay: float = 0.996, warmup_steps: int = 200):
        base = unwrap_model(model)
        self.module = copy.deepcopy(base).float().eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay = float(decay)
        self.warmup_steps = int(warmup_steps)
        self.num_updates = 0

    def to(self, device: str | torch.device) -> "ModelEMA":
        self.module.to(device)
        return self

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        if self.warmup_steps > 0:
            eff_decay = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        else:
            eff_decay = self.decay
        src = unwrap_model(model)
        for ep, mp in zip(self.module.parameters(), src.parameters()):
            ep.data.mul_(eff_decay).add_(mp.data.detach().to(device=ep.device, dtype=ep.dtype), alpha=1.0 - eff_decay)
        for eb, mb in zip(self.module.buffers(), src.buffers()):
            eb.data.copy_(mb.data.detach().to(device=eb.device, dtype=eb.dtype))

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "warmup_steps": self.warmup_steps,
            "num_updates": self.num_updates,
            "module": strip_compiled_state_dict(self.module.state_dict()),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.decay = float(state.get("decay", self.decay))
        self.warmup_steps = int(state.get("warmup_steps", self.warmup_steps))
        self.num_updates = int(state.get("num_updates", 0))
        sd = strip_compiled_state_dict(state["module"] if "module" in state else state)
        self.module.load_state_dict(sd, strict=True)


def atomic_torch_save(payload: Any, path: Path) -> None:
    """Atomically write a PyTorch checkpoint via a `.tmp` sibling and rename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, str(tmp))
    os.replace(tmp, path)


def atomic_write_json(payload: Any, path: Path) -> None:
    """Atomically write UTF-8 JSON via a `.tmp` sibling and rename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def atomic_save_npz(path: Path, *, compressed: bool = False, **arrays: Any) -> None:
    """Atomically write an `.npz` archive (optionally zlib-compressed) via `.tmp.npz` and rename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    if compressed:
        np.savez_compressed(str(tmp), **arrays)
    else:
        np.savez(str(tmp), **arrays)
    os.replace(tmp, path)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def resolve_song_files(entry: dict[str, Any], songs_root: Path) -> dict[str, Any]:
    """Resolve chart and audio stems for a catalog song across BOTH unpacked cloud shards and raw local packs.

    Unpacked cloud shard layout (from `pack_raw_for_cloud.py`):
        `<songs_root>/<song_id>/{notes.mid|notes.chart, full_mix.<ext>, drums.<ext>, guitar.<ext>, meta.json}`

    Original local Rock Band layout (from `v12_catalog.json`):
        `<songs_root>/<rel_chart_path>`, `<songs_root>/<rel_drum_stems[*]>` etc.
    """
    sid = entry["id"]
    root = Path(songs_root)
    shard_dir = root / sid

    def _find_first(base: Path, stem: str) -> Path | None:
        for ext in AUDIO_EXTS:
            cand = base / f"{stem}{ext}"
            if cand.is_file():
                return cand
        return None

    # 1. Prefer unpacked cloud shard layout when `<songs_root>/<song_id>/` exists
    if shard_dir.is_dir():
        chart_path = None
        for cname in ("notes.mid", "notes.chart"):
            cp = shard_dir / cname
            if cp.is_file():
                chart_path = cp
                break
        full_mix = _find_first(shard_dir, "full_mix")
        drums = _find_first(shard_dir, "drums")
        guitar = _find_first(shard_dir, "guitar")
        if chart_path is not None or full_mix is not None or drums is not None or guitar is not None:
            return {
                "layout": "cloud_shard",
                "song_dir": shard_dir,
                "chart_path": chart_path,
                "full_mix_paths": [full_mix] if full_mix is not None else [],
                "drum_paths": [drums] if drums is not None else [],
                "guitar_paths": [guitar] if guitar is not None else [],
                "other_paths": [],
            }

    # 2. Fallback to relative Rock Band catalog layout
    song_dir = root / entry["rel_song_dir"] if entry.get("rel_song_dir") else root
    chart_path = (root / entry["rel_chart_path"]) if entry.get("rel_chart_path") else None
    if chart_path is not None and not chart_path.is_file():
        chart_path = None

    drum_paths = [root / p for p in entry.get("rel_drum_stems", []) if (root / p).is_file()]
    guitar_paths = [root / p for p in entry.get("rel_guitar_stems", []) if (root / p).is_file()]
    full_mix_paths = [root / p for p in entry.get("rel_full_mix_stems", []) if (root / p).is_file()]
    known = set(drum_paths) | set(guitar_paths)
    other_paths = [p for p in full_mix_paths if p not in known]

    return {
        "layout": "catalog_rel",
        "song_dir": song_dir,
        "chart_path": chart_path,
        "full_mix_paths": full_mix_paths,
        "drum_paths": drum_paths,
        "guitar_paths": guitar_paths,
        "other_paths": other_paths,
    }


def write_audio_ogg(audio: np.ndarray, out_path: Path, sr: int = 44100, quality: int = 5) -> None:
    """Write mono `(N,)` or stereo `(2, N)` float32 audio atomically as Ogg Vorbis (fallback WAV if needed)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[0] in (1, 2) and arr.shape[1] > 2:
        data_nc = arr.T
    else:
        data_nc = arr
    data_nc = np.clip(np.nan_to_num(data_nc, nan=0.0, posinf=0.0, neginf=0.0), -0.999, 0.999)

    tmp = out_path.with_name(out_path.stem + ".tmp" + out_path.suffix)
    ff = os.environ.get("CHB_FFMPEG") or shutil.which("ffmpeg")

    # Prefer ffmpeg for Ogg Vorbis: avoids libsndfile 1.2.x Vorbis SIGSEGV on long buffers and honors `quality`.
    if out_path.suffix.lower() == ".ogg" and ff:
        n_ch = 1 if data_nc.ndim == 1 else int(data_nc.shape[1])
        cmd = [
            ff, "-v", "error", "-y",
            "-f", "f32le", "-ar", str(int(sr)), "-ac", str(n_ch), "-i", "pipe:0",
            "-c:a", "libvorbis", "-q:a", str(int(quality)),
            str(tmp),
        ]
        proc = subprocess.run(
            cmd,
            input=np.ascontiguousarray(data_nc, dtype=np.float32).tobytes(),
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0 and tmp.is_file() and tmp.stat().st_size > 0:
            os.replace(tmp, out_path)
            return
        tmp.unlink(missing_ok=True)
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed writing {out_path}: {err}")

    try:
        import soundfile as sf

        if out_path.suffix.lower() == ".ogg":
            sf.write(str(tmp), data_nc, int(sr), format="OGG", subtype="VORBIS")
        else:
            sf.write(str(tmp), data_nc, int(sr))
        os.replace(tmp, out_path)
        return
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        if not ff:
            raise RuntimeError(f"Failed writing {out_path} via soundfile ({exc}) and ffmpeg is not in PATH.") from exc
        raise


def load_audio_stereo(paths: list[Path], target_sr: int = 44100) -> np.ndarray:
    """Decode and sum one or more audio stems into a `(2, N)` float32 stereo array at `target_sr`."""
    import soundfile as sf
    from math import gcd
    from scipy.signal import resample_poly

    stems: list[np.ndarray] = []
    for p in paths:
        if not Path(p).is_file():
            continue
        try:
            x, sr = sf.read(str(p), dtype="float32", always_2d=True)
            if x.shape[1] == 1:
                st = np.repeat(x.T, 2, axis=0)
            else:
                st = x[:, :2].T.copy()
            if int(sr) != int(target_sr) and st.shape[1] > 0:
                g = gcd(int(sr), int(target_sr))
                st = np.stack(
                    [
                        resample_poly(st[0], int(target_sr) // g, int(sr) // g),
                        resample_poly(st[1], int(target_sr) // g, int(sr) // g),
                    ],
                    axis=0,
                ).astype(np.float32, copy=False)
            stems.append(st)
        except Exception as exc:
            log.debug("soundfile read fallback to ffmpeg for %s: %s", p, exc)
            from pipeline.audio_io import decode_audio_ffmpeg

            stems.append(decode_audio_ffmpeg(Path(p), target_sr=target_sr))

    if not stems:
        return np.zeros((2, 0), dtype=np.float32)
    n_max = max(s.shape[1] for s in stems)
    mix = np.zeros((2, n_max), dtype=np.float32)
    for s in stems:
        mix[:, : s.shape[1]] += s
    return mix


def format_duration(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h{m:02d}m{s:02d}s"
    if m > 0:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def safe_scheduler_step(sched: Any) -> None:
    """Advance LR scheduler safely without exceeding OneCycleLR's total_steps cap on resume."""
    if isinstance(sched, torch.optim.lr_scheduler.OneCycleLR):
        if int(getattr(sched, "last_epoch", 0)) >= int(getattr(sched, "total_steps", 0)):
            return
    sched.step()
