"""Modal.com Serverless GPU Deployment for CH AI Studio (by acloshh) — $0/mo Free Tier Safe!

Deploys `ml/server.py` on an on-demand NVIDIA L4 GPU with automatic public daily quotas so
Modal Starter's $30/mo free credits cover ~1,200-1,800 community songs/month at $0 cost:
  - CHB_PUBLIC_QUOTA=1
  - CHB_DAILY_GLOBAL_LIMIT=35  (max ~$21-$23/mo out of $30/mo free credits, persisted to Volume)
  - CHB_DAILY_IP_LIMIT=2       (2 free cloud songs/day per visitor)
  - max_containers=1, scaledown_window=60s (shuts down to $0 when idle)

Quick deploy (3 commands):
  1. pip install modal && modal setup
  2. modal secret create chb-hf-secret HF_TOKEN=hf_...   # only needed if HF repos are private
  3. modal deploy ml/modal_app.py

Then copy the printed `https://<user>--ch-ai-studio-web.modal.run` URL into `DEFAULT_CLOUD_API_URL`
at the top of `app.js`!
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import modal

APP_NAME = "ch-ai-studio-v12"
HF_CKPT_REPO = os.environ.get("CHB_HF_CKPT_REPO", "santiagod912/chb-v12-checkpoints")
HF_PRETRAINED_REPO = os.environ.get("CHB_HF_PRETRAINED_REPO", "santiagod912/chb-v12-drums-raw")
_RAW_GPU = os.environ.get("CHB_MODAL_GPU", "L4").strip()
MODAL_GPU = None if _RAW_GPU.lower() in ("none", "cpu", "0", "") else _RAW_GPU

_REPO_ROOT = Path(__file__).resolve().parent.parent
_IGNORE_TOP = {".git", ".claude", "export_para_ia", "ml.zip"}
_IGNORE_ML = {".venv", ".venv_rocm", "data", "checkpoints", "models", "archive", "__pycache__"}
_IGNORE_EXTS = {".zip", ".tar", ".gz", ".zst", ".pt", ".onnx", ".ckpt", ".npz", ".npy", ".pyc", ".sng", ".wav", ".mp3", ".ogg", ".flac"}


def _ignore_local_path(p: Path) -> bool:
    try:
        rel = p.relative_to(_REPO_ROOT)
    except ValueError:
        rel = p
    parts = rel.parts
    if not parts:
        return False
    if parts[0] in _IGNORE_TOP:
        return True
    if parts[0] == "ml" and len(parts) >= 2 and (parts[1] in _IGNORE_ML or parts[1].startswith(".venv")):
        return True
    if "__pycache__" in parts:
        return True
    if p.suffix.lower() in _IGNORE_EXTS:
        return True
    return False


app = modal.App(APP_NAME)
models_vol = modal.Volume.from_name("chb-v12-models", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libsndfile1", "git", "build-essential")
    .pip_install(
        "torch==2.5.1",
        "torchaudio==2.5.1",
        "numpy>=2.0,<2.4",
        "scipy",
        "librosa>=0.10.2",
        "soundfile",
        "mido==1.3.3",
        "pyloudnorm==0.2.0",
        "soxr>=0.3.7",
        "einops>=0.7",
        "rotary-embedding-torch>=0.6.1,<0.7.0",
        "demucs>=4.0",
        "onnxruntime",
        "fastapi",
        "uvicorn[standard]",
        "python-multipart",
        "huggingface_hub>=0.25,<1.0",
        "transformers==4.45.1",
        "audio-separator==0.49.1",
        "https://github.com/CPJKU/beat_this/archive/main.zip",
    )
    .add_local_dir(
        _REPO_ROOT,
        remote_path="/app",
        ignore=_ignore_local_path,
    )
)


def _sync_models_to_volume(vol_root: Path) -> None:
    """Download V12 checkpoints + audio-separator weights once into the persistent Modal Volume."""
    from huggingface_hub import hf_hub_download
    import tarfile

    tok = os.environ.get("HF_TOKEN") or None
    ckpt_dir = vol_root / "checkpoints"
    sep_dir = vol_root / "models" / "audio_separator"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sep_dir.mkdir(parents=True, exist_ok=True)

    wanted_ckpts = [
        ("guitar_v12/guitar_transformer_v12_best.pt", "guitar_transformer_v12_best.pt"),
        ("drums_v12/drums_conformer_v12_best.pt", "drums_conformer_v12_best.pt"),
        ("drums_v12/drums_conformer_v12_calibration.json", "drums_conformer_v12_calibration.json"),
        ("drums_v12/drum_onset_refiner_v11.onnx", "drum_onset_refiner_v11.onnx"),
        ("drums_v12/drum_onset_refiner_v11_meta.json", "drum_onset_refiner_v11_meta.json"),
        ("bass_v1/bass_v1.onnx", "bass_v1.onnx"),
        ("bass_v1/bass_v1_meta.json", "bass_v1_meta.json"),
    ]
    changed = False
    for remote_name, local_name in wanted_ckpts:
        dst = ckpt_dir / local_name
        if dst.is_file() and dst.stat().st_size > 64:
            continue
        try:
            dl = hf_hub_download(repo_id=HF_CKPT_REPO, repo_type="dataset", filename=remote_name, token=tok)
            shutil.copy2(dl, dst)
            changed = True
        except Exception as exc:
            print(f"[Modal Sync] Skipped optional {remote_name}: {exc}", flush=True)

    ro_ckpt = sep_dir / "BS-Roformer-SW.ckpt"
    ds_ckpt = sep_dir / "MDX23C-DrumSep-aufr33-jarredou.ckpt"
    if not (ro_ckpt.is_file() and ds_ckpt.is_file()):
        try:
            dl_tar = hf_hub_download(
                repo_id=HF_PRETRAINED_REPO,
                repo_type="dataset",
                filename="v12_drums_pretrained.tar",
                token=tok,
            )
            with tarfile.open(dl_tar, "r") as tf:
                tf.extractall(vol_root / "_tmp_pre")
            src_sep = vol_root / "_tmp_pre" / "ml" / "models" / "audio_separator"
            if src_sep.is_dir():
                for fp in src_sep.iterdir():
                    if fp.is_file():
                        shutil.copy2(fp, sep_dir / fp.name)
                        changed = True
            shutil.rmtree(vol_root / "_tmp_pre", ignore_errors=True)
        except Exception as exc:
            print(f"[Modal Sync] Pretrained tar warning: {exc}", flush=True)

    if changed:
        models_vol.commit()


_MODAL_SECRETS = (
    []
    if os.environ.get("CHB_HF_PUBLIC", "0") == "1"
    else [modal.Secret.from_name("chb-hf-secret")]
)


@app.function(
    image=image,
    gpu=MODAL_GPU,
    memory=16384,
    timeout=600,
    scaledown_window=60,
    max_containers=1,
    volumes={"/vol/chb": models_vol},
    secrets=_MODAL_SECRETS,
    env={
        "CHB_PUBLIC_QUOTA": "1",
        "CHB_DAILY_GLOBAL_LIMIT": "35",
        "CHB_DAILY_IP_LIMIT": "2",
        "CHB_PUBLIC_MAX_UPLOAD_MB": "40",
        "CHB_PUBLIC_MAX_BUNDLE_MB": "80",
        "CHB_PUBLIC_MAX_DURATION_SEC": "540",
        "CHB_PUBLIC_MAX_ACTIVE_JOBS": "3",
        "CHB_ALLOWED_ORIGINS": "https://acloshh.github.io,http://localhost:8080,http://127.0.0.1:8080",
        "CHB_ALLOWED_ORIGIN_REGEX": r"^https://[a-z0-9-]+--ch-ai-studio-v12-web(?:\.[a-z0-9-]+)?\.modal\.run$",
        "CHB_QUOTA_FILE": "/vol/chb/quota_state.json",
        "CHB_KOFI_URL": "https://ko-fi.com/acloshh",
        "TORCH_HOME": "/vol/chb/torch_cache",
        "HF_HOME": "/vol/chb/hf_cache",
    },
)
@modal.concurrent(max_inputs=4)
@modal.asgi_app()
def web():
    import sys

    vol_root = Path("/vol/chb")
    try:
        models_vol.reload()
    except Exception:
        pass
    (vol_root / "torch_cache").mkdir(parents=True, exist_ok=True)
    (vol_root / "hf_cache").mkdir(parents=True, exist_ok=True)
    _sync_models_to_volume(vol_root)

    # Link volume checkpoints & separator weights into /app/ml
    for sub in ("checkpoints", "models"):
        dst = Path("/app/ml") / sub
        if dst.is_dir() and not dst.is_symlink():
            shutil.rmtree(dst)
        if not dst.exists():
            dst.symlink_to(vol_root / sub)

    if "/app/ml" not in sys.path:
        sys.path.insert(0, "/app/ml")
    import server as chb_server

    chb_server._QUOTA.on_persist = models_vol.commit
    # Pre-warm models into persistent TORCH_HOME once so subsequent cold starts skip 300 MB downloads
    torch_hub_dir = vol_root / "torch_cache" / "hub" / "checkpoints"
    had_cached = torch_hub_dir.is_dir() and any(torch_hub_dir.glob("*.ckpt")) and any(torch_hub_dir.glob("*.th"))
    chb_server._ensure_models()
    if not had_cached:
        try:
            models_vol.commit()
        except Exception:
            pass
    return chb_server.app
