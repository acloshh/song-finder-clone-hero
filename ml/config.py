"""Shared configuration for Rock Band dataset parsing, training, and UVR/ONNX inference."""
import os
from pathlib import Path
import shutil

ML_ROOT = Path(__file__).resolve().parent
DATA_DIR = ML_ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
CHECKPOINTS_DIR = ML_ROOT / "checkpoints"
MANIFEST_PATH = DATA_DIR / "manifest.json"


def _resolve_e_drive() -> Path:
    if os.name == "nt":
        return Path(r"E:\\")
    env_root = os.environ.get("CHB_E_DRIVE")
    if env_root:
        return Path(env_root)
    if Path("/mnt/e/Canciones Guitar Hero").is_dir():
        return Path("/mnt/e")
    user = os.environ.get("USER", "")
    for base in (Path("/media") / user, Path("/run/media") / user):
        if base.is_dir():
            for cand in sorted(base.iterdir()):
                if (cand / "Canciones Guitar Hero").is_dir():
                    return cand
    return Path("/mnt/e")


_E_ROOT = _resolve_e_drive()
_GH_ROOT = _E_ROOT / "Canciones Guitar Hero"


def resolve_manifest_path(raw_path: str | Path) -> Path:
    """Translate a Windows E:\\ manifest path to the active Linux/Windows root."""
    if os.name == "nt":
        return Path(raw_path)
    s = str(raw_path)
    low = s.lower()
    if low.startswith("e:\\") or low.startswith("e:/"):
        rel = s[3:].replace("\\", "/")
        return _E_ROOT / rel
    return Path(s.replace("\\", "/"))

ROCK_BAND_ROOTS = [
    ("RB1", _GH_ROOT / "Rock Band 1"),
    ("RB1_DLC", _GH_ROOT / "Rock band 1 DLC" / "Rock Band 1 DLC"),
    ("RB2", _GH_ROOT / "Rock Band 2"),
    ("RB2_DLC", _GH_ROOT / "Rock Band 2 DLC" / "Rock Band 2 DLC"),
    ("RB3", _GH_ROOT / "Rock Band 3"),
    ("RB4", _GH_ROOT / "Rock Band 4"),
]

UVR_ROOT = _E_ROOT / "Ultimate Vocal Remover"
UVR_FFMPEG = (UVR_ROOT / "ffmpeg.exe") if os.name == "nt" else Path(shutil.which("ffmpeg") or "/usr/bin/ffmpeg")
UVR_HTDEMUCS_REPO = UVR_ROOT / "models" / "Demucs_Models" / "v3_v4_repo"
UVR_MDX_VOCAL_MODEL = UVR_ROOT / "models" / "MDX_Net_Models" / "UVR-MDX-NET-Inst_HQ_3.onnx"

# Audio & Log-Mel parameters shared strictly between training and inference
SAMPLE_RATE = 44100
HOP_LENGTH = 441          # 10.0 ms per frame -> exactly 100.0 fps
FPS = SAMPLE_RATE / HOP_LENGTH
N_FFT = 2048
N_MELS = 128
FMIN = 30.0
FMAX = 18000.0
LOG_EPS = 1e-6

# Canonical 8-class Pro Drums taxonomy
DRUM_CLASSES = [
    "kick",       # 0: MIDI 96 (and 95 = 2x bass pedal)
    "snare",      # 1: MIDI 97
    "hihat",      # 2: MIDI 98 without Tom marker 110 (Yellow Cymbal)
    "tom1",       # 3: MIDI 98 with Tom marker 110 (Yellow Tom)
    "ride",       # 4: MIDI 99 without Tom marker 111 (Blue Cymbal)
    "tom2",       # 5: MIDI 99 with Tom marker 111 (Blue Tom)
    "crash",      # 6: MIDI 100 without Tom marker 112 (Green Cymbal)
    "floor_tom",  # 7: MIDI 100 with Tom marker 112 (Green Tom)
]

CLASS_TO_IDX = {name: i for i, name in enumerate(DRUM_CLASSES)}
NUM_CLASSES = len(DRUM_CLASSES)

# Clone Hero lane mapping: (lane 0..4, is_cymbal)
CLASS_TO_CH = [
    (0, False),  # kick
    (1, False),  # snare
    (2, True),   # hihat (yellow cymbal)
    (2, False),  # tom1 (yellow pad)
    (3, True),   # ride (blue cymbal)
    (3, False),  # tom2 (blue pad)
    (4, True),   # crash (green cymbal)
    (4, False),  # floor_tom (green pad)
]

