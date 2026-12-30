"""Shared configuration for Rock Band PART GUITAR dataset, 2-channel Mel features, and GuitarTCN."""
from pathlib import Path

ML_ROOT = Path(__file__).resolve().parent
DATA_DIR = ML_ROOT / "data"
GUITAR_CACHE_DIR = DATA_DIR / "guitar_cache"
GUITAR_BLEED_DIR = DATA_DIR / "guitar_bleed_bank"
GUITAR_NORM_STATS_PATH = DATA_DIR / "guitar_norm_stats.npz"
MANIFEST_V2_PATH = DATA_DIR / "manifest_v2.json"
MANIFEST_V3_PATH = DATA_DIR / "manifest_v3.json"
MANIFEST_V4_PATH = DATA_DIR / "manifest_v4.json"
MANIFEST_V5_PATH = DATA_DIR / "manifest_v5.json"
GUITAR_V2_CACHE_DIR = DATA_DIR / "guitar_v2_cache"
GUITAR_V2_BLEED_DIR = DATA_DIR / "guitar_v2_bleed_bank"
GUITAR_V2_NORM_STATS_PATH = DATA_DIR / "guitar_v2_norm_stats.npz"
GUITAR_V3_NORM_STATS_PATH = DATA_DIR / "guitar_v3_norm_stats.npz"
GUITAR_V4_CACHE_DIR = DATA_DIR / "guitar_v4_cache"
GUITAR_V4_NORM_STATS_PATH = DATA_DIR / "guitar_v4_norm_stats.npz"
GUITAR_V5_CACHE_DIR = DATA_DIR / "guitar_v5_cache"
GUITAR_V5_BEAT_CACHE_DIR = DATA_DIR / "guitar_v5_beat_cache"
GUITAR_V5_NORM_STATS_PATH = DATA_DIR / "guitar_v5_norm_stats.npz"
GUITAR_V6_NORM_STATS_PATH = DATA_DIR / "guitar_v6_norm_stats.npz"
DRUMS_V4_CACHE_DIR = DATA_DIR / "drums_v4_cache"
DRUMS_V4_NORM_STATS_PATH = DATA_DIR / "drums_v4_norm_stats.npz"
DRUMS_V5_NORM_STATS_PATH = DATA_DIR / "drums_v5_norm_stats.npz"
DEMUCS_ADAPT_DRUMS_DIR = DATA_DIR / "demucs_adapt_cache" / "drums"
DEMUCS_ADAPT_GUITAR_DIR = DATA_DIR / "demucs_adapt_cache" / "guitar"
CHECKPOINTS_DIR = ML_ROOT / "checkpoints"
MANIFEST_PATH = DATA_DIR / "manifest.json"

GUITAR_SAMPLE_RATE = 44100
GUITAR_HOP_LENGTH = 441   # 10.0 ms/frame -> 100.0 fps
GUITAR_FPS = GUITAR_SAMPLE_RATE / GUITAR_HOP_LENGTH
GUITAR_N_MELS = 128
GUITAR_FMIN = 65.0
GUITAR_FMAX = 8000.0
GUITAR_LOG_EPS = 1e-6
GUITAR_N_FFT_FAST = 1024
GUITAR_N_FFT_PITCH = 4096

# 11 output channels:
# 0: onset_any, 1: is_chord, 2: sustain_active,
# 3..7: fret_0..fret_4 (G, R, Y, B, O),
# 8..10: dir_down, dir_same, dir_up
GUITAR_TARGETS = [
    "onset_any",
    "is_chord",
    "sustain_active",
    "fret_0",
    "fret_1",
    "fret_2",
    "fret_3",
    "fret_4",
    "dir_down",
    "dir_same",
    "dir_up",
]
GUITAR_NUM_TARGETS = len(GUITAR_TARGETS)
