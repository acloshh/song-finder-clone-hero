"""Unified FastAPI server serving CH AI Studio (by acloshh) + RoFormer/V11/V12 Pro Drums & Guitar AI API."""
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
import time
import uuid
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
import numpy as np
import onnxruntime as ort
import shutil
import uvicorn

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
log = logging.getLogger("server")

ML_DIR = Path(__file__).resolve().parent
REPO_ROOT = ML_DIR.parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from chart_builder import (
    V7_DRUM_DECODER_CFG,
    decode_audio_bytes_ffmpeg,
    get_drum_decoder_cfg,
    infer_pro_drums_probs,
    predict_drums_onnx,
    probs_to_hits,
    process_audio_to_sng,
    separate_with_htdemucs,
)
from config import CHECKPOINTS_DIR, DRUM_CLASSES, SAMPLE_RATE, UVR_HTDEMUCS_REPO
from device_utils import get_ort_providers, get_torch_device, get_torch_device_str, supports_complex_gpu
from sng_format import read_sng
from v8_limits import apply_resource_limits, make_safe_ort_session

MODEL_NAME_V8 = "drums_pro_v8"
TOM_CQT_MODEL_NAME = "tom_cqt_v8"
DRUM_REFINER_V10_NAME = "drum_onset_refiner_v10"
DRUM_REFINER_V11_NAME = "drum_onset_refiner_v11"
MODEL_NAME_V7 = "drums_pro_v7"
MODEL_NAME_V5 = "drums_pro_v5"
MODEL_NAME_V4 = "drums_pro_v4"
MODEL_NAME_V1 = "drums_pro_v1"
GUITAR_MODEL_NAME_V7 = "guitar_v7"
GUITAR_MODEL_NAME_V6 = "guitar_v6"
GUITAR_MODEL_NAME_V5 = "guitar_v5"
GUITAR_MODEL_NAME_V4 = "guitar_v4"
GUITAR_MODEL_NAME_V3 = "guitar_v3"
GUITAR_MODEL_NAME_V2 = "guitar_v2"
GUITAR_MODEL_NAME_V1 = "guitar_v1"
BASS_MODEL_NAME_V1 = "bass_v1"

WINNING_DRUMS_MODE = "v12_clean" if (CHECKPOINTS_DIR / "drums_conformer_v12_best.pt").is_file() else "v11_ens"
GUITAR_CONFORMER_V1_PT_PATH = CHECKPOINTS_DIR / "guitar_webgpu_v1_best.pt"
GUITAR_CONFORMER_V1_ONNX_PATH = CHECKPOINTS_DIR / "guitar_webgpu_v1_fp16.onnx"
GUITAR_V12_CKPT_PATH = CHECKPOINTS_DIR / "guitar_transformer_v12_best.pt"
try:
    from fretformer_v2 import is_fretformer_available as _is_ff2_available
    _FF2_ON_DISK = bool(_is_ff2_available())
except Exception:
    _FF2_ON_DISK = False
WINNING_GUITAR_ENSEMBLE = (
    "ff2_direct"
    if _FF2_ON_DISK
    else (
        "conformer_v1"
        if (GUITAR_CONFORMER_V1_PT_PATH.is_file() or GUITAR_CONFORMER_V1_ONNX_PATH.is_file())
        else ("v12_gen" if GUITAR_V12_CKPT_PATH.is_file() else "v10_ens")
    )
)


def _resolve_drums_paths() -> tuple[str, Path, Path]:
    # Primary Pro Drums backbone stays drums_pro_v1; v4 (7-ch) and v5 (surgical kick/ride/crash) blend via WINNING_DRUMS_MODE.
    return MODEL_NAME_V1, CHECKPOINTS_DIR / f"{MODEL_NAME_V1}.onnx", CHECKPOINTS_DIR / f"{MODEL_NAME_V1}_meta.json"


def _resolve_guitar_paths() -> tuple[str, Path, Path]:
    p3, m3 = CHECKPOINTS_DIR / f"{GUITAR_MODEL_NAME_V3}.onnx", CHECKPOINTS_DIR / f"{GUITAR_MODEL_NAME_V3}_meta.json"
    if p3.is_file() and m3.is_file():
        return GUITAR_MODEL_NAME_V3, p3, m3
    p2, m2 = CHECKPOINTS_DIR / f"{GUITAR_MODEL_NAME_V2}.onnx", CHECKPOINTS_DIR / f"{GUITAR_MODEL_NAME_V2}_meta.json"
    if p2.is_file() and m2.is_file():
        return GUITAR_MODEL_NAME_V2, p2, m2
    return GUITAR_MODEL_NAME_V1, CHECKPOINTS_DIR / f"{GUITAR_MODEL_NAME_V1}.onnx", CHECKPOINTS_DIR / f"{GUITAR_MODEL_NAME_V1}_meta.json"


MODEL_NAME, ONNX_PATH, META_PATH = _resolve_drums_paths()
DRUMS_V8_ONNX_PATH = CHECKPOINTS_DIR / f"{MODEL_NAME_V8}.onnx"
DRUMS_V8_META_PATH = CHECKPOINTS_DIR / f"{MODEL_NAME_V8}_meta.json"
TOM_CQT_ONNX_PATH = CHECKPOINTS_DIR / f"{TOM_CQT_MODEL_NAME}.onnx"
TOM_CQT_META_PATH = CHECKPOINTS_DIR / f"{TOM_CQT_MODEL_NAME}_meta.json"
DRUM_REFINER_V10_ONNX_PATH = CHECKPOINTS_DIR / f"{DRUM_REFINER_V10_NAME}.onnx"
DRUM_REFINER_V10_META_PATH = CHECKPOINTS_DIR / f"{DRUM_REFINER_V10_NAME}_meta.json"
DRUM_REFINER_V11_ONNX_PATH = CHECKPOINTS_DIR / f"{DRUM_REFINER_V11_NAME}.onnx"
DRUM_REFINER_V11_META_PATH = CHECKPOINTS_DIR / f"{DRUM_REFINER_V11_NAME}_meta.json"
DRUMS_V7_ONNX_PATH = CHECKPOINTS_DIR / f"{MODEL_NAME_V7}.onnx"
DRUMS_V7_META_PATH = CHECKPOINTS_DIR / f"{MODEL_NAME_V7}_meta.json"
DRUMS_V5_ONNX_PATH = CHECKPOINTS_DIR / f"{MODEL_NAME_V5}.onnx"
DRUMS_V5_META_PATH = CHECKPOINTS_DIR / f"{MODEL_NAME_V5}_meta.json"
DRUMS_V4_ONNX_PATH = CHECKPOINTS_DIR / f"{MODEL_NAME_V4}.onnx"
DRUMS_V4_META_PATH = CHECKPOINTS_DIR / f"{MODEL_NAME_V4}_meta.json"
GUITAR_MODEL_NAME, GUITAR_ONNX_PATH, GUITAR_META_PATH = _resolve_guitar_paths()
GUITAR_V7_ONNX_PATH = CHECKPOINTS_DIR / f"{GUITAR_MODEL_NAME_V7}.onnx"
GUITAR_V7_META_PATH = CHECKPOINTS_DIR / f"{GUITAR_MODEL_NAME_V7}_meta.json"
GUITAR_V6_ONNX_PATH = CHECKPOINTS_DIR / f"{GUITAR_MODEL_NAME_V6}.onnx"
GUITAR_V6_META_PATH = CHECKPOINTS_DIR / f"{GUITAR_MODEL_NAME_V6}_meta.json"
GUITAR_V5_ENC_ONNX_PATH = CHECKPOINTS_DIR / f"{GUITAR_MODEL_NAME_V5}_enc.onnx"
GUITAR_V5_DEC_ONNX_PATH = CHECKPOINTS_DIR / f"{GUITAR_MODEL_NAME_V5}_dec.onnx"
GUITAR_V5_META_PATH = CHECKPOINTS_DIR / f"{GUITAR_MODEL_NAME_V5}_meta.json"
GUITAR_V4_ONNX_PATH = CHECKPOINTS_DIR / f"{GUITAR_MODEL_NAME_V4}.onnx"
GUITAR_V4_META_PATH = CHECKPOINTS_DIR / f"{GUITAR_MODEL_NAME_V4}_meta.json"
GUITAR_V2_ONNX_PATH = CHECKPOINTS_DIR / f"{GUITAR_MODEL_NAME_V2}.onnx"
GUITAR_V2_META_PATH = CHECKPOINTS_DIR / f"{GUITAR_MODEL_NAME_V2}_meta.json"
GUITAR_V1_ONNX_PATH = CHECKPOINTS_DIR / f"{GUITAR_MODEL_NAME_V1}.onnx"
GUITAR_V1_META_PATH = CHECKPOINTS_DIR / f"{GUITAR_MODEL_NAME_V1}_meta.json"
BASS_V1_ONNX_PATH = CHECKPOINTS_DIR / f"{BASS_MODEL_NAME_V1}.onnx"
BASS_V1_META_PATH = CHECKPOINTS_DIR / f"{BASS_MODEL_NAME_V1}_meta.json"

_LOCK = threading.Lock()
_MODELS = {
    "initialized": False,
    "sess": None,
    "meta": None,
    "drums_v4_sess": None,
    "drums_v4_meta": None,
    "drums_v5_sess": None,
    "drums_v5_meta": None,
    "drums_v7_sess": None,
    "drums_v7_meta": None,
    "drums_v8_sess": None,
    "drums_v8_meta": None,
    "tom_cqt_sess": None,
    "tom_cqt_meta": None,
    "drum_refiner_v10_sess": None,
    "drum_refiner_v10_meta": None,
    "drum_refiner_v11_sess": None,
    "drum_refiner_v11_meta": None,
    "guitar_sess": None,
    "guitar_conformer_v1": None,
    "guitar_v12_model": None,
    "guitar_meta": None,
    "guitar_v7_sess": None,
    "guitar_v7_meta": None,
    "guitar_v6_sess": None,
    "guitar_v6_meta": None,
    "guitar_v5_enc_sess": None,
    "guitar_v5_dec_sess": None,
    "guitar_v4_sess": None,
    "guitar_v4_meta": None,
    "guitar_v2_sess": None,
    "guitar_v2_meta": None,
    "guitar_v1_sess": None,
    "guitar_v1_meta": None,
    "fretformer_v2": None,
    "fretformer_v2_ready": False,
    "drums_conformer_v11_ready": False,
    "strum_drums_ready": False,
    "bass_v1_sess": None,
    "bass_v1_meta": None,
    "demucs": None,
    "separator": "UVR HTDemucs",
    "providers": [],
    "drumsep_ready": False,
    "vocal_cleaner_ready": False,
    "studio_mode_ready": False,
    "mel_guitar_ready": False,
    "yourmt3_ready": False,
    "beat_tracker": "heuristic",
    "pitch_transcriber": None,
    "torch_device": "cpu",
    "gpu_name": "CPU",
}
_JOBS: dict[str, dict] = {}
_JOBS_LOCK = threading.Lock()


def _ensure_models() -> tuple:
    with _LOCK:
        if not _MODELS["initialized"]:
            apply_resource_limits(cpu_threads=4, vram_fraction=0.80, nice_delta=0)
            providers = get_ort_providers()
            torch_dev_str = get_torch_device_str()
            _, torch_dev_name = get_torch_device()
            if ONNX_PATH.is_file() and META_PATH.is_file():
                meta = json.loads(META_PATH.read_text(encoding="utf-8"))
                sess = make_safe_ort_session(ONNX_PATH, providers=providers)
            elif WINNING_DRUMS_MODE == "v12_clean":
                meta = {}
                sess = None
            else:
                raise RuntimeError(f"No se encontró el modelo entrenado en {ONNX_PATH}")

            drums_v4_sess = None
            drums_v4_meta = None
            drums_v5_sess = None
            drums_v5_meta = None
            drums_v7_sess = None
            drums_v7_meta = None
            drums_v8_sess = None
            drums_v8_meta = None
            tom_cqt_sess = None
            tom_cqt_meta = None
            drum_refiner_v10_sess = None
            drum_refiner_v10_meta = None
            drum_refiner_v11_sess = None
            drum_refiner_v11_meta = None
            if WINNING_DRUMS_MODE == "v11_ens":
                if DRUMS_V4_ONNX_PATH.is_file() and DRUMS_V4_META_PATH.is_file():
                    drums_v4_meta = json.loads(DRUMS_V4_META_PATH.read_text(encoding="utf-8"))
                    drums_v4_sess = make_safe_ort_session(DRUMS_V4_ONNX_PATH, providers=providers)
                if DRUMS_V5_ONNX_PATH.is_file() and DRUMS_V5_META_PATH.is_file():
                    drums_v5_meta = json.loads(DRUMS_V5_META_PATH.read_text(encoding="utf-8"))
                    drums_v5_sess = make_safe_ort_session(DRUMS_V5_ONNX_PATH, providers=providers)
                if DRUMS_V7_ONNX_PATH.is_file() and DRUMS_V7_META_PATH.is_file():
                    drums_v7_meta = json.loads(DRUMS_V7_META_PATH.read_text(encoding="utf-8"))
                    drums_v7_sess = make_safe_ort_session(DRUMS_V7_ONNX_PATH, providers=providers)
                if DRUMS_V8_ONNX_PATH.is_file() and DRUMS_V8_META_PATH.is_file():
                    drums_v8_meta = json.loads(DRUMS_V8_META_PATH.read_text(encoding="utf-8"))
                    drums_v8_sess = make_safe_ort_session(DRUMS_V8_ONNX_PATH, providers=providers)
                if TOM_CQT_ONNX_PATH.is_file():
                    if TOM_CQT_META_PATH.is_file():
                        tom_cqt_meta = json.loads(TOM_CQT_META_PATH.read_text(encoding="utf-8"))
                    tom_cqt_sess = make_safe_ort_session(TOM_CQT_ONNX_PATH, providers=providers)
                if DRUM_REFINER_V10_ONNX_PATH.is_file():
                    if DRUM_REFINER_V10_META_PATH.is_file():
                        drum_refiner_v10_meta = json.loads(DRUM_REFINER_V10_META_PATH.read_text(encoding="utf-8"))
                    drum_refiner_v10_sess = make_safe_ort_session(DRUM_REFINER_V10_ONNX_PATH, providers=providers)
            if WINNING_DRUMS_MODE in ("v11_ens", "v12_clean") and DRUM_REFINER_V11_ONNX_PATH.is_file():
                if DRUM_REFINER_V11_META_PATH.is_file():
                    drum_refiner_v11_meta = json.loads(DRUM_REFINER_V11_META_PATH.read_text(encoding="utf-8"))
                drum_refiner_v11_sess = make_safe_ort_session(DRUM_REFINER_V11_ONNX_PATH, providers=providers)

            guitar_sess = None
            guitar_meta = None
            guitar_v7_sess = None
            guitar_v7_meta = None
            guitar_v6_sess = None
            guitar_v6_meta = None
            guitar_v5_enc_sess = None
            guitar_v5_dec_sess = None
            guitar_v4_sess = None
            guitar_v4_meta = None
            guitar_v2_sess = None
            guitar_v2_meta = None
            guitar_v1_sess = None
            guitar_v1_meta = None
            if WINNING_GUITAR_ENSEMBLE == "v10_ens":
                if GUITAR_ONNX_PATH.is_file() and GUITAR_META_PATH.is_file():
                    guitar_meta = json.loads(GUITAR_META_PATH.read_text(encoding="utf-8"))
                    guitar_sess = make_safe_ort_session(GUITAR_ONNX_PATH, providers=providers)
                if GUITAR_V4_ONNX_PATH.is_file() and GUITAR_V4_META_PATH.is_file():
                    guitar_v4_meta = json.loads(GUITAR_V4_META_PATH.read_text(encoding="utf-8"))
                    guitar_v4_sess = make_safe_ort_session(GUITAR_V4_ONNX_PATH, providers=providers)
                if GUITAR_V6_ONNX_PATH.is_file() and GUITAR_V6_META_PATH.is_file():
                    guitar_v6_meta = json.loads(GUITAR_V6_META_PATH.read_text(encoding="utf-8"))
                    guitar_v6_sess = make_safe_ort_session(GUITAR_V6_ONNX_PATH, providers=providers)
                if GUITAR_V7_ONNX_PATH.is_file() and GUITAR_V7_META_PATH.is_file():
                    guitar_v7_meta = json.loads(GUITAR_V7_META_PATH.read_text(encoding="utf-8"))
                    guitar_v7_sess = make_safe_ort_session(GUITAR_V7_ONNX_PATH, providers=providers)
                if GUITAR_V5_ENC_ONNX_PATH.is_file() and GUITAR_V5_DEC_ONNX_PATH.is_file():
                    guitar_v5_enc_sess = make_safe_ort_session(GUITAR_V5_ENC_ONNX_PATH, providers=providers)
                    guitar_v5_dec_sess = make_safe_ort_session(GUITAR_V5_DEC_ONNX_PATH, providers=providers)
                if GUITAR_MODEL_NAME == GUITAR_MODEL_NAME_V3 and GUITAR_V2_ONNX_PATH.is_file() and GUITAR_V2_META_PATH.is_file():
                    guitar_v2_meta = json.loads(GUITAR_V2_META_PATH.read_text(encoding="utf-8"))
                    guitar_v2_sess = make_safe_ort_session(GUITAR_V2_ONNX_PATH, providers=providers)
                if GUITAR_MODEL_NAME in (GUITAR_MODEL_NAME_V3, GUITAR_MODEL_NAME_V2) and GUITAR_V1_ONNX_PATH.is_file() and GUITAR_V1_META_PATH.is_file():
                    guitar_v1_meta = json.loads(GUITAR_V1_META_PATH.read_text(encoding="utf-8"))
                    guitar_v1_sess = make_safe_ort_session(GUITAR_V1_ONNX_PATH, providers=providers)

            fretformer_v2 = None
            fretformer_v2_ready = False
            if WINNING_GUITAR_ENSEMBLE in ("ff2_direct", "v10_ens"):
                try:
                    from fretformer_v2 import FretformerV2, is_fretformer_available

                    if is_fretformer_available():
                        fretformer_v2 = FretformerV2(providers=providers)
                        fretformer_v2_ready = True
                except Exception as exc:
                    log.warning("Fretformer 2 unavailable: %s", exc)
                    fretformer_v2 = None
                    fretformer_v2_ready = False

            drums_conformer_v11_ready = False
            try:
                from drums_conformer_v11 import is_drums_conformer_v11_available, is_drums_conformer_v12_available

                drums_conformer_v11_ready = bool(is_drums_conformer_v12_available() or is_drums_conformer_v11_available())
            except Exception as exc:
                log.warning("DrumsConformerV11/V12 check failed: %s", exc)
                drums_conformer_v11_ready = False

            strum_drums_ready = False
            if WINNING_DRUMS_MODE == "v11_ens":
                try:
                    from strum_drums import is_strum_available

                    strum_drums_ready = bool(is_strum_available())
                except Exception as exc:
                    log.warning("STRUM availability check failed: %s", exc)
                    strum_drums_ready = False

            bass_v1_sess = None
            bass_v1_meta = None
            if BASS_V1_ONNX_PATH.is_file():
                if BASS_V1_META_PATH.is_file():
                    bass_v1_meta = json.loads(BASS_V1_META_PATH.read_text(encoding="utf-8"))
                bass_v1_sess = make_safe_ort_session(BASS_V1_ONNX_PATH, providers=providers)

            models_dir = ML_DIR / "models" / "audio_separator"
            studio_mode_ready = (models_dir / "BS-Roformer-SW.ckpt").is_file()
            mel_guitar_ready = (models_dir / "becruily_guitar.ckpt").is_file() and (models_dir / "config_guitar_becruily.yaml").is_file()
            drumsep_ready = (models_dir / "MDX23C-DrumSep-aufr33-jarredou.ckpt").is_file()
            vocal_cleaner_ready = (models_dir / "UVR-MDX-NET-Inst_HQ_3.onnx").is_file()

            demucs_model = None
            if supports_complex_gpu() and studio_mode_ready:
                sep_name = "BS-Roformer-SW 6s + Mel-Band Guitar (ROCm)" if mel_guitar_ready else "BS-Roformer-SW 6s (ROCm)"
            else:
                from demucs.pretrained import get_model

                try:
                    demucs_model = get_model("htdemucs_6s")
                    sep_name = "HTDemucs 6s (guitar + drums)"
                except Exception as exc:
                    log.warning("htdemucs_6s unavailable (%s); falling back to UVR HTDemucs v4", exc)
                    demucs_model = get_model("htdemucs", repo=UVR_HTDEMUCS_REPO)
                    sep_name = "UVR HTDemucs v4"
                demucs_model.eval()
            yourmt3_ready = False
            try:
                from yourmt3_transcriber import is_yourmt3_available

                yourmt3_ready = bool(supports_complex_gpu() and is_yourmt3_available())
            except Exception as exc:
                log.warning("YourMT3+ availability check failed: %s", exc)
                yourmt3_ready = False
            beat_tracker_name = "heuristic"
            pitch_name = None
            if not supports_complex_gpu():
                try:
                    from pro_separator import preload_drumsep, preload_vocal_cleaner

                    vocal_cleaner_ready = preload_vocal_cleaner()
                    drumsep_ready = preload_drumsep()
                except Exception as exc:
                    log.warning("CPU separator preload warning: %s", exc)
            try:
                from beat_tracker import preload_beat_tracker

                # Keep beat_this on CPU so GPU VRAM stays 100% free for RoFormer / DrumSep / YourMT3+
                if preload_beat_tracker("cpu"):
                    beat_tracker_name = "beat_this"
                elif torch_dev_str != "cpu" and preload_beat_tracker(torch_dev_str):
                    beat_tracker_name = "beat_this"
            except Exception as exc:
                log.warning("Beat This! preload failed: %s", exc)
            try:
                from pitch_transcriber import preload_pitch_transcriber

                if preload_pitch_transcriber():
                    pitch_name = "yourmt3+basic_pitch_onnx" if yourmt3_ready else "basic_pitch_onnx"
            except Exception as exc:
                log.warning("Basic Pitch preload failed: %s", exc)

            guitar_conformer_v1 = None
            if WINNING_GUITAR_ENSEMBLE == "conformer_v1" or (
                WINNING_GUITAR_ENSEMBLE == "ff2_direct"
                and (GUITAR_CONFORMER_V1_PT_PATH.is_file() or GUITAR_CONFORMER_V1_ONNX_PATH.is_file())
            ):
                try:
                    from pipeline.guitar_pipeline import load_guitar_conformer_v1

                    guitar_conformer_v1 = load_guitar_conformer_v1(
                        GUITAR_CONFORMER_V1_PT_PATH,
                        GUITAR_CONFORMER_V1_ONNX_PATH,
                        device=torch_dev_str,
                        providers=providers,
                    )
                except Exception as exc:
                    log.warning("GuitarConformerV1 failed to load (%s); checking V12 fallback", exc)
                    guitar_conformer_v1 = None

            guitar_v12_model = None
            if WINNING_GUITAR_ENSEMBLE == "v12_gen" or (
                WINNING_GUITAR_ENSEMBLE == "conformer_v1"
                and guitar_conformer_v1 is None
                and GUITAR_V12_CKPT_PATH.is_file()
            ):
                try:
                    from guitar_transformer_v12 import load_guitar_v12_model

                    guitar_v12_model = load_guitar_v12_model(GUITAR_V12_CKPT_PATH, device=torch_dev_str)
                except Exception as exc:
                    log.warning("Guitar V12 checkpoint failed to load (%s); falling back to deprecated flow", exc)
                    guitar_v12_model = None

            _MODELS.update(
                initialized=True,
                sess=sess,
                meta=meta,
                drums_v4_sess=drums_v4_sess,
                drums_v4_meta=drums_v4_meta,
                drums_v5_sess=drums_v5_sess,
                drums_v5_meta=drums_v5_meta,
                drums_v7_sess=drums_v7_sess,
                drums_v7_meta=drums_v7_meta,
                drums_v8_sess=drums_v8_sess,
                drums_v8_meta=drums_v8_meta,
                tom_cqt_sess=tom_cqt_sess,
                tom_cqt_meta=tom_cqt_meta,
                drum_refiner_v10_sess=drum_refiner_v10_sess,
                drum_refiner_v10_meta=drum_refiner_v10_meta,
                drum_refiner_v11_sess=drum_refiner_v11_sess,
                drum_refiner_v11_meta=drum_refiner_v11_meta,
                guitar_sess=guitar_sess,
                guitar_conformer_v1=guitar_conformer_v1,
                guitar_v12_model=guitar_v12_model,
                guitar_meta=guitar_meta,
                guitar_v7_sess=guitar_v7_sess,
                guitar_v7_meta=guitar_v7_meta,
                guitar_v6_sess=guitar_v6_sess,
                guitar_v6_meta=guitar_v6_meta,
                guitar_v5_enc_sess=guitar_v5_enc_sess,
                guitar_v5_dec_sess=guitar_v5_dec_sess,
                guitar_v4_sess=guitar_v4_sess,
                guitar_v4_meta=guitar_v4_meta,
                guitar_v2_sess=guitar_v2_sess,
                guitar_v2_meta=guitar_v2_meta,
                guitar_v1_sess=guitar_v1_sess,
                guitar_v1_meta=guitar_v1_meta,
                fretformer_v2=fretformer_v2,
                fretformer_v2_ready=fretformer_v2_ready,
                drums_conformer_v11_ready=drums_conformer_v11_ready,
                strum_drums_ready=strum_drums_ready,
                bass_v1_sess=bass_v1_sess,
                bass_v1_meta=bass_v1_meta,
                demucs=demucs_model,
                separator=sep_name,
                providers=sess.get_providers() if sess is not None else providers,
                drumsep_ready=drumsep_ready,
                vocal_cleaner_ready=vocal_cleaner_ready,
                studio_mode_ready=studio_mode_ready,
                mel_guitar_ready=mel_guitar_ready,
                yourmt3_ready=yourmt3_ready,
                beat_tracker=beat_tracker_name,
                pitch_transcriber=pitch_name,
                torch_device=torch_dev_str,
                gpu_name=torch_dev_name,
            )
    return _MODELS["sess"], _MODELS["meta"], _MODELS["demucs"]


def _active_drums_model_desc() -> str:
    d4_ok = DRUMS_V4_ONNX_PATH.is_file() and DRUMS_V4_META_PATH.is_file()
    d5_ok = DRUMS_V5_ONNX_PATH.is_file() and DRUMS_V5_META_PATH.is_file()
    d7_ok = DRUMS_V7_ONNX_PATH.is_file() and DRUMS_V7_META_PATH.is_file()
    d8_ok = DRUMS_V8_ONNX_PATH.is_file() and DRUMS_V8_META_PATH.is_file()
    cqt_ok = TOM_CQT_ONNX_PATH.is_file()
    ref10_ok = DRUM_REFINER_V10_ONNX_PATH.is_file()
    ref11_ok = DRUM_REFINER_V11_ONNX_PATH.is_file()
    if WINNING_DRUMS_MODE == "v12_clean":
        parts = ["drums_conformer_v12"]
        if ref11_ok:
            parts.append("refiner_v11")
        return "+".join(parts) + "(v12_clean)"
    if WINNING_DRUMS_MODE == "v11_ens" and d4_ok and d5_ok and d7_ok and d8_ok:
        parts = ["drums_pro_v1+v4+v5+v7+v8"]
        if _MODELS.get("drums_conformer_v11_ready"):
            parts.append("conformer_v11_46m")
        if _MODELS.get("strum_drums_ready"):
            parts.append("strum_p3_v14")
        if cqt_ok:
            parts.append("tom_cqt")
        if ref10_ok:
            parts.append("refiner_v10")
        if ref11_ok:
            parts.append("refiner_v11")
        return "+".join(parts) + "(v11_ens)"
    if WINNING_DRUMS_MODE in ("v10_ens", "v11_ens") and d4_ok and d5_ok and d7_ok and d8_ok:
        parts = ["drums_pro_v1+v4+v5+v7+v8"]
        if _MODELS.get("strum_drums_ready"):
            parts.append("strum_p3_v14")
        if cqt_ok:
            parts.append("tom_cqt")
        if ref10_ok:
            parts.append("refiner_v10")
        return "+".join(parts) + "(v10_ens)"
    if WINNING_DRUMS_MODE in ("v8_ens", "v10_ens", "v11_ens") and d4_ok and d5_ok and d7_ok and d8_ok:
        return "drums_pro_v1+v4+v5+v7+v8+tom_cqt(v8_ens)" if cqt_ok else "drums_pro_v1+v4+v5+v7+v8(v8_ens)"
    if WINNING_DRUMS_MODE in ("v7_ens", "v8_ens", "v10_ens", "v11_ens") and d4_ok and d5_ok and d7_ok:
        return "drums_pro_v1+v4+v5+v7(v7_ens)"
    if WINNING_DRUMS_MODE in ("v1_v4_v5_surg", "v7_ens", "v8_ens", "v10_ens", "v11_ens") and d4_ok and d5_ok:
        return "drums_pro_v1+v4+v5(surg)"
    if WINNING_DRUMS_MODE in ("v1_v4_ens", "v1_v4_v5_surg", "v7_ens", "v8_ens", "v10_ens", "v11_ens") and d4_ok:
        return "drums_pro_v1+v4"
    if WINNING_DRUMS_MODE == "v4_7ch" and d4_ok:
        return MODEL_NAME_V4
    return MODEL_NAME


def _active_guitar_model_desc() -> str | None:
    if WINNING_GUITAR_ENSEMBLE == "ff2_direct" and (_MODELS.get("fretformer_v2_ready") or _FF2_ON_DISK):
        return "fretformer_v2(6stem_direct+emhx)"
    if WINNING_GUITAR_ENSEMBLE == "conformer_v1" and (
        _MODELS.get("guitar_conformer_v1") is not None
        or GUITAR_CONFORMER_V1_PT_PATH.is_file()
        or GUITAR_CONFORMER_V1_ONNX_PATH.is_file()
    ):
        runner = _MODELS.get("guitar_conformer_v1")
        backend = getattr(runner, "backend_label", "torch")
        return f"guitar_conformer_v1(isolated_stem+ergo|{backend})"
    if WINNING_GUITAR_ENSEMBLE == "v12_gen" and (_MODELS.get("guitar_v12_model") is not None or GUITAR_V12_CKPT_PATH.is_file()):
        return "guitar_transformer_v12(grid_seq2seq+best_of_8+verifier)"
    guitar_ready = GUITAR_ONNX_PATH.is_file() and GUITAR_META_PATH.is_file()
    if not guitar_ready:
        return None
    v1_ok = GUITAR_V1_ONNX_PATH.is_file() and GUITAR_V1_META_PATH.is_file()
    v2_ok = GUITAR_V2_ONNX_PATH.is_file() and GUITAR_V2_META_PATH.is_file()
    v4_ok = GUITAR_V4_ONNX_PATH.is_file() and GUITAR_V4_META_PATH.is_file()
    v6_ok = GUITAR_V6_ONNX_PATH.is_file() and GUITAR_V6_META_PATH.is_file()
    v7_ok = GUITAR_V7_ONNX_PATH.is_file() and GUITAR_V7_META_PATH.is_file()
    v5_ok = GUITAR_V5_ENC_ONNX_PATH.is_file() and GUITAR_V5_DEC_ONNX_PATH.is_file()
    if WINNING_GUITAR_ENSEMBLE == "v10_ens" and GUITAR_MODEL_NAME == GUITAR_MODEL_NAME_V3 and v7_ok and v6_ok and v5_ok and v4_ok and v2_ok and v1_ok:
        return "guitar_v1+v2+v3+v4+v6+v7+v5on+yourmt3+fretformer2(v10_ens)"
    if WINNING_GUITAR_ENSEMBLE in ("v8_ens", "v10_ens") and GUITAR_MODEL_NAME == GUITAR_MODEL_NAME_V3 and v7_ok and v6_ok and v5_ok and v4_ok and v2_ok and v1_ok:
        return "guitar_v1+v2+v3+v4+v6+v7+v5on+yourmt3(v8_ens)"
    if WINNING_GUITAR_ENSEMBLE in ("v7_ens", "v8_ens") and GUITAR_MODEL_NAME == GUITAR_MODEL_NAME_V3 and v7_ok and v6_ok and v5_ok and v4_ok and v2_ok and v1_ok:
        return "guitar_v1+v2+v3+v4+v6+v7+v5on(v7_ens)"
    if WINNING_GUITAR_ENSEMBLE in ("v12346_v5on", "v7_ens") and GUITAR_MODEL_NAME == GUITAR_MODEL_NAME_V3 and v6_ok and v5_ok and v4_ok and v2_ok and v1_ok:
        return "guitar_v1+v2+v3+v4+v6+v5on"
    if WINNING_GUITAR_ENSEMBLE in ("v12346", "v12346_v5on", "v7_ens") and GUITAR_MODEL_NAME == GUITAR_MODEL_NAME_V3 and v6_ok and v4_ok and v2_ok and v1_ok:
        return "guitar_v1+v2+v3+v4+v6"
    if WINNING_GUITAR_ENSEMBLE in ("v1234", "v12346", "v12346_v5on", "v7_ens") and GUITAR_MODEL_NAME == GUITAR_MODEL_NAME_V3 and v4_ok and v2_ok and v1_ok:
        return "guitar_v1+v2+v3+v4"
    if WINNING_GUITAR_ENSEMBLE == "v1_v4" and v4_ok and v1_ok:
        return "guitar_v1+v4"
    if GUITAR_MODEL_NAME == GUITAR_MODEL_NAME_V3 and v2_ok and v1_ok:
        return "guitar_v1+v2+v3"
    if GUITAR_MODEL_NAME == GUITAR_MODEL_NAME_V3 and v1_ok:
        return "guitar_v1+v3"
    if GUITAR_MODEL_NAME == GUITAR_MODEL_NAME_V2 and v1_ok:
        return "guitar_v1+v2"
    return GUITAR_MODEL_NAME


def _cleanup_old_jobs() -> None:
    cutoff = time.time() - 1800
    with _JOBS_LOCK:
        stale = [jid for jid, j in _JOBS.items() if j.get("created_at", 0) < cutoff]
        for jid in stale:
            _JOBS.pop(jid, None)


def _set_job(job_id: str, **patch) -> None:
    with _JOBS_LOCK:
        if job_id in _JOBS:
            _JOBS[job_id].update(patch)


KOFI_URL = os.environ.get("CHB_KOFI_URL", "https://ko-fi.com/acloshh")
PUBLIC_QUOTA_ENABLED = os.environ.get("CHB_PUBLIC_QUOTA", "0").strip().lower() in ("1", "true", "yes", "on")
DAILY_GLOBAL_LIMIT = max(1, int(os.environ.get("CHB_DAILY_GLOBAL_LIMIT", "35")))
DAILY_IP_LIMIT = max(1, int(os.environ.get("CHB_DAILY_IP_LIMIT", "2")))
QUOTA_STATE_FILE = os.environ.get("CHB_QUOTA_FILE", "").strip()
TRUST_CF_HEADER = os.environ.get("CHB_TRUST_CF", "0").strip().lower() in ("1", "true", "yes", "on")
PUBLIC_MAX_UPLOAD_BYTES = max(5, int(os.environ.get("CHB_PUBLIC_MAX_UPLOAD_MB", "40"))) * 1024 * 1024
PUBLIC_MAX_BUNDLE_BYTES = max(10, int(os.environ.get("CHB_PUBLIC_MAX_BUNDLE_MB", "80"))) * 1024 * 1024
PUBLIC_MAX_DURATION_SEC = max(60.0, float(os.environ.get("CHB_PUBLIC_MAX_DURATION_SEC", "540")))
PUBLIC_MAX_ACTIVE_JOBS = max(1, int(os.environ.get("CHB_PUBLIC_MAX_ACTIVE_JOBS", "3")))
ALLOWED_ORIGINS_LIST = [
    o.strip().rstrip("/")
    for o in os.environ.get("CHB_ALLOWED_ORIGINS", "").split(",")
    if o.strip()
]
ALLOWED_ORIGIN_REGEX = os.environ.get("CHB_ALLOWED_ORIGIN_REGEX", "").strip()
_ALLOWED_ORIGIN_RE = re.compile(ALLOWED_ORIGIN_REGEX) if ALLOWED_ORIGIN_REGEX else None


class _DailyQuotaGuard:
    """UTC daily quota guard with optional disk persistence (disabled locally; enabled on public cloud)."""

    def __init__(self, enabled: bool, global_limit: int, ip_limit: int, state_path: str = "") -> None:
        self.enabled = bool(enabled)
        self.global_limit = int(global_limit)
        self.ip_limit = int(ip_limit)
        self.state_path = Path(state_path) if state_path else None
        self.on_persist = None
        self._lock = threading.RLock()
        self._day = self._today_utc()
        self._global_used = 0
        self._ip_used: dict[str, int] = {}
        self._load_locked()

    @staticmethod
    def _today_utc() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def _load_locked(self) -> None:
        if not self.enabled or self.state_path is None or not self.state_path.is_file():
            return
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("day") == self._today_utc():
                self._day = str(data["day"])
                self._global_used = max(0, int(data.get("global_used", 0)))
                raw_ips = data.get("ip_used", {})
                if isinstance(raw_ips, dict):
                    self._ip_used = {str(k): max(0, int(v)) for k, v in raw_ips.items()}
        except Exception as exc:
            log.warning("Quota state load skipped (%s): %s", self.state_path, exc)

    def _save_locked(self) -> None:
        if not self.enabled or self.state_path is None:
            return
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_path.with_suffix(".tmp")
            payload = {"day": self._day, "global_used": self._global_used, "ip_used": self._ip_used}
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            os.replace(tmp, self.state_path)
            if callable(self.on_persist):
                self.on_persist()
        except Exception as exc:
            log.warning("Quota state save warning (%s): %s", self.state_path, exc)

    def _roll_day_locked(self) -> None:
        today = self._today_utc()
        if today != self._day:
            self._day = today
            self._global_used = 0
            self._ip_used.clear()
            self._save_locked()

    def snapshot(self, client_ip: str) -> dict:
        with self._lock:
            self._roll_day_locked()
            u_used = self._ip_used.get(client_ip, 0)
            return {
                "enabled": self.enabled,
                "limit_user": self.ip_limit,
                "used_user": u_used,
                "remaining_user": max(0, self.ip_limit - u_used) if self.enabled else -1,
                "limit_global": self.global_limit,
                "used_global": self._global_used,
                "remaining_global": max(0, self.global_limit - self._global_used) if self.enabled else -1,
                "day_utc": self._day,
                "kofi_url": KOFI_URL,
            }

    def acquire(self, client_ip: str) -> tuple[bool, str, dict]:
        if not self.enabled:
            return True, "", self.snapshot(client_ip)
        with self._lock:
            self._roll_day_locked()
            u_used = self._ip_used.get(client_ip, 0)
            if self._global_used >= self.global_limit:
                snap = {
                    "enabled": True,
                    "limit_user": self.ip_limit,
                    "used_user": u_used,
                    "remaining_user": max(0, self.ip_limit - u_used),
                    "limit_global": self.global_limit,
                    "used_global": self._global_used,
                    "remaining_global": 0,
                    "day_utc": self._day,
                    "kofi_url": KOFI_URL,
                }
                return (
                    False,
                    f"Se alcanzó el cupo gratuito comunitario de hoy ({self.global_limit}/{self.global_limit} canciones). "
                    f"Volvé mañana (00:00 UTC), usá el Motor Local sin límites en tu PC o apoyá en {KOFI_URL} para sumar más GPU.",
                    snap,
                )
            if u_used >= self.ip_limit:
                snap = {
                    "enabled": True,
                    "limit_user": self.ip_limit,
                    "used_user": u_used,
                    "remaining_user": 0,
                    "limit_global": self.global_limit,
                    "used_global": self._global_used,
                    "remaining_global": max(0, self.global_limit - self._global_used),
                    "day_utc": self._day,
                    "kofi_url": KOFI_URL,
                }
                return (
                    False,
                    f"Usaste tus {self.ip_limit}/{self.ip_limit} canciones gratuitas de hoy en la nube. "
                    f"Podés volver mañana, correr el Motor Local sin límites en tu PC (pestaña Tutorial) o apoyar en {KOFI_URL}.",
                    snap,
                )
            self._global_used += 1
            self._ip_used[client_ip] = u_used + 1
            self._save_locked()
            return True, "", self.snapshot(client_ip)

    def refund(self, client_ip: str) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._roll_day_locked()
            if self._global_used > 0:
                self._global_used -= 1
            if self._ip_used.get(client_ip, 0) > 0:
                self._ip_used[client_ip] -= 1
            self._save_locked()


_QUOTA = _DailyQuotaGuard(PUBLIC_QUOTA_ENABLED, DAILY_GLOBAL_LIMIT, DAILY_IP_LIMIT, state_path=QUOTA_STATE_FILE)


def _client_ip(request: Request | None) -> str:
    """Extract client IP resisting X-Forwarded-For / CF-Connecting-IP header spoofing."""
    if request is None:
        return "local"
    if TRUST_CF_HEADER:
        cf = (request.headers.get("cf-connecting-ip") or "").strip()
        if cf:
            return cf
    xff = (request.headers.get("x-forwarded-for") or "").strip()
    if xff:
        # Take the RIGHTMOST entry appended by the trusted edge proxy (e.g., Modal),
        # ignoring any fake leading IPs injected by the client.
        parts = [p.strip() for p in xff.split(",") if p.strip()]
        if parts:
            return parts[-1]
    return (request.client.host if request.client else "") or "unknown"


def _is_origin_allowed(origin: str) -> bool:
    clean = origin.strip().rstrip("/")
    if not clean:
        return True
    if not PUBLIC_QUOTA_ENABLED or (not ALLOWED_ORIGINS_LIST and _ALLOWED_ORIGIN_RE is None):
        return True
    if clean in ALLOWED_ORIGINS_LIST:
        return True
    if _ALLOWED_ORIGIN_RE is not None and _ALLOWED_ORIGIN_RE.match(clean):
        return True
    return False


def _enforce_public_guards(request: Request | None) -> None:
    """Enforce origin allowlist and max concurrent active jobs in public cloud mode."""
    if not PUBLIC_QUOTA_ENABLED:
        return
    if request is not None:
        origin = request.headers.get("origin") or ""
        if origin and not _is_origin_allowed(origin):
            raise HTTPException(
                status_code=403,
                detail="Origen no autorizado para usar el motor IA público de CH AI Studio.",
            )
    with _JOBS_LOCK:
        active = sum(1 for j in _JOBS.values() if j.get("status") in ("queued", "running"))
    if active >= PUBLIC_MAX_ACTIVE_JOBS:
        raise HTTPException(
            status_code=429,
            detail={
                "message": "El servidor gratuito está procesando otras canciones ahora mismo. Probá de nuevo en 1 minuto.",
                "code": "SERVER_BUSY",
            },
        )


async def _read_upload_capped(uf: UploadFile, max_bytes: int | None) -> bytes:
    """Read an UploadFile incrementally so oversized uploads are rejected without exhausting RAM."""
    if max_bytes is None:
        return await uf.read()
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await uf.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            mb = max_bytes // (1024 * 1024)
            raise HTTPException(
                status_code=413,
                detail=f"Archivo demasiado grande para el servidor gratuito (máximo {mb} MB). Para archivos más pesados usá el Motor Local.",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _probe_audio_duration_sec(path: Path) -> float | None:
    """Fast audio duration probe (soundfile first, ffprobe fallback) to reject hour-long mixes on public cloud."""
    try:
        import soundfile as sf

        info = sf.info(str(path))
        if info.samplerate > 0 and info.frames > 0:
            return float(info.frames) / float(info.samplerate)
    except Exception:
        pass
    try:
        import subprocess

        ffprobe = shutil.which("ffprobe")
        if ffprobe:
            out = subprocess.check_output(
                [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
                stderr=subprocess.DEVNULL,
                timeout=8,
                text=True,
            ).strip()
            val = float(out)
            if val > 0:
                return val
    except Exception:
        pass
    return None


app = FastAPI(title="CH AI Studio (by acloshh) — Pro Drums & Guitar IA V12")
_cors_origins = ALLOWED_ORIGINS_LIST if (PUBLIC_QUOTA_ENABLED and (ALLOWED_ORIGINS_LIST or ALLOWED_ORIGIN_REGEX)) else ["*"]
_cors_regex = ALLOWED_ORIGIN_REGEX if (PUBLIC_QUOTA_ENABLED and ALLOWED_ORIGIN_REGEX) else None
import inspect as _inspect
_cors_kwargs = dict(
    allow_origins=_cors_origins,
    allow_origin_regex=_cors_regex,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["X-CHB-Summary", "Content-Disposition"],
)
if not PUBLIC_QUOTA_ENABLED and "allow_private_network" in _inspect.signature(CORSMiddleware.__init__).parameters:
    _cors_kwargs["allow_private_network"] = True
app.add_middleware(CORSMiddleware, **_cors_kwargs)


@app.middleware("http")
async def _private_network_access_mw(request: Request, call_next):
    response = await call_next(request)
    if not PUBLIC_QUOTA_ENABLED:
        response.headers["Access-Control-Allow-Private-Network"] = "true"
    return response


@app.on_event("startup")
def _startup_load() -> None:
    # Preload ONNX + HTDemucs weights so the first request responds immediately
    try:
        _ensure_models()
        drm_desc = _active_drums_model_desc()
        gtr_desc = _active_guitar_model_desc() or "heuristic"
        bass_desc = "bass_v1_neural" if _MODELS["bass_v1_sess"] is not None else "bass_dsp"
        print(
            f"[AI] Ready (V11 EMHX)! Drums={drm_desc} (DrumSep={_MODELS['drumsep_ready']}, ConformerV11={_MODELS['drums_conformer_v11_ready']}, STRUM={_MODELS['strum_drums_ready']}, RefinerV10={_MODELS['drum_refiner_v10_sess'] is not None}, RefinerV11={_MODELS['drum_refiner_v11_sess'] is not None}) | "
            f"Guitar={gtr_desc} (FF2={_MODELS['fretformer_v2_ready']}, BP={_MODELS['pitch_transcriber']}) | Bass={bass_desc} | Beats={_MODELS['beat_tracker']} | "
            f"Separator={_MODELS['separator']} | providers={_MODELS['providers']}",
            flush=True,
        )
    except Exception as exc:
        print(f"[AI WARN] Could not preload models: {exc}", flush=True)


@app.get("/api/ai/status")
def ai_status(request: Request):
    v12_drums_ready = (CHECKPOINTS_DIR / "drums_conformer_v12_best.pt").is_file()
    ff2_guitar_ready = bool(_MODELS.get("fretformer_v2_ready") or _FF2_ON_DISK)
    conformer_guitar_ready = bool(
        _MODELS.get("guitar_conformer_v1") is not None
        or GUITAR_CONFORMER_V1_PT_PATH.is_file()
        or GUITAR_CONFORMER_V1_ONNX_PATH.is_file()
    )
    v12_guitar_ready = _MODELS.get("guitar_v12_model") is not None or GUITAR_V12_CKPT_PATH.is_file()
    ready = (v12_drums_ready or (ONNX_PATH.is_file() and META_PATH.is_file())) and (
        UVR_HTDEMUCS_REPO.is_dir() or _MODELS["demucs"] is not None or _MODELS["studio_mode_ready"]
    )
    guitar_ready = bool(ff2_guitar_ready or conformer_guitar_ready or v12_guitar_ready or (GUITAR_ONNX_PATH.is_file() and GUITAR_META_PATH.is_file()))
    guitar_model_desc = _active_guitar_model_desc()
    providers = _MODELS["providers"] or get_ort_providers()
    gpu_label = _MODELS.get("gpu_name") or get_torch_device()[1]
    if gpu_label == "CPU" and "DmlExecutionProvider" in providers:
        gpu_label = "AMD Radeon RX 6600 (DirectML)"
    active_version = "V12" if (v12_drums_ready or ff2_guitar_ready or conformer_guitar_ready or v12_guitar_ready) else "V11"
    try:
        from fretformer_v3 import get_fretformer_v3_status

        f3_status = get_fretformer_v3_status()
    except Exception:
        f3_status = {"available": False}
    return {
        "ready": ready,
        "version": active_version,
        "drums_version": "V12" if v12_drums_ready else "V11",
        "guitar_version": "Fretformer3" if f3_status.get("guitar") else ("Fretformer2" if ff2_guitar_ready else ("ConformerV1" if conformer_guitar_ready else ("V12" if v12_guitar_ready else "V10"))),
        "fretformer_v3": f3_status,
        "engines": ["fusion", "fretformer3", "ch_local"] if f3_status.get("available") else ["ch_local"],
        "mode": "cloud_quota" if _QUOTA.enabled else "local_unlimited",
        "quota": _QUOTA.snapshot(_client_ip(request)),
        "kofi_url": KOFI_URL,
        "author": "acloshh",
        "model": _active_drums_model_desc(),
        "guitar_ready": guitar_ready,
        "guitar_model": guitar_model_desc,
        "bass_model": "bass_v1_neural" if (_MODELS["bass_v1_sess"] is not None or BASS_V1_ONNX_PATH.is_file()) else "bass_dsp",
        "classes": DRUM_CLASSES,
        "providers": providers,
        "gpu": gpu_label,
        "complex_gpu": supports_complex_gpu(),
        "separator": _MODELS["separator"] or "BS-Roformer-SW 6s",
        "drumsep": bool(_MODELS["drumsep_ready"]),
        "drums_conformer_v11": bool(_MODELS["drums_conformer_v11_ready"]),
        "strum_drums": bool(_MODELS["strum_drums_ready"]),
        "drum_refiner_v10": bool(_MODELS["drum_refiner_v10_sess"] is not None or DRUM_REFINER_V10_ONNX_PATH.is_file()),
        "drum_refiner_v11": bool(_MODELS["drum_refiner_v11_sess"] is not None or DRUM_REFINER_V11_ONNX_PATH.is_file()),
        "tom_cqt": bool(_MODELS["tom_cqt_sess"] is not None or TOM_CQT_ONNX_PATH.is_file()),
        "fretformer_v2": bool(_MODELS["fretformer_v2_ready"]),
        "emhx": True,
        "mel_guitar": bool(_MODELS["mel_guitar_ready"]),
        "yourmt3": bool(_MODELS["yourmt3_ready"]),
        "vocal_cleaner": bool(_MODELS["vocal_cleaner_ready"]),
        "studio_mode_ready": bool(_MODELS["studio_mode_ready"]),
        "bass_ready": True,
        "beat_tracker": _MODELS["beat_tracker"],
        "dynamic_tempo": True,
        "meter_detection": True,
        "pitch_transcriber": _MODELS["pitch_transcriber"],
        "structure": True,
    }


@app.post("/api/ai/create")
async def api_create(
    request: Request,
    file: UploadFile = File(...),
    name: str = Form("Mi canción"),
    artist: str = Form("Desconocido"),
    sensitivity: int = Form(2),
    drums: bool = Form(True),
    guitar: bool = Form(True),
    bass: bool = Form(True),
    include_stems: bool = Form(True),
    studio_mode: bool = Form(False),
    fast_mode: bool = Form(False),
    ai_engine: str = Form("fusion"),
    bpm: str = Form(""),
):
    _cleanup_old_jobs()
    _enforce_public_guards(request)
    ip = _client_ip(request)
    ok_q, q_msg, q_snap = _QUOTA.acquire(ip)
    if not ok_q:
        raise HTTPException(status_code=429, detail={"message": q_msg, "code": "QUOTA_EXCEEDED", "quota": q_snap})
    bpm_override = None
    if bpm and bpm.strip():
        try:
            val = float(bpm.strip())
            if 40.0 <= val <= 300.0:
                bpm_override = val
        except ValueError:
            pass
    try:
        orig_bytes = await _read_upload_capped(file, PUBLIC_MAX_UPLOAD_BYTES if PUBLIC_QUOTA_ENABLED else None)
    except HTTPException:
        _QUOTA.refund(ip)
        raise
    if len(orig_bytes) < 1024:
        _QUOTA.refund(ip)
        raise HTTPException(status_code=400, detail="Archivo de audio vacío o inválido.")

    orig_name = file.filename or "audio.mp3"
    suffix = Path(orig_name).suffix or ".mp3"
    fd, tmp_name = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    tmp_path = Path(tmp_name)
    tmp_path.write_bytes(orig_bytes)
    if PUBLIC_QUOTA_ENABLED:
        dur = _probe_audio_duration_sec(tmp_path)
        if dur is not None and dur > PUBLIC_MAX_DURATION_SEC:
            tmp_path.unlink(missing_ok=True)
            _QUOTA.refund(ip)
            max_min = int(round(PUBLIC_MAX_DURATION_SEC / 60.0))
            raise HTTPException(
                status_code=400,
                detail=f"El audio dura {dur/60.0:.1f} min (máximo {max_min} min en el servidor gratuito). Para temas más largos usá el Motor Local.",
            )

    job_id = uuid.uuid4().hex[:12]
    with _JOBS_LOCK:
        _JOBS[job_id] = {
            "kind": "create",
            "status": "queued",
            "stage": "queued",
            "pct": 2,
            "message": "En cola de procesamiento IA...",
            "created_at": time.time(),
            "summary": None,
            "result": None,
            "error": None,
        }

    def worker():
        try:
            with _LOCK:
                sess, meta, demucs_model = (
                    (_MODELS["sess"], _MODELS["meta"], _MODELS["demucs"])
                    if _MODELS["sess"] is not None
                    else (None, None, None)
                )
            if sess is None:
                sess, meta, demucs_model = _ensure_models()

            with _LOCK:
                sng_bytes, summary = process_audio_to_sng(
                    audio_path=tmp_path,
                    orig_filename=orig_name,
                    orig_bytes=orig_bytes,
                    demucs_model=demucs_model,
                    onnx_sess=sess,
                    meta=meta,
                    name=name.strip() or "Mi canción",
                    artist=artist.strip() or "Desconocido",
                    sensitivity=sensitivity,
                    want_drums=drums,
                    want_guitar=guitar,
                    want_bass=bass,
                    include_stems=include_stems,
                    studio_mode=studio_mode,
                    fast_mode=fast_mode,
                    ai_engine=ai_engine,
                    demucs_device=_MODELS.get("torch_device") or get_torch_device_str(),
                    bpm_override=bpm_override,
                    guitar_sess=_MODELS["guitar_sess"],
                    guitar_meta=_MODELS["guitar_meta"],
                    guitar_v1_sess=_MODELS["guitar_v1_sess"],
                    guitar_v1_meta=_MODELS["guitar_v1_meta"],
                    guitar_v2_sess=_MODELS["guitar_v2_sess"],
                    drums_v4_sess=_MODELS["drums_v4_sess"],
                    drums_v4_meta=_MODELS["drums_v4_meta"],
                    drums_v5_sess=_MODELS["drums_v5_sess"],
                    drums_v5_meta=_MODELS["drums_v5_meta"],
                    drums_v7_sess=_MODELS["drums_v7_sess"],
                    drums_v7_meta=_MODELS["drums_v7_meta"],
                    drums_v8_sess=_MODELS["drums_v8_sess"],
                    drums_v8_meta=_MODELS["drums_v8_meta"],
                    tom_cqt_sess=_MODELS["tom_cqt_sess"],
                    drum_refiner_v10_sess=_MODELS["drum_refiner_v10_sess"],
                    drum_refiner_v11_sess=_MODELS["drum_refiner_v11_sess"],
                    drums_mode=WINNING_DRUMS_MODE,
                    guitar_v4_sess=_MODELS["guitar_v4_sess"],
                    guitar_v4_meta=_MODELS["guitar_v4_meta"],
                    guitar_v6_sess=_MODELS["guitar_v6_sess"],
                    guitar_v6_meta=_MODELS["guitar_v6_meta"],
                    guitar_v7_sess=_MODELS["guitar_v7_sess"],
                    guitar_v7_meta=_MODELS["guitar_v7_meta"],
                    guitar_v5_enc_sess=_MODELS["guitar_v5_enc_sess"],
                    guitar_v5_dec_sess=_MODELS["guitar_v5_dec_sess"],
                    guitar_ensemble_mode=WINNING_GUITAR_ENSEMBLE,
                    guitar_v12_model=_MODELS.get("guitar_v12_model"),
                    guitar_conformer_v1=_MODELS.get("guitar_conformer_v1"),
                    fretformer_v2=_MODELS["fretformer_v2"],
                    bass_v1_sess=_MODELS["bass_v1_sess"],
                    on_progress=lambda stage, pct, msg: _set_job(
                        job_id, status="running", stage=stage, pct=pct, message=msg
                    ),
                )
            _set_job(
                job_id,
                status="done",
                stage="done",
                pct=100,
                message="¡Chart IA listo!",
                summary=summary,
                result=sng_bytes,
            )
        except Exception as exc:
            _QUOTA.refund(ip)
            _set_job(job_id, status="error", stage="error", message=str(exc), error=str(exc))
        finally:
            tmp_path.unlink(missing_ok=True)

    threading.Thread(target=worker, daemon=True).start()
    return {"job_id": job_id}


@app.post("/api/ai/drums")
async def api_drums(
    request: Request,
    file: UploadFile = File(...),
    sensitivity: int = Form(2),
):
    _cleanup_old_jobs()
    _enforce_public_guards(request)
    ip = _client_ip(request)
    ok_q, q_msg, q_snap = _QUOTA.acquire(ip)
    if not ok_q:
        raise HTTPException(status_code=429, detail={"message": q_msg, "code": "QUOTA_EXCEEDED", "quota": q_snap})
    try:
        sng_bytes = await _read_upload_capped(file, PUBLIC_MAX_BUNDLE_BYTES if PUBLIC_QUOTA_ENABLED else None)
    except HTTPException:
        _QUOTA.refund(ip)
        raise
    try:
        sng = read_sng(sng_bytes)
    except Exception as exc:
        _QUOTA.refund(ip)
        raise HTTPException(status_code=400, detail=f"No se pudo leer el archivo .sng: {exc}")

    audio_files = [
        f
        for f in sng["files"]
        if re.search(r"\.(ogg|opus|mp3|wav)$", f["name"], re.IGNORECASE)
        and not re.match(r"^(preview|crowd)\.", f["name"], re.IGNORECASE)
    ]
    if not audio_files:
        _QUOTA.refund(ip)
        raise HTTPException(status_code=400, detail="Esta canción no trae archivos de audio decodificables.")

    job_id = uuid.uuid4().hex[:12]
    with _JOBS_LOCK:
        _JOBS[job_id] = {
            "kind": "drums",
            "status": "queued",
            "stage": "queued",
            "pct": 5,
            "message": "Preparando detección de batería IA...",
            "created_at": time.time(),
            "summary": None,
            "result": None,
            "error": None,
        }

    def worker():
        try:
            sess, meta, demucs_model = _ensure_models()
            drum_stems = [f for f in audio_files if re.match(r"^drums", f["name"], re.IGNORECASE)]
            target_files = drum_stems if drum_stems else audio_files
            from_stems = len(drum_stems) > 0

            _set_job(
                job_id,
                status="running",
                stage="decoding",
                pct=15,
                message="Decodificando pistas de batería..." if from_stems else "Decodificando mezcla de audio...",
            )

            mix_stereo = None
            for f in target_files:
                ext = Path(f["name"]).suffix or ".ogg"
                st = decode_audio_bytes_ffmpeg(f["data"], ext=ext, target_sr=SAMPLE_RATE)
                if mix_stereo is None:
                    mix_stereo = st.copy()
                elif st.shape[1] > mix_stereo.shape[1]:
                    grown = st.copy()
                    grown[:, : mix_stereo.shape[1]] += mix_stereo
                    mix_stereo = grown
                else:
                    mix_stereo[:, : st.shape[1]] += st

            if PUBLIC_QUOTA_ENABLED and mix_stereo is not None:
                dur = float(mix_stereo.shape[1]) / float(SAMPLE_RATE)
                if dur > PUBLIC_MAX_DURATION_SEC:
                    max_min = int(round(PUBLIC_MAX_DURATION_SEC / 60.0))
                    raise ValueError(
                        f"El audio dura {dur/60.0:.1f} min (máximo {max_min} min en el servidor gratuito). Para temas más largos usá el Motor Local."
                    )

            if from_stems:
                drums_stereo = mix_stereo
            else:
                drums_stereo = None
                if supports_complex_gpu() and _MODELS.get("studio_mode_ready"):
                    _set_job(job_id, stage="separating", pct=30, message="Separando batería con BS-Roformer-SW (GPU)...")
                    try:
                        from pro_separator import separate_roformer_6s, unload_separator_models

                        with _LOCK:
                            stems = separate_roformer_6s(mix_stereo, sr=SAMPLE_RATE, single_stem="drums")
                            unload_separator_models("roformer")
                        if stems and "drums" in stems:
                            drums_stereo = stems["drums"]
                    except Exception as exc:
                        log.warning("BS-Roformer-SW drums separation fallback in api_drums: %s", exc)
                if drums_stereo is None:
                    _set_job(job_id, stage="separating", pct=30, message="Separando batería con UVR HTDemucs...")
                    with _LOCK:
                        if demucs_model is None:
                            from demucs.pretrained import get_model

                            demucs_model = get_model("htdemucs_6s")
                            demucs_model.eval()
                            _MODELS["demucs"] = demucs_model
                        stems = separate_with_htdemucs(
                            mix_stereo,
                            demucs_model,
                            device=_MODELS.get("torch_device") or get_torch_device_str(),
                        )
                    drums_stereo = stems["drums"]

            _set_job(job_id, stage="inferring", pct=75, message="Transcribiendo Pro Drums V11 (ConformerV11+V8+STRUM+TomCQT+RefinerV10/V11 + DrumSep) en GPU...")
            drum_extras: dict = {}
            probs, active_thresholds, _, active_d_mode = infer_pro_drums_probs(
                drums_stereo,
                sess,
                meta,
                drums_v4_sess=_MODELS["drums_v4_sess"],
                drums_v4_meta=_MODELS["drums_v4_meta"],
                drums_v5_sess=_MODELS["drums_v5_sess"],
                drums_v5_meta=_MODELS["drums_v5_meta"],
                drums_v7_sess=_MODELS["drums_v7_sess"],
                drums_v7_meta=_MODELS["drums_v7_meta"],
                drums_v8_sess=_MODELS["drums_v8_sess"],
                drums_v8_meta=_MODELS["drums_v8_meta"],
                tom_cqt_sess=_MODELS["tom_cqt_sess"],
                drum_refiner_v10_sess=_MODELS["drum_refiner_v10_sess"],
                drum_refiner_v11_sess=_MODELS["drum_refiner_v11_sess"],
                use_drumsep=bool(_MODELS["drumsep_ready"]),
                use_strum_drums=bool(_MODELS["strum_drums_ready"]),
                use_conformer_v11=bool(_MODELS["drums_conformer_v11_ready"]),
                strum_device=_MODELS.get("torch_device") or get_torch_device_str(),
                drums_mode=WINNING_DRUMS_MODE,
                extras_out=drum_extras,
            )
            if active_d_mode in ("v7_ens", "v8_ens", "v10_ens", "v11_ens", "v12_clean"):
                hits = probs_to_hits(
                    probs,
                    active_thresholds,
                    sensitivity=sensitivity,
                    drumsep_envs=drum_extras.get("ds_envs"),
                    **get_drum_decoder_cfg(active_d_mode),
                )
            else:
                hits = probs_to_hits(probs, active_thresholds, sensitivity=sensitivity)
            if not hits:
                raise RuntimeError("No se detectaron golpes de batería en este audio.")

            payload = {
                "fromStems": from_stems,
                "hits": [{"t": round(h["t"], 4), "lane": h["lane"], "cymbal": h["cymbal"]} for h in hits],
                "count": len(hits),
            }
            _set_job(
                job_id,
                status="done",
                stage="done",
                pct=100,
                message=f"Detectados {len(hits)} golpes Pro Drums",
                summary={"count": len(hits), "fromStems": from_stems},
                result=payload,
            )
        except Exception as exc:
            _QUOTA.refund(ip)
            _set_job(job_id, status="error", stage="error", message=str(exc), error=str(exc))

    threading.Thread(target=worker, daemon=True).start()
    return {"job_id": job_id}


@app.post("/api/ai/inject-drums")
async def api_inject_drums(
    request: Request,
    files: list[UploadFile] = File(...),
    sensitivity: int = Form(2),
    include_emhx: bool = Form(True),
    guitar_emhx: bool = Form(True),
    add_bass: bool = Form(True),
    save_drums_stem: bool = Form(False),
    output_mode: str = Form("zip_full"),
    folder_label: str = Form(""),
    ai_engine: str = Form("fusion"),
):
    """Inject Pro Drums V11/V12 into an uploaded community Clone Hero song folder (song.ogg + song.ini + notes.chart/mid)."""
    _cleanup_old_jobs()
    _enforce_public_guards(request)
    if not files:
        raise HTTPException(status_code=400, detail="Subí los archivos de la carpeta de la canción (audio + song.ini + notes.chart/notes.mid).")
    if output_mode not in ("zip_full", "zip_patch", "sng"):
        raise HTTPException(status_code=400, detail=f"Modo de salida inválido: {output_mode}")
    ip = _client_ip(request)
    ok_q, q_msg, q_snap = _QUOTA.acquire(ip)
    if not ok_q:
        raise HTTPException(status_code=429, detail={"message": q_msg, "code": "QUOTA_EXCEEDED", "quota": q_snap})

    tmp_dir = Path(tempfile.mkdtemp(prefix="chb_community_drums_"))
    saved_count = 0
    total_bundle_bytes = 0
    max_bundle = PUBLIC_MAX_BUNDLE_BYTES if PUBLIC_QUOTA_ENABLED else None
    try:
        for uf in files:
            raw_name = (uf.filename or "").replace("\\", "/")
            fname = Path(raw_name).name
            if not fname or fname in (".", "..") or fname.startswith("."):
                continue
            rem = (max_bundle - total_bundle_bytes) if max_bundle is not None else None
            data = await _read_upload_capped(uf, rem)
            total_bundle_bytes += len(data)
            dst_f = tmp_dir / fname
            dst_f.write_bytes(data)
            saved_count += 1
            if PUBLIC_QUOTA_ENABLED and re.search(r"\.(ogg|opus|mp3|wav|flac|m4a)$", fname, re.IGNORECASE):
                dur = _probe_audio_duration_sec(dst_f)
                if dur is not None and dur > PUBLIC_MAX_DURATION_SEC:
                    max_min = int(round(PUBLIC_MAX_DURATION_SEC / 60.0))
                    raise HTTPException(
                        status_code=400,
                        detail=f"El audio '{fname}' dura {dur/60.0:.1f} min (máximo {max_min} min en el servidor gratuito). Para temas más largos usá el Motor Local.",
                    )
    except HTTPException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        _QUOTA.refund(ip)
        raise
    except Exception as exc:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        _QUOTA.refund(ip)
        raise HTTPException(status_code=400, detail=f"Error leyendo archivos subidos: {exc}")

    if saved_count == 0:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        _QUOTA.refund(ip)
        raise HTTPException(status_code=400, detail="No se recibieron archivos válidos.")

    job_id = uuid.uuid4().hex[:12]
    with _JOBS_LOCK:
        _JOBS[job_id] = {
            "kind": "inject_drums",
            "status": "queued",
            "stage": "queued",
            "pct": 5,
            "message": "Preparando inyección de Pro Drums IA...",
            "created_at": time.time(),
            "summary": None,
            "result": None,
            "media_type": "application/zip",
            "filename": "song_pro_drums.zip",
            "error": None,
        }

    def worker():
        try:
            sess, meta, demucs_model = _ensure_models()
            from community_drums_injector import inject_pro_drums_into_song_dir

            def _separate_stems(mix_stereo: np.ndarray) -> dict[str, np.ndarray]:
                nonlocal demucs_model
                stems_res: dict[str, np.ndarray] | None = None
                if _MODELS.get("studio_mode_ready") and supports_complex_gpu():
                    try:
                        from pro_separator import separate_roformer_6s, unload_separator_models

                        with _LOCK:
                            stems = separate_roformer_6s(
                                mix_stereo,
                                sr=SAMPLE_RATE,
                                single_stem=None if add_bass else "drums",
                            )
                            unload_separator_models("roformer")
                        if stems and "drums" in stems:
                            stems_res = stems
                    except Exception as exc:
                        log.warning("BS-Roformer-SW fallback in inject-drums: %s", exc)
                if stems_res is None:
                    with _LOCK:
                        if demucs_model is None:
                            from demucs.pretrained import get_model

                            demucs_model = get_model("htdemucs_6s")
                            demucs_model.eval()
                            _MODELS["demucs"] = demucs_model
                        stems_res = separate_with_htdemucs(
                            mix_stereo,
                            demucs_model,
                            device=_MODELS.get("torch_device") or get_torch_device_str(),
                        )
                return stems_res

            def _separate_drums(mix_stereo: np.ndarray) -> np.ndarray:
                return _separate_stems(mix_stereo)["drums"]

            models_ctx = {
                "sess": sess,
                "meta": meta,
                "drums_v4_sess": _MODELS["drums_v4_sess"],
                "drums_v4_meta": _MODELS["drums_v4_meta"],
                "drums_v5_sess": _MODELS["drums_v5_sess"],
                "drums_v5_meta": _MODELS["drums_v5_meta"],
                "drums_v7_sess": _MODELS["drums_v7_sess"],
                "drums_v7_meta": _MODELS["drums_v7_meta"],
                "drums_v8_sess": _MODELS["drums_v8_sess"],
                "drums_v8_meta": _MODELS["drums_v8_meta"],
                "tom_cqt_sess": _MODELS["tom_cqt_sess"],
                "drum_refiner_v10_sess": _MODELS["drum_refiner_v10_sess"],
                "drum_refiner_v11_sess": _MODELS["drum_refiner_v11_sess"],
                "bass_v1_sess": _MODELS["bass_v1_sess"],
                "drumsep_ready": bool(_MODELS["drumsep_ready"]),
                "strum_drums_ready": bool(_MODELS["strum_drums_ready"]),
                "drums_conformer_v11_ready": bool(_MODELS["drums_conformer_v11_ready"]),
                "torch_device": _MODELS.get("torch_device") or get_torch_device_str(),
                "drums_mode": WINNING_DRUMS_MODE,
            }

            out_bytes, out_filename, media_type, summary = inject_pro_drums_into_song_dir(
                tmp_dir,
                models_ctx=models_ctx,
                separate_drums_fn=_separate_drums,
                separate_stems_fn=_separate_stems,
                sensitivity=sensitivity,
                include_emhx=include_emhx,
                guitar_emhx=guitar_emhx,
                add_bass=add_bass,
                save_drums_stem=save_drums_stem,
                output_mode=output_mode,
                folder_label=folder_label or None,
                ai_engine=ai_engine,
                on_progress=lambda st, pc, msg: _set_job(job_id, status="running", stage=st, pct=pc, message=msg),
            )
            _set_job(
                job_id,
                status="done",
                stage="done",
                pct=100,
                message=f"¡Pro Drums listos! ({summary['drumHits']} golpes Experto)",
                summary=summary,
                result=out_bytes,
                media_type=media_type,
                filename=out_filename,
            )
        except Exception as exc:
            _QUOTA.refund(ip)
            log.exception("inject-drums failed: %s", exc)
            _set_job(job_id, status="error", stage="error", message=str(exc), error=str(exc))
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    threading.Thread(target=worker, daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/ai/jobs/{job_id}")
def api_job_status(job_id: str):
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Trabajo no encontrado.")
        return {
            "job_id": job_id,
            "kind": job["kind"],
            "status": job["status"],
            "stage": job["stage"],
            "pct": job["pct"],
            "message": job["message"],
            "summary": job["summary"],
            "error": job["error"],
        }


@app.get("/api/ai/jobs/{job_id}/result")
def api_job_result(job_id: str):
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Trabajo no encontrado.")
        if job["status"] != "done":
            raise HTTPException(status_code=409, detail="El trabajo aún no finalizó.")
        kind = job["kind"]
        result = job["result"]
        summary = job["summary"]
        media_type = job.get("media_type", "application/octet-stream")
        filename = job.get("filename")

    if kind == "create":
        headers = {"X-CHB-Summary": json.dumps(summary or {})}
        return Response(content=result, media_type="application/octet-stream", headers=headers)
    if kind == "inject_drums":
        headers = {"X-CHB-Summary": json.dumps(summary or {})}
        if filename:
            safe_ascii = re.sub(r'[^A-Za-z0-9._() -]+', "_", filename)
            headers["Content-Disposition"] = f'attachment; filename="{safe_ascii}"'
        return Response(content=result, media_type=media_type, headers=headers)
    return JSONResponse(content=result)


# Serve static web app on root after /api/* routes
app.mount("/", StaticFiles(directory=str(REPO_ROOT), html=True), name="static")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080, log_level="info")
