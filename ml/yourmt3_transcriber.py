"""Polyphonic guitar MIDI transcriber powered by YourMT3+ (YPTF.MoE+Multi) on ROCm/CUDA GPU."""
from __future__ import annotations

from collections import Counter
import gc
import logging
import os
from pathlib import Path
import sys
import threading
from typing import Optional

import numpy as np
import torch
import torchaudio

from config import FPS, ML_ROOT, SAMPLE_RATE
from device_utils import get_torch_device_str

log = logging.getLogger("yourmt3_transcriber")

YOURMT3_ROOT = ML_ROOT / "models" / "yourmt3"
YOURMT3_SRC = YOURMT3_ROOT / "amt" / "src"
YOURMT3_CKPT_SPEC = "mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b36_nops@last.ckpt"
YOURMT3_CKPT_PATH = (
    YOURMT3_ROOT
    / "amt"
    / "logs"
    / "2024"
    / "mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b36_nops"
    / "checkpoints"
    / "last.ckpt"
)

# General MIDI guitar programs (24..31: Nylon, Steel, Jazz, Clean, Muted, Overdriven, Distortion, Harmonics)
GUITAR_PROGRAMS = set(range(24, 32))
BASS_PROGRAMS = set(range(32, 40))

from contextlib import contextmanager

_YMT3_LOCK = threading.Lock()
_YMT3_MODEL = None
_YMT3_DEVICE = None
_YMT3_FUNCS: dict[str, object] = {}
_YMT3_MOD_CACHE: dict[str, object] = {}
_COLLIDING_ROOTS = ("model", "config", "utils", "extras", "train")


def is_yourmt3_available() -> bool:
    return YOURMT3_CKPT_PATH.is_file() and (YOURMT3_ROOT / "model_helper.py").is_file()


@contextmanager
def _yourmt3_import_scope():
    """Temporarily isolate YourMT3's top-level packages (model/, config/, utils/) from ml/model.py & ml/config.py."""
    saved_path = list(sys.path)
    saved_mods: dict[str, object] = {}
    if "wandb" not in sys.modules:
        import types
        sys.modules["wandb"] = types.SimpleNamespace(
            init=lambda *a, **k: None,
            log=lambda *a, **k: None,
            Image=lambda *a, **k: None,
            Audio=lambda *a, **k: None,
            Table=lambda *a, **k: None,
            run=None,
        )
    for k in list(sys.modules.keys()):
        if any(k == r or k.startswith(r + ".") for r in _COLLIDING_ROOTS):
            saved_mods[k] = sys.modules.pop(k)
    for k, v in _YMT3_MOD_CACHE.items():
        sys.modules[k] = v
    # Put YourMT3 dirs first and remove ml/ (whether relative or absolute) so model/config resolve to YourMT3
    ml_res = ML_ROOT.resolve()
    ym_src_res = YOURMT3_SRC.resolve()
    ym_root_res = YOURMT3_ROOT.resolve()
    kept = []
    for p in saved_path:
        try:
            rp = Path(p or ".").resolve()
            if rp in (ml_res, ym_src_res, ym_root_res):
                continue
        except Exception:
            pass
        kept.append(p)
    sys.path[:] = [str(YOURMT3_SRC), str(YOURMT3_ROOT)] + kept
    prev_cwd = os.getcwd()
    os.chdir(str(YOURMT3_ROOT))
    try:
        yield
    finally:
        os.chdir(prev_cwd)
        for k in list(sys.modules.keys()):
            if any(k == r or k.startswith(r + ".") for r in _COLLIDING_ROOTS):
                _YMT3_MOD_CACHE[k] = sys.modules.pop(k)
        sys.modules.update(saved_mods)
        sys.path[:] = saved_path


def preload_yourmt3(device: Optional[str] = None, precision: str = "16") -> bool:
    """Load YPTF.MoE+Multi (noPS) checkpoint onto GPU (or CPU fallback)."""
    global _YMT3_MODEL, _YMT3_DEVICE
    if not is_yourmt3_available():
        return False
    dev = device or get_torch_device_str()
    with _YMT3_LOCK:
        if _YMT3_MODEL is not None:
            if _YMT3_DEVICE != dev:
                _YMT3_MODEL.to(dev)
                _YMT3_DEVICE = dev
            return True
        try:
            with _yourmt3_import_scope():
                from model_helper import load_model_checkpoint
                from utils.audio import slice_padded_array
                from utils.event2note import merge_zipped_note_events_and_ties_to_notes
                from utils.note2event import mix_notes

                _YMT3_FUNCS["slice_padded_array"] = slice_padded_array
                _YMT3_FUNCS["merge_zipped"] = merge_zipped_note_events_and_ties_to_notes
                _YMT3_FUNCS["mix_notes"] = mix_notes

                args = [
                    YOURMT3_CKPT_SPEC,
                    "-p", "2024",
                    "-tk", "mc13_full_plus_256",
                    "-dec", "multi-t5",
                    "-nl", "26",
                    "-enc", "perceiver-tf",
                    "-sqr", "1",
                    "-ff", "moe",
                    "-wf", "4",
                    "-nmoe", "8",
                    "-kmoe", "2",
                    "-act", "silu",
                    "-epe", "rope",
                    "-rp", "1",
                    "-ac", "spec",
                    "-hop", "300",
                    "-atc", "1",
                    "-pr", precision if dev == "cuda" else "32",
                ]
                model = load_model_checkpoint(args=args, device="cpu")
                model.to(dev)
                model.eval()
                _YMT3_MODEL = model
                _YMT3_DEVICE = dev
            return True
        except Exception as exc:
            log.warning("Could not load YourMT3+ on %s: %s", dev, exc)
            import traceback
            traceback.print_exc()
            return False


def unload_yourmt3() -> None:
    """Unload YourMT3+ model and free GPU VRAM cleanly."""
    global _YMT3_MODEL, _YMT3_DEVICE
    with _YMT3_LOCK:
        if _YMT3_MODEL is not None:
            try:
                _YMT3_MODEL.to("cpu")
            except Exception:
                pass
            _YMT3_MODEL = None
            _YMT3_DEVICE = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def transcribe_guitar_yourmt3(
    lead_mono: np.ndarray,
    sr: int = SAMPLE_RATE,
    device: Optional[str] = None,
    bsz: int = 8,
    min_midi: int = 38,
    max_midi: int = 88,
    isolated_guitar_stem: bool = True,
) -> list[dict]:
    """Run YourMT3+ YPTF.MoE+Multi on mono guitar audio -> Basic-Pitch-compatible note dicts."""
    arr = np.asarray(lead_mono, dtype=np.float32)
    if len(arr) < sr // 4:
        return []
    pk = float(np.max(np.abs(arr)))
    if pk > 1e-6:
        arr = arr * (0.95 / pk)

    dev = device or get_torch_device_str()
    if not preload_yourmt3(device=dev):
        return []

    slice_padded_array = _YMT3_FUNCS["slice_padded_array"]
    merge_zipped_note_events_and_ties_to_notes = _YMT3_FUNCS["merge_zipped"]
    mix_notes = _YMT3_FUNCS["mix_notes"]

    with _YMT3_LOCK:
        model = _YMT3_MODEL
        if model is None:
            return []
        target_sr = int(model.audio_cfg["sample_rate"])
        input_frames = int(model.audio_cfg["input_frames"])

        wav = torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0)  # (1, N)
        if sr != target_sr:
            wav = torchaudio.functional.resample(wav, int(sr), target_sr)
        audio_np = wav.numpy()
        segs = slice_padded_array(audio_np, input_frames, input_frames)  # (n_seg, input_frames)
        seg_t = torch.from_numpy(np.ascontiguousarray(segs, dtype=np.float32)).to(_YMT3_DEVICE).unsqueeze(1)

        with torch.no_grad():
            if _YMT3_DEVICE == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    pred_token_arr, _ = model.inference_file(bsz=bsz, audio_segments=seg_t)
            else:
                pred_token_arr, _ = model.inference_file(bsz=bsz, audio_segments=seg_t)

        num_channels = model.task_manager.num_decoding_channels
        n_items = seg_t.shape[0]
        start_secs_file = [input_frames * i / float(target_sr) for i in range(n_items)]
        pred_notes_in_file = []
        for ch in range(num_channels):
            pred_token_arr_ch = [a[:, ch, :] for a in pred_token_arr]
            zipped_ne, _, _ = model.task_manager.detokenize_list_batches(
                pred_token_arr_ch, start_secs_file, return_events=True
            )
            pred_notes_ch, _ = merge_zipped_note_events_and_ties_to_notes(zipped_ne)
            pred_notes_in_file.append(pred_notes_ch)
        raw_notes = mix_notes(pred_notes_in_file)

    # Filter & weight notes: guitar programs get highest weight; on isolated stems also keep pitched non-drum/non-bass
    guitar_only = []
    pitched_non_bass = []
    for n in raw_notes:
        if getattr(n, "is_drum", False):
            continue
        p = int(n.pitch)
        if not (int(min_midi) <= p <= int(max_midi)):
            continue
        st = float(n.onset)
        en = float(max(n.onset + 0.03, n.offset))
        prog = int(getattr(n, "program", 25))
        vel = float(getattr(n, "velocity", 1))
        base_amp = (vel / 127.0) if vel > 1.5 else (0.85 if vel > 0 else 0.5)
        rec = {
            "start": round(st, 5),
            "end": round(en, 5),
            "pitch": p,
            "amp": round(float(base_amp * (1.0 if prog in GUITAR_PROGRAMS else 0.78)), 4),
            "program": prog,
        }
        if prog in GUITAR_PROGRAMS:
            guitar_only.append(rec)
        if prog not in BASS_PROGRAMS:
            pitched_non_bass.append(rec)

    # On an already-isolated guitar stem, YourMT3+ sometimes labels clean guitar/synths as piano/strings;
    # keep all non-bass pitched notes if isolated_guitar_stem=True, else prefer guitar programs if rich enough.
    chosen = pitched_non_bass if isolated_guitar_stem else (guitar_only if len(guitar_only) >= 20 else pitched_non_bass)
    chosen.sort(key=lambda x: (x["start"], x["pitch"]))
    return chosen


def notes_to_pianoroll_128(
    notes: list[dict],
    target_frames: int,
    fps: float = FPS,
) -> np.ndarray:
    """Project MIDI note list into CQ-aligned (2, target_frames, 128) [note_active, onset_gauss] float32."""
    out = np.zeros((2, int(target_frames), 128), dtype=np.float32)
    if not notes or target_frames <= 0:
        return out

    note_88 = np.zeros((target_frames, 88), dtype=np.float32)
    onset_88 = np.zeros((target_frames, 88), dtype=np.float32)

    for n in notes:
        p = int(n["pitch"])
        m_idx = p - 21
        if not (0 <= m_idx < 88):
            continue
        amp = float(np.clip(n.get("amp", 0.85), 0.15, 1.0))
        f0 = int(round(float(n["start"]) * fps))
        f1 = int(round(float(n["end"]) * fps))
        if f1 <= f0:
            f1 = f0 + 2
        if f0 >= target_frames or f1 <= 0:
            continue
        c0 = max(0, f0)
        c1 = min(target_frames, f1)
        note_88[c0:c1, m_idx] = np.maximum(note_88[c0:c1, m_idx], amp)
        # Gaussian onset pulse (sigma ~ 1.0 frame = 10ms)
        for df in range(-2, 3):
            fi = f0 + df
            if 0 <= fi < target_frames:
                g = float(np.exp(-0.5 * (df / 0.9) ** 2)) * amp
                if g > onset_88[fi, m_idx]:
                    onset_88[fi, m_idx] = g

    # Exact same (88, 128) CQ projection matrix as extract_basic_pitch_pianoroll_128
    proj = np.zeros((88, 128), dtype=np.float32)
    for m_idx in range(88):
        midi = 21 + m_idx
        if 40 <= midi <= 99:
            b0 = 2 * (midi - 40)
            proj[m_idx, b0] = 1.0
            proj[m_idx, b0 + 1] = 0.85
            if b0 > 0:
                proj[m_idx, b0 - 1] = 0.25
        elif midi < 40:
            proj[m_idx, 0] += 0.35
            b_oct = 2 * ((midi + 12) - 40)
            if 0 <= b_oct < 119:
                proj[m_idx, b_oct] += 0.40
        else:
            hb = min(127, 120 + (midi - 100))
            proj[m_idx, hb] = 1.0

    out[0] = np.clip(note_88 @ proj, 0.0, 1.0)
    out[1] = np.clip(onset_88 @ proj, 0.0, 1.0)
    return out


def fuse_ymt3_and_bp_notes(
    ymt3_notes: list[dict],
    bp_notes: list[dict],
    ymt3_weight: float = 1.0,
    bp_weight: float = 0.55,
) -> list[dict]:
    """Combine YourMT3+ and Basic Pitch notes with relative confidence weights for extract_onset_midi_context."""
    fused = []
    for n in ymt3_notes or []:
        fused.append({
            "start": float(n["start"]),
            "end": float(n["end"]),
            "pitch": int(n["pitch"]),
            "amp": float(n.get("amp", 0.85)) * float(ymt3_weight),
        })
    for n in bp_notes or []:
        fused.append({
            "start": float(n["start"]),
            "end": float(n["end"]),
            "pitch": int(n["pitch"]),
            "amp": float(n.get("amp", 0.65)) * float(bp_weight),
        })
    fused.sort(key=lambda x: (x["start"], x["pitch"]))
    return fused


# General MIDI drum pitch -> CH Buscador 8-class Pro Drums index:
# 0=kick, 1=snare, 2=hihat, 3=tom1, 4=ride, 5=tom2, 6=crash, 7=floor_tom
GM_DRUM_TO_CLASS = {
    35: 0, 36: 0,                      # Acoustic / Electric Bass Drum -> kick
    37: 1, 38: 1, 39: 1, 40: 1,        # Side Stick / Acoustic / Hand Clap / Electric Snare -> snare
    42: 2, 44: 2, 46: 2,               # Closed / Pedal / Open Hi-Hat -> hihat
    48: 3, 50: 3,                      # Hi-Mid / High Tom -> tom1
    51: 4, 53: 4, 59: 4,               # Ride Cymbal 1 / Ride Bell / Ride Cymbal 2 -> ride
    45: 5, 47: 5,                      # Low / Low-Mid Tom -> tom2
    49: 6, 52: 6, 55: 6, 57: 6,        # Crash 1 / Chinese / Splash / Crash 2 -> crash
    41: 7, 43: 7,                      # Low / High Floor Tom -> floor_tom
}


def transcribe_drums_yourmt3(
    drums_mono: np.ndarray,
    sr: int = SAMPLE_RATE,
    device: Optional[str] = None,
    bsz: int = 8,
) -> list[dict]:
    """Run YourMT3+ YPTF.MoE+Multi on mono drums stem -> 8-class Pro Drums event dicts."""
    arr = np.asarray(drums_mono, dtype=np.float32)
    if len(arr) < sr // 4:
        return []
    pk = float(np.max(np.abs(arr)))
    if pk > 1e-6:
        arr = arr * (0.95 / pk)

    dev = device or get_torch_device_str()
    if not preload_yourmt3(device=dev):
        return []

    slice_padded_array = _YMT3_FUNCS["slice_padded_array"]
    merge_zipped_note_events_and_ties_to_notes = _YMT3_FUNCS["merge_zipped"]
    mix_notes = _YMT3_FUNCS["mix_notes"]

    with _YMT3_LOCK:
        model = _YMT3_MODEL
        if model is None:
            return []
        target_sr = int(model.audio_cfg["sample_rate"])
        input_frames = int(model.audio_cfg["input_frames"])

        wav = torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0)
        if sr != target_sr:
            wav = torchaudio.functional.resample(wav, int(sr), target_sr)
        segs = slice_padded_array(wav.numpy(), input_frames, input_frames)
        seg_t = torch.from_numpy(np.ascontiguousarray(segs, dtype=np.float32)).to(_YMT3_DEVICE).unsqueeze(1)

        with torch.no_grad():
            if _YMT3_DEVICE == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    pred_token_arr, _ = model.inference_file(bsz=bsz, audio_segments=seg_t)
            else:
                pred_token_arr, _ = model.inference_file(bsz=bsz, audio_segments=seg_t)

        num_channels = model.task_manager.num_decoding_channels
        n_items = seg_t.shape[0]
        start_secs_file = [input_frames * i / float(target_sr) for i in range(n_items)]
        pred_notes_in_file = []
        for ch in range(num_channels):
            pred_token_arr_ch = [a[:, ch, :] for a in pred_token_arr]
            zipped_ne, _, _ = model.task_manager.detokenize_list_batches(
                pred_token_arr_ch, start_secs_file, return_events=True
            )
            pred_notes_ch, _ = merge_zipped_note_events_and_ties_to_notes(zipped_ne)
            pred_notes_in_file.append(pred_notes_ch)
        raw_notes = mix_notes(pred_notes_in_file)

    hits: list[dict] = []
    for n in raw_notes:
        if not getattr(n, "is_drum", False):
            continue
        cls_idx = GM_DRUM_TO_CLASS.get(int(n.pitch))
        if cls_idx is None:
            continue
        vel = float(getattr(n, "velocity", 1))
        conf = (vel / 127.0) if vel > 1.5 else (0.90 if vel > 0 else 0.65)
        hits.append({
            "t": round(float(n.onset), 5),
            "cls": int(cls_idx),
            "pitch": int(n.pitch),
            "conf": round(float(np.clip(conf, 0.2, 1.0)), 4),
        })
    hits.sort(key=lambda x: (x["t"], x["cls"]))
    return hits


def ymt3_drum_hits_to_probs(
    hits: list[dict],
    target_frames: int,
    fps: float = FPS,
    sigma_frames: float = 1.35,
) -> np.ndarray:
    """Convert YourMT3+ discrete drum hits into smooth (target_frames, 8) probability curves."""
    out = np.zeros((int(target_frames), 8), dtype=np.float32)
    if not hits or target_frames <= 0:
        return out
    rad = int(np.ceil(3.0 * sigma_frames))
    for h in hits:
        c = int(h["cls"])
        if not (0 <= c < 8):
            continue
        f0 = int(round(float(h["t"]) * fps))
        conf = float(h.get("conf", 0.90))
        for df in range(-rad, rad + 1):
            fi = f0 + df
            if 0 <= fi < target_frames:
                val = conf * float(np.exp(-0.5 * (df / sigma_frames) ** 2))
                if val > out[fi, c]:
                    out[fi, c] = val
    return out
