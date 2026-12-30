"""Polyphonic MIDI pitch transcriber powered by Spotify Basic Pitch (ONNX, TensorFlow-free)."""
from __future__ import annotations

import logging
import threading
from math import gcd
from typing import Optional

import numpy as np
import onnxruntime as ort
from scipy.signal import resample_poly

from config import SAMPLE_RATE
from device_utils import get_ort_providers

log = logging.getLogger("pitch_transcriber")

_BP_LOCK = threading.Lock()
_BP_MODEL = None


def _get_bp_session():
    global _BP_MODEL
    with _BP_LOCK:
        if _BP_MODEL is None:
            from basic_pitch import ICASSP_2022_MODEL_PATH
            from basic_pitch.inference import Model

            model = Model(ICASSP_2022_MODEL_PATH)
            # Upgrade CPU session to an accelerated ORT provider (DirectML/ROCm/CUDA) when available
            providers = get_ort_providers()
            if any(p != "CPUExecutionProvider" for p in providers):
                try:
                    accel_sess = ort.InferenceSession(
                        str(ICASSP_2022_MODEL_PATH),
                        providers=providers,
                    )
                    # Sanity check 1 dummy frame window
                    from basic_pitch.constants import AUDIO_N_SAMPLES

                    dummy = np.zeros((1, AUDIO_N_SAMPLES, 1), dtype=np.float32)
                    accel_sess.run(
                        ["StatefulPartitionedCall:1", "StatefulPartitionedCall:2", "StatefulPartitionedCall:0"],
                        {"serving_default_input_2:0": dummy},
                    )
                    model.model = accel_sess
                except Exception as exc:
                    log.info("Basic Pitch staying on CPUExecutionProvider (%s)", exc)
            _BP_MODEL = model
        return _BP_MODEL


def preload_pitch_transcriber() -> bool:
    """Eagerly load Basic Pitch ONNX model."""
    try:
        _get_bp_session()
        return True
    except Exception as exc:
        log.warning("Could not preload Basic Pitch: %s", exc)
        return False


def _run_basic_pitch_raw(mono: np.ndarray, sr: int = SAMPLE_RATE) -> Optional[dict[str, np.ndarray]]:
    """Run in-memory Basic Pitch ONNX inference -> unwrapped {'note', 'onset', 'contour'} (T_bp, 88)."""
    arr = np.asarray(mono, dtype=np.float32)
    if len(arr) < sr // 4:
        return None

    peak = float(np.max(np.abs(arr)))
    if peak > 1e-6:
        arr = arr * (0.95 / peak)

    try:
        from basic_pitch.constants import AUDIO_N_SAMPLES, AUDIO_SAMPLE_RATE, FFT_HOP
        from basic_pitch.inference import unwrap_output, window_audio_file

        model = _get_bp_session()
    except Exception as exc:
        log.warning("Basic Pitch unavailable: %s", exc)
        return None

    if sr != AUDIO_SAMPLE_RATE:
        g = gcd(int(sr), int(AUDIO_SAMPLE_RATE))
        audio_22k = resample_poly(arr, AUDIO_SAMPLE_RATE // g, sr // g).astype(np.float32, copy=False)
    else:
        audio_22k = arr

    original_length = len(audio_22k)
    n_overlapping_frames = 30
    overlap_len = n_overlapping_frames * FFT_HOP
    hop_size = AUDIO_N_SAMPLES - overlap_len
    padded = np.concatenate([np.zeros((overlap_len // 2,), dtype=np.float32), audio_22k])

    raw_out: dict[str, list[np.ndarray]] = {"note": [], "onset": [], "contour": []}
    batch_win: list[np.ndarray] = []
    for win, _ in window_audio_file(padded, hop_size):
        batch_win.append(np.expand_dims(win, axis=0))
        if len(batch_win) >= 8:
            preds = model.predict(np.concatenate(batch_win, axis=0))
            for k, v in preds.items():
                raw_out[k].append(v)
            batch_win.clear()
    if batch_win:
        preds = model.predict(np.concatenate(batch_win, axis=0))
        for k, v in preds.items():
            raw_out[k].append(v)

    if not raw_out["note"]:
        return None

    return {
        k: unwrap_output(np.concatenate(raw_out[k], axis=0), original_length, n_overlapping_frames)
        for k in raw_out
    }


def extract_basic_pitch_pianoroll_128(
    lead_mono: np.ndarray,
    target_frames: int,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Project Basic Pitch note & onset posteriors into CQ-aligned (2, target_frames, 128) maps."""
    out = np.zeros((2, int(target_frames), 128), dtype=np.float32)
    if target_frames <= 0:
        return out
    unwrapped = _run_basic_pitch_raw(lead_mono, sr=sr)
    if unwrapped is None:
        return out

    note_p = np.asarray(unwrapped["note"], dtype=np.float32)   # (T_bp, 88), index 0 = MIDI 21
    onset_p = np.asarray(unwrapped["onset"], dtype=np.float32)
    t_bp = note_p.shape[0]
    if t_bp < 2:
        return out

    # Resample linearly from Basic Pitch frame rate (~86.13 fps) to target_frames (100 fps)
    src_x = np.linspace(0.0, 1.0, t_bp, dtype=np.float32)
    dst_x = np.linspace(0.0, 1.0, target_frames, dtype=np.float32)
    idx_f = np.interp(dst_x, src_x, np.arange(t_bp, dtype=np.float32))
    lo = np.clip(np.floor(idx_f).astype(np.int32), 0, t_bp - 1)
    hi = np.clip(lo + 1, 0, t_bp - 1)
    w = (idx_f - lo)[:, None]
    note_rs = (1.0 - w) * note_p[lo] + w * note_p[hi]
    onset_rs = (1.0 - w) * onset_p[lo] + w * onset_p[hi]

    # Build fixed (88, 128) projection matrix aligned to V2 CQ filterbank (E2=MIDI 40 -> bins 0..119 @ 2 bins/semi)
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
            # Sub-guitar bass notes fold gently into octave-up harmonic bins + lowest bin
            proj[m_idx, 0] += 0.35
            b_oct = 2 * ((midi + 12) - 40)
            if 0 <= b_oct < 119:
                proj[m_idx, b_oct] += 0.40
        else:
            hb = min(127, 120 + (midi - 100))
            proj[m_idx, hb] = 1.0

    out[0] = np.clip(note_rs @ proj, 0.0, 1.0)
    out[1] = np.clip(onset_rs @ proj, 0.0, 1.0)
    return out


def transcribe_lead_midi_onnx(
    lead_mono: np.ndarray,
    sr: int = SAMPLE_RATE,
    onset_thresh: float = 0.45,
    frame_thresh: float = 0.28,
    min_note_ms: float = 75.0,
    min_hz: float = 70.0,
    max_hz: float = 1350.0,
    min_midi: int = 38,
    max_midi: int = 88,
) -> list[dict]:
    """Run in-memory Basic Pitch ONNX inference and return note dicts sorted by start time."""
    unwrapped = _run_basic_pitch_raw(lead_mono, sr=sr)
    if unwrapped is None:
        return []

    try:
        from basic_pitch.constants import AUDIO_SAMPLE_RATE, FFT_HOP
        import basic_pitch.note_creation as infer
    except Exception as exc:
        log.warning("Basic Pitch note_creation unavailable: %s", exc)
        return []

    min_note_len = max(1, int(np.round(min_note_ms / 1000.0 * (AUDIO_SAMPLE_RATE / FFT_HOP))))
    _, note_events = infer.model_output_to_notes(
        unwrapped,
        onset_thresh=onset_thresh,
        frame_thresh=frame_thresh,
        min_note_len=min_note_len,
        min_freq=min_hz,
        max_freq=max_hz,
        multiple_pitch_bends=False,
        melodia_trick=True,
        midi_tempo=120.0,
    )

    notes: list[dict] = []
    for start_t, end_t, pitch, amp, _ in note_events:
        p = int(pitch)
        if int(min_midi) <= p <= int(max_midi):
            notes.append(
                {
                    "start": float(start_t),
                    "end": float(max(start_t, end_t)),
                    "pitch": p,
                    "amp": float(amp),
                }
            )
    notes.sort(key=lambda x: (x["start"], x["pitch"]))
    return notes


def extract_onset_midi_context(
    onset_times: np.ndarray,
    bp_notes: Optional[list[dict]],
    onset_tol: float = 0.065,
) -> Optional[dict]:
    """Map polyphonic Basic Pitch MIDI notes to each candidate guitar onset time."""
    if not bp_notes or len(onset_times) == 0:
        return None

    n = len(onset_times)
    root_midi = np.full(n, np.nan, dtype=np.float64)
    top_midi = np.full(n, np.nan, dtype=np.float64)
    poly_count = np.zeros(n, dtype=np.int32)
    sustain_end = np.zeros(n, dtype=np.float64)
    pitch_classes: list[frozenset[int]] = [frozenset() for _ in range(n)]

    starts = np.asarray([x["start"] for x in bp_notes], dtype=np.float64)
    j0 = 0
    m = len(bp_notes)

    for i, t in enumerate(onset_times):
        tf = float(t)
        while j0 < m and starts[j0] < tf - onset_tol:
            j0 += 1

        fresh = []
        k = j0
        while k < m and starts[k] <= tf + onset_tol:
            fresh.append(bp_notes[k])
            k += 1

        # Also include already-sustaining notes only when no fresh onset matched inside window
        active = fresh
        if not active:
            # Quick local scan for notes sounding across tf
            lo = max(0, j0 - 12)
            active = [bp_notes[idx] for idx in range(lo, j0) if bp_notes[idx]["start"] <= tf + 0.02 <= bp_notes[idx]["end"]]

        if not active:
            continue

        # Deduplicate octave echoes/weak ghosts: keep notes >= 0.45 * max amp at this onset
        max_amp = max(x["amp"] for x in active)
        strong = [x for x in active if x["amp"] >= 0.45 * max_amp]
        pitches = sorted({x["pitch"] for x in strong})
        pcs = frozenset(p % 12 for p in pitches)
        root_midi[i] = float(pitches[0])
        top_midi[i] = float(pitches[-1])
        poly_count[i] = len(pcs)
        pitch_classes[i] = pcs
        sustain_end[i] = max(x["end"] for x in strong)

    return {
        "root_midi": root_midi,
        "top_midi": top_midi,
        "poly_count": poly_count,
        "pitch_classes": pitch_classes,
        "sustain_end": sustain_end,
    }
