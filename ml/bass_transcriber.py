"""Dedicated Expert Bass AI charter combining Basic Pitch bass MIDI, low-end spectral onsets, kick lock, and ergonomic 5-fret Viterbi."""
from __future__ import annotations

from typing import Callable, Optional

import librosa
import numpy as np

from config import FPS, HOP_LENGTH, SAMPLE_RATE
from guitar_decoder import _apply_ordered_2bar_riff_lock, _apply_section_riff_lock, compute_quantized_ticks
from metrics import pick_peaks
from pitch_transcriber import transcribe_lead_midi_onnx

RES = 192


def _nearest_midi_for_times(times: np.ndarray, bp_notes: list[dict], tol: float = 0.070) -> np.ndarray:
    mids = np.full(len(times), np.nan, dtype=np.float32)
    ends = np.zeros(len(times), dtype=np.float32)
    if not bp_notes or len(times) == 0:
        return mids
    starts = np.asarray([n["start"] for n in bp_notes], dtype=np.float64)
    j = 0
    for i, t in enumerate(times):
        tf = float(t)
        while j < len(bp_notes) and starts[j] < tf - tol:
            j += 1
        cands = []
        k = j
        while k < len(bp_notes) and starts[k] <= tf + tol:
            cands.append(bp_notes[k])
            k += 1
        if cands:
            best = min(cands, key=lambda n: abs(n["start"] - tf) - 0.02 * n["amp"])
            mids[i] = float(best["pitch"])
            ends[i] = float(best["end"])
    return mids


def transcribe_bass_expert(
    bass_stereo: np.ndarray,
    beats: list[float],
    to_tick: Callable[[float], float],
    to_sec: Callable[[float], float],
    duration: float,
    downbeat_tick: int = 0,
    drum_probs: Optional[np.ndarray] = None,
    repeating_sections: Optional[list[tuple[int, int, int]]] = None,
    sensitivity: int = 2,
    res: int = RES,
    sr: int = SAMPLE_RATE,
) -> list[dict]:
    """Generate ergonomic ExpertDoubleBass notes from isolated bass stem + Basic Pitch MIDI + kick groove."""
    if bass_stereo is None or bass_stereo.size == 0 or duration < 5.0:
        return []
    mono = bass_stereo.mean(axis=0).astype(np.float32) if bass_stereo.ndim == 2 else np.asarray(bass_stereo, dtype=np.float32)
    peak = float(np.max(np.abs(mono))) if len(mono) else 0.0
    if peak < 1e-3:
        return []
    mono_n = mono * (0.95 / peak)

    # 1. Low-frequency spectral onset envelope (38..280 Hz) fused gently with kick-drum groove
    S = np.abs(librosa.stft(mono_n, n_fft=2048, hop_length=HOP_LENGTH))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    mask_lo = (freqs >= 35.0) & (freqs <= 320.0)
    log_s = np.log1p(15.0 * S[mask_lo, :])
    flux = np.maximum(0.0, np.diff(log_s, axis=1, prepend=log_s[:, :1])).sum(axis=0).astype(np.float32)
    if len(flux) < 20 or float(np.max(flux)) < 1e-4:
        return []
    p98 = float(np.percentile(flux, 98))
    env = np.clip(flux / max(1e-4, p98), 0.0, 2.0)

    if drum_probs is not None and len(drum_probs) > 0:
        m = min(len(env), len(drum_probs))
        env[:m] = 0.84 * env[:m] + 0.16 * drum_probs[:m, 0]

    bp_notes = transcribe_lead_midi_onnx(
        mono_n,
        sr=sr,
        onset_thresh=0.38,
        frame_thresh=0.25,
        min_note_ms=80.0,
        min_hz=35.0,
        max_hz=380.0,
        min_midi=24,
        max_midi=67,
    )
    bp_env = np.zeros_like(env)
    for bn in bp_notes:
        f = min(len(bp_env) - 1, max(0, int(round(bn["start"] * FPS))))
        bp_env[max(0, f - 1) : min(len(bp_env), f + 2)] = np.maximum(
            bp_env[max(0, f - 1) : min(len(bp_env), f + 2)], float(bn["amp"])
        )
    comb_env = 0.68 * env + 0.42 * bp_env

    sens = max(0, min(3, int(sensitivity)))
    th = [0.46, 0.38, 0.31, 0.25][sens]
    times = pick_peaks(comb_env, th, min_gap_frames=8, fps=FPS)
    times = times[times < duration - 0.08]
    if len(times) < 12:
        return []

    # Quantize strictly to 16ths/triplets (allow_64th=False keeps bass groove tight)
    qt_list = compute_quantized_ticks(times, to_tick=to_tick, to_sec=to_sec, res=res, anti_drift_sec=0.042, allow_64th=False)
    by_tick: dict[int, tuple[float, float]] = {}
    for qt, t in zip(qt_list, times):
        f = min(len(comb_env) - 1, max(0, int(round(float(t) * FPS))))
        strength = float(comb_env[f])
        prev = by_tick.get(qt)
        if prev is None or strength > prev[1]:
            by_tick[qt] = (float(t), strength)

    items = [(qt, by_tick[qt][0]) for qt in sorted(by_tick.keys())]
    if len(items) < 8:
        return []
    item_times = np.asarray([it[1] for it in items], dtype=np.float64)
    n_notes = len(items)

    # 2. Pitch contour: prefer Basic Pitch bass MIDI, fallback to bass spectral centroid in log bins
    mids = _nearest_midi_for_times(item_times, bp_notes)
    lo_freqs = freqs[mask_lo]
    spec_lo = S[mask_lo, :]
    pitch_est = np.zeros(n_notes, dtype=np.float32)
    for i, t_val in enumerate(item_times):
        if np.isfinite(mids[i]):
            pitch_est[i] = float(mids[i])
        else:
            f0 = min(spec_lo.shape[1] - 1, max(0, int(round(t_val * FPS)) + 1))
            f1 = min(spec_lo.shape[1], f0 + 4)
            v = spec_lo[:, f0:f1].mean(axis=1)
            hz = float(lo_freqs[int(np.argmax(v))]) if float(np.max(v)) > 1e-4 else 82.4
            pitch_est[i] = float(69.0 + 12.0 * np.log2(max(35.0, hz) / 440.0))

    # Build low-band normalized chroma vectors (12-D) for 2-bar & section groove locking
    chroma_b = np.zeros((n_notes, 12), dtype=np.float32)
    for i, m in enumerate(pitch_est):
        pc = int(round(m)) % 12
        chroma_b[i, pc] = 1.0

    # 3. Monophonic ergonomic 5-fret Viterbi mapper (frets 0..4)
    p_lo = float(np.percentile(pitch_est, 12))
    p_hi = float(np.percentile(pitch_est, 88))
    p_span = max(7.0, p_hi - p_lo)
    frets_idx = np.arange(5, dtype=np.float32)

    emissions = np.zeros((n_notes, 5), dtype=np.float32)
    for i in range(n_notes):
        target_f = float(np.clip((pitch_est[i] - p_lo) / p_span, 0.0, 1.0)) * 3.6 + 0.2
        emissions[i] = -0.85 * np.abs(frets_idx - target_f)
        # Anchor song root/low notes pleasantly around G/R rather than orange pinky overuse
        if target_f < 1.2:
            emissions[i, 4] -= 0.45

    dp = np.zeros((n_notes, 5), dtype=np.float32)
    back = np.zeros((n_notes, 5), dtype=np.int32)
    dp[0] = emissions[0]
    for i in range(1, n_notes):
        dp_pitch = float(pitch_est[i] - pitch_est[i - 1])
        dt = max(0.03, float(item_times[i] - item_times[i - 1]))
        tr = np.zeros((5, 5), dtype=np.float32)
        for s_prev in range(5):
            for s_cur in range(5):
                df = s_cur - s_prev
                jump = abs(df)
                if abs(dp_pitch) < 0.7:
                    sc = 2.2 if df == 0 else -1.8 * jump
                elif dp_pitch >= 0.7:
                    sc = 1.1 if (1 <= df <= 2) else (-1.2 if df <= 0 else -0.4 * jump)
                else:
                    sc = 1.1 if (-2 <= df <= -1) else (-1.2 if df >= 0 else -0.4 * jump)
                if dt < 0.16 and jump > 2:
                    sc -= 1.8 * (jump - 2)
                tr[s_prev, s_cur] = sc
        cand = dp[i - 1][:, None] + tr
        bp = np.argmax(cand, axis=0)
        dp[i] = cand[bp, np.arange(5)] + emissions[i]
        back[i] = bp

    state_seq = np.zeros(n_notes, dtype=np.int32)
    state_seq[-1] = int(np.argmax(dp[-1]))
    for i in range(n_notes - 2, -1, -1):
        state_seq[i] = back[i + 1, state_seq[i + 1]]

    # Apply Clone Hero groove consistency across repeated 2-bar & structural bass riffs
    state_seq = _apply_ordered_2bar_riff_lock(
        state_seq=state_seq,
        items=items,
        chroma_s=chroma_b,
        res=res,
        downbeat_tick=downbeat_tick,
        sim_th=0.88,
    )
    if repeating_sections:
        state_seq = _apply_section_riff_lock(
            state_seq=state_seq,
            items=items,
            chroma_s=chroma_b,
            repeating_sections=repeating_sections,
            res=res,
            downbeat_tick=downbeat_tick,
            sim_th=0.86,
        )

    # 4. Bass sustains where RMS stays >= 38% before a >= 1 beat gap
    rms = librosa.feature.rms(y=mono_n, frame_length=2048, hop_length=HOP_LENGTH)[0]
    notes_out: list[dict] = []
    for i, (tk, t_sec) in enumerate(items):
        nxt_tk = items[i + 1][0] if i + 1 < n_notes else (tk + 4 * res)
        gap = nxt_tk - tk
        note_len = 0
        if gap >= res and len(rms) > 0:
            f0 = min(len(rms) - 1, max(0, int(round(t_sec * FPS))))
            f_hold = min(len(rms) - 1, f0 + int(round(0.32 * FPS)))
            e0 = float(rms[f0])
            if e0 > 1e-4:
                end_f = f0
                max_f = min(len(rms), int(round(((items[i + 1][1] - 0.05) if i + 1 < n_notes else (t_sec + 2.0)) * FPS)))
                for fi in range(f_hold, max_f):
                    if rms[fi] >= 0.36 * e0:
                        end_f = fi
                    else:
                        break
                if end_f > f0 + int(round(0.24 * FPS)):
                    raw_len = max(0.0, float(to_tick(end_f / FPS)) - tk)
                    q_len = int((min(raw_len, gap - res / 4.0) // (res / 4.0)) * (res / 4.0))
                    if q_len >= res // 2:
                        note_len = q_len
        notes_out.append({"tick": int(tk), "t": float(t_sec), "lanes": [int(state_seq[i])], "len": int(note_len)})

    return notes_out
