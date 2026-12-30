"""Neural Beat & Downbeat Tracker powered by CP-JKU Beat This! with click-track / elastic grid builder."""
from __future__ import annotations

import logging
import threading
from typing import Optional

import numpy as np

from config import SAMPLE_RATE

log = logging.getLogger("beat_tracker")

_BT_LOCK = threading.Lock()
_BT_MODELS: dict[str, object] = {}


def _get_beat_this(device: str = "cpu"):
    with _BT_LOCK:
        inst = _BT_MODELS.get(device)
        if inst is None:
            from beat_this.inference import Audio2Beats

            inst = Audio2Beats(checkpoint_path="final0", device=device, dbn=False)
            _BT_MODELS[device] = inst
        return inst


def preload_beat_tracker(device: str = "cpu") -> bool:
    """Eagerly load Beat This! checkpoint so live requests have zero cold-start wait."""
    try:
        _get_beat_this(device=device)
        return True
    except Exception as exc:
        log.warning("Could not preload Beat This!: %s", exc)
        return False


def _filter_adjacent(times: np.ndarray, min_gap: float, scores: Optional[np.ndarray] = None) -> np.ndarray:
    if len(times) == 0:
        return times
    kept: list[int] = []
    for i, t in enumerate(times):
        if not kept or float(t - times[kept[-1]]) >= min_gap:
            kept.append(i)
        elif scores is not None and float(scores[i]) > float(scores[kept[-1]]):
            kept[-1] = i
    return times[kept]


def _fold_beat_times(beats: np.ndarray, downbeats: np.ndarray, target_dt: Optional[float] = None) -> tuple[np.ndarray, float]:
    """Normalize half/double-time fluctuations using median beat & downbeat bar spacing."""
    if len(beats) < 4:
        return beats, 0.5
    diffs = np.diff(beats)
    valid = diffs[(diffs >= 0.24) & (diffs <= 1.6)]
    if len(valid) == 0:
        return beats, 0.5
    med_dt = float(np.median(valid))

    # Infer bar-consistent beat period from downbeats when available (assume 4/4 unless 3/4 is clearly dominant)
    dt_bar = None
    if len(downbeats) >= 4:
        clean_db = _filter_adjacent(downbeats, max(1.0, 2.2 * med_dt))
        db_diffs = np.diff(clean_db)
        db_valid = db_diffs[(db_diffs >= 1.1) & (db_diffs <= 5.5)]
        if len(db_valid) >= 2:
            bar_med = float(np.median(db_valid))
            cand_dt = bar_med / 4.0
            if 0.30 <= cand_dt <= 1.25:
                dt_bar = cand_dt

    beat_dt = med_dt
    if dt_bar is not None and abs(2.0 * med_dt - dt_bar) <= 0.14 * dt_bar:
        beat_dt = dt_bar
    elif beat_dt < 0.36:
        beat_dt *= 2.0
    elif beat_dt > 1.08:
        beat_dt *= 0.5

    if target_dt is not None and target_dt > 0.25:
        if abs(beat_dt - 0.5 * target_dt) < 0.08 * target_dt:
            beat_dt = target_dt
        elif abs(beat_dt - 2.0 * target_dt) < 0.08 * target_dt:
            beat_dt = target_dt

    # Thin beats if Beat This! fired on 8th-note subdivisions
    thinned: list[float] = []
    for t in beats:
        tf = float(t)
        if not thinned:
            thinned.append(tf)
        elif tf - thinned[-1] >= 0.68 * beat_dt:
            thinned.append(tf)

    arr = np.asarray(thinned, dtype=np.float64)
    if len(arr) >= 4:
        d2 = np.diff(arr)
        v2 = d2[(d2 >= 0.55 * beat_dt) & (d2 <= 1.45 * beat_dt)]
        if len(v2) >= 3:
            beat_dt = float(np.median(v2))
    return arr, beat_dt


def track_beats_neural(
    audio_mono: np.ndarray,
    duration: float,
    sr: int = SAMPLE_RATE,
    bpm_override: float | None = None,
    device: str = "cpu",
) -> Optional[tuple[list[float], float, int, bool, int]]:
    """Estimate beats, BPM, downbeat beat-index (0..time_sig-1), click-track flag, and time_sig (3 or 4)."""
    try:
        a2b = _get_beat_this(device=device)
        beat_logits, downbeat_logits = a2b.spect2frames(a2b.signal2spect(np.asarray(audio_mono, dtype=np.float32), sr))
        beats_raw, downbeats_raw = a2b.frames2beats(beat_logits, downbeat_logits)
    except Exception as exc:
        if device != "cpu":
            log.warning("Beat This! inference failed on %s (%s); falling back to CPU", device, exc)
            try:
                a2b = _get_beat_this(device="cpu")
                beat_logits, downbeat_logits = a2b.spect2frames(a2b.signal2spect(np.asarray(audio_mono, dtype=np.float32), sr))
                beats_raw, downbeats_raw = a2b.frames2beats(beat_logits, downbeat_logits)
            except Exception as cpu_exc:
                log.warning("Beat This! CPU fallback failed: %s", cpu_exc)
                return None
        else:
            log.warning("Beat This! inference failed: %s", exc)
            return None

    beats_raw = np.asarray(beats_raw, dtype=np.float64)
    downbeats_raw = np.asarray(downbeats_raw, dtype=np.float64)
    if len(beats_raw) < 4:
        return None

    # Score raw beats & downbeats by frame logit confidence
    fps = 50.0
    dl = downbeat_logits.detach().cpu().numpy() if hasattr(downbeat_logits, "detach") else np.asarray(downbeat_logits)
    db_scores = np.asarray(
        [float(dl[min(len(dl) - 1, max(0, int(round(t * fps))))]) for t in downbeats_raw],
        dtype=np.float64,
    ) if len(downbeats_raw) else np.zeros(0)

    target_dt = (60.0 / float(bpm_override)) if (bpm_override and bpm_override > 20.0) else None
    beats_clean, beat_dt = _fold_beat_times(beats_raw, downbeats_raw, target_dt=target_dt)
    if len(beats_clean) < 4:
        return None

    # Enforce studio BPM limits (~65..188 BPM) unless user explicitly overrode BPM
    bpm_est = 60.0 / max(1e-4, beat_dt)
    if target_dt is not None:
        beat_dt = target_dt
        bpm_est = float(bpm_override)
    else:
        while bpm_est < 65.0:
            bpm_est *= 2.0
            beat_dt *= 0.5
        while bpm_est > 188.0:
            bpm_est *= 0.5
            beat_dt *= 2.0

    diffs = np.diff(beats_clean)
    in_band = diffs[(diffs >= 0.78 * beat_dt) & (diffs <= 1.22 * beat_dt)]
    inlier_ratio = len(in_band) / max(1, len(diffs))

    # Clean downbeats separated by at least 2.1 beats (supports 3/4 and 4/4)
    clean_db = _filter_adjacent(downbeats_raw, min_gap=max(0.85, 2.1 * beat_dt), scores=db_scores)
    time_sig = 4
    if len(clean_db) >= 5:
        db_beats = np.diff(clean_db) / max(1e-4, beat_dt)
        frac_3 = float(np.mean((db_beats >= 2.65) & (db_beats <= 3.35)))
        frac_4 = float(np.mean((db_beats >= 3.65) & (db_beats <= 4.35)))
        if frac_3 >= 0.65 and frac_4 < 0.30:
            time_sig = 3

    # Strict cumulative phase-drift check against a constant-BPM linear trend
    steps = np.zeros(len(beats_clean), dtype=np.float64)
    for idx_b in range(1, len(beats_clean)):
        steps[idx_b] = steps[idx_b - 1] + max(1, int(round((beats_clean[idx_b] - beats_clean[idx_b - 1]) / beat_dt)))
    if target_dt is not None:
        is_click = True
    elif len(steps) >= 8 and steps[-1] >= 8:
        slope_fit, intercept_fit = np.polyfit(steps, beats_clean, 1)
        resid = np.abs(beats_clean - (intercept_fit + slope_fit * steps))
        is_click = bool(
            inlier_ratio >= 0.72
            and float(np.percentile(resid, 85)) <= 0.022
            and float(np.percentile(resid, 95)) <= 0.036
        )
    else:
        is_click = False

    if is_click:
        if target_dt is None:
            slope_dt, _ = np.polyfit(steps, beats_clean, 1)
            raw_bpm = 60.0 / max(1e-4, float(slope_dt))
            for step in (1.0, 0.5, 0.1):
                snapped = round(raw_bpm / step) * step
                if abs(raw_bpm - snapped) <= (0.28 if step == 1.0 else (0.16 if step == 0.5 else 0.08)):
                    raw_bpm = float(round(snapped, 3))
                    break
            bpm_est = float(round(raw_bpm, 3))
            beat_dt = 60.0 / bpm_est

        ang = 2.0 * np.pi * (beats_clean % beat_dt) / beat_dt
        phase = float((np.arctan2(float(np.mean(np.sin(ang))), float(np.mean(np.cos(ang)))) / (2.0 * np.pi)) * beat_dt) % beat_dt

        # Anchor strictly at 0.0 (Offset=0 invariant) using the global circular-mean phase,
        # NOT beats_clean[0] (which can be 30-50 ms off on drumless intros).
        if phase < 0.015:
            grid: list[float] = [0.0]
            t_cur = beat_dt
        elif phase < max(0.15, 0.25 * beat_dt):
            grid = [0.0]
            t_cur = phase + beat_dt
        else:
            grid = [0.0]
            t_cur = phase
        k = 0
        while t_cur + k * beat_dt <= duration + beat_dt * 2.0:
            grid.append(float(round(t_cur + k * beat_dt, 6)))
            k += 1
        beats_out = grid if len(grid) >= 4 else beats_clean.tolist()
    else:
        # Bar-Smoothed Elastic Tempo Map: repair missing/double beats then regress every 1..2 bars
        repaired: list[float] = []
        first_t = float(beats_clean[0])
        while first_t > beat_dt * 1.1:
            first_t -= beat_dt
        if first_t >= 0.0:
            repaired.append(float(round(first_t, 6)))
        for b in beats_clean:
            bf = float(b)
            if not repaired:
                repaired.append(bf)
                continue
            gap = bf - repaired[-1]
            if gap < 0.45 * beat_dt:
                continue
            if gap > 1.55 * beat_dt:
                n_steps = max(2, int(round(gap / beat_dt)))
                sub = gap / n_steps
                for j in range(1, n_steps):
                    repaired.append(float(round(repaired[-1] + sub, 6)))
            repaired.append(float(round(bf, 6)))

        arr = np.asarray(repaired, dtype=np.float64)
        m = len(arr)
        bar_b = int(time_sig)
        blk = 2 * bar_b
        if m >= blk + 2:
            # Build 2-bar anchors, splitting at 1-bar when local tempo shifts > 1.8%
            anchor_ks: list[int] = [0]
            cur_k = 0
            while cur_k < m - 1:
                nxt_2 = min(m - 1, cur_k + blk)
                if nxt_2 - cur_k >= blk and cur_k + bar_b < nxt_2:
                    dt_a = (arr[cur_k + bar_b] - arr[cur_k]) / bar_b
                    dt_b = (arr[nxt_2] - arr[cur_k + bar_b]) / (nxt_2 - (cur_k + bar_b))
                    if abs(dt_b - dt_a) / max(1e-4, dt_a) > 0.018:
                        anchor_ks.append(cur_k + bar_b)
                anchor_ks.append(nxt_2)
                cur_k = nxt_2

            anchors: list[tuple[int, float]] = []
            for km in anchor_ks:
                lo = max(0, km - bar_b)
                hi = min(m, km + bar_b + 1)
                ks_w = np.arange(lo, hi, dtype=np.float64)
                ts_w = arr[lo:hi]
                if len(ks_w) >= 3:
                    w = np.maximum(0.25, 1.0 - 0.12 * np.abs(ks_w - km))
                    sl, ic = np.polyfit(ks_w, ts_w, 1, w=w)
                    anchors.append((km, float(sl * km + ic)))
                else:
                    anchors.append((km, float(arr[km])))

            dt_lo = max(0.25, 0.75 * beat_dt)
            dt_hi = min(1.08, 1.32 * beat_dt)
            smoothed: list[float] = [max(0.0, anchors[0][1])]
            for idx_a in range(len(anchors) - 1):
                ka, _ = anchors[idx_a]
                kb, tb_raw = anchors[idx_a + 1]
                dk = kb - ka
                if dk <= 0:
                    continue
                ta = smoothed[-1]
                tb = float(np.clip(tb_raw, ta + dk * dt_lo, ta + dk * dt_hi))
                seg_dt = (tb - ta) / dk
                for s_i in range(1, dk + 1):
                    smoothed.append(float(round(ta + s_i * seg_dt, 6)))
            if len(smoothed) >= 2 and smoothed[0] < 0.03:
                smoothed[0] = 0.0
            elif len(smoothed) >= 2 and smoothed[0] >= 0.03:
                dt0 = float(np.clip(smoothed[1] - smoothed[0], dt_lo, dt_hi))
                while smoothed[0] - dt0 > 0.03:
                    smoothed.insert(0, float(round(smoothed[0] - dt0, 6)))
                if smoothed[0] < 0.03:
                    smoothed[0] = 0.0
                elif smoothed[0] < 0.12:
                    smoothed[0] = 0.0
                else:
                    smoothed.insert(0, 0.0)
            tail_dt = float(np.clip(np.median(np.diff(smoothed[-min(9, len(smoothed)):])), dt_lo, dt_hi)) if len(smoothed) >= 3 else beat_dt
            while smoothed[-1] < duration + tail_dt * 2.0:
                smoothed.append(float(round(smoothed[-1] + tail_dt, 6)))
            beats_out = smoothed
            bpm_est = float(60.0 / max(1e-4, float(np.median(np.diff(arr)))))
        else:
            tail_dt = float(np.median(np.diff(repaired[-min(8, len(repaired)):]))) if len(repaired) >= 3 else beat_dt
            tail_dt = float(np.clip(tail_dt, 0.55 * beat_dt, 1.45 * beat_dt))
            while repaired[-1] < duration + tail_dt * 2.0:
                repaired.append(float(round(repaired[-1] + tail_dt, 6)))
            beats_out = repaired

    # Final invariant: beats_out must ALWAYS start at 0.0 before downbeat_p voting
    if beats_out:
        dt_lead = float(beats_out[1] - beats_out[0]) if len(beats_out) >= 2 and (beats_out[1] - beats_out[0]) > 0.05 else beat_dt
        while len(beats_out) > 2 and beats_out[0] < -1e-6:
            beats_out.pop(0)
        while beats_out[0] - dt_lead > 0.015:
            beats_out.insert(0, float(round(beats_out[0] - dt_lead, 6)))
        if beats_out[0] <= 0.015 or beats_out[0] < max(0.15, 0.25 * dt_lead):
            beats_out[0] = 0.0
        else:
            beats_out.insert(0, 0.0)

    # Compute downbeat_p in {0..time_sig-1}
    downbeat_p = 0
    if len(clean_db) > 0 and len(beats_out) >= time_sig:
        b_arr = np.asarray(beats_out, dtype=np.float64)
        votes = np.zeros(time_sig, dtype=np.float64)
        for db_t in clean_db:
            idx = int(np.argmin(np.abs(b_arr - db_t)))
            if abs(b_arr[idx] - db_t) <= 0.16:
                w = 1.0 + max(0.0, float(dl[min(len(dl) - 1, max(0, int(round(db_t * fps))))]))
                votes[idx % time_sig] += w
        if float(np.max(votes)) > 0.0:
            downbeat_p = int(np.argmax(votes))

    return beats_out, float(round(bpm_est, 3)), int(downbeat_p), bool(is_click), int(time_sig)
