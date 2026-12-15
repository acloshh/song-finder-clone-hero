"""Onset peak picking, MIREX +-50ms event matching, F1 evaluation, and threshold tuning."""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from config import DRUM_CLASSES, FPS, NUM_CLASSES

# Minimum inter-hit separation in frames (at 100 fps = 10ms/frame): 20-40ms to preserve fast fills & blast beats
MIN_GAP_FRAMES = [2, 2, 2, 3, 3, 3, 4, 3]
LEGACY_MIN_GAP_FRAMES = [4, 4, 4, 5, 5, 5, 6, 5]


def compute_dynamic_min_gap_frames(
    base_gaps: Sequence[int] = MIN_GAP_FRAMES,
    *,
    bpm: float | None = None,
    local_density_hz: float | None = None,
    fps: float = FPS,
    max_extra_gap: int = 2,
) -> list[int]:
    """Compute BPM/density-aware inter-hit suppression gaps with `base_gaps` as tight fast-passage floor.

    - Fast songs (BPM >= 165) or dense bursts (local_density_hz >= 8 Hz) stay at exact `base_gaps` (20-40ms)
      so rapid fills, double-bass pedals, and blast beats are never erased.
    - Slow/sparse grooves gently widen suppression by +1..+2 frames (capped below 45% of a 16th note)
      to suppress spurious drum-ring double triggers.
    """
    extra = 0
    if bpm is not None and bpm >= 165.0:
        extra = 0
    elif local_density_hz is not None and local_density_hz >= 8.0:
        extra = 0
    else:
        extra_bpm = 0
        if bpm is not None and bpm > 0.0:
            if bpm < 95.0:
                extra_bpm = 2
            elif bpm < 130.0:
                extra_bpm = 1
        if local_density_hz is not None:
            if local_density_hz >= 6.0:
                extra = 0
            elif local_density_hz >= 4.0:
                extra = min(extra_bpm, 1)
            elif bpm is None and local_density_hz < 2.5:
                extra = 1
            else:
                extra = extra_bpm
        else:
            extra = extra_bpm

    extra = min(max(0, int(max_extra_gap)), max(0, int(extra)))
    sixteenth_cap = None
    if bpm is not None and bpm > 0.0:
        sixteenth_cap = max(1, int(math.floor(0.45 * (60.0 / (float(bpm) * 4.0)) * float(fps))))

    out: list[int] = []
    for g in base_gaps:
        base = max(1, int(g))
        val = base + extra
        if sixteenth_cap is not None:
            val = max(base, min(val, sixteenth_cap))
        out.append(val)
    return out


def pick_peaks(
    probs_1d: np.ndarray,
    threshold: float,
    min_gap_frames: int,
    fps: float = FPS,
    *,
    bpm: float | None = None,
    dynamic_suppression: bool = False,
    max_extra_gap: int = 2,
) -> np.ndarray:
    """Pick local maxima >= threshold with greedy NMS enforcing min_gap_frames (optionally BPM/density-adaptive)."""
    n = len(probs_1d)
    if n < 3:
        return np.zeros(0, dtype=np.float64)

    cand = np.where(
        (probs_1d[1:-1] >= threshold)
        & (probs_1d[1:-1] >= probs_1d[:-2])
        & (probs_1d[1:-1] >= probs_1d[2:])
    )[0] + 1
    if len(cand) == 0:
        return np.zeros(0, dtype=np.float64)

    base_gap = max(1, int(min_gap_frames))
    if dynamic_suppression and (bpm is None or bpm < 165.0):
        # Compute local candidate density in a +-0.5s window (1.0s total) for each candidate
        half_win = max(1, int(round(0.5 * float(fps))))
        left_ix = np.searchsorted(cand, cand - half_win, side="left")
        right_ix = np.searchsorted(cand, cand + half_win, side="right")
        local_dens = (right_ix - left_ix).astype(np.float32) / (2.0 * half_win / float(fps))
        cand_gaps = np.asarray(
            [
                compute_dynamic_min_gap_frames(
                    (base_gap,),
                    bpm=bpm,
                    local_density_hz=float(d),
                    fps=fps,
                    max_extra_gap=max_extra_gap,
                )[0]
                for d in local_dens
            ],
            dtype=np.int32,
        )
    else:
        cand_gaps = None

    order_pos = np.argsort(-probs_1d[cand], kind="mergesort")
    suppressed = np.zeros(n, dtype=bool)
    kept = []
    for pos in order_pos:
        idx = int(cand[pos])
        if suppressed[idx]:
            continue
        kept.append(idx)
        gap = int(cand_gaps[pos]) if cand_gaps is not None else base_gap
        lo = max(0, idx - gap + 1)
        hi = min(n, idx + gap)
        suppressed[lo:hi] = True

    kept.sort()
    return np.asarray(kept, dtype=np.float64) / fps


def match_onsets(
    pred_times: np.ndarray,
    ref_times: np.ndarray,
    tolerance_sec: float = 0.050,
) -> tuple[int, int, int]:
    """Exact 1-to-1 sorted onset matching within +-tolerance_sec. Returns (tp, fp, fn)."""
    i = j = tp = 0
    np_len, nr_len = len(pred_times), len(ref_times)
    while i < np_len and j < nr_len:
        diff = pred_times[i] - ref_times[j]
        if abs(diff) <= tolerance_sec:
            tp += 1
            i += 1
            j += 1
        elif diff < -tolerance_sec:
            i += 1
        else:
            j += 1
    fp = np_len - tp
    fn = nr_len - tp
    return tp, fp, fn


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def evaluate_predictions(
    song_probs_list: list[np.ndarray],
    song_refs_list: list[list[np.ndarray]],
    thresholds: list[float],
    fps: float = FPS,
    tolerance_sec: float = 0.050,
) -> dict:
    """Evaluate Precision, Recall, F1 per class + Macro/Micro F1 across songs."""
    per_class = {}
    tot_tp = tot_fp = tot_fn = 0
    f1_list = []

    for c, name in enumerate(DRUM_CLASSES):
        tp_c = fp_c = fn_c = 0
        th = float(thresholds[c])
        gap = MIN_GAP_FRAMES[c]
        for probs, refs in zip(song_probs_list, song_refs_list):
            preds = pick_peaks(probs[:, c], th, gap, fps=fps)
            tp, fp, fn = match_onsets(preds, refs[c], tolerance_sec=tolerance_sec)
            tp_c += tp
            fp_c += fp
            fn_c += fn
        p, r, f1 = _prf(tp_c, fp_c, fn_c)
        per_class[name] = {
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
            "tp": tp_c,
            "fp": fp_c,
            "fn": fn_c,
            "threshold": round(th, 3),
        }
        f1_list.append(f1)
        tot_tp += tp_c
        tot_fp += fp_c
        tot_fn += fn_c

    mp, mr, micro_f1 = _prf(tot_tp, tot_fp, tot_fn)
    return {
        "macro_f1": round(float(np.mean(f1_list)), 4),
        "micro_f1": round(micro_f1, 4),
        "micro_precision": round(mp, 4),
        "micro_recall": round(mr, 4),
        "per_class": per_class,
    }


def tune_thresholds(
    song_probs_list: list[np.ndarray],
    song_refs_list: list[list[np.ndarray]],
    fps: float = FPS,
    tolerance_sec: float = 0.050,
) -> list[float]:
    """Grid-search per-class probability threshold maximizing F1 on validation songs."""
    grid = [round(0.15 + 0.05 * k, 2) for k in range(15)]  # 0.15 .. 0.85
    best_thresholds = []
    for c in range(NUM_CLASSES):
        best_th = 0.45
        best_f1 = -1.0
        gap = MIN_GAP_FRAMES[c]
        for th in grid:
            tp_c = fp_c = fn_c = 0
            for probs, refs in zip(song_probs_list, song_refs_list):
                preds = pick_peaks(probs[:, c], th, gap, fps=fps)
                tp, fp, fn = match_onsets(preds, refs[c], tolerance_sec=tolerance_sec)
                tp_c += tp
                fp_c += fp
                fn_c += fn
            _, _, f1 = _prf(tp_c, fp_c, fn_c)
            if f1 > best_f1:
                best_f1 = f1
                best_th = th
        best_thresholds.append(best_th)
    return best_thresholds
