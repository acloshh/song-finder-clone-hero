"""V12 Evaluation Suite: Pro Drums (Micro/Macro + per-piece F1) & Guitar (Onset/Chord/Sustain F1, contour_acc, riff_consistency, ergonomic_violations).

Designed to run 100% on CPU (both locally and in the cloud) against the frozen V12
60-song Blind Test slices (`blind_standard`, `blind_toms_rich`, `blind_fast_dense`).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from config import CLASS_TO_CH, DRUM_CLASSES, FPS, NUM_CLASSES
from guitar_midi_parser import parse_chart_guitar, parse_rock_band_guitar
from metrics import MIN_GAP_FRAMES, _prf, match_onsets, pick_peaks
from midi_parser import parse_chart_drums, parse_rock_band_drums

log = logging.getLogger("eval_v12_suite")

_CH_TO_CLASS: dict[tuple[int, bool], int] = {pair: idx for idx, pair in enumerate(CLASS_TO_CH)}

# Playable 3-note chord shapes on 5-fret Clone Hero / Rock Band Expert (Harmonix / C3 rules)
_STANDARD_TRIADS: set[tuple[int, int, int]] = {
    (0, 1, 2),
    (1, 2, 3),
    (2, 3, 4),
    (0, 2, 4),
    (0, 2, 3),
    (1, 2, 4),
    (0, 1, 3),
    (1, 3, 4),
}


# ---------------------------------------------------------------------------
# Helpers to normalize predicted & reference representations
# ---------------------------------------------------------------------------

def drum_events_to_class_times(events: Any) -> list[np.ndarray]:
    """Convert drum predictions or references into a list of 8 sorted float64 timestamp arrays.

    Supported input formats per song:
      - list[np.ndarray] of length 8 (already grouped by class index 0..7)
      - list[tuple[float, int]] of (time_sec, class_idx)
      - list[dict] with either {"t", "cls"} or {"t", "lane", "cymbal"}
    """
    if isinstance(events, list) and len(events) == NUM_CLASSES and all(
        isinstance(x, (np.ndarray, list, tuple)) and (len(x) == 0 or not isinstance(x[0], dict))
        for x in events
    ):
        # Disambiguate list of 8 timestamp arrays vs list of 8 (t, cls) tuples
        if len(events) == NUM_CLASSES and not (
            len(events[0]) == 2
            and isinstance(events[0], tuple)
            and isinstance(events[0][0], (int, float))
            and isinstance(events[0][1], int)
        ):
            return [np.sort(np.asarray(arr, dtype=np.float64)) for arr in events]

    buckets: list[list[float]] = [[] for _ in range(NUM_CLASSES)]
    for item in events:
        if isinstance(item, dict):
            t = float(item["t"])
            if "cls" in item:
                raw_cls = item["cls"]
                if isinstance(raw_cls, str):
                    cls = DRUM_CLASSES.index(raw_cls) if raw_cls in DRUM_CLASSES else -1
                else:
                    cls = int(raw_cls)
            elif "class_idx" in item:
                cls = int(item["class_idx"])
            elif "lane" in item:
                lane = int(item["lane"])
                cym = bool(item.get("cymbal", item.get("is_cymbal", False)))
                cls = _CH_TO_CLASS.get((lane, cym), -1)
            else:
                continue
        elif isinstance(item, (tuple, list)) and len(item) >= 2:
            t = float(item[0])
            cls = int(item[1])
        else:
            continue
        if 0 <= cls < NUM_CLASSES:
            buckets[cls].append(t)

    return [np.sort(np.asarray(b, dtype=np.float64)) for b in buckets]


def normalize_guitar_notes(notes: list[dict]) -> list[dict]:
    """Normalize predicted or reference guitar note dicts to canonical sorted schema."""
    out: list[dict] = []
    for n in notes:
        raw_frets = n.get("lanes", n.get("frets", ()))
        frets = tuple(sorted({int(f) for f in raw_frets if 0 <= int(f) <= 4}))
        if not frets:
            continue
        t = float(n["t"])
        dur = max(0.0, float(n.get("dur", 0.0)))
        is_sustain = bool(n.get("is_sustain", False) or dur >= 0.22 or int(n.get("len", 0)) > 0)
        out.append(
            {
                "t": t,
                "frets": frets,
                "lanes": list(frets),
                "dur": dur,
                "is_chord": len(frets) >= 2,
                "is_sustain": is_sustain,
            }
        )
    out.sort(key=lambda x: x["t"])
    return out


# ---------------------------------------------------------------------------
# Pro Drums Evaluation
# ---------------------------------------------------------------------------

def evaluate_pro_drums(
    song_preds_list: list[Any],
    song_refs_list: list[Any],
    tolerance_sec: float = 0.050,
) -> dict:
    """Evaluate 8-class Pro Drums: Micro/Macro F1, Toms/Cymbals Macro F1, and per-piece P/R/F1."""
    if len(song_preds_list) != len(song_refs_list):
        raise ValueError(
            f"Mismatched song count: {len(song_preds_list)} preds vs {len(song_refs_list)} refs"
        )

    pred_by_song = [drum_events_to_class_times(p) for p in song_preds_list]
    ref_by_song = [drum_events_to_class_times(r) for r in song_refs_list]

    per_class: dict[str, dict[str, Any]] = {}
    tot_tp = tot_fp = tot_fn = 0
    tot_ref = tot_pred = 0
    f1_all: list[float] = []
    f1_present: list[float] = []

    for c, name in enumerate(DRUM_CLASSES):
        tp_c = fp_c = fn_c = 0
        ref_c = pred_c = 0
        for p_cls, r_cls in zip(pred_by_song, ref_by_song):
            ref_c += len(r_cls[c])
            pred_c += len(p_cls[c])
            tp, fp, fn = match_onsets(p_cls[c], r_cls[c], tolerance_sec=tolerance_sec)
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
            "ref_count": ref_c,
            "pred_count": pred_c,
        }
        f1_all.append(f1)
        if ref_c > 0:
            f1_present.append(f1)
        tot_tp += tp_c
        tot_fp += fp_c
        tot_fn += fn_c
        tot_ref += ref_c
        tot_pred += pred_c

    mp, mr, micro_f1 = _prf(tot_tp, tot_fp, tot_fn)
    macro_f1 = float(np.mean(f1_all)) if f1_all else 0.0
    macro_present = float(np.mean(f1_present)) if f1_present else 0.0
    toms_f1 = float(np.mean([per_class[k]["f1"] for k in ("tom1", "tom2", "floor_tom")]))
    cymbals_f1 = float(np.mean([per_class[k]["f1"] for k in ("hihat", "ride", "crash")]))

    return {
        "n_songs": len(song_refs_list),
        "tolerance_sec": tolerance_sec,
        "micro_f1": round(micro_f1, 4),
        "micro_precision": round(mp, 4),
        "micro_recall": round(mr, 4),
        "macro_f1": round(macro_f1, 4),
        "macro_f1_present": round(macro_present, 4),
        "total": round(0.5 * micro_f1 + 0.5 * macro_f1, 4),
        "toms_macro_f1": round(toms_f1, 4),
        "cymbals_macro_f1": round(cymbals_f1, 4),
        "total_ref_hits": tot_ref,
        "total_pred_hits": tot_pred,
        "per_class": per_class,
    }


def evaluate_pro_drums_from_probs(
    song_probs_list: list[np.ndarray],
    song_refs_list: list[Any],
    thresholds: list[float],
    fps: float = FPS,
    tolerance_sec: float = 0.050,
) -> dict:
    """Peak-pick (T, 8) frame probabilities with class thresholds and evaluate Pro Drums."""
    preds_all: list[list[np.ndarray]] = []
    for probs in song_probs_list:
        p_cls = [
            pick_peaks(probs[:, c], float(thresholds[c]), MIN_GAP_FRAMES[c], fps=fps)
            for c in range(NUM_CLASSES)
        ]
        preds_all.append(p_cls)
    res = evaluate_pro_drums(preds_all, song_refs_list, tolerance_sec=tolerance_sec)
    for c, name in enumerate(DRUM_CLASSES):
        res["per_class"][name]["threshold"] = round(float(thresholds[c]), 4)
    return res


# ---------------------------------------------------------------------------
# Guitar Evaluation (Onset, Chord, Sustain, Contour, Riff Consistency, Ergonomics)
# ---------------------------------------------------------------------------

def compute_guitar_ergonomic_violations(notes: list[dict]) -> dict:
    """Count Clone Hero / Rock Band Expert ergonomic violations in a single predicted song chart.

    Calibrated against official Harmonix / C3 charting rules:
      - `fast_triad`: 3+ note chord with a different neighbor in < 0.145s (faster than 16ths @ 105 BPM).
      - `awkward_chord`:
          * 4+ fret chords (illegal in standard 5-fret Expert charts)
          * G+O (0, 4) 4-fret 2-note stretch
          * non-standard 3-note wide stretches like (0, 1, 4) or (0, 3, 4)
          * wide 3-fret stretches (0, 3) or (1, 4) during rapid chord changes (dt < 0.14s)
      - `impossible_chord_jump`:
          * chord-to-different-chord jump with dt_prev < 0.135s and centroid jump >= 2.0 frets
          * chord-to-different-chord change with dt_prev < 0.080s
      - `impossible_single_jump`:
          * single-note G <-> O jump (|f1 - f0| >= 4) in dt_prev < 0.075s
      - `sub_25ms_duplicate`:
          * consecutive events closer than 25ms (>40 NPS)
    """
    norm = normalize_guitar_notes(notes)
    breakdown = {
        "fast_triad": 0,
        "awkward_chord": 0,
        "impossible_chord_jump": 0,
        "impossible_single_jump": 0,
        "sub_25ms_duplicate": 0,
    }
    n_tot = len(norm)
    if n_tot == 0:
        return {
            "total_violations": 0,
            "n_notes": 0,
            "n_chords": 0,
            "violation_rate_per_100": 0.0,
            "breakdown": breakdown,
        }

    n_chords = 0
    for i, cur in enumerate(norm):
        frets = cur["frets"]
        t_cur = cur["t"]
        dt_prev = (t_cur - norm[i - 1]["t"]) if i > 0 else 10.0
        dt_next = (norm[i + 1]["t"] - t_cur) if i + 1 < n_tot else 10.0
        prev_frets = norm[i - 1]["frets"] if i > 0 else ()
        next_frets = norm[i + 1]["frets"] if i + 1 < n_tot else ()

        if i > 0 and dt_prev < 0.025:
            breakdown["sub_25ms_duplicate"] += 1

        if len(frets) >= 2:
            n_chords += 1
            # 1. Fast triad check (changing into/out of a 3-note chord faster than ~145ms)
            if len(frets) >= 3:
                diff_prev = i > 0 and frets != prev_frets and dt_prev < 0.145
                diff_next = (i + 1 < n_tot) and frets != next_frets and dt_next < 0.145
                if diff_prev and diff_next:
                    breakdown["fast_triad"] += 1

            # 2. Awkward / illegal chord shapes
            is_awkward = False
            if len(frets) >= 4:
                is_awkward = True
            elif len(frets) == 3 and frets not in _STANDARD_TRIADS:
                is_awkward = True
            elif len(frets) == 2:
                if frets == (0, 4):
                    is_awkward = True
                elif frets in ((0, 3), (1, 4)):
                    fast_change_prev = i > 0 and len(prev_frets) >= 2 and frets != prev_frets and dt_prev < 0.14
                    fast_change_next = (i + 1 < n_tot) and len(next_frets) >= 2 and frets != next_frets and dt_next < 0.14
                    if fast_change_prev or fast_change_next:
                        is_awkward = True
            if is_awkward:
                breakdown["awkward_chord"] += 1

            # 3. Impossible chord-to-chord jump
            if i > 0 and len(prev_frets) >= 2 and frets != prev_frets:
                c_prev = sum(prev_frets) / len(prev_frets)
                c_cur = sum(frets) / len(frets)
                if (dt_prev < 0.135 and abs(c_cur - c_prev) >= 2.0) or dt_prev < 0.080:
                    breakdown["impossible_chord_jump"] += 1
        else:
            # 4. Impossible single-note jump (G <-> O in < 75ms)
            if i > 0 and len(prev_frets) == 1 and abs(frets[0] - prev_frets[0]) >= 4 and dt_prev < 0.075:
                breakdown["impossible_single_jump"] += 1

    total = sum(breakdown.values())
    return {
        "total_violations": total,
        "n_notes": n_tot,
        "n_chords": n_chords,
        "violation_rate_per_100": round(100.0 * total / max(1, n_tot), 4),
        "breakdown": breakdown,
    }


def _match_guitar_song(
    preds: list[dict],
    refs: list[dict],
    tolerance_sec: float = 0.050,
) -> tuple[list[tuple[int, int]], int, int, int]:
    """1-to-1 sorted onset match between normalized pred and ref guitar notes.

    Returns (matched_index_pairs, tp, fp, fn).
    """
    i = j = 0
    matched: list[tuple[int, int]] = []
    np_len, nr_len = len(preds), len(refs)
    while i < np_len and j < nr_len:
        diff = preds[i]["t"] - refs[j]["t"]
        if abs(diff) <= tolerance_sec:
            matched.append((i, j))
            i += 1
            j += 1
        elif diff < -tolerance_sec:
            i += 1
        else:
            j += 1
    tp = len(matched)
    return matched, tp, np_len - tp, nr_len - tp


def compute_riff_consistency_song(
    preds: list[dict],
    refs: list[dict],
    matched_pairs: list[tuple[int, int]],
    motif_len: int = 4,
    rhythm_bin_sec: float = 0.040,
    max_gap_sec: float = 1.25,
) -> tuple[int, int, int]:
    """Measure how consistently the predicted chart assigns identical frets to repeated ground-truth riffs.

    Algorithm:
      1. Scan `refs` for contiguous motifs of length `motif_len` where all internal IOIs <= `max_gap_sec`.
      2. Key each motif by (exact ref fret sequence, quantized relative IOIs in `rhythm_bin_sec` bins).
      3. For each motif key that occurs >= 2 non-overlapping times in `refs`, compare the first
         anchor occurrence against subsequent occurrences whenever at least `motif_len - 1`
         notes in both occurrences were matched to predicted notes.
      4. Score exact predicted-fret agreement across matched positions of repeated riffs.

    Returns (consistent_notes, evaluated_notes, evaluated_riff_pairs).
    """
    if len(refs) < motif_len * 2 or not matched_pairs:
        return 0, 0, 0

    ref_to_pred: dict[int, int] = {r_idx: p_idx for p_idx, r_idx in matched_pairs}
    motifs: dict[tuple, list[int]] = defaultdict(list)

    for start in range(0, len(refs) - motif_len + 1):
        dts: list[int] = []
        valid = True
        for k in range(motif_len - 1):
            dt = refs[start + k + 1]["t"] - refs[start + k]["t"]
            if dt <= 0.0 or dt > max_gap_sec:
                valid = False
                break
            dts.append(int(round(dt / rhythm_bin_sec)))
        if not valid:
            continue
        fret_sig = tuple(refs[start + k]["frets"] for k in range(motif_len))
        # Ignore trivial flat single-note repetitions (e.g. G-G-G-G chugging) if only 1 unique state
        # unless it's a chord riff or has at least 2 distinct fret states.
        if len(set(fret_sig)) < 2 and not any(len(f) >= 2 for f in fret_sig):
            continue
        key = (fret_sig, tuple(dts))
        occ_list = motifs[key]
        # Keep non-overlapping occurrences only
        if not occ_list or start >= occ_list[-1] + motif_len:
            occ_list.append(start)

    consistent = 0
    evaluated = 0
    pairs = 0

    for occ_list in motifs.values():
        if len(occ_list) < 2:
            continue
        # Find first occurrence with enough matched notes to serve as anchor
        matched_occs: list[int] = []
        for st in occ_list:
            n_hit = sum(1 for k in range(motif_len) if (st + k) in ref_to_pred)
            if n_hit >= motif_len - 1:
                matched_occs.append(st)
        if len(matched_occs) < 2:
            continue
        anchor = matched_occs[0]
        for other in matched_occs[1:]:
            pair_eval = 0
            pair_ok = 0
            for k in range(motif_len):
                pa = ref_to_pred.get(anchor + k)
                pb = ref_to_pred.get(other + k)
                if pa is not None and pb is not None:
                    pair_eval += 1
                    if preds[pa]["frets"] == preds[pb]["frets"]:
                        pair_ok += 1
            if pair_eval >= motif_len - 1:
                consistent += pair_ok
                evaluated += pair_eval
                pairs += 1

    return consistent, evaluated, pairs


def evaluate_guitar(
    song_preds_list: list[list[dict]],
    song_refs_list: list[list[dict]],
    tolerance_sec: float = 0.050,
) -> dict:
    """Evaluate Expert Guitar: Onset/Chord/Sustain F1, contour_acc, riff_consistency, ergonomic_violations."""
    if len(song_preds_list) != len(song_refs_list):
        raise ValueError(
            f"Mismatched song count: {len(song_preds_list)} preds vs {len(song_refs_list)} refs"
        )

    tp_on = fp_on = fn_on = 0
    tp_ch = fp_ch = fn_ch = 0
    tp_su = fp_su = fn_su = 0
    fret_exact = 0
    fret_jacc_sum = 0.0

    dir_ok = dir_tot = 0
    dir_mov_ok = dir_mov_tot = 0

    riff_ok = riff_tot = riff_pairs = 0

    erg_total = 0
    erg_notes = 0
    erg_chords = 0
    erg_breakdown: dict[str, int] = defaultdict(int)

    for raw_preds, raw_refs in zip(song_preds_list, song_refs_list):
        preds = normalize_guitar_notes(raw_preds)
        refs = normalize_guitar_notes(raw_refs)

        # Ergonomics evaluated on ALL predicted notes (even unmatched ones!)
        erg = compute_guitar_ergonomic_violations(preds)
        erg_total += erg["total_violations"]
        erg_notes += erg["n_notes"]
        erg_chords += erg["n_chords"]
        for k, v in erg["breakdown"].items():
            erg_breakdown[k] += v

        matched, tp, fp, fn = _match_guitar_song(preds, refs, tolerance_sec=tolerance_sec)
        tp_on += tp
        fp_on += fp
        fn_on += fn

        for idx_m, (pi, ri) in enumerate(matched):
            pr = preds[pi]
            rf = refs[ri]
            p_set = set(pr["frets"])
            r_set = set(rf["frets"])
            if p_set == r_set:
                fret_exact += 1
            fret_jacc_sum += len(p_set & r_set) / max(1, len(p_set | r_set))

            p_ch = pr["is_chord"]
            r_ch = rf["is_chord"]
            if p_ch and r_ch:
                tp_ch += 1
            elif p_ch and not r_ch:
                fp_ch += 1
            elif not p_ch and r_ch:
                fn_ch += 1

            p_su = pr["is_sustain"]
            r_su = rf["is_sustain"]
            if p_su and r_su:
                tp_su += 1
            elif p_su and not r_su:
                fp_su += 1
            elif not p_su and r_su:
                fn_su += 1

            if idx_m > 0:
                prev_pi, prev_ri = matched[idx_m - 1]
                prev_pr = preds[prev_pi]
                prev_rf = refs[prev_ri]
                pc = (sum(pr["frets"]) / len(pr["frets"])) - (sum(prev_pr["frets"]) / len(prev_pr["frets"]))
                rc = (sum(rf["frets"]) / len(rf["frets"])) - (sum(prev_rf["frets"]) / len(prev_rf["frets"]))
                pd = -1 if pc <= -0.35 else (1 if pc >= 0.35 else 0)
                rd = -1 if rc <= -0.35 else (1 if rc >= 0.35 else 0)
                dir_tot += 1
                if pd == rd:
                    dir_ok += 1
                if rd != 0:
                    dir_mov_tot += 1
                    if pd == rd:
                        dir_mov_ok += 1

        rc_ok, rc_tot, rc_pairs = compute_riff_consistency_song(preds, refs, matched)
        riff_ok += rc_ok
        riff_tot += rc_tot
        riff_pairs += rc_pairs

    on_p, on_r, on_f1 = _prf(tp_on, fp_on, fn_on)
    ch_p, ch_r, ch_f1 = _prf(tp_ch, fp_ch, fn_ch)
    su_p, su_r, su_f1 = _prf(tp_su, fp_su, fn_su)

    contour_acc = dir_ok / max(1, dir_tot)
    contour_acc_moving = dir_mov_ok / max(1, dir_mov_tot)
    riff_consistency = (riff_ok / riff_tot) if riff_tot > 0 else 0.0
    erg_rate_per_100 = 100.0 * erg_total / max(1, erg_notes)

    # Composite V12 Guitar score (balances timing, chords, sustains, contour, riff consistency, ergonomics)
    erg_penalty = min(0.15, 0.015 * erg_rate_per_100)
    v12_score = max(
        0.0,
        0.30 * on_f1
        + 0.20 * ch_f1
        + 0.12 * su_f1
        + 0.20 * contour_acc
        + 0.18 * (riff_consistency if riff_tot > 0 else contour_acc)
        - erg_penalty,
    )

    return {
        "n_songs": len(song_refs_list),
        "tolerance_sec": tolerance_sec,
        "onset_f1": round(on_f1, 4),
        "onset_precision": round(on_p, 4),
        "onset_recall": round(on_r, 4),
        "chord_f1": round(ch_f1, 4),
        "chord_precision": round(ch_p, 4),
        "chord_recall": round(ch_r, 4),
        "sustain_f1": round(su_f1, 4),
        "sustain_precision": round(su_p, 4),
        "sustain_recall": round(su_r, 4),
        "contour_acc": round(contour_acc, 4),
        "contour_acc_moving": round(contour_acc_moving, 4),
        "riff_consistency": round(riff_consistency, 4),
        "riff_pairs_evaluated": riff_pairs,
        "riff_notes_evaluated": riff_tot,
        "ergonomic_violations": int(erg_total),
        "ergonomic_violation_rate_per_100": round(erg_rate_per_100, 4),
        "ergonomic_breakdown": {k: int(erg_breakdown[k]) for k in (
            "fast_triad",
            "awkward_chord",
            "impossible_chord_jump",
            "impossible_single_jump",
            "sub_25ms_duplicate",
        )},
        "fret_exact": round(fret_exact / max(1, tp_on), 4),
        "fret_jaccard": round(fret_jacc_sum / max(1, tp_on), 4),
        "total_pred_notes": int(erg_notes),
        "total_pred_chords": int(erg_chords),
        "v12_guitar_score": round(v12_score, 4),
    }


# ---------------------------------------------------------------------------
# Chart / File Loading & Multi-Slice Blind Suite Evaluation
# ---------------------------------------------------------------------------

def load_chart_events(path: Path, delay_sec: float = 0.0) -> dict[str, Any]:
    """Load both Pro Drums and Expert Guitar events from a `.mid`, `.chart`, or `.json` file."""
    suf = path.suffix.lower()
    if suf == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        return {
            "drums": payload.get("drums", []),
            "guitar": payload.get("guitar", []),
            "has_drums": bool(payload.get("drums")),
            "has_guitar": bool(payload.get("guitar")),
        }
    if suf == ".chart":
        pd = parse_chart_drums(path, delay_sec=delay_sec)
        pg = parse_chart_guitar(path, delay_sec=delay_sec)
    else:
        pd = parse_rock_band_drums(path, delay_sec=delay_sec)
        pg = parse_rock_band_guitar(path, delay_sec=delay_sec)
    return {
        "drums": pd.get("events", []),
        "guitar": pg.get("events", []),
        "has_drums": bool(pd.get("has_drums_track") and pd.get("events")),
        "has_guitar": bool(pg.get("has_guitar_track") and pg.get("events")),
    }


def _find_prediction_file(pred_dir: Path, song_id: str) -> Path | None:
    for ext in (".chart", ".mid", ".json"):
        cand = pred_dir / f"{song_id}{ext}"
        if cand.is_file():
            return cand
        nested = pred_dir / song_id / f"notes{ext}"
        if nested.is_file():
            return nested
    return None


def _resolve_ref_chart_path(songs_root: Path, entry: dict[str, Any]) -> Path | None:
    """Resolve reference chart across both local catalog layout and unpacked cloud shard layout."""
    rel = entry.get("rel_chart_path")
    if rel:
        cand = songs_root / rel
        if cand.is_file():
            return cand
    sid = entry.get("id")
    if sid:
        for cname in ("notes.mid", "notes.chart"):
            cand = songs_root / sid / cname
            if cand.is_file():
                return cand
    return None


def evaluate_v12_suite(
    catalog_path: Path,
    splits_path: Path,
    songs_root: Path,
    pred_dir: Path | None = None,
    oracle_self_check: bool = False,
    slices: list[str] | None = None,
    tolerance_sec: float = 0.050,
) -> dict:
    """Evaluate Pro Drums & Guitar across frozen V12 Blind Test slices."""
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    by_id = {s["id"]: s for s in catalog["songs"]}

    target_slices = slices or ["blind_standard", "blind_toms_rich", "blind_fast_dense"]
    report: dict[str, Any] = {
        "catalog": str(catalog_path),
        "splits": str(splits_path),
        "oracle_self_check": oracle_self_check,
        "tolerance_sec": tolerance_sec,
        "slices": {},
    }

    all_d_preds, all_d_refs = [], []
    all_g_preds, all_g_refs = [], []

    for sl_name in target_slices:
        sids = splits["splits"].get(sl_name, [])
        d_preds, d_refs = [], []
        g_preds, g_refs = [], []
        missing = 0

        for sid in sids:
            entry = by_id.get(sid)
            if entry is None:
                missing += 1
                continue
            ref_path = _resolve_ref_chart_path(songs_root, entry)
            if ref_path is None:
                missing += 1
                continue
            ref_ev = load_chart_events(ref_path, delay_sec=float(entry.get("delay_sec", 0.0)))

            if oracle_self_check:
                pred_ev = ref_ev
            else:
                if pred_dir is None:
                    raise ValueError("pred_dir is required unless --oracle-self-check is set.")
                pfile = _find_prediction_file(pred_dir, sid)
                if pfile is None:
                    missing += 1
                    continue
                pred_ev = load_chart_events(pfile, delay_sec=0.0)

            if entry.get("has_valid_drums") and ref_ev["has_drums"]:
                d_refs.append(ref_ev["drums"])
                d_preds.append(pred_ev["drums"])
                all_d_refs.append(ref_ev["drums"])
                all_d_preds.append(pred_ev["drums"])
            if entry.get("has_valid_guitar") and ref_ev["has_guitar"]:
                g_refs.append(ref_ev["guitar"])
                g_preds.append(pred_ev["guitar"])
                all_g_refs.append(ref_ev["guitar"])
                all_g_preds.append(pred_ev["guitar"])

        sl_res: dict[str, Any] = {
            "n_expected": len(sids),
            "n_missing": missing,
        }
        if d_refs:
            sl_res["drums"] = evaluate_pro_drums(d_preds, d_refs, tolerance_sec=tolerance_sec)
        if g_refs:
            sl_res["guitar"] = evaluate_guitar(g_preds, g_refs, tolerance_sec=tolerance_sec)
        report["slices"][sl_name] = sl_res

    overall: dict[str, Any] = {}
    if all_d_refs:
        overall["drums"] = evaluate_pro_drums(all_d_preds, all_d_refs, tolerance_sec=tolerance_sec)
    if all_g_refs:
        overall["guitar"] = evaluate_guitar(all_g_preds, all_g_refs, tolerance_sec=tolerance_sec)
    report["overall"] = overall
    return report


def format_suite_summary(report: dict) -> str:
    """Render a compact human-readable table of Pro Drums + Guitar metrics across slices."""
    lines: list[str] = ["=== V12 Evaluation Suite Summary ==="]
    sections = list(report.get("slices", {}).items())
    if report.get("overall"):
        sections.append(("OVERALL", report["overall"]))

    for name, data in sections:
        lines.append(f"\n[{name}]")
        d = data.get("drums")
        if d:
            pc = d["per_class"]
            pc_str = " | ".join(f"{k}:{pc[k]['f1']:.3f}" for k in DRUM_CLASSES)
            lines.append(
                f"  Drums  (n={d['n_songs']:2d}): Micro={d['micro_f1']:.4f}  Macro={d['macro_f1']:.4f}  "
                f"Total={d['total']:.4f}  Toms={d['toms_macro_f1']:.4f}  Cym={d['cymbals_macro_f1']:.4f}"
            )
            lines.append(f"    Per-piece F1: {pc_str}")
        g = data.get("guitar")
        if g:
            lines.append(
                f"  Guitar (n={g['n_songs']:2d}): Onset={g['onset_f1']:.4f}  Chord={g['chord_f1']:.4f}  "
                f"Sustain={g['sustain_f1']:.4f}  Contour={g['contour_acc']:.4f}  "
                f"RiffCons={g['riff_consistency']:.4f} ({g['riff_pairs_evaluated']} pairs)  "
                f"ErgViol={g['ergonomic_violations']} ({g['ergonomic_violation_rate_per_100']:.2f}/100)"
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="CH Buscador IA V12 Evaluation Suite (Pro Drums + Guitar)")
    parser.add_argument("--catalog", type=Path, required=True, help="Path to v12_catalog.json")
    parser.add_argument("--splits", type=Path, required=True, help="Path to v12_splits.json")
    parser.add_argument("--songs-root", type=Path, default=None, help="Root folder for relative catalog paths")
    parser.add_argument("--pred-dir", type=Path, default=None, help="Directory with predicted <song_id>.chart/.mid/.json")
    parser.add_argument("--oracle-self-check", action="store_true", help="Evaluate reference charts against themselves")
    parser.add_argument("--slices", nargs="+", default=None, help="Slices to evaluate (default: all 3 blind slices)")
    parser.add_argument("--tolerance-ms", type=float, default=50.0, help="MIREX onset matching tolerance in ms")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output report path")
    args = parser.parse_args()

    from dataset_rb_catalog import resolve_songs_root

    songs_root = resolve_songs_root(args.songs_root)
    report = evaluate_v12_suite(
        catalog_path=args.catalog,
        splits_path=args.splits,
        songs_root=songs_root,
        pred_dir=args.pred_dir,
        oracle_self_check=args.oracle_self_check,
        slices=args.slices,
        tolerance_sec=args.tolerance_ms / 1000.0,
    )
    print(format_suite_summary(report), flush=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved report -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
