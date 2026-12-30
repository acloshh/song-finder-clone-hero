"""Phase 4 (V10): Musical C3 / Rock Band EMHX Multi-Difficulty Down-Charter (Expert -> Hard -> Medium -> Easy).

Supports Pro Drums (preserving cymbal/tom flags), 5-Fret Guitar (preserving HOPOs/Taps/Sustains/Chords),
and 5-Fret Bass, enforcing official C3 playability rules (no overlaps, legal chord shapes, fret caps).
"""
from __future__ import annotations

from typing import Callable


def _fix_chord_for_diff(lanes: list[int], diff: str) -> list[int]:
    """Enforce official C3 / Rock Band chord shape & fret-range rules per difficulty."""
    # Handle open notes (7) cleanly: keep on Expert/Hard, map to Green (0) on Medium/Easy
    if lanes == [7]:
        return [7] if diff in ("expert", "hard") else [0]
    frets = sorted({int(f) for f in lanes if 0 <= int(f) <= 4})
    if not frets:
        return [0]

    if diff == "easy":
        # 3-fret box (0..2) and single notes ONLY
        f0 = frets[0]
        mapped = 0 if f0 <= 1 else (1 if f0 <= 2 else 2)
        return [mapped]

    if diff == "medium":
        # 4-fret box (0..3), no 3-chords, no GB (0,3)
        remapped = sorted({min(3, f) if f < 4 else 3 for f in frets})
        if len(remapped) >= 3:
            remapped = [remapped[0], remapped[-1]]
        if len(remapped) == 2 and (remapped[0], remapped[1]) == (0, 3):
            remapped = [0, 2]
        return remapped

    if diff == "hard":
        # 5-fret box (0..4), no 3-chords, no G+O (0,4)
        if len(frets) >= 3:
            frets = [frets[0], frets[-1]]
        if len(frets) == 2 and (frets[0], frets[1]) == (0, 4):
            frets = [0, 3]
        return frets

    # Expert: 3-note chords may NOT contain both Green(0) and Orange(4)
    if len(frets) >= 3 and 0 in frets and 4 in frets:
        frets = [f for f in frets if f != 4]
        if len(frets) < 2:
            frets = [0, 2]
    return frets


def _enforce_c3_sustains_and_no_overlap(notes: list[dict], res: int = 192, bpm: float = 120.0) -> list[dict]:
    """Enforce C3 minimum sustain length (~3/4 beat) and mandatory 1/32-note gap before next note."""
    if not notes:
        return []
    ordered = sorted(notes, key=lambda n: int(n["tick"]))
    # Merge notes on identical tick
    merged: list[dict] = []
    for n in ordered:
        tk = int(n["tick"])
        if merged and int(merged[-1]["tick"]) == tk:
            merged[-1]["lanes"] = sorted(set(merged[-1]["lanes"]) | set(n["lanes"]))
            merged[-1]["len"] = max(int(merged[-1].get("len", 0)), int(n.get("len", 0)))
            continue
        merged.append(dict(n))

    min_sus_ticks = int(round(res * (0.75 if bpm >= 100.0 else 0.50)))
    gap_ticks = max(12, res // 8)  # 1/32 note gap (24 ticks at res=192)

    for i, cur in enumerate(merged):
        s_len = int(cur.get("len", cur.get("sustain", 0)) or 0)
        if s_len < min_sus_ticks:
            s_len = 0
        if s_len > 0 and i + 1 < len(merged):
            max_len = int(merged[i + 1]["tick"]) - int(cur["tick"]) - gap_ticks
            if max_len < min_sus_ticks:
                s_len = 0
            elif s_len > max_len:
                s_len = max_len
        cur["len"] = max(0, int(s_len))
        cur["sustain"] = cur["len"]
        cur["is_sustain"] = cur["len"] > 0
    return merged


def _beat_importance(tick: int, downbeat_tick: int, res: int) -> float:
    """Score metric alignment of a tick (higher = stronger musical anchor to preserve during down-charting)."""
    rel = (tick - downbeat_tick) % (res * 4)
    if rel < 16 or (res * 4 - rel) < 16:
        return 4.0  # Bar downbeat!
    b_rem = (tick - downbeat_tick) % res
    if b_rem < 16 or (res - b_rem) < 16:
        return 3.0  # Quarter-note beat!
    if abs(b_rem - res // 2) < 16:
        return 2.0  # Eighth-note offbeat
    return 1.0      # 16th / triplet syncopation


def downchart_guitar_or_bass(
    expert_notes: list[dict],
    *,
    bpm: float = 120.0,
    downbeat_tick: int = 0,
    res: int = 192,
    is_bass: bool = False,
) -> dict[str, list[dict]]:
    """Generate authentic Expert / Hard / Medium / Easy 5-fret tracks from Expert notes."""
    if not expert_notes:
        return {"expert": [], "hard": [], "medium": [], "easy": []}

    # Clean Expert track with C3 hard legality (never drops Expert notes, only fixes illegal 3-chords & overlaps)
    exp: list[dict] = []
    for n in sorted(expert_notes, key=lambda x: int(x["tick"])):
        c = dict(n)
        c["lanes"] = _fix_chord_for_diff(list(n.get("lanes", [0])), "expert")
        exp.append(c)
    exp = _enforce_c3_sustains_and_no_overlap(exp, res=res, bpm=bpm)

    def _build_diff(
        src_notes: list[dict],
        diff: str,
        min_gap_beats: float,
        allow_hopo: bool,
        allow_tap: bool,
        dense_run_cap: int,
    ) -> list[dict]:
        # Mild BPM scaling so 8th/16th metric hierarchy stays consistent across 80-160 BPM
        bpm_scale = max(0.92, min(1.18, bpm / 120.0))
        min_gap_ticks = int(round(res * min_gap_beats * bpm_scale))
        dense_gap_ticks = int(round(res * 0.56 * bpm_scale))
        out: list[dict] = []
        dense_run = 0
        for i, n in enumerate(src_notes):
            tk = int(n["tick"])
            lanes = _fix_chord_for_diff(list(n["lanes"]), diff)
            imp = _beat_importance(tk, downbeat_tick, res)
            is_ch = len(lanes) >= 2
            is_sus = int(n.get("len", 0)) > 0

            if out:
                dt = tk - int(out[-1]["tick"])
                if dt < min_gap_ticks:
                    # Replace previous note ONLY if current note is a stronger downbeat/beat anchor and very close
                    prev_imp = _beat_importance(int(out[-1]["tick"]), downbeat_tick, res)
                    if imp > prev_imp + 0.5 and dt <= res // 2 and len(out) >= 2 and (tk - int(out[-2]["tick"])) >= min_gap_ticks:
                        out.pop()
                    else:
                        continue
                # Musical breather during relentless 8th/16th strumming runs
                if dense_run_cap > 0 and dt <= dense_gap_ticks and dense_run >= dense_run_cap and imp < 2.5 and not is_sus:
                    dense_run = 0
                    continue
                if diff == "easy" and dt < int(round(res * 0.90 * bpm_scale)) and imp < 2.5 and not is_sus:
                    continue
                if diff == "medium" and dt < int(round(res * 0.48 * bpm_scale)) and imp < 2.5 and not is_ch and not is_sus:
                    continue

            rec = dict(n)
            rec["lanes"] = lanes
            rec["is_chord"] = len(lanes) >= 2
            if not allow_hopo:
                rec["hopo"] = False
            if not allow_tap:
                rec["tap"] = False
            # Hard: avoid jarring immediate G<->O (0<->4) single-note leaps within fast passages
            if diff == "hard" and out and len(lanes) == 1 and len(out[-1]["lanes"]) == 1:
                dt_prev = tk - int(out[-1]["tick"])
                pf, cf = out[-1]["lanes"][0], lanes[0]
                if dt_prev <= dense_gap_ticks and abs(cf - pf) == 4:
                    rec["lanes"] = [3 if cf == 4 else 1]
            # Easy: preserve melodic contour smoothly when remapped to 3-fret box
            if diff == "easy" and out:
                prev_raw = sum(src_notes[max(0, i - 1)]["lanes"]) / max(1, len(src_notes[max(0, i - 1)]["lanes"]))
                cur_raw = sum(n["lanes"]) / max(1, len(n["lanes"]))
                pf = out[-1]["lanes"][0]
                if cur_raw > prev_raw + 0.4 and pf < 2:
                    rec["lanes"] = [pf + 1]
                elif cur_raw < prev_raw - 0.4 and pf > 0:
                    rec["lanes"] = [pf - 1]
            if out and (tk - int(out[-1]["tick"])) <= dense_gap_ticks:
                dense_run += 1
            else:
                dense_run = 1
            out.append(rec)

        # Hard: thin repeated consecutive 2-note chords slightly on weak beats
        if diff == "hard" and out:
            chord_run = 0
            for j, rec in enumerate(out):
                if len(rec["lanes"]) >= 2:
                    prev_same = j > 0 and out[j - 1]["lanes"] == rec["lanes"] and (int(rec["tick"]) - int(out[j - 1]["tick"])) <= dense_gap_ticks
                    chord_run = (chord_run + 1) if prev_same else 1
                    imp_j = _beat_importance(int(rec["tick"]), downbeat_tick, res)
                    if chord_run >= 3 and imp_j < 3.0 and int(rec.get("len", 0)) == 0:
                        rec["lanes"] = [rec["lanes"][0]]
                        rec["is_chord"] = False
                        chord_run = 0
                else:
                    chord_run = 0

        return _enforce_c3_sustains_and_no_overlap(out, res=res, bpm=bpm)

    def _thin_weak_guitar(notes: list[dict], target_n: int, allow_quarter_fallback: bool = False) -> list[dict]:
        if len(notes) <= target_n:
            return notes
        scored: list[tuple[float, int]] = []
        for idx, rec in enumerate(notes):
            tk = int(rec["tick"])
            imp = _beat_importance(tk, downbeat_tick, res)
            if int(rec.get("len", 0)) > 0:
                continue  # Never drop sustains
            if imp >= 4.0 or (imp >= 3.0 and not allow_quarter_fallback):
                continue  # Never drop bar downbeats (or quarter beats unless fallback)
            sc = imp
            if len(rec["lanes"]) >= 2:
                sc += 0.9
            if idx > 0:
                dt_p = tk - int(notes[idx - 1]["tick"])
                if notes[idx - 1]["lanes"] == rec["lanes"]:
                    sc -= 1.1
                if dt_p <= int(round(res * 0.56)):
                    sc -= 0.4
            scored.append((sc, idx))
        scored.sort(key=lambda x: (x[0], x[1]))
        drop_n = min(len(scored), max(0, len(notes) - target_n))
        drop_set = {idx for _, idx in scored[:drop_n]}
        if not drop_set:
            return notes
        return _enforce_c3_sustains_and_no_overlap(
            [rec for idx, rec in enumerate(notes) if idx not in drop_set],
            res=res,
            bpm=bpm,
        )

    # Hierarchical reduction: Expert -> Hard (~72-78%) -> Medium (~50-60%) -> Easy (~30-42%)
    hard = _build_diff(exp, "hard", min_gap_beats=0.33 if not is_bass else 0.36, allow_hopo=True, allow_tap=True, dense_run_cap=4)
    # Half-time / 16th-heavy songs (e.g. 80-95 BPM pure 16th riffs): relax Hard gap so it stays around ~70-76% instead of collapsing to ~50%
    if len(exp) >= 60 and len(hard) < int(round(len(exp) * 0.62)):
        hard = _build_diff(exp, "hard", min_gap_beats=0.23 if not is_bass else 0.25, allow_hopo=True, allow_tap=True, dense_run_cap=3)
    if len(exp) >= 60 and len(hard) > int(round(len(exp) * 0.80)):
        hard = _thin_weak_guitar(hard, int(round(len(exp) * 0.76)), allow_quarter_fallback=False)

    medium = _build_diff(hard, "medium", min_gap_beats=0.48 if not is_bass else 0.52, allow_hopo=False, allow_tap=False, dense_run_cap=2)
    if len(exp) >= 60 and len(medium) > int(round(len(hard) * 0.82)):
        medium = _thin_weak_guitar(medium, int(round(len(hard) * 0.75)), allow_quarter_fallback=True)

    easy = _build_diff(medium, "easy", min_gap_beats=0.92 if not is_bass else 1.00, allow_hopo=False, allow_tap=False, dense_run_cap=0)
    return {"expert": exp, "hard": hard, "medium": medium, "easy": easy}


def downchart_pro_drums(
    expert_drum_notes: list[tuple[int, int, bool]],
    *,
    bpm: float = 120.0,
    downbeat_tick: int = 0,
    res: int = 192,
) -> dict[str, list[tuple[int, int, bool]]]:
    """Generate authentic Expert / Hard / Medium / Easy Pro Drums tracks preserving groove & cymbal flags."""
    if not expert_drum_notes:
        return {"expert": [], "hard": [], "medium": [], "easy": []}

    exp = sorted(set((int(tk), int(ln), bool(cym)) for tk, ln, cym in expert_drum_notes))

    bpm_scale = max(0.92, min(1.18, bpm / 120.0))

    def _reduce(src_notes: list[tuple[int, int, bool]], diff: str) -> list[tuple[int, int, bool]]:
        by_tick: dict[int, list[tuple[int, bool]]] = {}
        for tk, ln, cym in src_notes:
            by_tick.setdefault(tk, []).append((ln, cym))
        ticks_sorted = sorted(by_tick.keys())

        out: list[tuple[int, int, bool]] = []
        last_kick = -10**9
        last_hand = -10**9
        hand_run = 0
        min_kick_gap = int(round(res * (0.68 if diff == "hard" else (0.95 if diff == "medium" else 1.85)) * bpm_scale))
        min_hand_gap = int(round(res * (0.34 if diff == "hard" else (0.48 if diff == "medium" else 0.92)) * bpm_scale))
        dense_hand_gap = int(round(res * 0.56 * bpm_scale))

        for tk in ticks_sorted:
            hits = by_tick[tk]
            imp = _beat_importance(tk, downbeat_tick, res)
            has_kick = any(ln == 0 for ln, _ in hits)
            hands = [(ln, cym) for ln, cym in hits if ln != 0]

            kept_kick = False
            if has_kick:
                if (tk - last_kick) >= min_kick_gap or (
                    diff == "hard" and imp >= 3.0 and (tk - last_kick) >= int(round(res * 0.48 * bpm_scale))
                ):
                    kept_kick = True

            kept_hands: list[tuple[int, bool]] = []
            if hands:
                dt_h = tk - last_hand
                if dt_h >= min_hand_gap or (
                    diff == "hard" and imp >= 3.0 and dt_h >= int(round(res * 0.26 * bpm_scale))
                ):
                    if diff == "easy":
                        # Easy: max 1 hand at a time (prefer Snare > Crash > HiHat/Ride > Toms)
                        prio = lambda h: 0 if h[0] == 1 else (1 if (h[0] == 4 and h[1]) else (2 if h[1] else 3))
                        kept_hands = [min(hands, key=prio)]
                    elif diff == "medium":
                        # Medium: thin offbeat hi-hat/ride repeats & cap at 2 simultaneous limbs total
                        is_pure_cym = all(cym and ln in (2, 3) for ln, cym in hands)
                        if dt_h <= dense_hand_gap and hand_run >= 2 and imp < 2.5 and is_pure_cym:
                            hand_run = 0
                            kept_hands = []
                        elif kept_kick and len(hands) >= 2:
                            if any(ln == 1 for ln, _ in hands):
                                kept_kick = False
                                kept_hands = hands[:2]
                            else:
                                kept_hands = hands[:1]
                        else:
                            kept_hands = hands[:2]
                    else:
                        # Hard: authentic RB Hard — drop weak-beat pure hi-hat/ride repeats in long 8th runs
                        is_pure_cym_keep = all(cym and ln in (2, 3) for ln, cym in hands)
                        if dt_h <= dense_hand_gap and hand_run >= 4 and imp < 2.5 and is_pure_cym_keep:
                            hand_run = 0
                            kept_hands = []
                        else:
                            kept_hands = hands[:2]
                            # On weak offbeats, simplify 3-limb hits (Kick + 2 hands) to 2 limbs
                            if kept_kick and len(kept_hands) >= 2 and imp < 3.0:
                                if any(ln == 1 for ln, _ in kept_hands):
                                    kept_kick = False
                                else:
                                    prio_h = lambda h: 0 if (h[0] == 4 and h[1]) else (1 if not h[1] else 2)
                                    kept_hands = [min(kept_hands, key=prio_h)]

            # Easy: never simultaneous kick + snare + cymbal; avoid kick+tom ambiguity
            if diff == "easy" and kept_kick and kept_hands:
                if kept_hands[0][0] == 1 or not kept_hands[0][1]:
                    kept_kick = False

            if kept_kick:
                out.append((tk, 0, False))
                last_kick = tk
            for ln, cym in kept_hands:
                out.append((tk, ln, cym))
            if kept_hands:
                hand_run = (hand_run + 1) if (tk - last_hand) <= dense_hand_gap else 1
                last_hand = tk

        return sorted(set(out))

    def _thin_weak_drums(notes: list[tuple[int, int, bool]], target_n: int, allow_quarter_cym: bool = False) -> list[tuple[int, int, bool]]:
        if len(notes) <= target_n:
            return notes
        scored: list[tuple[float, int]] = []
        for idx, (tk, ln, cym) in enumerate(notes):
            imp = _beat_importance(tk, downbeat_tick, res)
            if ln == 1 or (ln == 4 and cym):
                continue  # Never drop backbeat snares or crash accents
            if imp >= 4.0:
                continue  # Never drop bar downbeats
            if imp >= 3.0 and not (allow_quarter_cym and cym and ln in (2, 3)):
                continue
            if cym and ln in (2, 3):
                sc = imp - 1.0
            elif ln == 0:
                sc = imp - 0.4
            else:
                sc = imp + 0.6
            scored.append((sc, idx))
        scored.sort(key=lambda x: (x[0], x[1]))
        drop_n = min(len(scored), max(0, len(notes) - target_n))
        drop_set = {idx for _, idx in scored[:drop_n]}
        return [h for idx, h in enumerate(notes) if idx not in drop_set] if drop_set else notes

    # Hierarchical reduction: Expert -> Hard (~72-80%) -> Medium (~54-64%) -> Easy (~32-46%)
    hard = _reduce(exp, "hard")
    if len(exp) >= 60 and len(hard) > int(round(len(exp) * 0.80)):
        hard = _thin_weak_drums(hard, int(round(len(exp) * 0.76)), allow_quarter_cym=False)

    medium = _reduce(hard, "medium")
    if len(exp) >= 60 and len(medium) > int(round(len(hard) * 0.82)):
        medium = _thin_weak_drums(medium, int(round(len(hard) * 0.76)), allow_quarter_cym=True)

    easy = _reduce(medium, "easy")
    return {
        "expert": exp,
        "hard": hard,
        "medium": medium,
        "easy": easy,
    }
