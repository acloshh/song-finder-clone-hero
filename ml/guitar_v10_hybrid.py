"""V10 Hybrid Guitar Fusion: combines V8 multi-model onset/sustain/pitch with Fretformer 2 autoregressive chords/frets/structure."""
from __future__ import annotations

import numpy as np

from guitar_config import GUITAR_FPS
from guitar_decoder import GUITAR_STATES

# Map sorted fret tuple -> index in GUITAR_STATES (0..14)
_STATE_TO_IDX: dict[tuple[int, ...], int] = {tuple(sorted(st)): i for i, st in enumerate(GUITAR_STATES)}


def _frets_to_state15(lanes: list[int]) -> int:
    frets = tuple(sorted(f for f in lanes if 0 <= int(f) <= 4))
    if not frets:
        return 0
    if frets in _STATE_TO_IDX:
        return _STATE_TO_IDX[frets]
    # Reduce unusual 3+ chord to closest legal 2-note / 3-note shape in GUITAR_STATES
    if len(frets) >= 3:
        pair = (frets[0], frets[-1])
        if pair in _STATE_TO_IDX:
            return _STATE_TO_IDX[pair]
    if len(frets) >= 2:
        pair = (frets[0], frets[1])
        if pair in _STATE_TO_IDX:
            return _STATE_TO_IDX[pair]
    return _STATE_TO_IDX.get((frets[0],), 0)


def fretformer_notes_to_probs27(
    ff_notes: list[dict],
    target_frames: int,
    fps: float = GUITAR_FPS,
    onset_sigma: float = 1.6,
    attr_radius: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Project Fretformer 2 autoregressive notes onto (T, 27) probability curves + (T,) presence mask.

    Channels match guitar_v2/v4/v6/v7 exactly:
      0:     onset prob
      1:     sustain prob
      2..4:  chord_type [single, 2-chord, 3-chord]
      5..19: state15 (GUITAR_STATES)
      20..26: dir7 (-3..+3 centered at index 3)
    """
    probs = np.zeros((int(target_frames), 27), dtype=np.float32)
    mask = np.zeros(int(target_frames), dtype=np.float32)
    if not ff_notes or target_frames <= 0:
        return probs, mask

    # Default neutral priors on non-covered frames (masked out by `mask` during blending)
    probs[:, 2] = 1.0
    probs[:, 23] = 1.0

    rad_on = int(np.ceil(3.0 * onset_sigma))
    prev_center = None

    for n in ff_notes:
        t_sec = float(n["t"])
        f0 = int(round(t_sec * fps))
        if f0 < 0 or f0 >= target_frames:
            continue
        lanes = [int(f) for f in n.get("lanes", []) if 0 <= int(f) <= 4]
        if not lanes:
            lanes = [0]
        n_frets = len(set(lanes))
        ch_idx = 0 if n_frets <= 1 else (1 if n_frets == 2 else 2)
        st_idx = _frets_to_state15(lanes)

        center = float(sum(lanes)) / len(lanes)
        if prev_center is None:
            d7_idx = 3
        else:
            delta = int(round(center - prev_center))
            d7_idx = int(np.clip(delta + 3, 0, 6))
        prev_center = center

        # Onset Gaussian pulse
        for df in range(-rad_on, rad_on + 1):
            fi = f0 + df
            if 0 <= fi < target_frames:
                g = float(np.exp(-0.5 * (df / onset_sigma) ** 2))
                if g > probs[fi, 0]:
                    probs[fi, 0] = g

        # Sustain span
        dur = float(n.get("dur", 0.0))
        if n.get("is_sustain") and dur > 0.05:
            f1 = min(target_frames, int(round((t_sec + dur) * fps)))
            if f1 > f0:
                probs[f0:f1, 1] = 1.0

        # Attribute window (±attr_radius frames around note so V8 onsets within ±50ms inherit FF2 chord/fret/dir!)
        a0 = max(0, f0 - attr_radius)
        a1 = min(target_frames, f0 + attr_radius + 1)
        for fi in range(a0, a1):
            dist = abs(fi - f0)
            w = float(np.exp(-0.5 * (dist / max(1.0, attr_radius * 0.55)) ** 2))
            if w > mask[fi]:
                mask[fi] = w
                probs[fi, 2:5] = 0.0
                probs[fi, 2 + ch_idx] = 1.0
                probs[fi, 5:20] = 0.0
                probs[fi, 5 + st_idx] = 1.0
                probs[fi, 20:27] = 0.0
                probs[fi, 20 + d7_idx] = 1.0

    return probs, mask


def blend_v8_with_fretformer_probs(
    p1_s: np.ndarray,
    p2_s: np.ndarray,
    ff_probs: np.ndarray,
    ff_mask: np.ndarray,
    *,
    w_on: float = 0.20,
    w_su: float = 0.15,
    w_ch: float = 0.55,
    w_st: float = 0.25,
    w_d7: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Blend Fretformer 2 autoregressive probability curves into V8 p1_s/p2_s, masked to FF2 note neighborhoods."""
    n = min(len(p1_s), len(p2_s), len(ff_probs), len(ff_mask))
    p1 = p1_s[:n].copy()
    p2 = p2_s[:n].copy()
    ff = ff_probs[:n]
    m = ff_mask[:n, None]  # (n, 1) in [0, 1]

    if w_on > 0.0:
        p1[:, 0] = (1.0 - w_on) * p1[:, 0] + w_on * ff[:, 0]
        p2[:, 0] = (1.0 - w_on) * p2[:, 0] + w_on * ff[:, 0]
    if w_su > 0.0:
        p2[:, 1] = (1.0 - w_su) * p2[:, 1] + w_su * ff[:, 1]
    if w_ch > 0.0:
        # Only blend chord/state/dir where Fretformer 2 actually placed a note nearby (`m`)!
        wc = w_ch * m
        p2[:, 2:5] = (1.0 - wc) * p2[:, 2:5] + wc * ff[:, 2:5]
        # Also nudge p1 chord head (channels 2:5 if present — p1 is 15-ch or 27-ch)
        if p1.shape[1] >= 5:
            p1[:, 2:5] = (1.0 - 0.5 * wc) * p1[:, 2:5] + (0.5 * wc) * ff[:, 2:5]
    if w_st > 0.0:
        ws = w_st * m
        p2[:, 5:20] = (1.0 - ws) * p2[:, 5:20] + ws * ff[:, 5:20]
    if w_d7 > 0.0:
        wd = w_d7 * m
        p2[:, 20:27] = (1.0 - wd) * p2[:, 20:27] + wd * ff[:, 20:27]

    return p1, p2


_POWER_CHORDS: list[tuple[int, int]] = [(0, 2), (1, 3), (2, 4)]


def _closest_power_chord(root_fret: int, target_center: float | None = None) -> list[int]:
    """Return the most ergonomic standard Clone Hero power chord (G+Y, R+B, Y+O) for root_fret."""
    f = max(0, min(4, int(root_fret)))
    if f <= 0:
        return [0, 2]
    if f == 1:
        return [1, 3]
    if f == 2:
        if target_center is not None and target_center < 2.0:
            return [0, 2]
        return [2, 4]
    if f == 3:
        return [1, 3]
    return [2, 4]


def _expand_root_to_chord(
    root_fret: int,
    ff_lanes: list[int],
    *,
    allow_triad: bool = False,
    allow_adjacent: bool = False,
) -> list[int]:
    """Expand V8 single-note root into a playable Clone Hero power chord / triad preserving contour."""
    f = max(0, min(4, int(root_fret)))
    ff_s = sorted({int(x) for x in ff_lanes if 0 <= int(x) <= 4})
    span = (ff_s[-1] - ff_s[0]) if len(ff_s) >= 2 else 2

    if allow_triad and len(ff_s) >= 3:
        if f == 0:
            return [0, 2, 4] if span >= 3 else [0, 1, 2]
        if f >= 2:
            return [2, 3, 4]
        return [0, 2, 4]

    if allow_adjacent and span == 1:
        if f == 0:
            return [0, 1]
        if f >= 3:
            return [3, 4]

    return _closest_power_chord(f, target_center=(float(sum(ff_s)) / len(ff_s) if ff_s else None))


def apply_surgical_ff2_chord_rescue(
    v8_notes: list[dict],
    p2_s: np.ndarray,
    ff_notes: list[dict],
    *,
    add_v8_min: float = 0.15,
    tolerance_sec: float = 0.055,
    fps: float = GUITAR_FPS,
) -> list[dict]:
    """V10/V11 Guitar Chord Rescue with strict Clone Hero speed & ergonomics gating.

    Preserves V8 onset timing, sustain, and melodic fret anchor, while rescuing
    missed chords using Fretformer 2 without creating unplayable chord jumps or fast 3-note chords.
    """
    if not v8_notes or not ff_notes:
        return v8_notes
    ns = [dict(n, lanes=list(n["lanes"])) for n in v8_notes]
    ff_t = np.asarray([float(x["t"]) for x in ff_notes], dtype=np.float64)
    n_f = len(p2_s)
    n_tot = len(ns)
    for idx_n, n in enumerate(ns):
        t = float(n["t"])
        ix = int(np.searchsorted(ff_t, t))
        best_j, best_dt = None, tolerance_sec + 1.0
        for j in (ix - 1, ix, ix + 1):
            if 0 <= j < len(ff_t):
                dt = abs(ff_t[j] - t)
                if dt < best_dt:
                    best_dt = dt
                    best_j = j
        if best_j is None or best_dt > tolerance_sec:
            continue
        ff_lanes = [int(x) for x in ff_notes[best_j].get("lanes", []) if 0 <= int(x) <= 4]
        fi = min(n_f - 1, max(0, int(round(t * fps))))
        # V8 chord probability = 1 - p(single) over ±1 frame around onset
        v8_ch_p = float(1.0 - p2_s[max(0, fi - 1) : min(n_f, fi + 2), 2].min())
        dt_prev = (t - float(ns[idx_n - 1]["t"])) if idx_n > 0 else 1.0
        dt_next = (float(ns[idx_n + 1]["t"]) - t) if idx_n + 1 < n_tot else 1.0

        if len(ff_lanes) >= 2 and len(n["lanes"]) == 1 and v8_ch_p >= add_v8_min:
            prev_lanes = ns[idx_n - 1]["lanes"] if idx_n > 0 else []
            is_fast = (dt_prev < 0.145) and (dt_next < 0.145)
            same_as_prev_chord = (
                len(prev_lanes) >= 2
                and n["lanes"][0] in prev_lanes
                and abs(float(n.get("midi", -999)) - float(ns[idx_n - 1].get("midi", -999))) <= 1.2
            )
            if (not is_fast) or same_as_prev_chord:
                if same_as_prev_chord:
                    n["lanes"] = list(prev_lanes)
                else:
                    allow_tri = (dt_prev >= 0.26) and (dt_next >= 0.24)
                    allow_adj = (dt_prev >= 0.22) and (dt_next >= 0.20)
                    n["lanes"] = _expand_root_to_chord(
                        n["lanes"][0], ff_lanes, allow_triad=allow_tri, allow_adjacent=allow_adj
                    )
                n["is_chord"] = len(n["lanes"]) >= 2
        if ff_notes[best_j].get("hopo"):
            n["hopo"] = True
        if ff_notes[best_j].get("tap"):
            n["tap"] = True
    return ns


def enforce_guitar_ergonomics_and_memory(
    notes: list[dict],
    *,
    res: int = 192,
    downbeat_tick: int = 0,
    repeating_sections: list[tuple[int, int, int]] | None = None,
) -> list[dict]:
    """Enforce Clone Hero playable chord transitions + post-rescue riff & section memory."""
    if len(notes) < 2:
        return notes
    out = [dict(n, lanes=sorted({int(f) for f in n["lanes"] if 0 <= int(f) <= 4}) or [0]) for n in notes]

    # 1. Eliminate unplayable rapid chord transitions & awkward shapes
    _LEGAL_FAST_CHORDS = {(0, 2), (1, 3), (2, 4)}
    for i in range(len(out)):
        lanes = out[i]["lanes"]
        if len(lanes) < 2:
            continue
        t_cur = float(out[i]["t"])
        dt_prev = (t_cur - float(out[i - 1]["t"])) if i > 0 else 1.0
        dt_next = (float(out[i + 1]["t"]) - t_cur) if i + 1 < len(out) else 1.0
        prev_lanes = out[i - 1]["lanes"] if i > 0 else []

        # Never keep 3-note chords during rapid chord changes
        if len(lanes) >= 3 and (dt_prev < 0.26 or dt_next < 0.22):
            if lanes != prev_lanes:
                lanes = _closest_power_chord(lanes[0], target_center=float(sum(lanes)) / len(lanes))

        # Eliminate awkward stretches like G+B, R+O, G+O, R+Y, Y+B on fast transitions
        tup = tuple(lanes)
        if len(lanes) == 2 and tup not in _LEGAL_FAST_CHORDS:
            if dt_prev < 0.24 or dt_next < 0.22 or (lanes[-1] - lanes[0]) >= 3 or tup in {(1, 2), (2, 3)}:
                lanes = _closest_power_chord(lanes[0], target_center=float(sum(lanes)) / len(lanes))

        # Smooth impossible rapid chord-to-chord jumps (e.g. G+Y <-> Y+O in < 160ms)
        if len(prev_lanes) >= 2 and lanes != prev_lanes and dt_prev < 0.17:
            c_prev = float(sum(prev_lanes)) / len(prev_lanes)
            c_cur = float(sum(lanes)) / len(lanes)
            if abs(c_cur - c_prev) >= 1.9:
                # Step through the middle power chord (R+B) so the hand moves smoothly
                lanes = [1, 3]
            elif dt_prev < 0.105 and len(lanes) >= 2:
                # Faster than ~140 BPM 16ths changing chord -> single anchor note is far more playable
                lanes = [lanes[0]]

        out[i]["lanes"] = sorted(set(lanes))
        out[i]["is_chord"] = len(out[i]["lanes"]) >= 2

    # 2. Enforce pitch-change anti-repeat on single-note melodic runs (if pitch moved >= 2.0 semitones)
    for i in range(1, len(out)):
        l_prev = out[i - 1]["lanes"]
        l_cur = out[i]["lanes"]
        if len(l_prev) != 1 or len(l_cur) != 1 or l_prev[0] != l_cur[0]:
            continue
        m_prev = out[i - 1].get("midi")
        m_cur = out[i].get("midi")
        if m_prev is None or m_cur is None:
            continue
        dm = float(m_cur) - float(m_prev)
        f = l_cur[0]
        if dm >= 2.0 and f < 4:
            step = 2 if (dm >= 5.0 and f <= 2) else 1
            out[i]["lanes"] = [min(4, f + step)]
        elif dm <= -2.0 and f > 0:
            step = 2 if (dm <= -5.0 and f >= 2) else 1
            out[i]["lanes"] = [max(0, f - step)]

    # 3. Post-rescue riff & repeating-section memory lock (keeps chords + frets identical on repeated sections!)
    has_ticks = all("tick" in n for n in out)
    if has_ticks and res > 0:
        bar_ticks = 4 * res
        by_bar: dict[int, list[int]] = {}
        for idx, n in enumerate(out):
            b = (int(n["tick"]) - downbeat_tick) // bar_ticks
            by_bar.setdefault(b, []).append(idx)

        def _propagate_bar(ba: int, bb: int) -> None:
            ia_list = by_bar.get(ba, [])
            ib_list = by_bar.get(bb, [])
            if len(ia_list) < 2 or len(ib_list) < 2:
                return
            rel_a = [((int(out[ia]["tick"]) - downbeat_tick) % bar_ticks, ia) for ia in ia_list]
            matches: list[tuple[int, int]] = []
            midi_diffs: list[float] = []
            for ib in ib_list:
                tb = (int(out[ib]["tick"]) - downbeat_tick) % bar_ticks
                best_ia, best_dt = None, 28
                for ta, ia in rel_a:
                    d = abs(tb - ta)
                    if d < best_dt:
                        best_dt = d
                        best_ia = ia
                if best_ia is not None:
                    matches.append((best_ia, ib))
                    ma, mb = out[best_ia].get("midi"), out[ib].get("midi")
                    if ma is not None and mb is not None:
                        midi_diffs.append(abs(float(ma) - float(mb)))
            overlap = len(matches) / max(1, max(len(ia_list), len(ib_list)))
            if overlap < 0.72:
                return
            if midi_diffs and float(np.median(midi_diffs)) > 1.2:
                return
            for ia, ib in matches:
                out[ib]["lanes"] = list(out[ia]["lanes"])
                out[ib]["is_chord"] = len(out[ib]["lanes"]) >= 2

        if repeating_sections:
            for bar_a, bar_b, n_bars in repeating_sections:
                for k in range(n_bars):
                    _propagate_bar(bar_a + k, bar_b + k)

    return out


def transfer_fretformer_human_annotations(
    notes: list[dict],
    ff_notes: list[dict],
    tolerance_sec: float = 0.055,
) -> list[dict]:
    """Transfer Fretformer 2's human-authored HOPO and Tap flags onto matched hybrid notes."""
    if not notes or not ff_notes:
        return notes
    ff_t = np.asarray([float(x["t"]) for x in ff_notes], dtype=np.float64)
    for n in notes:
        t = float(n["t"])
        idx = int(np.searchsorted(ff_t, t))
        best_j = None
        best_dt = tolerance_sec + 1.0
        for j in (idx - 1, idx, idx + 1):
            if 0 <= j < len(ff_t):
                dt = abs(ff_t[j] - t)
                if dt < best_dt:
                    best_dt = dt
                    best_j = j
        if best_j is not None and best_dt <= tolerance_sec:
            if ff_notes[best_j].get("hopo"):
                n["hopo"] = True
            if ff_notes[best_j].get("tap"):
                n["tap"] = True
    return notes
