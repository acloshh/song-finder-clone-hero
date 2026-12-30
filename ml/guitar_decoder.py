"""Ergonomic Viterbi/DP guitar chart decoder with logit-calibrated direction, acoustic similarity, and multi-metric evaluation."""
from collections import Counter
import numpy as np

from guitar_config import GUITAR_FPS, GUITAR_SAMPLE_RATE
from metrics import match_onsets, pick_peaks

# 15 playable Expert Guitar Hero / Clone Hero button combinations
GUITAR_STATES: list[tuple[int, ...]] = [
    (0,), (1,), (2,), (3,), (4,),
    (0, 2), (1, 3), (2, 4), (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 2, 4), (0, 1, 2), (2, 3, 4),
]
_STATE_CENTROIDS = np.asarray([sum(s) / len(s) for s in GUITAR_STATES], dtype=np.float32)
_STATE_LOW_FRET = np.asarray([s[0] for s in GUITAR_STATES], dtype=np.float32)
_STATE_SIZES = np.asarray([len(s) for s in GUITAR_STATES], dtype=np.float32)
_STATE_IS_SINGLE = _STATE_SIZES == 1
_STATE_IS_CHORD = _STATE_SIZES >= 2
_STATE_IS_TWO_CHORD = _STATE_SIZES == 2
_STATE_IS_TRIAD = _STATE_SIZES >= 3
_STATE_IS_ERGO_TWO = np.asarray([st in {(0, 2), (1, 3), (2, 4)} for st in GUITAR_STATES], dtype=bool)
_STATE_MASKS = np.zeros((len(GUITAR_STATES), 5), dtype=np.float32)
for _si, _st in enumerate(GUITAR_STATES):
    for _fr in _st:
        _STATE_MASKS[_si, _fr] = 1.0

# Prefer standard Guitar Hero power-chord shapes (G+Y, R+B, Y+O) over awkward adjacent pairs
_POWER_SHAPES = {(0, 2), (1, 3), (2, 4)}
_AWKWARD_SHAPES = {(1, 2), (2, 3)}
_STATE_POWER_BONUS = np.zeros(len(GUITAR_STATES), dtype=np.float32)
_STATE_TRIAD_BONUS = np.zeros(len(GUITAR_STATES), dtype=np.float32)
for _si, _st in enumerate(GUITAR_STATES):
    if _st in _POWER_SHAPES:
        _STATE_POWER_BONUS[_si] = 1.15
    elif _st in _AWKWARD_SHAPES:
        _STATE_POWER_BONUS[_si] = -0.35
    if _st == (0, 2, 4):
        _STATE_TRIAD_BONUS[_si] = 0.40


def compute_quantized_ticks(
    times: list[float] | np.ndarray,
    to_tick,
    to_sec=None,
    fast_eligible: list[bool] | None = None,
    res: int = 192,
    anti_drift_sec: float = 0.036,
    allow_64th: bool = True,
) -> list[int]:
    """Quantize event times to 16ths (with measure-level triplet gating, clean fast-32nds, and 36ms anti-drift)."""
    n = len(times)
    if n == 0:
        return []

    raw_ticks = [max(0.0, float(to_tick(float(t)))) for t in times]
    step16 = res / 4.0   # 48
    step3 = res / 3.0    # 64
    step32 = res / 8.0   # 24
    step64 = res / 16.0  # 12

    # 1. Measure-level Triplet Gating (only allow triplet snapping where a real triplet group exists)
    is_trip_cand = [False] * n
    beat_trip_cnt: Counter[int] = Counter()
    bar_trip_cnt: Counter[int] = Counter()
    for i, rt in enumerate(raw_ticks):
        q16 = round(rt / step16) * step16
        q3 = round(rt / step3) * step3
        q3_mod = int(round(q3)) % res
        is_interior_triplet = abs(q3_mod - 64) <= 2 or abs(q3_mod - 128) <= 2
        if is_interior_triplet and abs(rt - q3) <= 10.0 and abs(rt - q3) < abs(rt - q16) - 8.0 and abs(rt - q16) > 10.0:
            is_trip_cand[i] = True
            b_idx = int(rt // res)
            beat_trip_cnt[b_idx] += 1
            bar_trip_cnt[b_idx // 4] += 1

    # 2. Clean Fast-Fill / Roll Detection (only allow 32nds between confident/rapid consecutive events)
    is_fast = [False] * n
    for i in range(1, n):
        if raw_ticks[i] - raw_ticks[i - 1] < 36.0:
            if fast_eligible is None or (fast_eligible[i] and fast_eligible[i - 1]):
                is_fast[i] = True
                is_fast[i - 1] = True

    qt_list: list[int] = []
    for i, rt in enumerate(raw_ticks):
        q16 = int(round(rt / step16) * step16)
        b_idx = int(rt // res)
        use_triplet = is_trip_cand[i] and (beat_trip_cnt[b_idx] >= 2 or bar_trip_cnt[b_idx // 4] >= 3)
        if is_fast[i]:
            q32 = int(round(rt / step32) * step32)
            qt = q32 if abs(rt - q32) < abs(rt - q16) - 4.0 else q16
        elif use_triplet:
            qt = int(round(rt / step3) * step3)
        else:
            qt = q16

        # 3. Anti-Drift Safety Guard: never drag a well-detected onset > anti_drift_sec away from audio
        if to_sec is not None:
            t_orig = float(times[i])
            err = abs(float(to_sec(qt)) - t_orig)
            if err > anti_drift_sec:
                q32 = int(round(rt / step32) * step32)
                err32 = abs(float(to_sec(q32)) - t_orig)
                if err32 < err:
                    qt, err = q32, err32
                if allow_64th and err > max(0.034, anti_drift_sec - 0.002):
                    q64 = int(round(rt / step64) * step64)
                    if abs(float(to_sec(q64)) - t_orig) < err:
                        qt = q64

        qt_list.append(qt)

    return qt_list


def _extract_guitar_spectral_features(
    guitar_mono: np.ndarray | None,
    onset_times: np.ndarray,
    sr: int = GUITAR_SAMPLE_RATE,
) -> dict | None:
    """Compute octave-free CQT spectral vectors, 12-bin chroma, and consecutive similarity."""
    if guitar_mono is None or len(guitar_mono) < 4096 or len(onset_times) == 0:
        return None
    mono = np.asarray(guitar_mono, dtype=np.float32)
    peak = float(np.max(np.abs(mono)))
    if peak < 1e-4:
        return None

    import librosa  # lazy import keeps training/lightweight utilities fast unless pitch audio is provided

    cqt_hop = 512  # power-of-2 hop required by librosa.cqt multirate filterbank
    cqt_fps = sr / float(cqt_hop)
    fmin = float(librosa.note_to_hz("E2"))
    C = np.abs(
        librosa.cqt(
            y=mono / peak,
            sr=sr,
            hop_length=cqt_hop,
            fmin=fmin,
            n_bins=60,
            bins_per_octave=12,
        )
    ).astype(np.float32)
    t_cqt = C.shape[1]
    if t_cqt == 0:
        return None

    n = len(onset_times)
    spec_u = np.zeros((n, 60), dtype=np.float32)
    chroma = np.zeros((n, 12), dtype=np.float32)
    sim_prev = np.zeros(n, dtype=np.float32)
    chroma_sim_prev = np.zeros(n, dtype=np.float32)

    for i, t_i in enumerate(onset_times):
        t_val = float(t_i)
        nxt_t = float(onset_times[i + 1]) if i + 1 < n else t_val + 0.25
        w_start = t_val + 0.012
        w_end = max(w_start + 0.015, min(nxt_t - 0.015, t_val + 0.12))
        c0 = min(t_cqt - 1, max(0, int(round(w_start * cqt_fps))))
        c1 = min(t_cqt, max(c0 + 1, int(round(w_end * cqt_fps))))
        spec = C[:, c0:c1].mean(axis=1)

        spec_u[i] = spec / (float(np.linalg.norm(spec)) + 1e-6)
        chr_vec = spec[:48].reshape(4, 12).sum(axis=0)
        chroma[i] = chr_vec / (float(np.linalg.norm(chr_vec)) + 1e-6)

        if i > 0:
            sim_prev[i] = float(np.dot(spec_u[i], spec_u[i - 1]))
            chroma_sim_prev[i] = float(np.dot(chroma[i], chroma[i - 1]))

    return {
        "spec_u": spec_u,
        "chroma": chroma,
        "sim_prev": sim_prev,
        "chroma_sim_prev": chroma_sim_prev,
    }


def _contradicts_dir(dir_logits: np.ndarray, dc: float) -> bool:
    s = np.sort(dir_logits)
    if float(s[2] - s[1]) < 0.6:
        return False
    pred_d = int(np.argmax(dir_logits)) - 1  # -1: down, 0: same, 1: up
    if pred_d == 1:
        return dc <= 0.25
    if pred_d == -1:
        return dc >= -0.25
    return abs(dc) > 0.35


def _apply_motif_consistency(
    state_seq: np.ndarray,
    times: np.ndarray,
    spec_u: np.ndarray,
    is_chord_seq: np.ndarray,
    l_dir_seq: np.ndarray,
    is_triad_seq: np.ndarray | None = None,
) -> np.ndarray:
    """Align repeated identical acoustic motifs within each phrase unless confident neural direction opposes it."""
    n = len(state_seq)
    if n < 3:
        return state_seq.copy()

    out = state_seq.copy()
    phrases: list[tuple[int, int]] = []
    phrase_start = 0
    for i in range(1, n):
        if times[i] - times[i - 1] >= 1.0:
            phrases.append((phrase_start, i))
            phrase_start = i
    phrases.append((phrase_start, n))

    for p0, p1 in phrases:
        for i in range(p0, p1):
            ti = float(times[i])
            ch_i = bool(is_chord_seq[i])
            lo_j = max(p0, i - 12)
            hi_j = min(p1, i + 13)
            matches: list[int] = []
            for j in range(lo_j, hi_j):
                if bool(is_chord_seq[j]) != ch_i:
                    continue
                if abs(float(times[j]) - ti) > 8.0:
                    continue
                if float(np.dot(spec_u[i], spec_u[j])) >= 0.92:
                    matches.append(int(out[j]))
            if len(matches) < 3:
                continue

            top = Counter(matches).most_common(2)
            maj_s, maj_cnt = top[0]
            if len(top) > 1 and maj_cnt <= top[1][1]:
                continue
            if maj_s == int(out[i]):
                continue
            if is_triad_seq is not None and not is_triad_seq[i] and _STATE_IS_TRIAD[maj_s]:
                continue

            new_c = float(_STATE_CENTROIDS[maj_s])
            if i > p0 and _contradicts_dir(l_dir_seq[i], new_c - float(_STATE_CENTROIDS[out[i - 1]])):
                continue
            if i + 1 < p1 and _contradicts_dir(l_dir_seq[i + 1], float(_STATE_CENTROIDS[out[i + 1]]) - new_c):
                continue
            out[i] = maj_s

    return out


def decode_guitar_probs(
    probs: np.ndarray,
    to_tick=None,
    duration: float | None = None,
    sensitivity: int = 2,
    res: int = 192,
    fps: float = GUITAR_FPS,
    onset_th: float = 0.48,
    sustain_th: float = 0.48,
    to_sec=None,
    guitar_mono: np.ndarray | None = None,
    w_chord: float = 3.5,
    chord_th: float = 0.42,
) -> list[dict]:
    """Decode (T, 11) guitar probs with logit-calibrated direction, chord unbiasing & octave-free similarity."""
    if len(probs) < 3:
        return []

    sens = max(0, min(3, int(sensitivity)))
    sens_off = [0.09, 0.04, 0.0, -0.06][sens]
    th = min(0.85, max(0.25, float(onset_th) + sens_off))
    min_gap = 4 if sens >= 2 else 6
    times = pick_peaks(probs[:, 0], th, min_gap_frames=min_gap, fps=fps)
    if duration is not None:
        times = times[times < duration - 0.05]
    if len(times) == 0:
        return []

    n_frames = len(probs)
    if to_tick is not None:
        qt_list = compute_quantized_ticks(times, to_tick=to_tick, to_sec=to_sec, res=res)
        by_tick: dict[int, tuple[float, float]] = {}
        for qt, t in zip(qt_list, times):
            f = min(n_frames - 1, max(0, int(round(float(t) * fps))))
            strength = float(probs[f, 0])
            prev = by_tick.get(qt)
            if prev is None or strength > prev[1]:
                by_tick[qt] = (float(t), strength)
        items = [(qt, by_tick[qt][0]) for qt in sorted(by_tick.keys())]
    else:
        items = [(int(round(float(t) * fps)), float(t)) for t in times]

    if not items:
        return []

    n_notes = len(items)
    item_times = np.asarray([it[1] for it in items], dtype=np.float64)
    spec_feats = _extract_guitar_spectral_features(guitar_mono, item_times, sr=GUITAR_SAMPLE_RATE)

    n_states = len(GUITAR_STATES)
    eps = 1e-3
    emissions = np.zeros((n_notes, n_states), dtype=np.float32)
    log_dir_seq = np.zeros((n_notes, 3), dtype=np.float32)
    l_dir_seq = np.zeros((n_notes, 3), dtype=np.float32)
    frames_seq = np.zeros(n_notes, dtype=np.int32)
    is_chord_seq = np.zeros(n_notes, dtype=bool)
    is_triad_seq = np.zeros(n_notes, dtype=bool)

    for i, t_sec in enumerate(item_times):
        f = min(n_frames - 1, max(0, int(round(float(t_sec) * fps))))
        frames_seq[i] = f
        f_lo = max(0, f - 1)
        f_hi = min(n_frames - 1, f + 1)

        p_chord_peak = float(0.6 * probs[f, 1] + 0.2 * probs[f_lo, 1] + 0.2 * probs[f_hi, 1])
        p_raw = float(np.clip(p_chord_peak, 1e-4, 1.0 - 1e-4))
        p_chord_cal = p_raw / (p_raw + w_chord * (1.0 - p_raw))

        dt_prev = float(item_times[i] - item_times[i - 1]) if i > 0 else 1.0
        dt_next = float(item_times[i + 1] - item_times[i]) if i + 1 < n_notes else 1.0

        # Gameplay chord gating: suppress fast shredding chords unless confident repeated strum
        if dt_prev < 0.145 and dt_next < 0.145:
            same_strum = spec_feats is not None and float(spec_feats["sim_prev"][i]) >= 0.88
            allow_chord = (p_raw >= 0.84) and same_strum
        else:
            allow_chord = p_chord_cal >= chord_th

        is_chord = bool(allow_chord)
        is_triad = bool(is_chord and p_raw >= 0.88 and dt_prev >= 0.30 and dt_next >= 0.28)
        is_chord_seq[i] = is_chord
        is_triad_seq[i] = is_triad

        # Undo sigmoid compression on direction (8:11) & frets (3:8) via log-odds
        p_dir_raw = np.clip(
            0.6 * probs[f, 8:11] + 0.2 * probs[f_lo, 8:11] + 0.2 * probs[f_hi, 8:11],
            eps,
            1.0 - eps,
        )
        l_dir = np.log(p_dir_raw / (1.0 - p_dir_raw)).astype(np.float32)
        l_dir_seq[i] = l_dir
        scaled = l_dir / 0.70
        m_sc = float(np.max(scaled))
        log_dir_seq[i] = (scaled - m_sc) - float(np.log(np.sum(np.exp(scaled - m_sc))))

        p_frets = np.clip(
            0.6 * probs[f, 3:8] + 0.2 * probs[f_lo, 3:8] + 0.2 * probs[f_hi, 3:8],
            eps,
            1.0 - eps,
        )
        l_frets = np.log(p_frets / (1.0 - p_frets)).astype(np.float32)
        l_frets = l_frets - float(l_frets.mean())
        score = ((_STATE_MASKS @ l_frets) / _STATE_SIZES * 0.75).astype(np.float32)

        if not is_chord:
            score[~_STATE_IS_SINGLE] = -1e4
        elif not is_triad:
            score[~_STATE_IS_TWO_CHORD] = -1e4
            score += _STATE_POWER_BONUS
        else:
            score[_STATE_IS_SINGLE] = -1e4
            score += _STATE_POWER_BONUS + _STATE_TRIAD_BONUS

        emissions[i] = score

    # Pairwise transition geometry: shape (n_states_prev, n_states_curr)
    cent_diff = _STATE_CENTROIDS[None, :] - _STATE_CENTROIDS[:, None]
    pair_dir = np.where(cent_diff <= -0.35, 0, np.where(cent_diff >= 0.35, 2, 1))
    abs_jump = np.abs(cent_diff)
    same_state = np.eye(n_states, dtype=np.float32)
    same_low_fret = (_STATE_LOW_FRET[:, None] == _STATE_LOW_FRET[None, :]).astype(np.float32)
    both_chords = _STATE_IS_CHORD[:, None] & _STATE_IS_CHORD[None, :]
    single_chord_pair = (_STATE_IS_SINGLE[:, None] & _STATE_IS_CHORD[None, :]) | (
        _STATE_IS_CHORD[:, None] & _STATE_IS_SINGLE[None, :]
    )

    dp = np.zeros((n_notes, n_states), dtype=np.float32)
    back = np.zeros((n_notes, n_states), dtype=np.int32)
    dp[0] = emissions[0]

    for i in range(1, n_notes):
        dt = max(0.02, float(item_times[i] - item_times[i - 1]))
        trans = log_dir_seq[i][pair_dir] * 1.9

        if (
            spec_feats is not None
            and float(spec_feats["sim_prev"][i]) >= 0.86
            and float(spec_feats["chroma_sim_prev"][i]) >= 0.88
        ):
            rep = float(np.clip((float(spec_feats["sim_prev"][i]) - 0.84) / 0.14, 0.0, 1.0))
            if bool(is_chord_seq[i] == is_chord_seq[i - 1]):
                trans += same_state * (2.4 * rep) - (0.8 * rep) * abs_jump
            else:
                trans += single_chord_pair * same_low_fret * (1.8 * rep)

        jump_pen = np.zeros_like(abs_jump)
        if dt < 0.14:
            jump_pen -= np.maximum(0.0, abs_jump - 2.0) * 2.2
        elif dt < 0.25:
            jump_pen -= np.maximum(0.0, abs_jump - 3.0) * 1.0
        if dt < 0.24:
            jump_pen -= both_chords * np.maximum(0.0, abs_jump - 1.5) * 1.2

        scores = dp[i - 1][:, None] + trans + jump_pen
        best_prev = np.argmax(scores, axis=0)
        dp[i] = scores[best_prev, np.arange(n_states)] + emissions[i]
        back[i] = best_prev

    state_seq = np.zeros(n_notes, dtype=np.int32)
    state_seq[-1] = int(np.argmax(dp[-1]))
    for i in range(n_notes - 2, -1, -1):
        state_seq[i] = back[i + 1, state_seq[i + 1]]

    if spec_feats is not None:
        state_seq = _apply_motif_consistency(
            state_seq,
            item_times,
            spec_feats["spec_u"],
            is_chord_seq,
            l_dir_seq,
            is_triad_seq=is_triad_seq,
        )

    # Build final notes + sustains from probs[:, 2]
    notes: list[dict] = []
    for i, (qt_or_f, t_sec) in enumerate(items):
        lanes = list(GUITAR_STATES[int(state_seq[i])])
        f0 = int(frames_seq[i])
        nxt_t = items[i + 1][1] if i + 1 < n_notes else (t_sec + 2.0)
        max_f = min(n_frames, int(round((nxt_t - 0.04) * fps)))
        sust_end_f = f0
        if max_f > f0 + 12:
            for f in range(f0 + 4, max_f):
                if probs[f, 2] >= sustain_th:
                    sust_end_f = f
                elif f > f0 + 6:
                    break

        if to_tick is not None:
            tick = int(qt_or_f)
            nxt_tick = int(items[i + 1][0]) if i + 1 < n_notes else tick + 4 * res
            gap = nxt_tick - tick
            note_len = 0
            if sust_end_f > f0 + 10 and gap >= res:
                raw_len = max(0.0, float(to_tick(sust_end_f / fps)) - tick)
                q_len = int((min(raw_len, gap - res / 4.0) // (res / 4.0)) * (res / 4.0))
                if q_len >= res // 2:
                    note_len = q_len
            notes.append({"tick": tick, "t": t_sec, "lanes": lanes, "len": note_len})
        else:
            dur = max(0.0, (sust_end_f - f0) / fps) if sust_end_f > f0 + 12 else 0.0
            notes.append({"t": t_sec, "lanes": lanes, "dur": dur, "is_sustain": dur >= 0.22})

    return notes


def _score_matched_guitar_pairs(
    song_preds_list: list[list[dict]],
    song_refs_list: list[list[dict]],
    tolerance_sec: float = 0.050,
) -> dict:
    tp_on = fp_on = fn_on = 0
    tp_ch = fp_ch = fn_ch = 0
    tp_su = fp_su = fn_su = 0
    fret_exact = 0
    fret_jacc_sum = 0.0
    dir_ok = 0
    dir_tot = 0

    for preds, refs in zip(song_preds_list, song_refs_list):
        pred_t = np.asarray([p["t"] for p in preds], dtype=np.float64)
        ref_t = np.asarray([r["t"] for r in refs], dtype=np.float64)

        tp, fp, fn = match_onsets(pred_t, ref_t, tolerance_sec=tolerance_sec)
        tp_on += tp
        fp_on += fp
        fn_on += fn

        i = j = 0
        matched_pairs = []
        while i < len(preds) and j < len(refs):
            diff = preds[i]["t"] - refs[j]["t"]
            if abs(diff) <= tolerance_sec:
                matched_pairs.append((preds[i], refs[j]))
                i += 1
                j += 1
            elif diff < -tolerance_sec:
                i += 1
            else:
                j += 1

        for k, (pr, rf) in enumerate(matched_pairs):
            p_set = set(pr["lanes"])
            r_set = set(rf["frets"])
            if p_set == r_set:
                fret_exact += 1
            fret_jacc_sum += len(p_set & r_set) / max(1, len(p_set | r_set))

            p_ch = len(p_set) >= 2
            r_ch = bool(rf["is_chord"])
            if p_ch and r_ch:
                tp_ch += 1
            elif p_ch and not r_ch:
                fp_ch += 1
            elif not p_ch and r_ch:
                fn_ch += 1

            p_su = bool(pr.get("is_sustain"))
            r_su = bool(rf.get("is_sustain"))
            if p_su and r_su:
                tp_su += 1
            elif p_su and not r_su:
                fp_su += 1
            elif not p_su and r_su:
                fn_su += 1

            if k > 0:
                prev_pr, prev_rf = matched_pairs[k - 1]
                pc = sum(pr["lanes"]) / len(pr["lanes"]) - sum(prev_pr["lanes"]) / len(prev_pr["lanes"])
                rc = sum(rf["frets"]) / len(rf["frets"]) - sum(prev_rf["frets"]) / len(prev_rf["frets"])
                pd = -1 if pc <= -0.35 else (1 if pc >= 0.35 else 0)
                rd = -1 if rc <= -0.35 else (1 if rc >= 0.35 else 0)
                dir_tot += 1
                if pd == rd:
                    dir_ok += 1

    def _f1(tp, fp, fn):
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        return round(p, 4), round(r, 4), round(f1, 4)

    on_p, on_r, on_f1 = _f1(tp_on, fp_on, fn_on)
    _, _, ch_f1 = _f1(tp_ch, fp_ch, fn_ch)
    _, _, su_f1 = _f1(tp_su, fp_su, fn_su)
    return {
        "onset_f1": on_f1,
        "onset_precision": on_p,
        "onset_recall": on_r,
        "chord_f1": ch_f1,
        "sustain_f1": su_f1,
        "dir_acc": round(dir_ok / max(1, dir_tot), 4),
        "fret_exact": round(fret_exact / max(1, tp_on), 4),
        "fret_jaccard": round(fret_jacc_sum / max(1, tp_on), 4),
    }


def evaluate_guitar_predictions(
    song_probs_list: list[np.ndarray],
    song_refs_list: list[list[dict]],
    onset_th: float = 0.48,
    fps: float = GUITAR_FPS,
    tolerance_sec: float = 0.050,
) -> dict:
    """Evaluate Onset F1, Chord F1, Sustain F1, Fret Exact/Jaccard, and Direction Accuracy (v1)."""
    preds_all = [
        decode_guitar_probs(probs, to_tick=None, sensitivity=2, fps=fps, onset_th=onset_th)
        for probs in song_probs_list
    ]
    return _score_matched_guitar_pairs(preds_all, song_refs_list, tolerance_sec=tolerance_sec)


def _viterbi_decode_v2(
    emissions: np.ndarray,
    log_delta7_seq: np.ndarray,
    item_times: np.ndarray,
    is_chord_seq: np.ndarray,
    sim_prev: np.ndarray | None,
    chroma_sim_prev: np.ndarray | None,
    delta_mat_idx: np.ndarray,
    extra_anchor: np.ndarray | None = None,
    log_dir1_seq: np.ndarray | None = None,
    delta7_weight: float = 1.6,
    dir1_weight: float = 0.0,
) -> np.ndarray:
    n_notes, n_states = emissions.shape
    eff_em = emissions + extra_anchor if extra_anchor is not None else emissions

    cent_diff = _STATE_CENTROIDS[None, :] - _STATE_CENTROIDS[:, None]
    pair_dir = (
        np.where(cent_diff <= -0.35, 0, np.where(cent_diff >= 0.35, 2, 1))
        if (log_dir1_seq is not None and dir1_weight != 0.0)
        else None
    )
    abs_jump = np.abs(cent_diff)
    same_state = np.eye(n_states, dtype=np.float32)
    same_low_fret = (_STATE_LOW_FRET[:, None] == _STATE_LOW_FRET[None, :]).astype(np.float32)
    both_chords = _STATE_IS_CHORD[:, None] & _STATE_IS_CHORD[None, :]
    single_chord_pair = (_STATE_IS_SINGLE[:, None] & _STATE_IS_CHORD[None, :]) | (
        _STATE_IS_CHORD[:, None] & _STATE_IS_SINGLE[None, :]
    )

    dp = np.zeros((n_notes, n_states), dtype=np.float32)
    back = np.zeros((n_notes, n_states), dtype=np.int32)
    dp[0] = eff_em[0]

    for i in range(1, n_notes):
        dt = max(0.02, float(item_times[i] - item_times[i - 1]))
        trans = log_delta7_seq[i][delta_mat_idx] * delta7_weight
        if pair_dir is not None and log_dir1_seq is not None:
            trans = trans + log_dir1_seq[i][pair_dir] * dir1_weight

        if sim_prev is not None and chroma_sim_prev is not None:
            if float(sim_prev[i]) >= 0.86 and float(chroma_sim_prev[i]) >= 0.88:
                rep = float(np.clip((float(sim_prev[i]) - 0.84) / 0.14, 0.0, 1.0))
                if bool(is_chord_seq[i] == is_chord_seq[i - 1]):
                    trans += same_state * (2.2 * rep) - (0.75 * rep) * abs_jump
                else:
                    trans += single_chord_pair * same_low_fret * (1.7 * rep)

        jump_pen = np.zeros_like(abs_jump)
        if dt < 0.14:
            jump_pen -= np.maximum(0.0, abs_jump - 2.0) * 2.2
        elif dt < 0.25:
            jump_pen -= np.maximum(0.0, abs_jump - 3.0) * 1.0
        if dt < 0.24:
            jump_pen -= both_chords * np.maximum(0.0, abs_jump - 1.5) * 1.2

        scores = dp[i - 1][:, None] + trans + jump_pen
        best_prev = np.argmax(scores, axis=0)
        dp[i] = scores[best_prev, np.arange(n_states)] + eff_em[i]
        back[i] = best_prev

    state_seq = np.zeros(n_notes, dtype=np.int32)
    state_seq[-1] = int(np.argmax(dp[-1]))
    for i in range(n_notes - 2, -1, -1):
        state_seq[i] = back[i + 1, state_seq[i + 1]]
    return state_seq


def _apply_songwide_riff_lock(
    state_seq: np.ndarray,
    emissions: np.ndarray,
    log_delta7_seq: np.ndarray,
    items: list[tuple[int, float]],
    chroma: np.ndarray,
    is_chord_seq: np.ndarray,
    is_triad_seq: np.ndarray,
    sim_prev: np.ndarray,
    chroma_sim_prev: np.ndarray,
    delta_mat_idx: np.ndarray,
    res: int = 192,
    downbeat_tick: int = 0,
    log_dir1_seq: np.ndarray | None = None,
    delta7_weight: float = 1.6,
    dir1_weight: float = 0.0,
) -> np.ndarray:
    """Lock repeated 4-beat verse/chorus bars to their first canonical decoded fret pattern."""
    bar_ticks = 4 * res
    bars: dict[int, list[int]] = {}
    for idx, (qt, _) in enumerate(items):
        b_idx = (int(qt) - downbeat_tick) // bar_ticks
        bars.setdefault(b_idx, []).append(idx)

    # Build L2-normalized chroma fingerprint per bar with >= 4 notes
    bar_keys = sorted(bars.keys())
    bar_chroma: dict[int, np.ndarray] = {}
    for b_idx in bar_keys:
        idxs = bars[b_idx]
        if len(idxs) < 4:
            continue
        vec = chroma[idxs].mean(axis=0)
        vec = vec / (float(np.linalg.norm(vec)) + 1e-6)
        bar_chroma[b_idx] = vec

    if len(bar_chroma) < 2:
        return state_seq

    anchor = np.zeros_like(emissions)
    matched_any = False
    valid_bars = sorted(bar_chroma.keys())
    for pos_b, b_idx in enumerate(valid_bars):
        idxs_b = bars[b_idx]
        n_b = len(idxs_b)
        vec_b = bar_chroma[b_idx]
        best_a = None
        best_sim = 0.91
        for a_idx in valid_bars[:pos_b]:
            if a_idx + 1 >= b_idx:
                # Allow consecutive riff repetition too! Just skip self.
                pass
            n_a = len(bars[a_idx])
            if abs(n_a - n_b) > max(1, int(round(0.15 * max(n_a, n_b)))):
                continue
            sim = float(np.dot(vec_b, bar_chroma[a_idx]))
            if sim >= best_sim:
                best_sim = sim
                best_a = a_idx
        if best_a is None:
            continue

        idxs_a = bars[best_a]
        rel_a = [((int(items[ia][0]) - downbeat_tick) % bar_ticks, ia) for ia in idxs_a]
        for ib in idxs_b:
            tb = (int(items[ib][0]) - downbeat_tick) % bar_ticks
            best_ia = None
            best_dt = 25  # +-24 ticks (1/32nd note tolerance)
            for ta, ia in rel_a:
                dt = abs(tb - ta)
                if dt < best_dt:
                    best_dt = dt
                    best_ia = ia
            if best_ia is None:
                continue
            st_a = int(state_seq[best_ia])
            if bool(is_chord_seq[ib]) != bool(_STATE_IS_CHORD[st_a]):
                continue
            if not is_triad_seq[ib] and _STATE_IS_TRIAD[st_a]:
                continue
            anchor[ib, st_a] += 1.1
            matched_any = True

    if not matched_any:
        return state_seq

    item_times = np.asarray([it[1] for it in items], dtype=np.float64)
    return _viterbi_decode_v2(
        emissions=emissions,
        log_delta7_seq=log_delta7_seq,
        item_times=item_times,
        is_chord_seq=is_chord_seq,
        sim_prev=sim_prev,
        chroma_sim_prev=chroma_sim_prev,
        delta_mat_idx=delta_mat_idx,
        extra_anchor=anchor,
        log_dir1_seq=log_dir1_seq,
        delta7_weight=delta7_weight,
        dir1_weight=dir1_weight,
    )


def _extract_sustains_and_notes(
    items: list[tuple[int, float]],
    state_seq: np.ndarray,
    frames_seq: np.ndarray,
    sustain_probs: np.ndarray,
    to_tick=None,
    res: int = 192,
    fps: float = GUITAR_FPS,
    sustain_th: float = 0.48,
    use_v7_sustain: bool = False,
    bp_sustain_end: np.ndarray | None = None,
    guitar_mono: np.ndarray | None = None,
    sustain_off_delta: float = 0.12,
) -> list[dict]:
    """Attach quantized/raw sustains and build decoded note dicts."""
    n_notes = len(items)
    n_frames = len(sustain_probs)
    sust_curve = sustain_probs
    if use_v7_sustain and n_frames >= 3:
        k3 = np.ones(3, dtype=np.float32) / 3.0
        sust_curve = np.convolve(np.asarray(sustain_probs, dtype=np.float32), k3, mode="same")

    off_th = max(0.25, float(sustain_th) - float(sustain_off_delta))
    notes: list[dict] = []
    for i, (qt_or_f, t_sec) in enumerate(items):
        lanes = list(GUITAR_STATES[int(state_seq[i])])
        f0 = int(frames_seq[i])
        nxt_t = items[i + 1][1] if i + 1 < n_notes else (t_sec + 2.0)
        max_f = min(n_frames, int(round((nxt_t - 0.04) * fps)))
        sust_end_f = f0
        if max_f > f0 + 12:
            if use_v7_sustain:
                low_streak = 0
                active_cnt = 0
                for f in range(f0 + 4, max_f):
                    val = float(sust_curve[f])
                    if val >= sustain_th:
                        active_cnt += 1
                    if val >= off_th:
                        sust_end_f = f
                        low_streak = 0
                    else:
                        low_streak += 1
                        if f > f0 + 6 and low_streak >= 2:
                            break
                if active_cnt < 2:
                    sust_end_f = f0
            else:
                for f in range(f0 + 4, max_f):
                    if sust_curve[f] >= sustain_th:
                        sust_end_f = f
                    elif f > f0 + 6:
                        break

        if to_tick is not None:
            tick = int(qt_or_f)
            nxt_tick = int(items[i + 1][0]) if i + 1 < n_notes else tick + 4 * res
            gap = nxt_tick - tick
            note_len = 0
            if sust_end_f > f0 + 10 and gap >= res:
                raw_len = max(0.0, float(to_tick(sust_end_f / fps)) - tick)
                q_len = int((min(raw_len, gap - res / 4.0) // (res / 4.0)) * (res / 4.0))
                if q_len >= res // 2:
                    note_len = q_len
            notes.append({"tick": tick, "t": t_sec, "lanes": lanes, "len": note_len})
        else:
            dur = max(0.0, (sust_end_f - f0) / fps) if sust_end_f > f0 + 12 else 0.0
            notes.append({"t": t_sec, "lanes": lanes, "dur": dur, "is_sustain": dur >= 0.22})
    return notes


def decode_guitar_v2_probs(
    probs_27: np.ndarray,
    to_tick=None,
    duration: float | None = None,
    sensitivity: int = 2,
    res: int = 192,
    fps: float = GUITAR_FPS,
    onset_th: float = 0.45,
    sustain_th: float = 0.48,
    to_sec=None,
    guitar_mono: np.ndarray | None = None,
    beats: list[float] | None = None,
    downbeat_tick: int = 0,
) -> list[dict]:
    """Decode calibrated (T, 27) GuitarNetV2 probs with exact delta_7 transitions & song-wide riff lock."""
    if len(probs_27) < 3:
        return []

    sens = max(0, min(3, int(sensitivity)))
    sens_off = [0.09, 0.04, 0.0, -0.06][sens]
    th = min(0.85, max(0.25, float(onset_th) + sens_off))
    min_gap = 4 if sens >= 2 else 6
    times = pick_peaks(probs_27[:, 0], th, min_gap_frames=min_gap, fps=fps)
    if duration is not None:
        times = times[times < duration - 0.05]
    if len(times) == 0:
        return []

    n_frames = len(probs_27)
    if to_tick is not None:
        qt_list = compute_quantized_ticks(times, to_tick=to_tick, to_sec=to_sec, res=res)
        by_tick: dict[int, tuple[float, float]] = {}
        for qt, t in zip(qt_list, times):
            f = min(n_frames - 1, max(0, int(round(float(t) * fps))))
            strength = float(probs_27[f, 0])
            prev = by_tick.get(qt)
            if prev is None or strength > prev[1]:
                by_tick[qt] = (float(t), strength)
        items = [(qt, by_tick[qt][0]) for qt in sorted(by_tick.keys())]
    else:
        items = [(int(round(float(t) * fps)), float(t)) for t in times]

    if not items:
        return []

    n_notes = len(items)
    item_times = np.asarray([it[1] for it in items], dtype=np.float64)
    spec_feats = _extract_guitar_spectral_features(guitar_mono, item_times, sr=GUITAR_SAMPLE_RATE)

    n_states = len(GUITAR_STATES)
    eps = 1e-4
    emissions = np.zeros((n_notes, n_states), dtype=np.float32)
    log_delta7_seq = np.zeros((n_notes, 7), dtype=np.float32)
    l_dir_seq = np.zeros((n_notes, 3), dtype=np.float32)
    frames_seq = np.zeros(n_notes, dtype=np.int32)
    is_chord_seq = np.zeros(n_notes, dtype=bool)
    is_triad_seq = np.zeros(n_notes, dtype=bool)

    for i, t_sec in enumerate(item_times):
        f = min(n_frames - 1, max(0, int(round(float(t_sec) * fps))))
        frames_seq[i] = f
        f_lo = max(0, f - 1)
        f_hi = min(n_frames - 1, f + 1)

        p_ct = np.clip(0.6 * probs_27[f, 2:5] + 0.2 * probs_27[f_lo, 2:5] + 0.2 * probs_27[f_hi, 2:5], eps, 1.0)
        p_ct = p_ct / float(p_ct.sum())
        p_s15 = np.clip(0.6 * probs_27[f, 5:20] + 0.2 * probs_27[f_lo, 5:20] + 0.2 * probs_27[f_hi, 5:20], eps, 1.0)
        p_s15 = p_s15 / float(p_s15.sum())
        p_d7 = np.clip(0.6 * probs_27[f, 20:27] + 0.2 * probs_27[f_lo, 20:27] + 0.2 * probs_27[f_hi, 20:27], eps, 1.0)
        p_d7 = p_d7 / float(p_d7.sum())

        log_delta7_seq[i] = np.log(p_d7).astype(np.float32)
        p_down = float(p_d7[0:3].sum())
        p_same = float(p_d7[3])
        p_up = float(p_d7[4:7].sum())
        l_dir_seq[i] = np.log(np.clip([p_down, p_same, p_up], eps, 1.0)).astype(np.float32)

        dt_prev = float(item_times[i] - item_times[i - 1]) if i > 0 else 1.0
        dt_next = float(item_times[i + 1] - item_times[i]) if i + 1 < n_notes else 1.0

        p_single, p_two, p_tri = float(p_ct[0]), float(p_ct[1]), float(p_ct[2])
        p_any_chord = p_two + p_tri
        if dt_prev < 0.145 and dt_next < 0.145:
            same_strum = spec_feats is not None and float(spec_feats["sim_prev"][i]) >= 0.88
            allow_chord = (p_any_chord >= 0.78) and same_strum
        else:
            allow_chord = p_any_chord > max(p_single, 0.48)

        is_chord = bool(allow_chord)
        is_triad = bool(is_chord and p_tri >= 0.55 and dt_prev >= 0.28 and dt_next >= 0.25)
        is_chord_seq[i] = is_chord
        is_triad_seq[i] = is_triad

        score = np.log(p_s15).astype(np.float32)
        if not is_chord:
            score[~_STATE_IS_SINGLE] = -1e4
        elif not is_triad:
            score[~_STATE_IS_TWO_CHORD] = -1e4
            score += _STATE_POWER_BONUS * 0.55
        else:
            score[_STATE_IS_SINGLE] = -1e4
            score += _STATE_POWER_BONUS * 0.55 + _STATE_TRIAD_BONUS * 0.5

        emissions[i] = score

    cent_diff = _STATE_CENTROIDS[None, :] - _STATE_CENTROIDS[:, None]
    delta_mat_idx = np.clip(np.round(cent_diff), -3, 3).astype(np.int32) + 3

    sim_prev = spec_feats["sim_prev"] if spec_feats is not None else None
    chroma_sim_prev = spec_feats["chroma_sim_prev"] if spec_feats is not None else None

    state_seq = _viterbi_decode_v2(
        emissions=emissions,
        log_delta7_seq=log_delta7_seq,
        item_times=item_times,
        is_chord_seq=is_chord_seq,
        sim_prev=sim_prev,
        chroma_sim_prev=chroma_sim_prev,
        delta_mat_idx=delta_mat_idx,
    )

    if to_tick is not None and beats is not None and spec_feats is not None:
        state_seq = _apply_songwide_riff_lock(
            state_seq=state_seq,
            emissions=emissions,
            log_delta7_seq=log_delta7_seq,
            items=items,
            chroma=spec_feats["chroma"],
            is_chord_seq=is_chord_seq,
            is_triad_seq=is_triad_seq,
            sim_prev=spec_feats["sim_prev"],
            chroma_sim_prev=spec_feats["chroma_sim_prev"],
            delta_mat_idx=delta_mat_idx,
            res=res,
            downbeat_tick=downbeat_tick,
        )

    if spec_feats is not None:
        state_seq = _apply_motif_consistency(
            state_seq,
            item_times,
            spec_feats["spec_u"],
            is_chord_seq,
            l_dir_seq,
            is_triad_seq=is_triad_seq,
        )

    return _extract_sustains_and_notes(
        items=items,
        state_seq=state_seq,
        frames_seq=frames_seq,
        sustain_probs=probs_27[:, 1],
        to_tick=to_tick,
        res=res,
        fps=fps,
        sustain_th=sustain_th,
    )


_SHARP_CQT_CACHE: dict[tuple, tuple[np.ndarray, float]] = {}


def _extract_sharp_harmonic_cqt(
    guitar_mono: np.ndarray | None,
    onset_times: np.ndarray,
    bpo: int = 24,
    med_k: int = 11,
    sr: int = GUITAR_SAMPLE_RATE,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute sharpened 24-bin/oct log-CQT harmonic-comb vectors (EQ-invariant) and 12-bin chroma."""
    if guitar_mono is None or len(guitar_mono) < 4096 or len(onset_times) == 0:
        return None
    mono = np.asarray(guitar_mono, dtype=np.float32)
    peak = float(np.max(np.abs(mono)))
    if peak < 1e-4:
        return None

    import librosa
    from scipy.ndimage import median_filter

    hop = 512
    cfps = sr / float(hop)
    fmin = float(librosa.note_to_hz("E2"))
    n_bins = 4 * bpo + (bpo // 2)
    cache_key = (len(mono), round(peak, 5), round(float(mono[::1024].sum()), 4), int(bpo), int(med_k), int(sr))
    cached = _SHARP_CQT_CACHE.get(cache_key)
    if cached is not None:
        S, cfps = cached
    else:
        C = np.abs(
            librosa.cqt(y=mono / peak, sr=sr, hop_length=hop, fmin=fmin, n_bins=n_bins, bins_per_octave=bpo)
        ).astype(np.float32)
        if C.shape[1] == 0:
            return None
        log_c = np.log1p(12.0 * C)
        S = np.maximum(0.0, log_c - median_filter(log_c, size=(med_k, 1))).astype(np.float32, copy=False)
        if len(_SHARP_CQT_CACHE) >= 8:
            _SHARP_CQT_CACHE.pop(next(iter(_SHARP_CQT_CACHE)))
        _SHARP_CQT_CACHE[cache_key] = (S, cfps)
    t_cqt = S.shape[1]
    if t_cqt == 0:
        return None

    n = len(onset_times)
    sharp_u = np.zeros((n, n_bins), dtype=np.float32)
    chroma_s = np.zeros((n, 12), dtype=np.float32)
    fold_bins = 4 * bpo
    sub = max(1, bpo // 12)

    for i, t_i in enumerate(onset_times):
        t_val = float(t_i)
        nxt_t = float(onset_times[i + 1]) if i + 1 < n else t_val + 0.25
        w0 = t_val + 0.015
        w1 = max(w0 + 0.020, min(nxt_t - 0.012, t_val + 0.14))
        c0 = min(t_cqt - 1, max(0, int(round(w0 * cfps))))
        c1 = min(t_cqt, max(c0 + 1, int(round(w1 * cfps))))
        v = S[:, c0:c1].mean(axis=1)
        sharp_u[i] = v / (float(np.linalg.norm(v)) + 1e-6)
        ch = v[:fold_bins].reshape(4, 12, sub).sum(axis=(0, 2))
        chroma_s[i] = ch / (float(np.linalg.norm(ch)) + 1e-6)

    return sharp_u, chroma_s


def _build_pitch_clusters(
    sharp_u: np.ndarray,
    chroma_s: np.ndarray,
    item_times: np.ndarray,
    th_clust: float = 0.76,
    th_ch: float = 0.84,
    win_sec: float | None = None,
    note_pitch: np.ndarray | None = None,
    note_conf: np.ndarray | None = None,
) -> tuple[list[list[int]], np.ndarray, np.ndarray, np.ndarray]:
    """Group song-wide repeated identical acoustic notes using greedy complete-linkage clustering."""
    n_notes = len(item_times)
    sim_mat = sharp_u @ sharp_u.T
    ch_mat = chroma_s @ chroma_s.T
    sim_prev = np.zeros(n_notes, dtype=np.float32)
    ch_prev = np.zeros(n_notes, dtype=np.float32)
    if n_notes > 1:
        sim_prev[1:] = np.diag(sim_mat, k=1)
        ch_prev[1:] = np.diag(ch_mat, k=1)

    clusters: list[list[int]] = []
    note_to_cl = np.full(n_notes, -1, dtype=np.int32)
    has_pitch_guard = note_pitch is not None and note_conf is not None and len(note_pitch) == n_notes
    for i in range(n_notes):
        ti = float(item_times[i])
        pi_ok = bool(has_pitch_guard and np.isfinite(note_pitch[i]) and float(note_conf[i]) >= 1.5)
        pi_val = float(note_pitch[i]) if pi_ok else 0.0
        best_c = -1
        best_avg = th_clust
        for cid in range(len(clusters) - 1, -1, -1):
            members = clusters[cid]
            if win_sec is not None and (ti - float(item_times[members[-1]])) > win_sec:
                continue
            rep = members if len(members) <= 8 else (members[:4] + members[-4:])
            if pi_ok:
                rep_p = [float(note_pitch[r]) for r in rep if np.isfinite(note_pitch[r]) and float(note_conf[r]) >= 1.5]
                if rep_p and abs(pi_val - float(np.median(rep_p))) >= 1.1:
                    continue
            sims = sim_mat[i, rep]
            csims = ch_mat[i, rep]
            if float(np.min(sims)) >= th_clust and float(np.min(csims)) >= th_ch:
                avg = float(np.mean(sims))
                if avg > best_avg:
                    best_avg = avg
                    best_c = cid
        if best_c >= 0:
            clusters[best_c].append(i)
            note_to_cl[i] = best_c
        else:
            note_to_cl[i] = len(clusters)
            clusters.append([i])

    return clusters, note_to_cl, sim_prev, ch_prev


def _estimate_cluster_pitch_midi(
    sharp_u: np.ndarray,
    clusters: list[list[int]],
    bpo: int = 24,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate harmonic fundamental pitch (semitones above E2) & peak confidence per cluster via 4-HSS."""
    n_bins = sharp_u.shape[1]
    max_f0 = min(3 * bpo, n_bins - 1)
    h_offsets = [(0, 1.0), (bpo, 0.72), (int(round(bpo * 19.0 / 12.0)), 0.48), (2 * bpo, 0.32)]
    cl_pitch = np.full(len(clusters), np.nan, dtype=np.float32)
    cl_conf = np.zeros(len(clusters), dtype=np.float32)
    for cid, members in enumerate(clusters):
        spec = sharp_u[members].mean(axis=0)
        if float(np.max(spec)) < 1e-4:
            continue
        hss = np.zeros(max_f0, dtype=np.float32)
        for off, w in h_offsets:
            end = min(max_f0, n_bins - off)
            if end > 0:
                hss[:end] += w * spec[off : off + end]
        reg = np.ones(max_f0, dtype=np.float32)
        if max_f0 > 2 * bpo:
            reg[2 * bpo :] = np.linspace(1.0, 0.82, max_f0 - 2 * bpo)
        hss_w = hss * reg
        b_best = int(np.argmax(hss_w))
        cl_pitch[cid] = float(b_best) * (12.0 / bpo)
        cl_conf[cid] = float(hss_w[b_best] / (float(np.mean(hss_w)) + 1e-5))
    return cl_pitch, cl_conf


def _apply_adjacent_1bar_riff_lock(
    state_seq: np.ndarray,
    items: list[tuple[int, float]],
    chroma_s: np.ndarray,
    res: int = 192,
    downbeat_tick: int = 0,
    sim_th: float = 0.86,
) -> np.ndarray:
    """Lock immediately repeating 1-bar (4-beat) guitar riffs so identical consecutive bars play the same frets."""
    bar_ticks = 4 * res
    slot_ticks = res // 2
    bars: dict[int, list[int]] = {}
    for idx, (qt, _) in enumerate(items):
        b_idx = (int(qt) - downbeat_tick) // bar_ticks
        bars.setdefault(b_idx, []).append(idx)

    bar_dna: dict[int, np.ndarray] = {}
    for b_idx, idxs in bars.items():
        if len(idxs) < 3:
            continue
        mat = np.zeros((8, 12), dtype=np.float32)
        for idx in idxs:
            rel = (int(items[idx][0]) - downbeat_tick) % bar_ticks
            sl = min(7, max(0, int(round(rel / float(slot_ticks)))))
            mat[sl] += chroma_s[idx]
        vec = mat.reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-5:
            bar_dna[b_idx] = vec / norm

    if len(bar_dna) < 2:
        return state_seq

    out = state_seq.copy()
    valid = sorted(bar_dna.keys())
    for b_idx in valid:
        a_idx = b_idx - 1
        if a_idx not in bar_dna:
            continue
        if float(np.dot(bar_dna[b_idx], bar_dna[a_idx])) < sim_th:
            continue
        rel_a = [((int(items[ia][0]) - downbeat_tick) % bar_ticks, ia) for ia in bars[a_idx]]
        for ib in bars[b_idx]:
            tb = (int(items[ib][0]) - downbeat_tick) % bar_ticks
            best_ia = None
            best_dt = 25
            for ta, ia in rel_a:
                dt = abs(tb - ta)
                if dt < best_dt:
                    best_dt = dt
                    best_ia = ia
            if best_ia is not None:
                out[ib] = out[best_ia]
    return out


def _apply_ordered_2bar_riff_lock(
    state_seq: np.ndarray,
    items: list[tuple[int, float]],
    chroma_s: np.ndarray,
    res: int = 192,
    downbeat_tick: int = 0,
    sim_th: float = 0.86,
) -> np.ndarray:
    """Lock repeated 2-bar (8-beat) musical riffs using time-ordered 16-slot half-beat chroma DNA."""
    blk_ticks = 8 * res
    slot_ticks = res // 2
    blocks: dict[int, list[int]] = {}
    for idx, (qt, _) in enumerate(items):
        b_idx = (int(qt) - downbeat_tick) // blk_ticks
        blocks.setdefault(b_idx, []).append(idx)

    blk_dna: dict[int, np.ndarray] = {}
    for b_idx, idxs in blocks.items():
        if len(idxs) < 6:
            continue
        mat = np.zeros((16, 12), dtype=np.float32)
        for idx in idxs:
            rel = (int(items[idx][0]) - downbeat_tick) % blk_ticks
            sl = min(15, max(0, int(round(rel / float(slot_ticks)))))
            mat[sl] += chroma_s[idx]
        vec = mat.reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-5:
            blk_dna[b_idx] = vec / norm

    if len(blk_dna) < 2:
        return state_seq

    out = state_seq.copy()
    valid = sorted(blk_dna.keys())
    for pos_b, b_idx in enumerate(valid):
        vec_b = blk_dna[b_idx]
        idxs_b = blocks[b_idx]
        best_a = None
        best_sim = sim_th
        for a_idx in valid[:pos_b]:
            sim = float(np.dot(vec_b, blk_dna[a_idx]))
            if sim >= best_sim:
                best_sim = sim
                best_a = a_idx
        if best_a is None:
            continue
        rel_a = [((int(items[ia][0]) - downbeat_tick) % blk_ticks, ia) for ia in blocks[best_a]]
        for ib in idxs_b:
            tb = (int(items[ib][0]) - downbeat_tick) % blk_ticks
            best_ia = None
            best_dt = 25
            for ta, ia in rel_a:
                dt = abs(tb - ta)
                if dt < best_dt:
                    best_dt = dt
                    best_ia = ia
            if best_ia is not None:
                out[ib] = out[best_ia]
    return out


def _apply_section_riff_lock(
    state_seq: np.ndarray,
    items: list[tuple[int, float]],
    chroma_s: np.ndarray,
    repeating_sections: list[tuple[int, int, int]],
    res: int = 192,
    downbeat_tick: int = 0,
    sim_th: float = 0.85,
) -> np.ndarray:
    """Propagate fret patterns across matching structural sections (e.g., Estribillo 1 -> Estribillo 2)."""
    if not repeating_sections:
        return state_seq
    bar_ticks = 4 * res
    by_bar: dict[int, list[int]] = {}
    bar_dna: dict[int, np.ndarray] = {}
    for idx, (qt, _) in enumerate(items):
        b = (int(qt) - downbeat_tick) // bar_ticks
        by_bar.setdefault(b, []).append(idx)

    for b, idxs in by_bar.items():
        if len(idxs) < 2:
            continue
        mat = np.zeros((8, 12), dtype=np.float32)
        for idx in idxs:
            rel = (int(items[idx][0]) - downbeat_tick) % bar_ticks
            sl = min(7, max(0, int(round(rel / float(res // 2)))))
            mat[sl] += chroma_s[idx]
        v = mat.reshape(-1)
        nrm = float(np.linalg.norm(v))
        if nrm > 1e-5:
            bar_dna[b] = v / nrm

    out = state_seq.copy()
    for bar_a, bar_b, n_bars in repeating_sections:
        for k in range(n_bars):
            ba, bb = bar_a + k, bar_b + k
            if ba not in bar_dna or bb not in bar_dna:
                continue
            if float(np.dot(bar_dna[ba], bar_dna[bb])) < sim_th:
                continue
            rel_a = [((int(items[ia][0]) - downbeat_tick) % bar_ticks, ia) for ia in by_bar.get(ba, [])]
            for ib in by_bar.get(bb, []):
                tb = (int(items[ib][0]) - downbeat_tick) % bar_ticks
                best_ia = None
                best_dt = 28
                for ta, ia in rel_a:
                    dt = abs(tb - ta)
                    if dt < best_dt:
                        best_dt = dt
                        best_ia = ia
                if best_ia is not None:
                    out[ib] = out[best_ia]
    return out


def decode_guitar_ensemble_probs(
    probs_v1: np.ndarray,
    probs_v2: np.ndarray,
    to_tick=None,
    duration: float | None = None,
    sensitivity: int = 2,
    res: int = 192,
    fps: float = GUITAR_FPS,
    onset_th: float = 0.35,
    sustain_th: float = 0.48,
    to_sec=None,
    guitar_mono: np.ndarray | None = None,
    beats: list[float] | None = None,
    downbeat_tick: int = 0,
    is_click_grid: bool = False,
    bp_notes: list[dict] | None = None,
    repeating_sections: list[tuple[int, int, int]] | None = None,
    sections: list[dict] | None = None,
    onset_v1_weight: float = 0.50,
    dir1_weight: float = 0.55,
    w_pitch_dir: float = 0.25,
    w_pitch_anchor: float = 0.18,
    th_clust: float = 0.75,
    chord_bp_boost: float = 0.05,
    use_bp_primary_pitch: bool = False,
    use_v7_sustain: bool = False,
    sustain_off_delta: float = 0.12,
    local_pitch_blend: float = 0.0,
    use_mag_pitch_dir: bool = False,
) -> list[dict]:
    """Decode Guitar ensemble probabilities with pitch-guided clusters, ergonomic chords, and 2-bar riff locking."""
    n_frames = min(len(probs_v1), len(probs_v2))
    if n_frames < 3:
        return []
    p1 = probs_v1[:n_frames]
    p2 = probs_v2[:n_frames]

    w_v1 = float(onset_v1_weight)
    p_onset = w_v1 * p1[:, 0] + (1.0 - w_v1) * p2[:, 0]
    p_sust = p2[:, 1]

    sens = max(0, min(3, int(sensitivity)))
    sens_off = [0.09, 0.04, 0.0, -0.06][sens]
    th = min(0.85, max(0.22, float(onset_th) + sens_off))
    min_gap = 4 if sens >= 2 else 6
    times = pick_peaks(p_onset, th, min_gap_frames=min_gap, fps=fps)
    if duration is not None:
        times = times[times < duration - 0.05]
    if len(times) == 0:
        return []

    if to_tick is not None:
        qt_list = compute_quantized_ticks(
            times,
            to_tick=to_tick,
            to_sec=to_sec,
            res=res,
            anti_drift_sec=(0.055 if is_click_grid else 0.036),
            allow_64th=False,
        )
        by_tick: dict[int, tuple[float, float]] = {}
        for qt, t in zip(qt_list, times):
            f = min(n_frames - 1, max(0, int(round(float(t) * fps))))
            strength = float(p_onset[f])
            prev = by_tick.get(qt)
            if prev is None or strength > prev[1]:
                by_tick[qt] = (float(t), strength)
        items = [(qt, by_tick[qt][0]) for qt in sorted(by_tick.keys())]
    else:
        items = [(int(round(float(t) * fps)), float(t)) for t in times]

    if not items:
        return []

    n_notes = len(items)
    item_times = np.asarray([it[1] for it in items], dtype=np.float64)
    bp_ctx = None
    if bp_notes:
        try:
            from pitch_transcriber import extract_onset_midi_context

            bp_ctx = extract_onset_midi_context(item_times, bp_notes)
        except Exception:
            bp_ctx = None

    sharp_pair = _extract_sharp_harmonic_cqt(guitar_mono, item_times, bpo=24, med_k=11, sr=GUITAR_SAMPLE_RATE)

    note_pitch = np.full(n_notes, np.nan, dtype=np.float32)
    note_conf = np.zeros(n_notes, dtype=np.float32)
    if use_bp_primary_pitch:
        if sharp_pair is not None:
            cqt_np, cqt_nc = _estimate_cluster_pitch_midi(sharp_pair[0], [[i] for i in range(n_notes)], bpo=24)
        else:
            cqt_np = np.full(n_notes, np.nan, dtype=np.float32)
            cqt_nc = np.zeros(n_notes, dtype=np.float32)
        for i in range(n_notes):
            f = min(n_frames - 1, max(0, int(round(float(item_times[i]) * fps))))
            p_raw_ch = float(p2[f, 3] + p2[f, 4]) > float(p2[f, 2])
            bp_val = np.nan
            if bp_ctx is not None:
                rm = float(bp_ctx["root_midi"][i])
                tm = float(bp_ctx["top_midi"][i])
                pc = int(bp_ctx["poly_count"][i])
                bp_val = tm if (pc <= 1 and not p_raw_ch and np.isfinite(tm)) else rm
            if np.isfinite(bp_val):
                while bp_val < 38.0:
                    bp_val += 12.0
                while bp_val > 88.0:
                    bp_val -= 12.0
                note_pitch[i] = float(bp_val - 40.0)
                note_conf[i] = 5.0
            elif np.isfinite(cqt_np[i]) and float(cqt_nc[i]) >= 3.2:
                note_pitch[i] = float(cqt_np[i])
                note_conf[i] = float(cqt_nc[i])

    if sharp_pair is not None:
        sharp_u, chroma_s = sharp_pair
        clusters, note_to_cl, sim_prev, ch_prev = _build_pitch_clusters(
            sharp_u,
            chroma_s,
            item_times,
            th_clust=float(th_clust),
            th_ch=0.83,
            win_sec=None,
            note_pitch=(note_pitch if use_bp_primary_pitch else None),
            note_conf=(note_conf if use_bp_primary_pitch else None),
        )
    else:
        sharp_u = chroma_s = None
        clusters = [[i] for i in range(n_notes)]
        note_to_cl = np.arange(n_notes, dtype=np.int32)
        sim_prev = np.zeros(n_notes, dtype=np.float32)
        ch_prev = np.zeros(n_notes, dtype=np.float32)

    n_states = len(GUITAR_STATES)
    eps = 1e-4
    p_ct_arr = np.zeros((n_notes, 3), dtype=np.float32)
    p_s15_arr = np.zeros((n_notes, 15), dtype=np.float32)
    log_d7_seq = np.zeros((n_notes, 7), dtype=np.float32)
    log_dir1_seq = np.zeros((n_notes, 3), dtype=np.float32)
    frames_seq = np.zeros(n_notes, dtype=np.int32)

    prior_d7 = np.asarray([0.04, 0.08, 0.16, 0.44, 0.16, 0.08, 0.04], dtype=np.float32)
    log_prior_d7 = np.log(prior_d7)

    for i, t_sec in enumerate(item_times):
        f = min(n_frames - 1, max(0, int(round(float(t_sec) * fps))))
        frames_seq[i] = f
        fl = max(0, f - 1)
        fh = min(n_frames - 1, f + 1)

        p_ct = np.clip(0.6 * p2[f, 2:5] + 0.2 * p2[fl, 2:5] + 0.2 * p2[fh, 2:5], eps, 1.0)
        p_ct = p_ct / float(p_ct.sum())
        p_s15 = np.clip(0.6 * p2[f, 5:20] + 0.2 * p2[fl, 5:20] + 0.2 * p2[fh, 5:20], eps, 1.0)
        p_s15 = p_s15 / float(p_s15.sum())
        p_d7 = np.clip(0.6 * p2[f, 20:27] + 0.2 * p2[fl, 20:27] + 0.2 * p2[fh, 20:27], eps, 1.0)
        p_d7 = p_d7 / float(p_d7.sum())

        p_ct_arr[i] = p_ct
        p_s15_arr[i] = p_s15

        ld7 = np.log(p_d7) - 0.10 * log_prior_d7
        ld7 -= float(np.max(ld7))
        ld7 -= float(np.log(np.sum(np.exp(ld7))))
        log_d7_seq[i] = ld7.astype(np.float32)

        p_dir1 = np.clip(0.6 * p1[f, 8:11] + 0.2 * p1[fl, 8:11] + 0.2 * p1[fh, 8:11], 1e-3, 1.0 - 1e-3)
        ld1 = np.log(p_dir1 / (1.0 - p_dir1)).astype(np.float32)
        sc1 = ld1 / 0.70
        m1 = float(np.max(sc1))
        log_dir1_seq[i] = ((sc1 - m1) - float(np.log(np.sum(np.exp(sc1 - m1))))).astype(np.float32)

    p_any_all = p_ct_arr[:, 1] + p_ct_arr[:, 2]
    raw_ch_rate = float(np.mean(p_any_all > 0.50))
    base_ch_th = 0.50 if raw_ch_rate <= 0.55 else min(0.68, 0.50 + 0.55 * (raw_ch_rate - 0.55))

    def _sec_kind_at(tk: int) -> str:
        if not sections:
            return ""
        for sec in sections:
            if int(sec["tick"]) <= tk < int(sec.get("tick_end", sec["tick"] + 999999)):
                return str(sec.get("kind", ""))
        return str(sections[-1].get("kind", ""))

    bar_ticks = 4 * res
    is_chord_seq = np.zeros(n_notes, dtype=bool)
    is_triad_seq = np.zeros(n_notes, dtype=bool)
    for i in range(n_notes):
        dt_prev = float(item_times[i] - item_times[i - 1]) if i > 0 else 1.0
        dt_next = float(item_times[i + 1] - item_times[i]) if i + 1 < n_notes else 1.0
        p_single, p_two, p_tri = float(p_ct_arr[i, 0]), float(p_ct_arr[i, 1]), float(p_ct_arr[i, 2])
        p_any_chord = p_two + p_tri
        if bp_ctx is not None:
            pc_cnt = int(bp_ctx["poly_count"][i])
            r_m = bp_ctx["root_midi"][i]
            t_m = bp_ctx["top_midi"][i]
            if pc_cnt >= 2 and np.isfinite(r_m) and np.isfinite(t_m):
                span = int(round(t_m - r_m))
                if span in (3, 4, 5, 7, 12):
                    p_any_chord = min(1.0, p_any_chord + float(chord_bp_boost))
            elif pc_cnt == 1:
                p_any_chord = max(0.0, p_any_chord - 0.03)

        sec_kind = _sec_kind_at(int(items[i][0])) if to_tick is not None else ""
        if sec_kind in ("intro", "verse"):
            p_any_chord = max(0.0, p_any_chord - 0.05)
        elif sec_kind == "solo":
            p_any_chord = max(0.0, p_any_chord - 0.10)
        elif sec_kind == "chorus" and to_tick is not None:
            rel_bar = (int(items[i][0]) - downbeat_tick) % bar_ticks
            if min(rel_bar, abs(rel_bar - 2 * res)) <= max(16, res // 8):
                p_any_chord = min(1.0, p_any_chord + 0.06)

        same_prev = (i > 0) and (note_to_cl[i] == note_to_cl[i - 1] or float(sim_prev[i]) >= 0.72)
        if dt_prev < 0.145 and dt_next < 0.145:
            allow_chord = (p_any_chord >= 0.78) and same_prev
        elif sec_kind == "solo":
            allow_chord = p_any_chord > max(p_single, base_ch_th, 0.76)
        else:
            allow_chord = p_any_chord > max(p_single, base_ch_th)
        is_chord_seq[i] = bool(allow_chord)
        is_triad_seq[i] = bool(allow_chord and p_tri >= 0.60 and dt_prev >= 0.30 and dt_next >= 0.28 and sec_kind != "solo")

    # Cluster-level chord/single consensus so repeated identical sounds never flicker single<->chord
    for members in clusters:
        if len(members) < 2:
            continue
        mean_any = float(np.mean(p_ct_arr[members, 1] + p_ct_arr[members, 2]))
        mean_sin = float(np.mean(p_ct_arr[members, 0]))
        cl_ch = mean_any > max(mean_sin, base_ch_th)
        for idx in members:
            dt_p = float(item_times[idx] - item_times[idx - 1]) if idx > 0 else 1.0
            dt_n = float(item_times[idx + 1] - item_times[idx]) if idx + 1 < n_notes else 1.0
            if dt_p < 0.145 and dt_n < 0.145 and float(sim_prev[idx]) < 0.72:
                continue
            is_chord_seq[idx] = cl_ch
            if not cl_ch:
                is_triad_seq[idx] = False

    # Split mixed-chord clusters (from fast-shred single gating) into homogeneous sub-clusters
    sub_clusters: list[list[int]] = []
    sub_note_to_cl = np.zeros(n_notes, dtype=np.int32)
    for members in clusters:
        by_ch: dict[bool, list[int]] = {}
        for idx in members:
            by_ch.setdefault(bool(is_chord_seq[idx]), []).append(idx)
        for sub_m in by_ch.values():
            scid = len(sub_clusters)
            sub_clusters.append(sub_m)
            for idx in sub_m:
                sub_note_to_cl[idx] = scid
    clusters = sub_clusters
    note_to_cl = sub_note_to_cl

    if sharp_u is not None:
        cl_pitch, cl_conf = _estimate_cluster_pitch_midi(sharp_u, clusters, bpo=24)
        if use_bp_primary_pitch:
            for cid, members in enumerate(clusters):
                vals = [float(note_pitch[idx]) for idx in members if np.isfinite(note_pitch[idx]) and float(note_conf[idx]) >= 4.5]
                if vals and (len(vals) >= max(1, (len(members) + 1) // 2) or float(cl_conf[cid]) < 3.6):
                    cl_pitch[cid] = float(np.median(vals))
                    cl_conf[cid] = 5.0
        elif bp_ctx is not None:
            bp_roots = bp_ctx["root_midi"]
            for cid, members in enumerate(clusters):
                if float(cl_conf[cid]) >= 3.6 and not np.isnan(cl_pitch[cid]):
                    continue
                vals = [float(bp_roots[idx]) for idx in members if np.isfinite(bp_roots[idx])]
                if len(vals) >= max(1, (len(members) + 1) // 2) and float(np.std(vals)) <= 0.9:
                    cl_pitch[cid] = float(np.median(vals)) - 40.0
                    cl_conf[cid] = max(float(cl_conf[cid]), 4.4)
        valid_p = cl_pitch[~np.isnan(cl_pitch)]
        if len(valid_p) >= 3:
            p_lo, p_hi = float(np.percentile(valid_p, 10)), float(np.percentile(valid_p, 90))
            p_span = max(7.0, p_hi - p_lo)
        else:
            p_lo, p_span = 0.0, 12.0
    else:
        cl_pitch = np.full(len(clusters), np.nan, dtype=np.float32)
        cl_conf = np.zeros(len(clusters), dtype=np.float32)
        if bp_ctx is not None:
            bp_roots = bp_ctx["root_midi"]
            for cid, members in enumerate(clusters):
                vals = [float(bp_roots[idx]) for idx in members if np.isfinite(bp_roots[idx])]
                if vals and float(np.std(vals)) <= 0.9:
                    cl_pitch[cid] = float(np.median(vals)) - 40.0
                    cl_conf[cid] = 4.8
        p_lo, p_span = 0.0, 12.0

    # Precompute note-level pitches for local phrase range normalization & transition contour
    eff_note_p = np.asarray([float(cl_pitch[int(note_to_cl[i])]) for i in range(n_notes)], dtype=np.float32)
    eff_note_c = np.asarray([float(cl_conf[int(note_to_cl[i])]) for i in range(n_notes)], dtype=np.float32)
    if use_bp_primary_pitch:
        for i in range(n_notes):
            if np.isfinite(note_pitch[i]) and float(note_conf[i]) >= 3.2:
                eff_note_p[i] = float(note_pitch[i])
                eff_note_c[i] = float(note_conf[i])

    loc_blend = float(local_pitch_blend)
    emissions = np.zeros((n_notes, n_states), dtype=np.float32)
    for i in range(n_notes):
        cid = int(note_to_cl[i])
        score = np.log(np.clip(p_s15_arr[i], eps, 1.0)).astype(np.float32) * 1.15
        p_cur = float(eff_note_p[i]) if use_bp_primary_pitch else float(cl_pitch[cid])
        c_cur = float(eff_note_c[i]) if use_bp_primary_pitch else float(cl_conf[cid])
        if (not np.isnan(p_cur)) and c_cur >= 3.2 and w_pitch_anchor > 0.0:
            song_norm = float(np.clip((p_cur - p_lo) / p_span, 0.0, 1.0))
            if loc_blend > 0.0:
                w_lo, w_hi = max(0, i - 8), min(n_notes, i + 9)
                loc_vals = [float(eff_note_p[j]) for j in range(w_lo, w_hi) if np.isfinite(eff_note_p[j]) and float(eff_note_c[j]) >= 3.0]
                if len(loc_vals) >= 4:
                    l_lo, l_hi = float(np.percentile(loc_vals, 10)), float(np.percentile(loc_vals, 90))
                    loc_norm = float(np.clip((p_cur - l_lo) / max(5.0, l_hi - l_lo), 0.0, 1.0))
                    norm_v = (1.0 - loc_blend) * song_norm + loc_blend * loc_norm
                else:
                    norm_v = song_norm
            else:
                norm_v = song_norm
            target_fret = norm_v * 3.4 + 0.3
            score -= float(w_pitch_anchor) * np.abs(_STATE_CENTROIDS - target_fret)
        if not is_chord_seq[i]:
            score[~_STATE_IS_SINGLE] = -1e4
        elif not is_triad_seq[i]:
            score[~_STATE_IS_ERGO_TWO] = -1e4
        else:
            score[~(_STATE_IS_ERGO_TWO | _STATE_IS_TRIAD)] = -1e4
            score += _STATE_TRIAD_BONUS * 0.5
        emissions[i] = score

    cent_diff = _STATE_CENTROIDS[None, :] - _STATE_CENTROIDS[:, None]
    pair_dir = np.where(cent_diff <= -0.35, 0, np.where(cent_diff >= 0.35, 2, 1))
    delta_mat_idx = np.clip(np.round(cent_diff), -3, 3).astype(np.int32) + 3
    abs_jump = np.abs(cent_diff)
    same_state = np.eye(n_states, dtype=np.float32)
    both_chords = _STATE_IS_CHORD[:, None] & _STATE_IS_CHORD[None, :]

    trans_all = np.zeros((n_notes, n_states, n_states), dtype=np.float32)
    for i in range(1, n_notes):
        dt = max(0.02, float(item_times[i] - item_times[i - 1]))
        tr = log_d7_seq[i][delta_mat_idx] * 1.05 + log_dir1_seq[i][pair_dir] * float(dir1_weight)
        ci, cp = int(note_to_cl[i]), int(note_to_cl[i - 1])
        pi_v = float(eff_note_p[i]) if use_bp_primary_pitch else float(cl_pitch[ci])
        pp_v = float(eff_note_p[i - 1]) if use_bp_primary_pitch else float(cl_pitch[cp])
        ci_v = float(eff_note_c[i]) if use_bp_primary_pitch else float(cl_conf[ci])
        cp_v = float(eff_note_c[i - 1]) if use_bp_primary_pitch else float(cl_conf[cp])
        has_both_pitch = (not np.isnan(pi_v)) and (not np.isnan(pp_v)) and ci_v >= 3.2 and cp_v >= 3.2
        dp_semi = (pi_v - pp_v) if has_both_pitch else 0.0
        pitch_changed = has_both_pitch and abs(dp_semi) >= (1.3 if use_bp_primary_pitch else 1.5)

        if (not pitch_changed) and ((ci == cp) or (float(sim_prev[i]) >= 0.76 and float(ch_prev[i]) >= 0.86)):
            if is_chord_seq[i] == is_chord_seq[i - 1]:
                tr += same_state * 3.8 - 1.2 * abs_jump
        else:
            if has_both_pitch:
                if use_bp_primary_pitch and abs(dp_semi) <= 0.4 and is_chord_seq[i] == is_chord_seq[i - 1]:
                    tr += same_state * (0.65 * float(w_pitch_dir))
                elif dp_semi >= (1.2 if use_bp_primary_pitch else 1.5):
                    wp = float(w_pitch_dir)
                    pen_dn = -1.25 * wp if use_bp_primary_pitch else -0.25
                    pen_sm = -0.95 * wp if use_bp_primary_pitch else -0.15
                    tr += np.where(cent_diff >= 0.35, wp, np.where(cent_diff <= -0.35, pen_dn, pen_sm))
                    # Allow staying on top edge (Orange / high chord) when pitch rises further
                    top_edge = (_STATE_CENTROIDS >= 3.5)[:, None] & (same_state > 0.5)
                    tr = np.where(top_edge, tr - pen_sm * 0.75, tr)
                    if use_mag_pitch_dir and use_bp_primary_pitch and dp_semi >= 4.0:
                        tr += np.where(cent_diff >= 1.5, 0.40 * wp, 0.0)
                elif dp_semi <= -(1.2 if use_bp_primary_pitch else 1.5):
                    wp = float(w_pitch_dir)
                    pen_up = -1.25 * wp if use_bp_primary_pitch else -0.25
                    pen_sm = -0.95 * wp if use_bp_primary_pitch else -0.15
                    tr += np.where(cent_diff <= -0.35, wp, np.where(cent_diff >= 0.35, pen_up, pen_sm))
                    # Allow staying on bottom edge (Green / low chord) when pitch drops further
                    bot_edge = (_STATE_CENTROIDS <= 0.5)[:, None] & (same_state > 0.5)
                    tr = np.where(bot_edge, tr - pen_sm * 0.75, tr)
                    if use_mag_pitch_dir and use_bp_primary_pitch and dp_semi <= -4.0:
                        tr += np.where(cent_diff <= -1.5, 0.40 * wp, 0.0)
            if sharp_pair is not None and float(sim_prev[i]) < 0.50 and float(ch_prev[i]) < 0.72:
                tr -= same_state * 0.85
        if dt < 0.14:
            tr -= np.maximum(0.0, abs_jump - 2.0) * 2.4
        elif dt < 0.25:
            tr -= np.maximum(0.0, abs_jump - 3.0) * 1.1
        if dt < 0.26:
            tr -= both_chords * np.maximum(0.0, abs_jump - 1.5) * 2.0
        trans_all[i] = tr

    # Pass 1: exact Viterbi DP
    dp = np.zeros((n_notes, n_states), dtype=np.float32)
    back = np.zeros((n_notes, n_states), dtype=np.int32)
    dp[0] = emissions[0]
    for i in range(1, n_notes):
        sc = dp[i - 1][:, None] + trans_all[i]
        bp = np.argmax(sc, axis=0)
        dp[i] = sc[bp, np.arange(n_states)] + emissions[i]
        back[i] = bp
    state_seq = np.zeros(n_notes, dtype=np.int32)
    state_seq[-1] = int(np.argmax(dp[-1]))
    for i in range(n_notes - 2, -1, -1):
        state_seq[i] = back[i + 1, state_seq[i + 1]]

    # Snap multi-note clusters to canonical state before coordinate ascent (only pitch-consistent clusters)
    cl_pitch_locked = [True] * len(clusters)
    for cid, members in enumerate(clusters):
        if len(members) < 2:
            continue
        p_vals = [float(eff_note_p[idx]) for idx in members if np.isfinite(eff_note_p[idx]) and float(eff_note_c[idx]) >= 3.2]
        if len(p_vals) >= 2 and (max(p_vals) - min(p_vals)) >= 1.8:
            cl_pitch_locked[cid] = False
            continue
        tot = emissions[members].sum(axis=0)
        for idx in members:
            tot[int(state_seq[idx])] += 1.0
        best_s = int(np.argmax(tot))
        for idx in members:
            state_seq[idx] = best_s

    # Pass 2: Joint Cluster Coordinate Ascent enforcing 100% same button per pitch-consistent cluster
    cl_order = sorted(range(len(clusters)), key=lambda c: (-len(clusters[c]), clusters[c][0]))
    for _ in range(6):
        changed = False
        for cid in cl_order:
            if not cl_pitch_locked[cid]:
                continue
            members = clusters[cid]
            sc = np.zeros(n_states, dtype=np.float32)
            for idx in members:
                sc += emissions[idx]
                if idx > 0:
                    if note_to_cl[idx - 1] == cid:
                        sc += np.diag(trans_all[idx])
                    else:
                        sc += trans_all[idx][state_seq[idx - 1], :]
                if idx + 1 < n_notes and note_to_cl[idx + 1] != cid:
                    sc += trans_all[idx + 1][:, state_seq[idx + 1]]
            best_s = int(np.argmax(sc))
            if best_s != int(state_seq[members[0]]):
                changed = True
                for idx in members:
                    state_seq[idx] = best_s
        if not changed:
            break

    if to_tick is not None and chroma_s is not None:
        state_seq = _apply_adjacent_1bar_riff_lock(
            state_seq=state_seq,
            items=items,
            chroma_s=chroma_s,
            res=res,
            downbeat_tick=downbeat_tick,
            sim_th=0.86,
        )
        state_seq = _apply_ordered_2bar_riff_lock(
            state_seq=state_seq,
            items=items,
            chroma_s=chroma_s,
            res=res,
            downbeat_tick=downbeat_tick,
            sim_th=0.82,
        )
        if repeating_sections:
            state_seq = _apply_section_riff_lock(
                state_seq=state_seq,
                items=items,
                chroma_s=chroma_s,
                repeating_sections=repeating_sections,
                res=res,
                downbeat_tick=downbeat_tick,
                sim_th=0.82,
            )

    notes_out = _extract_sustains_and_notes(
        items=items,
        state_seq=state_seq,
        frames_seq=frames_seq,
        sustain_probs=p_sust,
        to_tick=to_tick,
        res=res,
        fps=fps,
        sustain_th=sustain_th,
        use_v7_sustain=use_v7_sustain,
        bp_sustain_end=(bp_ctx["sustain_end"] if bp_ctx is not None else None),
        guitar_mono=guitar_mono,
        sustain_off_delta=sustain_off_delta,
    )
    if bp_ctx is not None:
        bp_roots = bp_ctx["root_midi"]
        for i, note_d in enumerate(notes_out):
            if i < len(bp_roots) and np.isfinite(bp_roots[i]):
                note_d["midi"] = float(bp_roots[i])
    return notes_out


def evaluate_guitar_v2_predictions(
    song_probs_list: list[np.ndarray],
    song_refs_list: list[list[dict]],
    onset_th: float = 0.45,
    fps: float = GUITAR_FPS,
    tolerance_sec: float = 0.050,
) -> dict:
    """Evaluate Onset F1, Chord F1, Sustain F1, Fret Exact/Jaccard, and Direction Accuracy (v2)."""
    preds_all = [
        decode_guitar_v2_probs(probs, to_tick=None, sensitivity=2, fps=fps, onset_th=onset_th)
        for probs in song_probs_list
    ]
    return _score_matched_guitar_pairs(preds_all, song_refs_list, tolerance_sec=tolerance_sec)


def tune_guitar_onset_threshold(
    song_probs_list: list[np.ndarray],
    song_refs_list: list[list[dict]],
    fps: float = GUITAR_FPS,
) -> float:
    """Find optimal onset_any probability threshold maximizing Onset F1 on validation."""
    best_th, best_f1 = 0.48, -1.0
    for th in [round(0.25 + 0.05 * k, 2) for k in range(12)]:
        tp_t = fp_t = fn_t = 0
        for probs, refs in zip(song_probs_list, song_refs_list):
            pred_t = pick_peaks(probs[:, 0], th, min_gap_frames=6, fps=fps)
            ref_t = np.asarray([r["t"] for r in refs], dtype=np.float64)
            tp, fp, fn = match_onsets(pred_t, ref_t, tolerance_sec=0.050)
            tp_t += tp
            fp_t += fp
            fn_t += fn
        f1 = 2 * tp_t / max(1, 2 * tp_t + fp_t + fn_t)
        if f1 > best_f1:
            best_f1 = f1
            best_th = th
    return best_th
