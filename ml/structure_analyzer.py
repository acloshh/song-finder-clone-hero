"""Multi-stem song structure analyzer, Clone Hero [Events] sections, official Solos, Star Power, and HOPO/Tap annotator."""
from __future__ import annotations

from typing import Optional

import librosa
import numpy as np

from config import HOP_LENGTH, SAMPLE_RATE

STEM_KEYS = ("vocals", "drums", "bass", "guitar", "piano")


def _stem_rms_100(arr: Optional[np.ndarray], n_frames: int) -> np.ndarray:
    if arr is None or arr.size == 0 or n_frames <= 0:
        return np.zeros(n_frames, dtype=np.float32)
    mono = arr.mean(axis=0).astype(np.float32) if arr.ndim == 2 else np.asarray(arr, dtype=np.float32)
    r = librosa.feature.rms(y=mono, hop_length=HOP_LENGTH)[0]
    out = np.zeros(n_frames, dtype=np.float32)
    m = min(n_frames, len(r))
    out[:m] = r[:m]
    return out


def _bar_features(
    full_mix_mono: np.ndarray,
    lead_mono: np.ndarray,
    beats: list[float],
    downbeat_p: int,
    sr: int = SAMPLE_RATE,
    stems: Optional[dict[str, np.ndarray]] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """Compute bar-synchronous Chroma, MFCC, Lead/Mix stats, and 5-stem RMS profiles."""
    n_beats = len(beats)
    bar_starts = list(range(int(downbeat_p), n_beats - 4, 4))
    if len(bar_starts) < 4:
        return np.zeros((0, 12)), np.zeros((0, 12)), np.zeros((0, 2)), np.zeros((0, 5)), []

    chroma = librosa.feature.chroma_stft(y=full_mix_mono, sr=sr, hop_length=HOP_LENGTH, n_fft=2048)
    mfcc = librosa.feature.mfcc(y=full_mix_mono, sr=sr, hop_length=HOP_LENGTH, n_mfcc=13)[1:]
    rms_mix = librosa.feature.rms(y=full_mix_mono, hop_length=HOP_LENGTH)[0]
    rms_lead = librosa.feature.rms(y=lead_mono, hop_length=HOP_LENGTH)[0]

    fps = sr / HOP_LENGTH
    n_frames = chroma.shape[1]
    n_bars = len(bar_starts)
    b_ch = np.zeros((n_bars, 12), dtype=np.float32)
    b_mf = np.zeros((n_bars, 12), dtype=np.float32)
    b_lead_ratio = np.zeros(n_bars, dtype=np.float32)
    b_energy = np.zeros(n_bars, dtype=np.float32)
    b_stems = np.zeros((n_bars, len(STEM_KEYS)), dtype=np.float32)

    stem_rms = (
        np.stack([_stem_rms_100(stems.get(k), n_frames) for k in STEM_KEYS], axis=1)
        if stems
        else None
    )

    for i, bi in enumerate(bar_starts):
        f0 = min(n_frames - 1, max(0, int(round(beats[bi] * fps))))
        f1 = min(n_frames, max(f0 + 1, int(round(beats[bi + 4] * fps))))
        v_ch = np.mean(chroma[:, f0:f1], axis=1)
        nrm = float(np.linalg.norm(v_ch))
        b_ch[i] = v_ch / nrm if nrm > 1e-6 else v_ch

        v_mf = np.mean(mfcc[:, f0:f1], axis=1)
        v_mf = v_mf - np.mean(v_mf)
        nrm_m = float(np.linalg.norm(v_mf))
        b_mf[i] = v_mf / nrm_m if nrm_m > 1e-6 else v_mf

        rm = float(np.mean(rms_mix[f0:f1]))
        rl = float(np.mean(rms_lead[f0:f1]))
        b_energy[i] = rm
        b_lead_ratio[i] = rl / (rm + 1e-5)

        if stem_rms is not None:
            b_stems[i] = np.mean(stem_rms[f0:f1], axis=0)

    if stem_rms is not None:
        # Normalize each stem column relative to its own 90th percentile so profiles span [0..~1.3]
        for j in range(len(STEM_KEYS)):
            p90 = float(np.percentile(b_stems[:, j], 90)) if n_bars else 0.0
            if p90 > 1e-5:
                b_stems[:, j] = np.clip(b_stems[:, j] / p90, 0.0, 2.0)

    return b_ch, b_mf, np.stack([b_energy, b_lead_ratio], axis=1), b_stems, bar_starts


def _checkerboard_novelty(ssm: np.ndarray, kernel_bars: int = 4) -> np.ndarray:
    """Compute Foote checkerboard novelty across bars."""
    n = ssm.shape[0]
    nov = np.zeros(n, dtype=np.float32)
    k = kernel_bars
    if n < 2 * k + 1:
        return nov
    idx = np.arange(-k, k) + 0.5
    g = np.exp(-(idx ** 2) / (2.0 * (0.65 * k) ** 2))
    ker = np.outer(g, g)
    sign = np.outer(np.where(idx < 0, -1.0, 1.0), np.where(idx < 0, -1.0, 1.0))
    ker = ker * sign
    for i in range(k, n - k):
        patch = ssm[i - k : i + k, i - k : i + k]
        nov[i] = float(np.sum(patch * ker))
    mx = float(np.max(nov))
    if mx > 1e-6:
        nov /= mx
    return nov


def analyze_song_structure(
    full_mix_mono: np.ndarray,
    lead_mono: np.ndarray,
    beats: list[float],
    downbeat_p: int = 0,
    res: int = 192,
    sr: int = SAMPLE_RATE,
    stems: Optional[dict[str, np.ndarray]] = None,
) -> tuple[list[dict], list[tuple[int, int, int]], int]:
    """Segment song using multi-stem cues into (Intro/Verso/Pre-Coro/Estribillo/Puente/Solo/Outro) + repeating bars."""
    b_ch, b_mf, b_stats, b_stems, bar_starts = _bar_features(
        full_mix_mono, lead_mono, beats, downbeat_p, sr=sr, stems=stems
    )
    n_bars = len(bar_starts)
    db_tick = int(downbeat_p) * int(res)
    if n_bars < 8:
        return ([{"bar": 0, "bar_end": n_bars, "tick": 0, "label": "Intro", "kind": "intro", "group": 0}], [], n_bars)

    has_stems = stems is not None and float(np.max(b_stems)) > 1e-4
    if has_stems:
        stem_u = b_stems / np.maximum(1e-6, np.linalg.norm(b_stems, axis=1, keepdims=True))
        feat = np.concatenate([0.55 * b_ch, 0.25 * b_mf, 0.20 * stem_u], axis=1)
    else:
        feat = np.concatenate([0.65 * b_ch, 0.35 * b_mf], axis=1)

    feat_c = feat - np.mean(feat, axis=0, keepdims=True)
    feat_c = feat_c / np.maximum(1e-6, np.linalg.norm(feat_c, axis=1, keepdims=True))
    ssm = feat_c @ feat_c.T

    nov = _checkerboard_novelty(ssm, kernel_bars=4)
    bounds = [0]
    for i in range(4, n_bars - 3):
        if nov[i] < 0.20:
            continue
        if nov[i] >= float(np.max(nov[max(0, i - 2) : min(n_bars, i + 3)])):
            if i - bounds[-1] >= 4:
                aligned = int(round(i / 4.0) * 4)
                pos = aligned if (abs(aligned - i) <= 1 and aligned - bounds[-1] >= 4 and n_bars - aligned >= 3) else i
                if pos > bounds[-1]:
                    bounds.append(pos)
    if n_bars - bounds[-1] < 3 and len(bounds) > 1:
        bounds[-1] = n_bars
    else:
        bounds.append(n_bars)

    # Split overly long homogeneous sections (>16 bars) only at 8-bar chunks
    split_bounds = [bounds[0]]
    for a, b in zip(bounds[:-1], bounds[1:]):
        cur = a
        while b - cur > 16:
            cur += 8
            split_bounds.append(cur)
        split_bounds.append(b)
    bounds = split_bounds

    def _build_seg(idx: int, a: int, b: int) -> dict:
        v = np.mean(feat_c[a:b], axis=0)
        nrm = float(np.linalg.norm(v))
        if nrm > 1e-6:
            v = v / nrm
        mid = a + max(1, (b - a) // 2)
        e1 = float(np.mean(b_stats[a:mid, 0]))
        e2 = float(np.mean(b_stats[mid:b, 0])) if mid < b else e1
        vox_mean = float(np.mean(b_stems[a:b, 0])) if has_stems else 0.5
        drm_mean = float(np.mean(b_stems[a:b, 1])) if has_stems else float(np.mean(b_stats[a:b, 0]))
        gtr_mean = float(np.mean(b_stems[a:b, 3])) if has_stems else float(np.mean(b_stats[a:b, 1]))
        return {
            "idx": idx,
            "a": a,
            "b": b,
            "len": b - a,
            "vec": v,
            "energy": float(np.mean(b_stats[a:b, 0])),
            "lead_ratio": float(np.mean(b_stats[a:b, 1])),
            "vox": vox_mean,
            "drm": drm_mean,
            "gtr": gtr_mean,
            "energy_slope": e2 / max(1e-5, e1),
        }

    segs = [_build_seg(i, a, b) for i, (a, b) in enumerate(zip(bounds[:-1], bounds[1:]))]

    def _cluster(seg_list: list[dict]) -> tuple[list[list[int]], list[int]]:
        grps: list[list[int]] = []
        s_grp = [-1] * len(seg_list)
        for i, s in enumerate(seg_list):
            best_g = -1
            best_sim = 0.0
            for gi, members in enumerate(grps):
                sims = [float(np.dot(s["vec"], seg_list[m]["vec"])) for m in members]
                sim = float(np.mean(sims))
                if sim > best_sim and abs(s["len"] - seg_list[members[0]]["len"]) <= max(4, seg_list[members[0]]["len"] // 2):
                    best_sim = sim
                    best_g = gi
            if best_g >= 0 and best_sim >= 0.62:
                s_grp[i] = best_g
                grps[best_g].append(i)
            else:
                s_grp[i] = len(grps)
                grps.append([i])
        return grps, s_grp

    groups, seg_group = _cluster(segs)

    # Merge consecutive same-group fragments (<= 16 bars total, similar vocal energy) to stop Verso 1..7 fragmentation
    merged_bounds = [segs[0]["a"]]
    cur_a = segs[0]["a"]
    cur_b = segs[0]["b"]
    cur_g = seg_group[0]
    cur_vox = segs[0]["vox"]
    for i in range(1, len(segs)):
        s = segs[i]
        g = seg_group[i]
        if g == cur_g and (s["b"] - cur_a) <= 16 and abs(s["vox"] - cur_vox) <= 0.30:
            cur_b = s["b"]
            cur_vox = 0.5 * (cur_vox + s["vox"])
        else:
            merged_bounds.append(cur_b)
            cur_a, cur_b, cur_g, cur_vox = s["a"], s["b"], g, s["vox"]
    merged_bounds.append(cur_b)

    segs = [_build_seg(i, a, b) for i, (a, b) in enumerate(zip(merged_bounds[:-1], merged_bounds[1:]))]
    groups, seg_group = _cluster(segs)

    med_energy = float(np.median(b_stats[:, 0]))
    med_lead = float(np.median(b_stats[:, 1]))
    active_vox_vals = [s["vox"] for s in segs if s["vox"] > 0.12]
    med_vox = float(np.median(active_vox_vals)) if active_vox_vals else 0.5

    group_counts = [len(g) for g in groups]
    rep_groups = [gi for gi, cnt in enumerate(group_counts) if cnt >= 2]
    chorus_group = None
    if rep_groups:
        chorus_group = max(
            rep_groups,
            key=lambda gi: (
                group_counts[gi],
                float(np.mean([segs[m]["energy"] + 0.25 * segs[m]["drm"] for m in groups[gi]])),
            ),
        )

    # Second pass: assign structural kinds and human-friendly Clone Hero labels
    prelim_kinds: list[str] = []
    for i, s in enumerate(segs):
        g = seg_group[i]
        is_first = i == 0
        is_last = i == len(segs) - 1 and len(segs) >= 3
        cnt = group_counts[g]
        low_vox = has_stems and (s["vox"] < 0.42 * med_vox) and (s["gtr"] >= 0.55)
        high_lead = s["lead_ratio"] >= 1.18 * med_lead and s["energy"] >= 0.72 * med_energy

        if is_first and (cnt == 1 or (has_stems and s["vox"] < 0.35 * med_vox) or s["energy"] < 0.90 * med_energy or s["len"] <= 8):
            prelim_kinds.append("intro")
        elif is_last and (cnt == 1 or (has_stems and s["vox"] < 0.35 * med_vox) or s["energy"] < 0.88 * med_energy):
            prelim_kinds.append("outro")
        elif g == chorus_group:
            prelim_kinds.append("chorus")
        elif cnt == 1 and (low_vox or high_lead) and s["energy"] >= 0.72 * med_energy and s["len"] >= 4:
            prelim_kinds.append("solo")
        elif cnt >= 2:
            prelim_kinds.append("verse")
        else:
            prelim_kinds.append("bridge")

    # Promote short rising section directly before a chorus into Pre-Coro
    for i in range(1, len(segs) - 1):
        if prelim_kinds[i + 1] == "chorus" and prelim_kinds[i] in ("bridge", "verse") and 4 <= segs[i]["len"] <= 8:
            if segs[i]["energy_slope"] >= 1.07 or (i > 0 and prelim_kinds[i - 1] == "verse"):
                prelim_kinds[i] = "prechorus"

    counters = {"verse": 0, "prechorus": 0, "chorus": 0, "bridge": 0, "solo": 0}
    sections_out: list[dict] = []
    for i, (s, kind) in enumerate(zip(segs, prelim_kinds)):
        g = seg_group[i]
        if kind == "intro":
            label = "Intro"
        elif kind == "outro":
            label = "Outro"
        elif kind == "chorus":
            counters["chorus"] += 1
            label = f"Estribillo {counters['chorus']}"
        elif kind == "prechorus":
            counters["prechorus"] += 1
            label = "Pre-Coro" if counters["prechorus"] == 1 else f"Pre-Coro {counters['prechorus']}"
        elif kind == "solo":
            counters["solo"] += 1
            label = "Solo" if counters["solo"] == 1 else f"Solo {counters['solo']}"
        elif kind == "bridge":
            counters["bridge"] += 1
            if counters["bridge"] <= 2:
                label = "Puente" if counters["bridge"] == 1 else f"Puente {counters['bridge']}"
            else:
                counters["verse"] += 1
                kind = "verse"
                label = f"Verso {counters['verse']}"
        else:
            counters["verse"] += 1
            label = f"Verso {counters['verse']}"

        tick = 0 if i == 0 else db_tick + s["a"] * 4 * int(res)
        tick_end = db_tick + s["b"] * 4 * int(res)
        sections_out.append({
            "bar": int(s["a"]),
            "bar_end": int(s["b"]),
            "tick": int(tick),
            "tick_end": int(tick_end),
            "label": label,
            "kind": kind,
            "group": int(g),
            "energy": round(s["energy"], 4),
        })

    repeating_pairs: list[tuple[int, int, int]] = []
    for g_members in groups:
        if len(g_members) < 2:
            continue
        tpl = segs[g_members[0]]
        for m_idx in g_members[1:]:
            tgt = segs[m_idx]
            n_cmp = min(tpl["len"], tgt["len"])
            if n_cmp >= 4:
                repeating_pairs.append((int(tpl["a"]), int(tgt["a"]), int(n_cmp)))
    repeating_pairs.sort(key=lambda x: (x[1], x[0]))

    return sections_out, repeating_pairs, n_bars


def extract_solo_ranges(
    sections: Optional[list[dict]],
    guitar_notes: list[dict],
    min_notes: int = 12,
) -> list[tuple[int, int]]:
    """Return Clone Hero [ExpertSingle] (solo_tick, soloend_tick) ranges for qualifying Solo sections."""
    if not sections or not guitar_notes:
        return []
    ranges: list[tuple[int, int]] = []
    for sec in sections:
        if sec.get("kind") != "solo":
            continue
        t0 = int(sec["tick"])
        t1 = int(sec.get("tick_end", t0))
        in_sec = [n["tick"] for n in guitar_notes if t0 <= n["tick"] < t1]
        if len(in_sec) >= min_notes:
            s_tk = int(in_sec[0])
            e_tk = int(in_sec[-1])
            if e_tk > s_tk:
                ranges.append((s_tk, e_tk))
    return ranges


def generate_star_power_phrases(
    note_ticks: list[int],
    total_bars: int,
    downbeat_tick: int = 0,
    res: int = 192,
    sections: Optional[list[dict]] = None,
) -> list[tuple[int, int]]:
    """Place Clone Hero Star Power phrases (`S 2 <len>`) on Chorus/Solo/Pre-Coro boundaries when available."""
    if not note_ticks or total_bars < 8:
        return []
    bar_ticks = 4 * int(res)
    arr = np.asarray(sorted(note_ticks), dtype=np.int64)
    phrases: list[tuple[int, int]] = []

    def _count_notes(start_tk: int, dur_tk: int) -> int:
        lo = int(np.searchsorted(arr, start_tk, side="left"))
        hi = int(np.searchsorted(arr, start_tk + dur_tk, side="left"))
        return hi - lo

    # 1. Section-anchored placements (Estribillo, Solo, Pre-Coro) with >= 8-bar spacing
    candidate_bars: list[tuple[int, int]] = []
    if sections:
        prio = {"chorus": 0, "solo": 1, "prechorus": 2, "bridge": 3, "verse": 4}
        for sec in sections:
            k = sec.get("kind", "")
            b = int(sec.get("bar", 0))
            if k in prio and b >= 4 and b + 2 < total_bars:
                candidate_bars.append((prio[k], b))
        candidate_bars.sort(key=lambda x: (x[0], x[1]))

    chosen_bars: list[int] = []
    for _, b in candidate_bars:
        if any(abs(b - cb) < 8 for cb in chosen_bars):
            continue
        start_tk = int(downbeat_tick) + b * bar_ticks
        if _count_notes(start_tk, 2 * bar_ticks) >= 6:
            chosen_bars.append(b)
            phrases.append((start_tk, 2 * bar_ticks))

    # 2. Fill remaining long gaps (>= 14 bars without Star Power) cleanly
    bar = 4
    while bar + 2 < total_bars:
        if all(abs(bar - cb) >= 10 for cb in chosen_bars):
            start_tk = int(downbeat_tick) + bar * bar_ticks
            if _count_notes(start_tk, 2 * bar_ticks) >= 6:
                chosen_bars.append(bar)
                phrases.append((start_tk, 2 * bar_ticks))
                bar += 10
                continue
        bar += 2

    phrases.sort(key=lambda x: x[0])
    return phrases


def _section_kind_at_tick(tick: int, sections: Optional[list[dict]]) -> str:
    if not sections:
        return ""
    for sec in sections:
        if int(sec["tick"]) <= tick < int(sec.get("tick_end", sec["tick"] + 999999)):
            return str(sec.get("kind", ""))
    return str(sections[-1].get("kind", ""))


def annotate_guitar_hopos(
    guitar_notes: list[dict],
    res: int = 192,
    sections: Optional[list[dict]] = None,
    hopo_probs: Optional[np.ndarray] = None,
    tap_probs: Optional[np.ndarray] = None,
    fps: float = 100.0,
) -> list[dict]:
    """Annotate clean legato HOPOs (`N 5 0`) and fast solo Taps (`N 6 0`), fusing neural heads when present."""
    if len(guitar_notes) < 2:
        return guitar_notes

    min_gap = max(8, int(round(0.08 * res)))
    run_len = 0

    for i in range(len(guitar_notes)):
        cur = guitar_notes[i]
        cur["hopo"] = False
        cur["tap"] = False
        if i == 0:
            continue

        prev = guitar_notes[i - 1]
        kind = _section_kind_at_tick(int(cur["tick"]), sections)
        in_solo = kind == "solo"
        max_gap = int(round((0.44 if in_solo else 0.38) * res))
        max_run = 16 if in_solo else 12

        if len(cur["lanes"]) != 1 or len(prev["lanes"]) != 1:
            run_len = 0
            continue
        if cur["lanes"][0] == prev["lanes"][0]:
            run_len = 0
            continue
        gap = int(cur["tick"]) - int(prev["tick"])
        if gap < min_gap or gap > max_gap:
            run_len = 0
            continue
        if int(prev.get("len", 0)) > gap // 2:
            run_len = 0
            continue

        # Check neural HOPO/Tap predictions if provided (Guitar v4)
        f_idx = min(len(hopo_probs) - 1, max(0, int(round(float(cur.get("t", 0.0)) * fps)))) if hopo_probs is not None and len(hopo_probs) else -1
        p_hopo_nn = float(np.max(hopo_probs[max(0, f_idx - 1) : f_idx + 2])) if f_idx >= 0 else None
        p_tap_nn = float(np.max(tap_probs[max(0, f_idx - 1) : f_idx + 2])) if (tap_probs is not None and f_idx >= 0 and len(tap_probs)) else None

        m_cur = cur.get("midi")
        m_prev = prev.get("midi")
        dm = abs(float(m_cur) - float(m_prev)) if (m_cur is not None and m_prev is not None) else None
        if dm is not None and (dm < 0.8 or dm > (9.5 if in_solo else 7.5)):
            run_len = 0
            continue
        if p_hopo_nn is not None and p_hopo_nn < 0.18 and not in_solo:
            run_len = 0
            continue
        if run_len >= max_run:
            run_len = 0
            continue

        # Tap note (`N 6 0`) only for confident neural Tap OR fast wide solo legato interval
        if (p_tap_nn is not None and p_tap_nn >= 0.52) or (
            in_solo and gap <= int(round(0.26 * res)) and (dm is not None and dm >= 5.0) and abs(cur["lanes"][0] - prev["lanes"][0]) >= 2
        ):
            cur["tap"] = True
        else:
            cur["hopo"] = True
        run_len += 1

    return guitar_notes
