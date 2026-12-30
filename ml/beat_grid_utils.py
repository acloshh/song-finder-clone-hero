"""Beat-synchronous 1/16-note grid extraction, feature pooling, and discrete token encoding for Guitar v5."""
from __future__ import annotations

import io
from pathlib import Path
import re
from typing import Optional

import mido
import numpy as np

from midi_parser import _build_tempo_segments
from prepare_v2_cache import frets_to_state15
from sng_format import read_sng

STYLE_TO_ID = {"rb": 0, "gh": 1, "csc": 2, "comm": 3}
NUM_STYLES = 4
SUSTAIN_TOKEN = 16
VOCAB_SIZE = 17  # 0=REST, 1..15=state15+1, 16=SUSTAIN


def _grid_from_midi_obj(mid: mido.MidiFile, duration_sec: float, delay_sec: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Build exact 1/16 timestamps (sec), bpm array, pos_in_bar, bar_idx, and primary time_sig."""
    segs, _ = _build_tempo_segments(mid)
    tpb = mid.ticks_per_beat or 480
    step16_tk = max(1, tpb // 4)

    # Extract time signature numerator changes from MIDI
    ts_events: list[tuple[int, int]] = []
    for tr in mid.tracks:
        t = 0
        for msg in tr:
            t += msg.time
            if msg.type == "time_signature":
                ts_events.append((t, int(msg.numerator)))
    ts_events.sort()
    if not ts_events:
        ts_events = [(0, 4)]

    # Primary meter (mostly 4, or 3 when 3/4 dominates)
    primary_ts = 3 if ts_events[0][1] == 3 else 4
    grid_t: list[float] = []
    bpms: list[float] = []
    pos_in_bar: list[int] = []
    bar_idx: list[int] = []

    si = 0
    tsi = 0
    tick = 0
    bar_b = ts_events[0][1]
    cur_bar = 0
    step_in_bar = 0
    steps_per_bar = max(4, bar_b * 4)

    while True:
        while si + 1 < len(segs) and segs[si + 1][0] <= tick:
            si += 1
        while tsi + 1 < len(ts_events) and ts_events[tsi + 1][0] <= tick:
            tsi += 1
            new_b = ts_events[tsi][1]
            if new_b != bar_b:
                bar_b = max(2, min(8, new_b))
                steps_per_bar = bar_b * 4
                step_in_bar = 0
                cur_bar += 1

        t0, s0, uspq = segs[si]
        sec = s0 + ((tick - t0) / tpb) * (uspq / 1_000_000.0) + delay_sec
        if sec > duration_sec + 0.15:
            break
        grid_t.append(float(sec))
        bpms.append(float(60_000_000.0 / max(1, uspq)))
        pos_in_bar.append(int(step_in_bar % 16))
        bar_idx.append(int(cur_bar))

        tick += step16_tk
        step_in_bar += 1
        if step_in_bar >= steps_per_bar:
            step_in_bar = 0
            cur_bar += 1

    return (
        np.asarray(grid_t, dtype=np.float64),
        np.asarray(bpms, dtype=np.float32),
        np.asarray(pos_in_bar, dtype=np.uint8),
        np.asarray(bar_idx, dtype=np.int32),
        int(primary_ts),
    )


def _grid_from_chart_text(text: str, duration_sec: float, delay_sec: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Parse [Song] Resolution + [SyncTrack] B / TS lines into 1/16 timestamps."""
    res_m = re.search(r"Resolution\s*=\s*(\d+)", text)
    res = int(res_m.group(1)) if res_m else 192
    off_m = re.search(r"Offset\s*=\s*([-\d.]+)", text)
    offset = float(off_m.group(1)) if off_m else 0.0
    step16_tk = max(1, res // 4)

    tempos: list[tuple[int, float]] = []
    ts_events: list[tuple[int, int]] = []
    sync_m = re.search(r"\[SyncTrack\]\s*\{([^}]*)\}", text, re.S)
    if sync_m:
        for raw in sync_m.group(1).splitlines():
            m_b = re.match(r"^\s*(\d+)\s*=\s*B\s+(\d+)", raw)
            if m_b and int(m_b.group(2)) > 0:
                tempos.append((int(m_b.group(1)), float(int(m_b.group(2))) / 1000.0))
            m_t = re.match(r"^\s*(\d+)\s*=\s*TS\s+(\d+)", raw)
            if m_t:
                ts_events.append((int(m_t.group(1)), max(2, min(8, int(m_t.group(2))))))

    tempos.sort()
    if not tempos or tempos[0][0] > 0:
        tempos.insert(0, (0, 120.0))
    ts_events.sort()
    if not ts_events:
        ts_events = [(0, 4)]

    # Build cumulative segments (tick, sec, bpm)
    segs: list[tuple[int, float, float]] = []
    cur_sec = offset + delay_sec
    for i, (tk, bpm) in enumerate(tempos):
        segs.append((tk, cur_sec, bpm))
        if i + 1 < len(tempos):
            cur_sec += ((tempos[i + 1][0] - tk) / res) * (60.0 / bpm)

    primary_ts = 3 if ts_events[0][1] == 3 else 4
    grid_t, bpms, pos_in_bar, bar_idx = [], [], [], []
    si = 0
    tsi = 0
    tick = 0
    bar_b = ts_events[0][1]
    cur_bar = 0
    step_in_bar = 0
    steps_per_bar = bar_b * 4

    while True:
        while si + 1 < len(segs) and segs[si + 1][0] <= tick:
            si += 1
        while tsi + 1 < len(ts_events) and ts_events[tsi + 1][0] <= tick:
            tsi += 1
            new_b = ts_events[tsi][1]
            if new_b != bar_b:
                bar_b = new_b
                steps_per_bar = bar_b * 4
                step_in_bar = 0
                cur_bar += 1

        t0, s0, bpm = segs[si]
        sec = s0 + ((tick - t0) / res) * (60.0 / bpm)
        if sec > duration_sec + 0.15:
            break
        grid_t.append(float(sec))
        bpms.append(float(bpm))
        pos_in_bar.append(int(step_in_bar % 16))
        bar_idx.append(int(cur_bar))

        tick += step16_tk
        step_in_bar += 1
        if step_in_bar >= steps_per_bar:
            step_in_bar = 0
            cur_bar += 1

    return (
        np.asarray(grid_t, dtype=np.float64),
        np.asarray(bpms, dtype=np.float32),
        np.asarray(pos_in_bar, dtype=np.uint8),
        np.asarray(bar_idx, dtype=np.int32),
        int(primary_ts),
    )


def extract_chart_beat_grid(song_entry: dict, duration_sec: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Extract 1/16 beat grid from a manifest entry (.mid, .chart, or .sng)."""
    delay = float(song_entry.get("delay_sec", 0.0))
    fmt = song_entry.get("chart_format", "mid")
    if fmt == "sng" or (song_entry.get("sng_path") and str(song_entry.get("chart_path", "")).lower().endswith(".sng")):
        sng = read_sng(Path(song_entry["sng_path"]).read_bytes())
        files = {f["name"].lower(): f for f in sng.get("files", [])}
        if "notes.mid" in files:
            mid = mido.MidiFile(file=io.BytesIO(files["notes.mid"]["data"]), clip=True)
            return _grid_from_midi_obj(mid, duration_sec, delay_sec=delay)
        chart_f = next((v for k, v in files.items() if k.endswith(".chart")), None)
        if chart_f is not None:
            txt = chart_f["data"].decode("utf-8", errors="replace")
            return _grid_from_chart_text(txt, duration_sec, delay_sec=delay)
        raise RuntimeError("No notes.mid or notes.chart in .sng")

    cp = Path(song_entry.get("chart_path") or song_entry["midi_path"])
    if cp.suffix.lower() == ".chart":
        txt = cp.read_text(encoding="utf-8", errors="replace")
        return _grid_from_chart_text(txt, duration_sec, delay_sec=delay)
    mid = mido.MidiFile(str(cp), clip=True)
    return _grid_from_midi_obj(mid, duration_sec, delay_sec=delay)


def beats_list_to_16th_grid(beats: list[float], time_sig: int = 4, downbeat_p: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert inference beat timestamps [b0, b1, ...] into 1/16 grid, bpm, pos_in_bar, and bar_idx."""
    b_arr = np.asarray(beats, dtype=np.float64)
    if len(b_arr) < 2:
        return np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.uint8), np.zeros(0, dtype=np.int32)
    grid_t: list[float] = []
    bpms: list[float] = []
    pos_in_bar: list[int] = []
    bar_idx: list[int] = []
    ts = max(3, min(4, int(time_sig)))
    for i in range(len(b_arr) - 1):
        t0, t1 = float(b_arr[i]), float(b_arr[i + 1])
        dt = max(1e-3, t1 - t0)
        bpm = float(60.0 / dt)
        b_rel = i - int(downbeat_p)
        bar_i = 0 if b_rel < 0 else (1 + (b_rel // ts) if downbeat_p > 0 else b_rel // ts)
        beat_in_bar = (b_rel % ts) if b_rel >= 0 else (i % ts)
        for q in range(4):
            grid_t.append(t0 + (q * 0.25) * dt)
            bpms.append(bpm)
            pos_in_bar.append(int((beat_in_bar * 4 + q) % 16))
            bar_idx.append(int(bar_i))
    return (
        np.asarray(grid_t, dtype=np.float64),
        np.asarray(bpms, dtype=np.float32),
        np.asarray(pos_in_bar, dtype=np.uint8),
        np.asarray(bar_idx, dtype=np.int32),
    )


def pool_features_to_16th(
    feat_5ch: np.ndarray,
    grid_times: np.ndarray,
    t_start_sec: float = 0.0,
    fps: float = 100.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Pool (C, T, F) 100-fps features onto beat-synced 1/16 slots -> ((C, S_keep, F) float16, keep_indices)."""
    t_len = feat_5ch.shape[1]
    t_end = t_start_sec + t_len / float(fps)
    keep = np.where((grid_times >= t_start_sec - 0.02) & (grid_times < t_end - 0.02))[0]
    if len(keep) == 0:
        return np.zeros((feat_5ch.shape[0], 0, feat_5ch.shape[2]), dtype=np.float16), keep

    out = np.zeros((feat_5ch.shape[0], len(keep), feat_5ch.shape[2]), dtype=np.float16)
    f32 = feat_5ch.astype(np.float32, copy=False)
    for out_i, gk in enumerate(keep):
        tk = float(grid_times[gk]) - t_start_sec
        dt_l = (float(grid_times[gk] - grid_times[gk - 1]) if gk > 0 else 0.125) * 0.45
        dt_r = (float(grid_times[gk + 1] - grid_times[gk]) if gk + 1 < len(grid_times) else 0.125) * 0.45
        f0 = max(0, min(t_len - 1, int(np.floor((tk - dt_l) * fps))))
        f1 = max(f0 + 1, min(t_len, int(np.ceil((tk + dt_r) * fps)) + 1))
        sl = f32[:, f0:f1, :]
        pooled = 0.60 * np.max(sl, axis=1) + 0.40 * np.mean(sl, axis=1)
        out[:, out_i, :] = pooled.astype(np.float16)
    return out, keep


def encode_guitar_16th_tokens(
    events: list[dict],
    sub_times: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode Guitar events onto 1/16 grid slice -> (tokens uint8 0..16, hopo uint8, tap uint8)."""
    s_len = len(sub_times)
    tokens = np.zeros(s_len, dtype=np.uint8)
    hopos = np.zeros(s_len, dtype=np.uint8)
    taps = np.zeros(s_len, dtype=np.uint8)
    if s_len < 2 or not events:
        return tokens, hopos, taps

    t_min, t_max = float(sub_times[0]) - 0.05, float(sub_times[-1]) + 0.08
    # Track onset strength/chord preference if 2 fast notes quantize onto the same 1/16 slot
    onset_slots: dict[int, tuple[int, int, int, int, float]] = {}  # k -> (tok, dur_steps, hopo, tap, err)
    for ev in events:
        et = float(ev["t"])
        if et < t_min or et > t_max:
            continue
        k = int(np.argmin(np.abs(sub_times - et)))
        err = abs(float(sub_times[k]) - et)
        loc_dt = float(sub_times[min(s_len - 1, k + 1)] - sub_times[max(0, k - 1)]) / (2.0 if 0 < k < s_len - 1 else 1.0)
        if err > max(0.06, 0.72 * loc_dt):
            continue
        st15 = frets_to_state15(tuple(ev["frets"]))
        tok = st15 + 1  # 1..15
        end_t = et + float(ev.get("dur", 0.0)) if ev.get("is_sustain") else et
        k_end = int(np.argmin(np.abs(sub_times - end_t))) if end_t > et + 0.04 else k
        dur_steps = max(0, k_end - k)
        h_f = 1 if ev.get("is_hopo") else 0
        t_f = 1 if ev.get("is_tap") else 0
        prev = onset_slots.get(k)
        if prev is None or err < prev[4]:
            onset_slots[k] = (tok, dur_steps, h_f, t_f, err)

    sorted_ks = sorted(onset_slots.keys())
    for idx, k in enumerate(sorted_ks):
        tok, dur_steps, h_f, t_f, _ = onset_slots[k]
        tokens[k] = tok
        hopos[k] = h_f
        taps[k] = t_f
        nxt_k = sorted_ks[idx + 1] if idx + 1 < len(sorted_ks) else s_len
        hold_end = min(nxt_k - 1, k + dur_steps)
        for hk in range(k + 1, hold_end + 1):
            if tokens[hk] == 0:
                tokens[hk] = SUSTAIN_TOKEN

    return tokens, hopos, taps
