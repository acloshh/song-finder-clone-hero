"""Parser for Rock Band PART GUITAR (Expert 5-fret notes, chords, sustains, and pitch contour)."""
from pathlib import Path
import mido
import numpy as np

from guitar_config import GUITAR_FPS, GUITAR_NUM_TARGETS
from midi_parser import _build_tempo_segments, _make_tick_to_sec


def _find_guitar_track(mid: mido.MidiFile) -> mido.MidiTrack | None:
    for track in mid.tracks:
        for msg in track:
            if msg.type == "track_name" and msg.name.strip().upper() == "PART GUITAR":
                return track
    return None


def _build_guitar_events_from_raw(
    raw_notes: list[tuple[int, int, int]],
    tick_to_sec,
    tpb: int,
    delay_sec: float,
    forced_hopo_ticks: set[int] | None = None,
    forced_tap_ticks: set[int] | None = None,
    tap_spans: list[tuple[int, int]] | None = None,
) -> dict:
    """Group raw (start_tick, end_tick, fret) notes into Expert chord/sustain/contour/HOPO/Tap events."""
    if not raw_notes:
        return {"events": [], "has_guitar_track": True, "duration_midi": 0.0}

    raw_notes.sort(key=lambda x: (x[0], x[2]))

    grouped: list[list[tuple[int, int, int]]] = []
    for item in raw_notes:
        if grouped and abs(item[0] - grouped[-1][0][0]) <= 1:
            grouped[-1].append(item)
        else:
            grouped.append([item])

    hopo_thresh_ticks = max(1, int(round(0.36 * tpb)))
    f_hopo = forced_hopo_ticks or set()
    f_tap = forced_tap_ticks or set()

    def _in_tap_span(tk: int) -> bool:
        if not tap_spans:
            return False
        return any(a <= tk < b for a, b in tap_spans)

    events = []
    prev_centroid = None
    prev_t0 = None
    prev_frets = None
    for grp in grouped:
        t0 = grp[0][0]
        t_sec = tick_to_sec(t0) + delay_sec
        if t_sec < 0.0:
            continue
        max_end_tick = max(x[1] for x in grp)
        dur_ticks = max_end_tick - t0
        end_sec = tick_to_sec(max_end_tick) + delay_sec
        dur_sec = max(0.0, end_sec - t_sec)
        frets = tuple(sorted({x[2] for x in grp}))
        centroid = sum(frets) / len(frets)
        is_sustain = (dur_ticks >= 0.45 * tpb) and (dur_sec >= 0.22)

        is_tap = (t0 in f_tap) or _in_tap_span(t0)
        natural_hopo = (
            len(frets) == 1
            and prev_frets is not None
            and len(prev_frets) == 1
            and frets != prev_frets
            and prev_t0 is not None
            and (t0 - prev_t0) <= hopo_thresh_ticks
        )
        # `.chart` `N 5` flips natural HOPO state; MIDI note 101 forces HOPO
        is_hopo = (not is_tap) and (natural_hopo ^ (t0 in f_hopo))

        if prev_centroid is None:
            direction = 0
        else:
            diff = centroid - prev_centroid
            direction = -1 if diff <= -0.35 else (1 if diff >= 0.35 else 0)
        prev_centroid = centroid
        prev_t0 = t0
        prev_frets = frets

        events.append(
            {
                "t": float(t_sec),
                "dur": float(dur_sec),
                "frets": frets,
                "is_chord": len(frets) >= 2,
                "is_sustain": is_sustain,
                "dir": direction,
                "is_hopo": bool(is_hopo),
                "is_tap": bool(is_tap),
            }
        )

    return {
        "events": events,
        "has_guitar_track": True,
        "duration_midi": events[-1]["t"] if events else 0.0,
    }


def parse_rock_band_guitar(midi_path: Path, delay_sec: float = 0.0) -> dict:
    """Parse Expert PART GUITAR events (frets, chords, sustains, contour direction)."""
    mid = mido.MidiFile(str(midi_path), clip=True)
    tpb = mid.ticks_per_beat or 480
    segments, _ = _build_tempo_segments(mid)
    tick_to_sec = _make_tick_to_sec(segments, tpb)

    track = _find_guitar_track(mid)
    if track is None:
        return {"events": [], "has_guitar_track": False, "duration_midi": 0.0}

    abs_tick = 0
    open_notes: dict[int, int] = {}
    raw_notes: list[tuple[int, int, int]] = []  # (start_tick, end_tick, fret 0..4)
    hopo_spans: list[tuple[int, int]] = []
    strum_spans: list[tuple[int, int]] = []
    tap_spans: list[tuple[int, int]] = []
    tap_start = None

    for msg in track:
        abs_tick += msg.time
        if msg.type == "note_on" and msg.velocity > 0 and 96 <= msg.note <= 102:
            if msg.note not in open_notes:
                open_notes[msg.note] = abs_tick
        elif (msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0)) and 96 <= msg.note <= 102:
            if msg.note in open_notes:
                t0 = open_notes.pop(msg.note)
                t1 = max(t0 + 1, abs_tick)
                if msg.note <= 100:
                    raw_notes.append((t0, t1, msg.note - 96))
                elif msg.note == 101:
                    hopo_spans.append((t0, t1))
                elif msg.note == 102:
                    strum_spans.append((t0, t1))
        elif msg.type == "sysex":
            data = getattr(msg, "data", ())
            # Clone Hero / Phase Shift Tap note SysEx: [0x50, 0x53, 0x00, 0x00, diff_or_ff, 0x04, state]
            if len(data) >= 7 and data[0] == 0x50 and data[1] == 0x53 and data[5] == 0x04:
                if data[6] == 1 and tap_start is None:
                    tap_start = abs_tick
                elif data[6] == 0 and tap_start is not None:
                    tap_spans.append((tap_start, max(tap_start + 1, abs_tick)))
                    tap_start = None

    for note, t0 in open_notes.items():
        if note <= 100:
            raw_notes.append((t0, max(t0 + 1, abs_tick), note - 96))

    # Build note ticks whose natural HOPO flag must flip (RB forced HOPO 101 or forced strum 102)
    unique_starts = sorted({r[0] for r in raw_notes})
    hopo_thresh_ticks = max(1, int(round(0.36 * tpb)))
    by_start: dict[int, set[int]] = {}
    for t0, _, fr in raw_notes:
        by_start.setdefault(t0, set()).add(fr)
    forced_flip: set[int] = set()
    prev_t = None
    prev_f = None
    for t0 in unique_starts:
        fs = by_start[t0]
        nat = len(fs) == 1 and prev_f is not None and len(prev_f) == 1 and fs != prev_f and prev_t is not None and (t0 - prev_t) <= hopo_thresh_ticks
        in_fhopo = any(a <= t0 < b for a, b in hopo_spans)
        in_fstrum = any(a <= t0 < b for a, b in strum_spans)
        if (in_fhopo and not nat) or (in_fstrum and nat):
            forced_flip.add(t0)
        prev_t, prev_f = t0, fs

    return _build_guitar_events_from_raw(
        raw_notes,
        tick_to_sec,
        tpb,
        delay_sec,
        forced_hopo_ticks=forced_flip,
        tap_spans=tap_spans or None,
    )


def parse_chart_guitar(chart_path: Path, delay_sec: float = 0.0) -> dict:
    """Parse ExpertSingle events from a Clone Hero / Moonscraper notes.chart file."""
    import re

    text = None
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            text = chart_path.read_text(encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        return {"events": [], "has_guitar_track": False, "duration_midi": 0.0}

    res = 192
    offset_sec = 0.0
    raw_tempos: dict[int, int] = {}
    raw_notes: list[tuple[int, int, int]] = []
    forced_hopo: set[int] = set()
    forced_tap: set[int] = set()
    has_expert_single = False
    section = ""

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line in ("{", "}"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
            if section == "ExpertSingle":
                has_expert_single = True
            continue
        if "=" not in line:
            continue
        if section == "Song":
            k, v = [p.strip() for p in line.split("=", 1)]
            kl = k.lower()
            if kl == "resolution":
                try:
                    res = max(1, int(float(v)))
                except ValueError:
                    pass
            elif kl == "offset":
                try:
                    offset_sec = float(v)
                except ValueError:
                    pass
        elif section == "SyncTrack":
            m = re.match(r"^(\d+)\s*=\s*B\s+(\d+)", line)
            if m:
                bpm_milli = max(1000, int(m.group(2)))
                raw_tempos[int(m.group(1))] = int(round(60_000_000_000.0 / bpm_milli))
        elif section == "ExpertSingle":
            m = re.match(r"^(\d+)\s*=\s*N\s+(\d+)\s+(\d+)", line)
            if m:
                tk, lane, nlen = int(m.group(1)), int(m.group(2)), int(m.group(3))
                if 0 <= lane <= 4:
                    raw_notes.append((tk, tk + max(1, nlen), lane))
                elif lane == 5:
                    forced_hopo.add(tk)
                elif lane == 6:
                    forced_tap.add(tk)

    if not has_expert_single or not raw_notes:
        return {"events": [], "has_guitar_track": has_expert_single, "duration_midi": 0.0}

    if 0 not in raw_tempos:
        raw_tempos[0] = 500000
    sorted_tempos = sorted(raw_tempos.items())
    segments: list[tuple[int, float, int]] = []
    cur_sec = 0.0
    for idx, (tick, uspq) in enumerate(sorted_tempos):
        segments.append((tick, cur_sec, uspq))
        if idx + 1 < len(sorted_tempos):
            next_tick = sorted_tempos[idx + 1][0]
            cur_sec += (next_tick - tick) / res * (uspq / 1_000_000.0)
    tick_to_sec = _make_tick_to_sec(segments, res)

    return _build_guitar_events_from_raw(
        raw_notes,
        tick_to_sec,
        res,
        delay_sec + offset_sec,
        forced_hopo_ticks=forced_hopo,
        forced_tap_ticks=forced_tap,
    )


def parse_guitar_chart_text(text: str, delay_sec: float = 0.0) -> dict:
    """Parse ExpertSingle directly from notes.chart string contents."""
    import tempfile, os
    fd, tmp = tempfile.mkstemp(suffix=".chart")
    os.close(fd)
    tp = Path(tmp)
    try:
        tp.write_text(text, encoding="utf-8")
        return parse_chart_guitar(tp, delay_sec=delay_sec)
    finally:
        tp.unlink(missing_ok=True)


def parse_guitar_from_sng_bytes(sng: dict, delay_sec: float = 0.0) -> dict:
    """Parse Expert Guitar directly from an unpacked .sng dict (notes.mid preferred, else notes.chart)."""
    import tempfile, os
    by_name = {f["name"].lower(): f["data"] for f in sng.get("files", [])}
    if "notes.mid" in by_name:
        fd, tmp = tempfile.mkstemp(suffix=".mid")
        os.close(fd)
        tp = Path(tmp)
        try:
            tp.write_bytes(by_name["notes.mid"])
            res = parse_rock_band_guitar(tp, delay_sec=delay_sec)
            if res["has_guitar_track"] and res["events"]:
                res["chart_format"] = "mid"
                return res
        finally:
            tp.unlink(missing_ok=True)
    if "notes.chart" in by_name:
        txt = by_name["notes.chart"].decode("utf-8-sig", errors="replace")
        res = parse_guitar_chart_text(txt, delay_sec=delay_sec)
        res["chart_format"] = "chart"
        return res
    return {"events": [], "has_guitar_track": False, "duration_midi": 0.0}


def parse_guitar_chart_any(song: dict) -> dict:
    """Parse Expert guitar events from either notes.mid or notes.chart specified in manifest entry."""
    fmt = song.get("chart_format", "mid")
    path = Path(song.get("chart_path") or song["midi_path"])
    delay_sec = float(song.get("delay_sec", 0.0))
    if fmt == "chart" or path.suffix.lower() == ".chart":
        return parse_chart_guitar(path, delay_sec=delay_sec)
    return parse_rock_band_guitar(path, delay_sec=delay_sec)


def guitar_events_to_targets(
    events: list[dict],
    num_frames: int,
    fps: float = GUITAR_FPS,
    spread_sigma: float = 0.75,
) -> np.ndarray:
    """Build (num_frames, 11) float32 target matrix from guitar events."""
    targets = np.zeros((num_frames, GUITAR_NUM_TARGETS), dtype=np.float32)
    if num_frames <= 0 or not events:
        return targets

    if spread_sigma > 0.0:
        radius = max(1, int(round(2.0 * spread_sigma)))
        offsets = np.arange(-radius, radius + 1, dtype=np.float32)
        weights = np.exp(-0.5 * (offsets / spread_sigma) ** 2).astype(np.float32)
    else:
        offsets = np.array([0], dtype=np.float32)
        weights = np.array([1.0], dtype=np.float32)

    for ev in events:
        center = int(round(ev["t"] * fps))
        dir_ch = 8 + (int(ev["dir"]) + 1)  # 8:down, 9:same, 10:up
        frets = ev["frets"]
        is_chord = bool(ev["is_chord"])

        for off, w in zip(offsets, weights):
            f = center + int(off)
            if not (0 <= f < num_frames):
                continue
            if w > targets[f, 0]:
                targets[f, 0] = w
            if is_chord and w > targets[f, 1]:
                targets[f, 1] = w
            for fr in frets:
                if w > targets[f, 3 + fr]:
                    targets[f, 3 + fr] = w
            if w > targets[f, dir_ch]:
                targets[f, dir_ch] = w

        if ev.get("is_sustain") and ev["dur"] > 0.05:
            s0 = max(0, int(round((ev["t"] + 0.03) * fps)))
            s1 = min(num_frames, int(round((ev["t"] + ev["dur"] - 0.02) * fps)))
            if s1 > s0:
                targets[s0:s1, 2] = 1.0

    return targets
