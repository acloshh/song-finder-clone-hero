"""Parser for Rock Band song.ini and notes.mid (PART DRUMS with Pro Drums tom markers)."""
from bisect import bisect_right
from pathlib import Path
import mido
import numpy as np

from config import DRUM_CLASSES, FPS, NUM_CLASSES

# Rock Band MIDI Pro Drums tom markers (note active = Tom, inactive = Cymbal)
_TOM_MARKER_NOTES = {
    110: 98,   # Yellow tom marker -> note 98 becomes tom1 instead of hihat
    111: 99,   # Blue tom marker -> note 99 becomes tom2 instead of ride
    112: 100,  # Green tom marker -> note 100 becomes floor_tom instead of crash
}


def parse_song_ini(song_dir: Path) -> dict:
    """Parse song.ini metadata with utf-8/latin-1 fallback."""
    ini_path = song_dir / "song.ini"
    meta = {
        "name": song_dir.name,
        "artist": "Unknown",
        "delay_sec": 0.0,
        "pro_drums": False,
        "diff_drums": None,
        "song_length_ms": None,
    }
    if not ini_path.is_file():
        return meta

    text = None
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            text = ini_path.read_text(encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        return meta

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("[") or "=" not in line:
            continue
        k, v = [part.strip() for part in line.split("=", 1)]
        kl = k.lower()
        if kl == "name" and v:
            meta["name"] = v
        elif kl == "artist" and v:
            meta["artist"] = v
        elif kl == "delay":
            try:
                meta["delay_sec"] = float(v) / 1000.0
            except ValueError:
                pass
        elif kl == "pro_drums":
            meta["pro_drums"] = v.lower() in ("true", "1", "yes")
        elif kl == "diff_drums":
            try:
                meta["diff_drums"] = int(v)
            except ValueError:
                pass
        elif kl == "song_length":
            try:
                meta["song_length_ms"] = float(v)
            except ValueError:
                pass
    return meta


def _build_tempo_segments(mid: mido.MidiFile) -> tuple[list[tuple[int, float, int]], list[tuple[float, float]]]:
    """Build sorted cumulative tempo segments (tick, sec, uspq) and BPM list."""
    raw_tempos: dict[int, int] = {}
    for track in mid.tracks:
        abs_tick = 0
        for msg in track:
            abs_tick += msg.time
            if msg.type == "set_tempo" and msg.tempo > 0:
                raw_tempos[abs_tick] = msg.tempo

    if 0 not in raw_tempos:
        raw_tempos[0] = 500000  # standard 120 BPM fallback

    sorted_tempos = sorted(raw_tempos.items())
    tpb = mid.ticks_per_beat or 480
    segments: list[tuple[int, float, int]] = []
    tempos_sec: list[tuple[float, float]] = []
    cur_sec = 0.0

    for idx, (tick, uspq) in enumerate(sorted_tempos):
        segments.append((tick, cur_sec, uspq))
        tempos_sec.append((cur_sec, 60_000_000.0 / uspq))
        if idx + 1 < len(sorted_tempos):
            next_tick = sorted_tempos[idx + 1][0]
            cur_sec += (next_tick - tick) / tpb * (uspq / 1_000_000.0)

    return segments, tempos_sec


def _make_tick_to_sec(segments: list[tuple[int, float, int]], tpb: int):
    seg_ticks = [s[0] for s in segments]

    def tick_to_sec(tick: int) -> float:
        i = bisect_right(seg_ticks, tick) - 1
        if i < 0:
            i = 0
        t0, s0, uspq = segments[i]
        return s0 + (tick - t0) / tpb * (uspq / 1_000_000.0)

    return tick_to_sec


def _find_drums_track(mid: mido.MidiFile) -> mido.MidiTrack | None:
    for track in mid.tracks:
        for msg in track:
            if msg.type == "track_name" and msg.name.strip().upper() == "PART DRUMS":
                return track
    return None


def _merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    intervals.sort()
    merged = [intervals[0]]
    for start, end in intervals[1:]:
        prev_s, prev_e = merged[-1]
        if start <= prev_e:
            merged[-1] = (prev_s, max(prev_e, end))
        else:
            merged.append((start, end))
    return merged


def _is_tom_active(tick: int, merged_intervals: list[tuple[int, int]], starts: list[int]) -> bool:
    """Return True when `tick` falls inside an active Pro Drums tom marker interval."""
    if not merged_intervals:
        return False
    # Allow 1-tick tolerance at interval start for MIDI quantization jitter
    idx = bisect_right(starts, tick + 1) - 1
    if idx < 0:
        return False
    start, end = merged_intervals[idx]
    if start == end:
        return start - 1 <= tick <= end + 1
    return start - 1 <= tick < end


def parse_rock_band_drums(
    midi_path: Path,
    delay_sec: float = 0.0,
    include_double_kick: bool = True,
) -> dict:
    """Parse Expert Pro Drums events from a Rock Band notes.mid file.

    Returns dict with:
      - events: sorted list of (time_sec, class_idx)
      - counts: dict mapping class name -> hit count
      - tempos: list of (time_sec, bpm)
      - duration_midi: last drum event timestamp in seconds
      - has_drums_track: bool
    """
    mid = mido.MidiFile(str(midi_path), clip=True)
    tpb = mid.ticks_per_beat or 480
    segments, tempos_sec = _build_tempo_segments(mid)
    tick_to_sec = _make_tick_to_sec(segments, tpb)

    track = _find_drums_track(mid)
    empty_counts = {c: 0 for c in DRUM_CLASSES}
    if track is None:
        return {
            "events": [],
            "counts": empty_counts,
            "tempos": tempos_sec,
            "duration_midi": 0.0,
            "has_drums_track": False,
        }

    abs_tick = 0
    open_toms: dict[int, int] = {}
    tom_intervals: dict[int, list[tuple[int, int]]] = {110: [], 111: [], 112: []}
    raw_hits: list[tuple[int, int]] = []  # (tick, midi_note)
    valid_notes = {96, 97, 98, 99, 100} | ({95} if include_double_kick else set())
    has_five_lane = False
    has_tom_markers = False

    for msg in track:
        abs_tick += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            note = msg.note
            if note in tom_intervals:
                has_tom_markers = True
                if note not in open_toms:
                    open_toms[note] = abs_tick
            elif note == 101:
                has_five_lane = True
            elif note in valid_notes:
                raw_hits.append((abs_tick, note))
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            note = msg.note
            if note in open_toms:
                tom_intervals[note].append((open_toms.pop(note), abs_tick))

    for note, start in open_toms.items():
        tom_intervals[note].append((start, max(start + 1, abs_tick)))

    merged_toms = {n: _merge_intervals(ivs) for n, ivs in tom_intervals.items()}
    tom_starts = {n: [iv[0] for iv in merged_toms[n]] for n in merged_toms}

    seen = set()
    events: list[tuple[float, int]] = []
    for tick, note in raw_hits:
        t = tick_to_sec(tick) + delay_sec
        if t < 0.0:
            continue
        if note in (95, 96):
            cls = 0  # kick
        elif note == 97:
            cls = 1  # snare
        elif note == 98:
            cls = 3 if _is_tom_active(tick, merged_toms[110], tom_starts[110]) else 2
        elif note == 99:
            cls = 5 if _is_tom_active(tick, merged_toms[111], tom_starts[111]) else 4
        elif note == 100:
            cls = 7 if _is_tom_active(tick, merged_toms[112], tom_starts[112]) else 6
        else:
            continue

        key = (round(t, 4), cls)
        if key in seen:
            continue
        seen.add(key)
        events.append((t, cls))

    events.sort(key=lambda x: (x[0], x[1]))
    counts = {c: 0 for c in DRUM_CLASSES}
    for _, cls in events:
        counts[DRUM_CLASSES[cls]] += 1

    return {
        "events": events,
        "counts": counts,
        "tempos": tempos_sec,
        "duration_midi": events[-1][0] if events else 0.0,
        "has_drums_track": True,
        "has_five_lane": has_five_lane,
        "has_tom_markers": has_tom_markers,
    }


def parse_gh5_drums(
    midi_path: Path,
    delay_sec: float = 0.0,
    include_double_kick: bool = True,
) -> dict:
    """Parse unambiguous classes (kick=0, snare=1, floor_tom=7) from Guitar Hero 5-lane PART DRUMS."""
    mid = mido.MidiFile(str(midi_path), clip=True)
    tpb = mid.ticks_per_beat or 480
    segments, tempos_sec = _build_tempo_segments(mid)
    tick_to_sec = _make_tick_to_sec(segments, tpb)

    track = _find_drums_track(mid)
    empty_counts = {c: 0 for c in DRUM_CLASSES}
    if track is None:
        return {
            "events": [],
            "counts": empty_counts,
            "tempos": tempos_sec,
            "duration_midi": 0.0,
            "has_drums_track": False,
        }

    abs_tick = 0
    note_map = {96: 0, 97: 1, 101: 7}
    if include_double_kick:
        note_map[95] = 0

    seen = set()
    events: list[tuple[float, int]] = []
    for msg in track:
        abs_tick += msg.time
        if msg.type == "note_on" and msg.velocity > 0 and msg.note in note_map:
            t = tick_to_sec(abs_tick) + delay_sec
            if t < 0.0:
                continue
            cls = note_map[msg.note]
            key = (round(t, 4), cls)
            if key not in seen:
                seen.add(key)
                events.append((t, cls))

    events.sort(key=lambda x: (x[0], x[1]))
    counts = {c: 0 for c in DRUM_CLASSES}
    for _, cls in events:
        counts[DRUM_CLASSES[cls]] += 1

    return {
        "events": events,
        "counts": counts,
        "tempos": tempos_sec,
        "duration_midi": events[-1][0] if events else 0.0,
        "has_drums_track": True,
        "has_five_lane": has_five_lane,
        "has_tom_markers": has_tom_markers,
    }


def events_to_frame_targets(
    events: list[tuple[float, int]],
    num_frames: int,
    fps: float = FPS,
    spread_sigma_frames: float = 0.0,
) -> np.ndarray:
    """Convert [(time_sec, class_idx), ...] into a (num_frames, NUM_CLASSES) float32 target matrix."""
    targets = np.zeros((num_frames, NUM_CLASSES), dtype=np.float32)
    if num_frames <= 0 or not events:
        return targets

    if spread_sigma_frames <= 0.0:
        for t, cls in events:
            f = int(round(t * fps))
            if 0 <= f < num_frames:
                targets[f, cls] = 1.0
        return targets

    radius = max(1, int(round(2.0 * spread_sigma_frames)))
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    weights = np.exp(-0.5 * (offsets / spread_sigma_frames) ** 2).astype(np.float32)
    for t, cls in events:
        center = int(round(t * fps))
        for off, w in zip(offsets, weights):
            f = center + int(off)
            if 0 <= f < num_frames and w > targets[f, cls]:
                targets[f, cls] = w
    return targets


def parse_chart_drums(
    chart_path_or_text,
    delay_sec: float = 0.0,
    include_double_kick: bool = True,
) -> dict:
    """Parse [ExpertDrums] from a Clone Hero .chart file or text string into canonical 8-class Pro Drums."""
    import re

    empty_counts = {c: 0 for c in DRUM_CLASSES}
    if isinstance(chart_path_or_text, Path):
        text = None
        for enc in ("utf-8-sig", "utf-8", "latin-1"):
            try:
                text = chart_path_or_text.read_text(encoding=enc)
                break
            except UnicodeDecodeError:
                continue
        if text is None:
            return {"events": [], "counts": empty_counts, "tempos": [], "duration_midi": 0.0, "has_drums_track": False, "has_five_lane": False, "has_pro_markers": False}
    else:
        text = str(chart_path_or_text)

    res = 192
    offset_sec = 0.0
    raw_tempos: dict[int, int] = {}
    by_tick: dict[int, set[int]] = {}
    has_drums = False
    section = ""

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line in ("{", "}"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
            if section == "ExpertDrums":
                has_drums = True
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
            if m and int(m.group(2)) > 0:
                raw_tempos[int(m.group(1))] = int(round(60_000_000_000.0 / int(m.group(2))))
        elif section == "ExpertDrums":
            m = re.match(r"^(\d+)\s*=\s*N\s+(\d+)\s+(\d+)", line)
            if m:
                tk, fret = int(m.group(1)), int(m.group(2))
                by_tick.setdefault(tk, set()).add(fret)

    if not has_drums or not by_tick:
        return {"events": [], "counts": empty_counts, "tempos": [], "duration_midi": 0.0, "has_drums_track": False, "has_five_lane": False, "has_pro_markers": False}

    if 0 not in raw_tempos:
        raw_tempos[0] = 500000
    sorted_tempos = sorted(raw_tempos.items())
    segments: list[tuple[int, float, int]] = []
    tempos_sec: list[tuple[float, float]] = []
    cur_sec = 0.0
    for idx, (tick, uspq) in enumerate(sorted_tempos):
        segments.append((tick, cur_sec, uspq))
        tempos_sec.append((cur_sec, 60_000_000.0 / uspq))
        if idx + 1 < len(sorted_tempos):
            next_tick = sorted_tempos[idx + 1][0]
            cur_sec += (next_tick - tick) / res * (uspq / 1_000_000.0)
    tick_to_sec = _make_tick_to_sec(segments, res)

    has_five_lane = False
    has_pro_markers = False
    events: list[tuple[float, int]] = []
    seen = set()
    for tk, frets in sorted(by_tick.items()):
        t = tick_to_sec(tk) + delay_sec + offset_sec
        if t < 0.0:
            continue
        if 5 in frets:
            has_five_lane = True
        if any(f in frets for f in (66, 67, 68)):
            has_pro_markers = True
        hit_classes: list[int] = []
        if 0 in frets or (include_double_kick and 32 in frets):
            hit_classes.append(0)
        if 1 in frets:
            hit_classes.append(1)
        if 2 in frets:
            hit_classes.append(2 if 66 in frets else 3)
        if 3 in frets:
            hit_classes.append(4 if 67 in frets else 5)
        if 4 in frets:
            hit_classes.append(6 if 68 in frets else 7)
        for cls in hit_classes:
            key = (round(t, 4), cls)
            if key not in seen:
                seen.add(key)
                events.append((t, cls))

    events.sort(key=lambda x: (x[0], x[1]))
    counts = {c: 0 for c in DRUM_CLASSES}
    for _, cls in events:
        counts[DRUM_CLASSES[cls]] += 1
    return {
        "events": events,
        "counts": counts,
        "tempos": tempos_sec,
        "duration_midi": events[-1][0] if events else 0.0,
        "has_drums_track": True,
        "has_five_lane": has_five_lane,
        "has_pro_markers": has_pro_markers,
    }


def parse_drums_from_sng_bytes(sng: dict, delay_sec: float = 0.0) -> dict:
    """Parse Pro Drums directly from an unpacked .sng dict (preferring notes.mid when present, else notes.chart)."""
    import io

    by_name = {f["name"].lower(): f["data"] for f in sng.get("files", [])}
    empty_counts = {c: 0 for c in DRUM_CLASSES}
    if "notes.mid" in by_name:
        mid = mido.MidiFile(file=io.BytesIO(by_name["notes.mid"]), clip=True)
        # Re-use file-based parser via BytesIO by saving minimal tmp only if needed; inline fast path:
        import tempfile, os
        fd, tmp = tempfile.mkstemp(suffix=".mid")
        os.close(fd)
        tp = Path(tmp)
        try:
            tp.write_bytes(by_name["notes.mid"])
            res = parse_rock_band_drums(tp, delay_sec=delay_sec)
            if res["has_drums_track"]:
                res["chart_format"] = "mid"
                return res
        finally:
            tp.unlink(missing_ok=True)
    if "notes.chart" in by_name:
        txt = by_name["notes.chart"].decode("utf-8-sig", errors="replace")
        res = parse_chart_drums(txt, delay_sec=delay_sec)
        res["chart_format"] = "chart"
        return res
    return {"events": [], "counts": empty_counts, "tempos": [], "duration_midi": 0.0, "has_drums_track": False, "has_five_lane": False, "has_pro_markers": False}


