"""Parser for Rock Band / Clone Hero PART BASS (ExpertDoubleBass 5-fret notes, sustains, and contour)."""
from __future__ import annotations

import os
from pathlib import Path
import re
import tempfile

import mido

from guitar_midi_parser import _build_guitar_events_from_raw
from midi_parser import _build_tempo_segments, _make_tick_to_sec


def _find_bass_track(mid: mido.MidiFile) -> mido.MidiTrack | None:
    for track in mid.tracks:
        for msg in track:
            if msg.type == "track_name" and msg.name.strip().upper() == "PART BASS":
                return track
    return None


def parse_rock_band_bass(midi_path: Path, delay_sec: float = 0.0) -> dict:
    """Parse Expert PART BASS events from a Rock Band notes.mid file."""
    mid = mido.MidiFile(str(midi_path), clip=True)
    tpb = mid.ticks_per_beat or 480
    segments, _ = _build_tempo_segments(mid)
    tick_to_sec = _make_tick_to_sec(segments, tpb)

    track = _find_bass_track(mid)
    if track is None:
        return {"events": [], "has_bass_track": False, "duration_midi": 0.0}

    abs_tick = 0
    open_notes: dict[int, int] = {}
    raw_notes: list[tuple[int, int, int]] = []
    for msg in track:
        abs_tick += msg.time
        if msg.type == "note_on" and msg.velocity > 0 and 96 <= msg.note <= 100:
            if msg.note not in open_notes:
                open_notes[msg.note] = abs_tick
        elif (msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0)) and 96 <= msg.note <= 100:
            if msg.note in open_notes:
                t0 = open_notes.pop(msg.note)
                t1 = max(t0 + 1, abs_tick)
                raw_notes.append((t0, t1, msg.note - 96))
    for note, t0 in open_notes.items():
        raw_notes.append((t0, max(t0 + 1, abs_tick), note - 96))

    res = _build_guitar_events_from_raw(raw_notes, tick_to_sec, tpb, delay_sec)
    res["has_bass_track"] = bool(res.get("events"))
    return res


def parse_chart_bass(chart_path_or_text, delay_sec: float = 0.0) -> dict:
    """Parse [ExpertDoubleBass] events from a Clone Hero .chart file or text string."""
    if isinstance(chart_path_or_text, Path):
        text = None
        for enc in ("utf-8-sig", "utf-8", "latin-1"):
            try:
                text = chart_path_or_text.read_text(encoding=enc)
                break
            except UnicodeDecodeError:
                continue
        if text is None:
            return {"events": [], "has_bass_track": False, "duration_midi": 0.0}
    else:
        text = str(chart_path_or_text)

    res = 192
    offset_sec = 0.0
    raw_tempos: dict[int, int] = {}
    raw_notes: list[tuple[int, int, int]] = []
    has_bass = False
    section = ""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line in ("{", "}"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
            if section == "ExpertDoubleBass":
                has_bass = True
            continue
        if "=" not in line:
            continue
        if section == "Song":
            k, v = [p.strip() for p in line.split("=", 1)]
            if k.lower() == "resolution":
                try:
                    res = max(1, int(float(v)))
                except ValueError:
                    pass
            elif k.lower() == "offset":
                try:
                    offset_sec = float(v)
                except ValueError:
                    pass
        elif section == "SyncTrack":
            m = re.match(r"^(\d+)\s*=\s*B\s+(\d+)", line)
            if m:
                bpm_milli = max(1000, int(m.group(2)))
                raw_tempos[int(m.group(1))] = int(round(60_000_000_000.0 / bpm_milli))
        elif section == "ExpertDoubleBass":
            m = re.match(r"^(\d+)\s*=\s*N\s+(\d+)\s+(\d+)", line)
            if m:
                tk, lane, nlen = int(m.group(1)), int(m.group(2)), int(m.group(3))
                if 0 <= lane <= 4:
                    raw_notes.append((tk, tk + max(1, nlen), lane))
                elif lane == 7:
                    # Open bass note -> map to lowest fret (green=0) for 5-fret compatibility
                    raw_notes.append((tk, tk + max(1, nlen), 0))

    if not has_bass or not raw_notes:
        return {"events": [], "has_bass_track": False, "duration_midi": 0.0}
    if 0 not in raw_tempos:
        raw_tempos[0] = 500000

    # Build piecewise linear tick->sec map
    sorted_t = sorted(raw_tempos.items())
    segs: list[tuple[int, float, int]] = []
    cur_sec = 0.0
    prev_tk, prev_us = sorted_t[0]
    segs.append((prev_tk, cur_sec, prev_us))
    for tk, us in sorted_t[1:]:
        cur_sec += ((tk - prev_tk) / res) * (prev_us / 1_000_000.0)
        segs.append((tk, cur_sec, us))
        prev_tk, prev_us = tk, us
    seg_starts = [s[0] for s in segs]

    from bisect import bisect_right

    def tick_to_sec(tk: int) -> float:
        i = max(0, bisect_right(seg_starts, tk) - 1)
        st_tk, st_sec, us = segs[i]
        return st_sec + ((tk - st_tk) / res) * (us / 1_000_000.0) + offset_sec

    out = _build_guitar_events_from_raw(raw_notes, tick_to_sec, res, delay_sec)
    out["has_bass_track"] = bool(out.get("events"))
    return out


def parse_bass_from_sng_bytes(sng: dict, delay_sec: float = 0.0) -> dict:
    """Parse Expert PART BASS directly from an unpacked .sng dict."""
    by_name = {f["name"].lower(): f["data"] for f in sng.get("files", [])}
    if "notes.mid" in by_name:
        fd, tmp = tempfile.mkstemp(suffix=".mid")
        os.close(fd)
        tp = Path(tmp)
        try:
            tp.write_bytes(by_name["notes.mid"])
            res = parse_rock_band_bass(tp, delay_sec=delay_sec)
            if res.get("has_bass_track"):
                return res
        finally:
            tp.unlink(missing_ok=True)
    if "notes.chart" in by_name:
        txt = by_name["notes.chart"].decode("utf-8-sig", errors="replace")
        return parse_chart_bass(txt, delay_sec=delay_sec)
    return {"events": [], "has_bass_track": False, "duration_midi": 0.0}


def parse_song_bass_linux(s: dict) -> dict | None:
    """Resolve manifest song entry and parse Expert PART BASS ground-truth events."""
    from config import resolve_manifest_path
    from sng_format import read_sng

    delay = float(s.get("delay_sec", 0.0))
    is_sng = bool(s.get("is_community") or s.get("chart_format") == "sng")
    try:
        if is_sng and s.get("sng_path"):
            sng = read_sng(resolve_manifest_path(s["sng_path"]).read_bytes())
            return parse_bass_from_sng_bytes(sng, delay_sec=delay)
        if s.get("chart_format") == "chart" and s.get("chart_path"):
            return parse_chart_bass(resolve_manifest_path(s["chart_path"]), delay_sec=delay)
        if s.get("midi_path"):
            return parse_rock_band_bass(resolve_manifest_path(s["midi_path"]), delay_sec=delay)
    except Exception:
        return None
    return None
