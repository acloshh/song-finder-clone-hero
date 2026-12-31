"""Inject Pro Drums V11/V12 (EMHX + Pro cymbals + anti-flam quantization) into community Clone Hero song folders.

Supports:
  - Folders with `notes.chart`, `notes.mid`, BOTH, or audio-only (`song.ogg` + `song.ini`).
  - Exact tempo-map alignment using the chart's own `[SyncTrack]` (including `Resolution`, `Offset`,
    and `song.ini` `delay`) or MIDI tempo track — zero BPM drift against existing Guitar/Bass/Lyrics.
  - Automatic stem detection: uses isolated `drums.*` / `drums_1..4.*` directly when present, or
    separates drums from `song.ogg` / multi-stem mix via BS-Roformer-SW (or HTDemucs fallback).
  - Clean packaging as full Clone Hero folder `.zip`, lightweight patch `.zip` (`notes.*` + `song.ini`),
    or `.sng` archive.
"""
from __future__ import annotations

from bisect import bisect_right
import io
import logging
from pathlib import Path
import re
from typing import Any, Callable
import zipfile

import mido
import numpy as np

from chart_builder import (
    RES,
    V7_DRUM_DECODER_CFG,
    decode_audio_ffmpeg,
    encode_ogg_ffmpeg,
    estimate_smart_beat_grid,
    get_drum_decoder_cfg,
    infer_pro_drums_probs,
    make_sec_converter,
    make_tick_converter,
    probs_to_hits,
    quantize_drum_hits,
)
from config import SAMPLE_RATE
from emhx_downcharter import downchart_guitar_or_bass, downchart_pro_drums
from inject_gh3_pro_drums import (
    _build_part_drums_track,
    _estimate_drum_tier,
    _midi_tempo_converters,
    _update_song_ini,
)
from inject_pack_pro_drums import _inject_drums_into_chart_file
from midi_parser import parse_rock_band_drums, parse_song_ini
from sng_format import write_sng
from structure_analyzer import generate_star_power_phrases

log = logging.getLogger("community_drums_injector")

AUDIO_EXTS = {".ogg", ".opus", ".mp3", ".wav", ".flac", ".m4a"}
EXCLUDED_AUDIO_RE = re.compile(r"^(crowd|preview)(\b|[._-])", re.IGNORECASE)
DRUM_STEM_RE = re.compile(r"^drums(?:_([1-4]))?$", re.IGNORECASE)
BASS_STEM_RE = re.compile(r"^bass$", re.IGNORECASE)


def _safe_filename(text: str, fallback: str = "song") -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", (text or "").strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    return cleaned[:90] or fallback


def _read_text_auto(path: Path) -> str:
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="replace")


def classify_community_song_files(song_dir: Path) -> dict[str, Any]:
    """Classify chart, MIDI, song.ini, audio stems, and extra assets inside a Clone Hero song folder."""
    files = sorted((p for p in song_dir.iterdir() if p.is_file()), key=lambda p: p.name.lower())
    chart_path = None
    midi_path = None
    ini_path = None
    drum_numbered: list[Path] = []
    drum_single: list[Path] = []
    bass_audio: list[Path] = []
    other_audio: list[Path] = []
    extra_files: list[Path] = []

    for p in files:
        low = p.name.lower()
        if low == "notes.chart":
            chart_path = p
        elif low == "notes.mid":
            midi_path = p
        elif low == "song.ini":
            ini_path = p
        elif p.suffix.lower() in AUDIO_EXTS:
            stem = p.stem.strip()
            if EXCLUDED_AUDIO_RE.match(stem):
                extra_files.append(p)
                continue
            m_d = DRUM_STEM_RE.match(stem)
            if m_d:
                if m_d.group(1) is not None:
                    drum_numbered.append(p)
                else:
                    drum_single.append(p)
            else:
                if BASS_STEM_RE.match(stem):
                    bass_audio.append(p)
                other_audio.append(p)
        else:
            extra_files.append(p)

    drum_audio = drum_numbered if drum_numbered else drum_single
    mix_audio = sorted(drum_audio + other_audio, key=lambda p: p.name.lower())
    return {
        "chart_path": chart_path,
        "midi_path": midi_path,
        "ini_path": ini_path,
        "drum_audio": drum_audio,
        "bass_audio": bass_audio,
        "other_audio": other_audio,
        "mix_audio": mix_audio,
        "extra_files": extra_files,
        "all_files": files,
    }


def _chart_tempo_converters(chart_text: str, duration: float, delay_sec: float = 0.0):
    """Build exact sec <-> chart_tick (RES=192) converters from a Clone Hero .chart `[Song]` & `[SyncTrack]`."""
    c_res = RES
    offset_sec = 0.0
    raw_tempos: dict[int, int] = {}
    section = ""

    for raw_line in chart_text.splitlines():
        line = raw_line.strip()
        if not line or line in ("{", "}"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
            continue
        if "=" not in line:
            continue
        if section == "Song":
            k, v = [p.strip() for p in line.split("=", 1)]
            kl = k.lower()
            v_clean = v.strip().strip('"')
            if kl == "resolution":
                try:
                    c_res = max(1, int(float(v_clean)))
                except ValueError:
                    pass
            elif kl == "offset":
                try:
                    offset_sec = float(v_clean)
                except ValueError:
                    pass
        elif section == "SyncTrack":
            m = re.match(r"^(\d+)\s*=\s*B\s+(\d+)", line)
            if m and int(m.group(2)) > 0:
                raw_tempos[int(m.group(1))] = int(round(60_000_000_000.0 / int(m.group(2))))

    if 0 not in raw_tempos:
        raw_tempos[0] = 500_000  # 120 BPM default

    sorted_tempos = sorted(raw_tempos.items())
    segments: list[tuple[int, float, int]] = []
    tempos_sec: list[tuple[float, float]] = []
    cur_sec = 0.0
    for idx, (tk, uspq) in enumerate(sorted_tempos):
        segments.append((tk, cur_sec, uspq))
        tempos_sec.append((cur_sec, 60_000_000.0 / uspq))
        if idx + 1 < len(sorted_tempos):
            nxt_tk = sorted_tempos[idx + 1][0]
            cur_sec += (nxt_tk - tk) / float(c_res) * (uspq / 1_000_000.0)

    seg_ticks = [s[0] for s in segments]
    seg_secs = [s[1] for s in segments]
    total_offset = float(delay_sec) + float(offset_sec)

    def sec_to_chart_tick(sec: float) -> float:
        t = max(0.0, float(sec) - total_offset)
        idx = bisect_right(seg_secs, t) - 1
        idx = max(0, min(len(segments) - 1, idx))
        st_tick, st_sec, uspq = segments[idx]
        return float(st_tick) + (t - st_sec) * (1_000_000.0 / uspq) * float(c_res)

    def chart_tick_to_sec(ctk: float) -> float:
        ct = max(0.0, float(ctk))
        idx = bisect_right(seg_ticks, ct) - 1
        idx = max(0, min(len(segments) - 1, idx))
        st_tick, st_sec, uspq = segments[idx]
        return total_offset + st_sec + (ct - st_tick) / float(c_res) * (uspq / 1_000_000.0)

    def to_tick_res(sec: float) -> float:
        return sec_to_chart_tick(sec) * (float(RES) / float(c_res))

    def to_sec_res(rtick: float) -> float:
        return chart_tick_to_sec(float(rtick) * (float(c_res) / float(RES)))

    bpms = [b for _, b in tempos_sec if 35.0 <= b <= 320.0]
    med_bpm = float(np.median(bpms)) if bpms else 120.0
    end_ctk = sec_to_chart_tick(duration)
    total_bars = max(1, int(end_ctk // (4 * c_res)))
    return to_tick_res, to_sec_res, med_bpm, total_bars, c_res


def _build_skeleton_chart_from_beats(
    beats: list[float],
    *,
    name: str,
    artist: str,
    bpm: float,
    time_sig: int = 4,
    audio_stream_name: str = "song.ogg",
) -> str:
    """Create a minimal valid Clone Hero `.chart` skeleton when only audio + song.ini were provided."""
    sync_events: list[tuple[int, int, str]] = []
    if len(beats) >= 2:
        from pipeline.beat_grid import canonicalize_sync_track

        _, canon_lines = canonicalize_sync_track(beats, res=RES, time_sig=time_sig, downbeat_p=0)
        sync_lines = [f"  {ln}" for ln in canon_lines]
    else:
        sync_events.append((0, 0, f"  0 = B {int(round(bpm * 1000))}"))
        sync_events.append((0, 1, f"  0 = TS {int(time_sig)}"))
        sync_lines = [ln for _, _, ln in sync_events]

    safe_name = name.replace('"', "'")
    safe_artist = artist.replace('"', "'")
    return (
        "[Song]\n"
        "{\n"
        f'  Name = "{safe_name}"\n'
        f'  Artist = "{safe_artist}"\n'
        '  Charter = "CH Buscador IA"\n'
        "  Offset = 0\n"
        f"  Resolution = {RES}\n"
        "  Player2 = bass\n"
        "  Difficulty = 0\n"
        "  PreviewStart = 0\n"
        "  PreviewEnd = 0\n"
        '  Genre = "rock"\n'
        '  MediaType = "cd"\n'
        f'  MusicStream = "{audio_stream_name}"\n'
        "}\n"
        "[SyncTrack]\n"
        "{\n"
        + "\n".join(sync_lines)
        + "\n}\n"
        "[Events]\n"
        "{\n"
        "}\n"
    )


def _ensure_song_ini(ini_path: Path, *, name: str, artist: str, diff_tier: int, duration_ms: int) -> None:
    if not ini_path.is_file():
        ini_path.write_text(
            "[song]\n"
            f"name = {name}\n"
            f"artist = {artist}\n"
            "charter = CH Buscador IA\n"
            f"song_length = {int(duration_ms)}\n"
            "delay = 0\n"
            f"diff_drums = {int(diff_tier)}\n"
            f"diff_drums_real = {int(diff_tier)}\n"
            "pro_drums = True\n"
            "five_lane_drums = False\n",
            encoding="utf-8",
        )
    else:
        _update_song_ini(ini_path, diff_tier)


def _decode_and_sum_audio(paths: list[Path], target_sr: int = SAMPLE_RATE) -> np.ndarray:
    mix: np.ndarray | None = None
    for p in paths:
        st = decode_audio_ffmpeg(p, target_sr=target_sr)
        if mix is None:
            mix = st.copy()
        elif st.shape[1] > mix.shape[1]:
            grown = st.copy()
            grown[:, : mix.shape[1]] += mix
            mix = grown
        else:
            mix[:, : st.shape[1]] += st
    if mix is None or mix.shape[1] < target_sr // 2:
        raise RuntimeError("No se pudo decodificar audio válido de la canción.")
    return mix


def _parse_ini_metadata_pairs(ini_path: Path) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    if not ini_path.is_file():
        return pairs
    for raw in _read_text_auto(ini_path).splitlines():
        line = raw.strip()
        if not line or line.startswith("[") or line.startswith(";") or line.startswith("#"):
            continue
        if "=" in line:
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip()
            if k:
                pairs.append((k, v))
    return pairs


_GUITAR_CHART_SECTIONS = (
    ("easy", "EasySingle"),
    ("medium", "MediumSingle"),
    ("hard", "HardSingle"),
    ("expert", "ExpertSingle"),
)
_GUITAR_MIDI_BASE = {
    "easy": 60,
    "medium": 72,
    "hard": 84,
    "expert": 96,
}


def _find_chart_section_body(chart_text: str, sec_name: str) -> str | None:
    m = re.search(rf"\[{re.escape(sec_name)}\]\s*\{{(.*?)\}}", chart_text, flags=re.S | re.I)
    return m.group(1) if m else None


def _chart_section_has_notes(body: str | None) -> bool:
    if not body:
        return False
    return re.search(r"^\s*\d+\s*=\s*N\s+[0-47]\s+\d+", body, flags=re.M) is not None


def _fill_missing_instrument_emhx_in_chart(
    chart_path: Path,
    *,
    bpm: float,
    track_kind: str = "guitar",
) -> tuple[list[str], dict[str, int]]:
    """Fill missing Easy/Medium/Hard guitar or bass sections in `notes.chart` from Expert.

    Never modifies the Expert section or any existing non-empty Easy/Medium/Hard section.
    Returns `(added_diffs, counts_by_diff)`.
    """
    is_bass = track_kind == "bass"
    suffix = "DoubleBass" if is_bass else "Single"
    txt = _read_text_auto(chart_path)
    newline = "\r\n" if "\r\n" in txt else "\n"

    exp_body = _find_chart_section_body(txt, f"Expert{suffix}")
    if not _chart_section_has_notes(exp_body):
        return [], {}

    missing: list[tuple[str, str]] = []
    for diff_key, sec_name in (("easy", f"Easy{suffix}"), ("medium", f"Medium{suffix}"), ("hard", f"Hard{suffix}")):
        if not _chart_section_has_notes(_find_chart_section_body(txt, sec_name)):
            missing.append((diff_key, sec_name))
    if not missing:
        return [], {}

    m_res = re.search(r"Resolution\s*=\s*(\d+)", txt, re.I)
    c_res = max(1, int(m_res.group(1))) if m_res else RES

    by_tick: dict[int, dict[str, Any]] = {}
    sp_events: list[tuple[int, int]] = []
    solo_events: list[tuple[int, str]] = []

    assert exp_body is not None
    for raw_line in exp_body.splitlines():
        line = raw_line.strip()
        if not line or "=" not in line:
            continue
        m_n = re.match(r"^(\d+)\s*=\s*N\s+(\d+)\s+(\d+)", line)
        if m_n:
            tk, lane, dur = int(m_n.group(1)), int(m_n.group(2)), int(m_n.group(3))
            rec = by_tick.setdefault(tk, {"tick": tk, "lanes": set(), "len": 0, "hopo": False, "tap": False})
            if lane in (0, 1, 2, 3, 4, 7):
                rec["lanes"].add(lane)
                if dur > rec["len"]:
                    rec["len"] = dur
            elif lane == 5:
                rec["hopo"] = True
            elif lane == 6:
                rec["tap"] = True
            continue
        m_s = re.match(r"^(\d+)\s*=\s*S\s+2\s+(\d+)", line)
        if m_s:
            sp_events.append((int(m_s.group(1)), int(m_s.group(2))))
            continue
        m_e = re.match(r"^(\d+)\s*=\s*E\s+(solo(?:end)?)\b", line, re.I)
        if m_e:
            solo_events.append((int(m_e.group(1)), m_e.group(2).lower()))

    expert_notes = [
        {
            "tick": tk,
            "lanes": sorted(rec["lanes"]),
            "len": int(rec["len"]),
            "hopo": bool(rec["hopo"]),
            "tap": bool(rec["tap"]),
        }
        for tk, rec in sorted(by_tick.items())
        if rec["lanes"]
    ]
    if not expert_notes:
        return [], {}

    diffs = downchart_guitar_or_bass(expert_notes, bpm=float(bpm), downbeat_tick=0, res=c_res, is_bass=is_bass)

    added_diffs: list[str] = []
    added_counts: dict[str, int] = {}
    blocks: list[str] = []
    for diff_key, sec_name in missing:
        notes = diffs.get(diff_key) or []
        if not notes:
            continue
        txt = re.sub(rf"\r?\n?\[{re.escape(sec_name)}\]\s*\{{.*?\}}\r?\n?", newline, txt, flags=re.S | re.I)
        lines_ev: list[tuple[int, int, str]] = []
        for n in notes:
            tk = max(0, int(n["tick"]))
            dur = max(0, int(n.get("len", 0)))
            for ln in n["lanes"]:
                lines_ev.append((tk, 0, f"  {tk} = N {int(ln)} {dur}"))
            if n.get("hopo"):
                lines_ev.append((tk, 1, f"  {tk} = N 5 0"))
            if n.get("tap"):
                lines_ev.append((tk, 2, f"  {tk} = N 6 0"))
        for st, sdur in sp_events:
            lines_ev.append((st, 3, f"  {st} = S 2 {sdur}"))
        for st, ev in solo_events:
            lines_ev.append((st, 4, f"  {st} = E {ev}"))
        lines_ev.sort(key=lambda x: (x[0], x[1]))
        blocks.append(newline.join([f"[{sec_name}]", "{", *[x[2] for x in lines_ev], "}"]))
        added_diffs.append(diff_key)
        added_counts[diff_key] = len(notes)

    if not blocks:
        return [], {}

    new_txt = txt.rstrip() + newline + newline.join(blocks) + newline
    tmp = chart_path.with_suffix(".chart.tmp")
    tmp.write_text(new_txt, encoding="utf-8")
    tmp.replace(chart_path)
    return added_diffs, added_counts


def _fill_missing_guitar_emhx_in_chart(chart_path: Path, *, bpm: float) -> tuple[list[str], dict[str, int]]:
    return _fill_missing_instrument_emhx_in_chart(chart_path, bpm=bpm, track_kind="guitar")


def _fill_missing_instrument_emhx_in_midi(
    mid_obj: mido.MidiFile,
    *,
    bpm: float,
    tpb: int,
    track_kind: str = "guitar",
) -> tuple[list[str], dict[str, int]]:
    """Fill missing Easy/Medium/Hard notes in `PART GUITAR` or `PART BASS` from Expert (`96..100`).

    Preserves all existing messages (Expert notes, existing lower diffs, Star Power, Solos, SysEx).
    Returns `(added_diffs, counts_by_diff)`.
    """
    is_bass = track_kind == "bass"
    target_track_name = "PART BASS" if is_bass else "PART GUITAR"
    gtr_idx = None
    for idx, tr in enumerate(mid_obj.tracks):
        if tr.name.strip().upper() == target_track_name:
            gtr_idx = idx
            break
    if gtr_idx is None:
        return [], {}

    tr = mid_obj.tracks[gtr_idx]
    existing_diffs: set[str] = set()
    active_exp: dict[int, int] = {}
    exp_intervals: list[tuple[int, int, int]] = []  # (start_tk, lane, dur)
    hopo_ranges: list[tuple[int, int]] = []
    hopo_start: int | None = None

    orig_events: list[tuple[int, int, mido.Message]] = []  # (abs_tick, seq, msg)
    abs_t = 0
    seq = 0
    for msg in tr:
        abs_t += int(msg.time)
        if msg.type == "end_of_track":
            continue
        orig_events.append((abs_t, seq, msg.copy(time=0)))
        seq += 1

        if msg.type == "note_on" and msg.velocity > 0:
            note = int(msg.note)
            for d_name, base in _GUITAR_MIDI_BASE.items():
                if base <= note <= base + 4:
                    existing_diffs.add(d_name)
                    break
            if 96 <= note <= 100:
                active_exp[note] = abs_t
            elif note == 101:
                hopo_start = abs_t
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            note = int(msg.note)
            if 96 <= note <= 100 and note in active_exp:
                st = active_exp.pop(note)
                exp_intervals.append((st, note - 96, max(0, abs_t - st)))
            elif note == 101 and hopo_start is not None:
                hopo_ranges.append((hopo_start, abs_t))
                hopo_start = None

    # Close any unclosed Expert notes gracefully
    for note, st in active_exp.items():
        exp_intervals.append((st, note - 96, max(20, tpb // 4)))

    if "expert" not in existing_diffs or not exp_intervals:
        return [], {}

    missing = [d for d in ("easy", "medium", "hard") if d not in existing_diffs]
    if not missing:
        return [], {}

    def _is_forced_hopo(tk: int) -> bool:
        return any(a <= tk < b for a, b in hopo_ranges)

    by_tick: dict[int, dict[str, Any]] = {}
    min_sus = int(round(tpb * (0.75 if bpm >= 100.0 else 0.50)))
    for st, lane, dur in sorted(exp_intervals):
        rec = by_tick.setdefault(st, {"tick": st, "lanes": set(), "len": 0, "hopo": _is_forced_hopo(st), "tap": False})
        rec["lanes"].add(lane)
        if dur >= min_sus and dur > rec["len"]:
            rec["len"] = dur

    expert_notes = [
        {
            "tick": tk,
            "lanes": sorted(rec["lanes"]),
            "len": int(rec["len"]),
            "hopo": bool(rec["hopo"]),
            "tap": False,
        }
        for tk, rec in sorted(by_tick.items())
        if rec["lanes"]
    ]
    if not expert_notes:
        return [], {}

    diffs = downchart_guitar_or_bass(expert_notes, bpm=float(bpm), downbeat_tick=0, res=int(tpb), is_bass=is_bass)

    note_len_default = max(20, int(round(tpb / 4)))
    added_diffs: list[str] = []
    added_counts: dict[str, int] = {}
    new_events: list[tuple[int, int, mido.Message]] = []  # (abs_tick, order, msg)

    for diff_key in missing:
        notes = diffs.get(diff_key) or []
        if not notes:
            continue
        base_pitch = _GUITAR_MIDI_BASE[diff_key]
        # Collect (start, requested_dur) per pitch so note_on/note_off never overlap
        per_pitch: dict[int, list[tuple[int, int]]] = {}
        for n in notes:
            tk = max(0, int(n["tick"]))
            req_dur = int(n.get("len", 0))
            for ln in n["lanes"]:
                if 0 <= int(ln) <= 4:
                    per_pitch.setdefault(base_pitch + int(ln), []).append((tk, req_dur))
            if diff_key == "hard" and n.get("hopo"):
                per_pitch.setdefault(base_pitch + 5, []).append((tk, 0))

        for pitch, items in sorted(per_pitch.items()):
            items.sort(key=lambda x: x[0])
            dedup: list[tuple[int, int]] = []
            for tk, rd in items:
                if dedup and dedup[-1][0] == tk:
                    dedup[-1] = (tk, max(dedup[-1][1], rd))
                else:
                    dedup.append((tk, rd))
            for i, (t0, rd) in enumerate(dedup):
                nxt = dedup[i + 1][0] if i + 1 < len(dedup) else (t0 + max(note_len_default, rd) + 20)
                max_dur = max(10, nxt - t0 - 10) if nxt - t0 > 12 else max(4, (nxt - t0) // 2)
                dur = min(max_dur, rd if rd > 0 else note_len_default)
                dur = max(4, dur)
                t1 = t0 + dur
                new_events.append((t0, 2, mido.Message("note_on", note=pitch, velocity=100, channel=0, time=0)))
                new_events.append((t1, 1, mido.Message("note_off", note=pitch, velocity=0, channel=0, time=0)))

        added_diffs.append(diff_key)
        added_counts[diff_key] = len(notes)

    if not added_diffs:
        return [], {}

    # Merge original track messages + newly added E/M/H notes cleanly in tick order
    merged: list[tuple[int, int, int, mido.Message]] = []
    for tk, s_idx, msg in orig_events:
        # Preserve original relative ordering at identical tick (meta/track_name first, note_off before note_on)
        prio = 0 if msg.is_meta else (1 if (msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0)) else 2)
        merged.append((tk, prio, s_idx, msg))
    for i, (tk, prio, msg) in enumerate(new_events):
        merged.append((tk, prio, seq + 1000 + i, msg))
    merged.sort(key=lambda x: (x[0], x[1], x[2]))

    new_tr = mido.MidiTrack()
    cur_t = 0
    for tk, _, _, msg in merged:
        msg.time = max(0, tk - cur_t)
        new_tr.append(msg)
        cur_t = tk
    new_tr.append(mido.MetaMessage("end_of_track", time=0))
    mid_obj.tracks[gtr_idx] = new_tr
    return added_diffs, added_counts


def _fill_missing_guitar_emhx_in_midi(
    mid_obj: mido.MidiFile,
    *,
    bpm: float,
    tpb: int,
) -> tuple[list[str], dict[str, int]]:
    return _fill_missing_instrument_emhx_in_midi(mid_obj, bpm=bpm, tpb=tpb, track_kind="guitar")


def _has_bass_in_midi(mid_obj: mido.MidiFile | None) -> bool:
    if mid_obj is None:
        return False
    for tr in mid_obj.tracks:
        if tr.name.strip().upper() == "PART BASS":
            for msg in tr:
                if msg.type == "note_on" and msg.velocity > 0 and 60 <= int(msg.note) <= 100:
                    return True
    return False


def _has_bass_in_chart(chart_path: Path | None) -> bool:
    if chart_path is None or not chart_path.is_file():
        return False
    txt = _read_text_auto(chart_path)
    return _chart_section_has_notes(_find_chart_section_body(txt, "ExpertDoubleBass"))


def _build_part_bass_track(
    bass_diffs: dict[str, list[dict]],
    sp_phrases: list[tuple[int, int]],
    *,
    tpb: int = 480,
) -> mido.MidiTrack:
    """Build a standard Clone Hero / Rock Band `PART BASS` MIDI track from `RES=192` EMHX notes."""
    scale = float(tpb) / float(RES)
    note_len_default = max(20, int(round(tpb / 4)))
    events: list[tuple[int, int, mido.Message]] = []

    for diff_key in ("easy", "medium", "hard", "expert"):
        notes = bass_diffs.get(diff_key) or []
        if not notes:
            continue
        base_pitch = _GUITAR_MIDI_BASE[diff_key]
        per_pitch: dict[int, list[tuple[int, int]]] = {}
        for n in notes:
            tk = max(0, int(round(float(n["tick"]) * scale)))
            rd = max(0, int(round(float(n.get("len", 0)) * scale)))
            for ln in n.get("lanes", ()):
                if 0 <= int(ln) <= 4:
                    per_pitch.setdefault(base_pitch + int(ln), []).append((tk, rd))
        for pitch, items in sorted(per_pitch.items()):
            items.sort(key=lambda x: x[0])
            dedup: list[tuple[int, int]] = []
            for tk, rd in items:
                if dedup and dedup[-1][0] == tk:
                    dedup[-1] = (tk, max(dedup[-1][1], rd))
                else:
                    dedup.append((tk, rd))
            for i, (t0, rd) in enumerate(dedup):
                nxt = dedup[i + 1][0] if i + 1 < len(dedup) else (t0 + max(note_len_default, rd) + 20)
                max_dur = max(10, nxt - t0 - 10) if nxt - t0 > 12 else max(4, (nxt - t0) // 2)
                dur = max(4, min(max_dur, rd if rd > 0 else note_len_default))
                events.append((t0, 2, mido.Message("note_on", note=pitch, velocity=100, channel=0, time=0)))
                events.append((t0 + dur, 1, mido.Message("note_off", note=pitch, velocity=0, channel=0, time=0)))

    for sp_start, sp_dur in sp_phrases:
        t0 = max(0, int(round(float(sp_start) * scale)))
        t1 = t0 + max(24, int(round(float(sp_dur) * scale)))
        events.append((t0, 2, mido.Message("note_on", note=116, velocity=100, channel=0, time=0)))
        events.append((t1, 1, mido.Message("note_off", note=116, velocity=0, channel=0, time=0)))

    events.sort(key=lambda x: (x[0], x[1]))
    tr = mido.MidiTrack()
    tr.append(mido.MetaMessage("track_name", name="PART BASS", time=0))
    cur = 0
    for tk, _, msg in events:
        msg.time = max(0, tk - cur)
        tr.append(msg)
        cur = tk
    tr.append(mido.MetaMessage("end_of_track", time=0))
    return tr


def _inject_bass_into_chart_file(
    chart_path: Path,
    bass_diffs: dict[str, list[dict]],
    sp_phrases: list[tuple[int, int]],
) -> None:
    """Inject `[Easy/Medium/Hard/ExpertDoubleBass]` sections into `notes.chart` scaled to its Resolution."""
    txt = _read_text_auto(chart_path)
    newline = "\r\n" if "\r\n" in txt else "\n"
    m_res = re.search(r"Resolution\s*=\s*(\d+)", txt, re.I)
    c_res = max(1, int(m_res.group(1))) if m_res else RES
    scale = float(c_res) / float(RES)

    sec_map = (
        ("easy", "EasyDoubleBass"),
        ("medium", "MediumDoubleBass"),
        ("hard", "HardDoubleBass"),
        ("expert", "ExpertDoubleBass"),
    )
    for _, sec_name in sec_map:
        txt = re.sub(rf"\r?\n?\[{re.escape(sec_name)}\]\s*\{{.*?\}}\r?\n?", newline, txt, flags=re.S | re.I)

    blocks: list[str] = []
    for diff_key, sec_name in sec_map:
        notes = bass_diffs.get(diff_key) or []
        if not notes:
            continue
        lines_ev: list[tuple[int, int, str]] = []
        for n in notes:
            tk = max(0, int(round(float(n["tick"]) * scale)))
            dur = max(0, int(round(float(n.get("len", 0)) * scale)))
            for ln in n.get("lanes", ()):
                if 0 <= int(ln) <= 4:
                    lines_ev.append((tk, 0, f"  {tk} = N {int(ln)} {dur}"))
        for st, sdur in sp_phrases:
            st_s = max(0, int(round(float(st) * scale)))
            sd_s = max(1, int(round(float(sdur) * scale)))
            lines_ev.append((st_s, 3, f"  {st_s} = S 2 {sd_s}"))
        lines_ev.sort(key=lambda x: (x[0], x[1]))
        blocks.append(newline.join([f"[{sec_name}]", "{", *[x[2] for x in lines_ev], "}"]))

    if not blocks:
        return
    new_txt = txt.rstrip() + newline + newline.join(blocks) + newline
    tmp = chart_path.with_suffix(".chart.tmp")
    tmp.write_text(new_txt, encoding="utf-8")
    tmp.replace(chart_path)


def _update_song_ini_bass(ini_path: Path, bass_tier: int) -> None:
    if not ini_path.is_file():
        return
    txt = _read_text_auto(ini_path)
    newline = "\r\n" if "\r\n" in txt else "\n"
    if re.search(r"^\s*diff_bass\s*=", txt, flags=re.M | re.I):
        txt = re.sub(r"^\s*diff_bass\s*=.*$", f"diff_bass = {int(bass_tier)}", txt, flags=re.M | re.I)
    else:
        txt = txt.rstrip() + newline + f"diff_bass = {int(bass_tier)}" + newline
    ini_path.write_text(txt, encoding="utf-8")


def _transcribe_community_bass(
    bass_stereo: np.ndarray,
    *,
    bass_v1_sess,
    to_tick: Callable[[float], float],
    to_sec: Callable[[float], float],
    med_bpm: float,
    duration: float,
    drum_probs: np.ndarray | None,
    sensitivity: int,
) -> tuple[list[dict], str]:
    """Transcribe Expert Bass aligned to the song's existing tempo map via Bass V1 neural (DSP fallback)."""
    beat_sec = 60.0 / max(40.0, float(med_bpm))
    beats = [float(i) * beat_sec for i in range(int(duration / beat_sec) + 2)]
    bass_notes: list[dict] = []
    bass_mode = "none"

    if bass_v1_sess is not None:
        try:
            from bass_v1_model import BASS_NUM_OUTPUTS, compute_bass_v1_features
            from guitar_decoder import decode_guitar_v2_probs
            from pipeline.audio_io import predict_multichannel_onnx
            from pipeline.guitar_pipeline import V9_BASS_ONSET_TH

            bass_mono = bass_stereo.mean(axis=0).astype(np.float32) if bass_stereo.ndim == 2 else np.asarray(bass_stereo, dtype=np.float32)
            b_peak = float(np.max(np.abs(bass_mono))) if len(bass_mono) else 0.0
            if b_peak > 1e-6:
                bass_mono = (bass_mono * (0.95 / b_peak)).astype(np.float32, copy=False)
            f3_bass = compute_bass_v1_features(bass_mono, sr=SAMPLE_RATE)
            p_bass = predict_multichannel_onnx(f3_bass, bass_v1_sess, BASS_NUM_OUTPUTS)
            bass_notes = decode_guitar_v2_probs(
                p_bass,
                to_tick=to_tick,
                to_sec=to_sec,
                guitar_mono=bass_mono,
                beats=beats,
                downbeat_tick=0,
                duration=duration,
                sensitivity=int(sensitivity),
                res=RES,
                onset_th=V9_BASS_ONSET_TH,
            )
            if bass_notes:
                bass_mode = "bass_v1_neural"
        except Exception as exc:
            log.warning("Community neural Bass V1 fallback to DSP: %s", exc)
            bass_notes = []

    if not bass_notes:
        try:
            from bass_transcriber import transcribe_bass_expert

            bass_notes = transcribe_bass_expert(
                bass_stereo,
                beats=beats,
                to_tick=to_tick,
                to_sec=to_sec,
                duration=duration,
                downbeat_tick=0,
                drum_probs=drum_probs,
                sensitivity=int(sensitivity),
                res=RES,
                sr=SAMPLE_RATE,
            )
            if bass_notes:
                bass_mode = "bass_dsp"
        except Exception as exc:
            log.warning("Community Bass DSP fallback failed: %s", exc)
            bass_notes = []

    return bass_notes, bass_mode


def inject_pro_drums_into_song_dir(
    song_dir: Path,
    *,
    models_ctx: dict[str, Any],
    separate_drums_fn: Callable[[np.ndarray], np.ndarray],
    separate_stems_fn: Callable[[np.ndarray], dict[str, np.ndarray]] | None = None,
    sensitivity: int = 2,
    include_emhx: bool = True,
    guitar_emhx: bool = True,
    add_bass: bool = True,
    save_drums_stem: bool = False,
    output_mode: str = "zip_full",
    folder_label: str | None = None,
    ai_engine: str = "ch_local",
    on_progress: Callable[[str, int, str], None] | None = None,
    dry_run_probs: np.ndarray | None = None,
) -> tuple[bytes, str, str, dict[str, Any]]:
    """Run Pro Drums + optional Bass AI / EMHX injection on a community Clone Hero song folder."""

    def _prog(stage: str, pct: int, msg: str) -> None:
        if on_progress is not None:
            on_progress(stage, pct, msg)

    req_engine = str(ai_engine or "ch_local").strip().lower()
    if req_engine not in ("fusion", "fretformer3", "ch_local"):
        req_engine = "ch_local"
    if req_engine in ("fusion", "fretformer3"):
        try:
            from fretformer_v3 import is_fretformer_v3_available

            if not is_fretformer_v3_available():
                req_engine = "ch_local"
        except Exception:
            req_engine = "ch_local"
    use_f3_only = req_engine == "fretformer3"
    use_f3_fusion = req_engine == "fusion"

    info = classify_community_song_files(song_dir)
    if not info["mix_audio"]:
        raise RuntimeError("No se encontró ningún archivo de audio válido (song.ogg, drums.ogg, guitar.ogg, mp3, wav, etc.).")

    ini_meta = parse_song_ini(song_dir) if info["ini_path"] else {}
    delay_sec = float(ini_meta.get("delay_sec", 0.0))
    song_name = str(ini_meta.get("name") or folder_label or "Community Song").strip()
    song_artist = str(ini_meta.get("artist") or "Unknown").strip()

    from_stems = len(info["drum_audio"]) > 0
    _prog(
        "decoding",
        15,
        "Decodificando pistas aisladas..." if from_stems else "Decodificando audio de la canción...",
    )

    mix_stereo: np.ndarray | None = None
    bass_stereo: np.ndarray | None = None
    if info.get("bass_audio"):
        try:
            bass_stereo = _decode_and_sum_audio(info["bass_audio"], target_sr=SAMPLE_RATE)
        except Exception:
            bass_stereo = None

    if from_stems:
        drums_stereo = _decode_and_sum_audio(info["drum_audio"], target_sr=SAMPLE_RATE)
        duration = drums_stereo.shape[1] / float(SAMPLE_RATE)
        if use_f3_only or use_f3_fusion:
            try:
                mix_stereo = _decode_and_sum_audio(info["mix_audio"], target_sr=SAMPLE_RATE)
            except Exception:
                mix_stereo = drums_stereo
    else:
        mix_stereo = _decode_and_sum_audio(info["mix_audio"], target_sr=SAMPLE_RATE)
        duration = mix_stereo.shape[1] / float(SAMPLE_RATE)
        if use_f3_only and not save_drums_stem:
            drums_stereo = mix_stereo
        else:
            _prog("separating", 30, "Separando pistas de batería y bajo con IA..." if add_bass else "Separando pista de batería con IA...")
            if separate_stems_fn is not None:
                stems_out = separate_stems_fn(mix_stereo)
                drums_stereo = stems_out["drums"]
                if bass_stereo is None and "bass" in stems_out:
                    bass_stereo = stems_out["bass"]
            else:
                drums_stereo = separate_drums_fn(mix_stereo)

    # 1. Build exact tempo converters from existing notes.mid or notes.chart (zero BPM drift!)
    tempo_source = "midi"
    mid_obj = None
    tpb = 480
    chart_path: Path | None = info["chart_path"]
    midi_path: Path | None = info["midi_path"]

    if midi_path is not None:
        mid_obj = mido.MidiFile(str(midi_path))
        to_tick, to_sec, med_bpm, total_bars, tpb = _midi_tempo_converters(mid_obj, duration, delay_sec=delay_sec)
        tempo_source = "notes.mid"
    elif chart_path is not None:
        chart_txt = _read_text_auto(chart_path)
        to_tick, to_sec, med_bpm, total_bars, _ = _chart_tempo_converters(chart_txt, duration, delay_sec=delay_sec)
        tempo_source = "notes.chart"
    else:
        _prog("beats", 48, "Sin notes.chart/notes.mid: estimando grilla de tempo automática...")
        from beat_tracker import track_beats_neural
        from pipeline.beat_grid import ensure_beats_start_at_zero, estimate_beat_grid

        ref_stereo = mix_stereo if mix_stereo is not None else drums_stereo
        ref_mono = ref_stereo.mean(axis=0).astype(np.float32)
        drums_mono = drums_stereo.mean(axis=0).astype(np.float32)
        bt_res = track_beats_neural(ref_mono, duration, sr=SAMPLE_RATE, device="cpu")
        if bt_res is not None:
            beats, med_bpm, _down_p, _is_click, time_sig = bt_res
        else:
            beats, med_bpm = estimate_beat_grid(
                np.zeros((0, 8), dtype=np.float32), drums_mono, duration, full_mix_mono=ref_mono
            )
            _down_p, time_sig = 0, 4
        beats, _down_p = ensure_beats_start_at_zero(beats, downbeat_p=_down_p, time_sig=time_sig)
        to_tick = make_tick_converter(beats, res=RES)
        to_sec = make_sec_converter(beats, res=RES)
        total_bars = max(1, int(len(beats) // max(1, time_sig)))
        chart_path = song_dir / "notes.chart"
        primary_audio = info["mix_audio"][0].name
        chart_path.write_text(
            _build_skeleton_chart_from_beats(
                beats,
                name=song_name,
                artist=song_artist,
                bpm=med_bpm,
                time_sig=time_sig,
                audio_stream_name=primary_audio,
            ),
            encoding="utf-8",
        )
        tempo_source = "auto_beats"

    # 2. Run Pro Drums inference (CH AI native / Fretformer 3 / Fusion locked to community tempo map)
    need_new_bass = bool(add_bass) and not (_has_bass_in_midi(mid_obj) or _has_bass_in_chart(chart_path))
    f3_comm_res: dict[str, Any] | None = None
    if (use_f3_only or use_f3_fusion) and dry_run_probs is None:
        try:
            from fretformer_v3 import run_fretformer_v3

            # Build exact community beat timestamps from to_sec (skipping any negative ticks from negative delay)
            first_b = 0
            while first_b < 200 and float(to_sec(first_b * RES)) < -0.005:
                first_b += 1
            chart_beats: list[float] = []
            b_idx = first_b
            while len(chart_beats) < 4096:
                tb = max(0.0, float(to_sec(b_idx * RES)))
                if chart_beats and tb <= chart_beats[-1] + 0.01:
                    tb = chart_beats[-1] + 0.05
                chart_beats.append(tb)
                if tb > duration + 1.5:
                    break
                b_idx += 1
            f3_insts = ["drums"] + (["bass"] if need_new_bass else [])
            f3_audio = mix_stereo if mix_stereo is not None else drums_stereo
            _prog("inferring", 52, "Transcribiendo con Fretformer 3 alineado al tempo original...")
            f3_style = ({1: "safe", 2: "standard", 3: "wild"}.get(int(sensitivity), "standard") if use_f3_only else "standard")
            f3_comm_res = run_fretformer_v3(
                f3_audio,
                sr=SAMPLE_RATE,
                instruments=f3_insts,
                beats=chart_beats,
                bpm=float(med_bpm),
                resolution=RES,
                difficulty="expert",
                style=f3_style,
                device="auto",
                title=song_name,
                artist=song_artist,
                on_progress=lambda st, pc, msg: _prog(st, 52 + int(round(pc * 0.28)), msg),
            )
            # Shift ticks if first_b > 0
            if first_b > 0 and f3_comm_res:
                shift_tk = first_b * RES
                if f3_comm_res.get("drums") and f3_comm_res["drums"].get("drum_notes"):
                    f3_comm_res["drums"]["drum_notes"] = [
                        (int(tk) + shift_tk, ln, cym) for tk, ln, cym in f3_comm_res["drums"]["drum_notes"]
                    ]
                if f3_comm_res.get("bass") and f3_comm_res["bass"].get("notes"):
                    for bn in f3_comm_res["bass"]["notes"]:
                        bn["tick"] = int(bn["tick"]) + shift_tk
        except Exception as exc:
            log.warning("Fretformer 3 community inject fallback to CH local: %s", exc)
            f3_comm_res = None
            if use_f3_only:
                use_f3_only = False
                if (not from_stems) and mix_stereo is not None and drums_stereo is mix_stereo:
                    drums_stereo = separate_drums_fn(mix_stereo)

    drum_extras: dict[str, Any] = {}
    probs: np.ndarray | None = None
    if use_f3_only and f3_comm_res and (f3_comm_res.get("drums") or {}).get("drum_notes"):
        expert_q = list(f3_comm_res["drums"]["drum_notes"])
        active_d_mode = "fretformer_v3"
    else:
        _prog("inferring", 62, "Transcribiendo Pro Drums IA (Conformer + DrumSep + Refiner)...")
        if dry_run_probs is not None:
            probs = dry_run_probs
            active_thresholds = [0.5] * 8
            active_d_mode = "v11_ens"
        else:
            probs, active_thresholds, _, active_d_mode = infer_pro_drums_probs(
                drums_stereo,
                models_ctx["sess"],
                models_ctx["meta"],
                drums_v4_sess=models_ctx.get("drums_v4_sess"),
                drums_v4_meta=models_ctx.get("drums_v4_meta"),
                drums_v5_sess=models_ctx.get("drums_v5_sess"),
                drums_v5_meta=models_ctx.get("drums_v5_meta"),
                drums_v7_sess=models_ctx.get("drums_v7_sess"),
                drums_v7_meta=models_ctx.get("drums_v7_meta"),
                drums_v8_sess=models_ctx.get("drums_v8_sess"),
                drums_v8_meta=models_ctx.get("drums_v8_meta"),
                tom_cqt_sess=models_ctx.get("tom_cqt_sess"),
                drum_refiner_v10_sess=models_ctx.get("drum_refiner_v10_sess"),
                drum_refiner_v11_sess=models_ctx.get("drum_refiner_v11_sess"),
                use_drumsep=bool(models_ctx.get("drumsep_ready")),
                use_strum_drums=bool(models_ctx.get("strum_drums_ready")),
                use_conformer_v11=bool(models_ctx.get("drums_conformer_v11_ready")),
                strum_device=models_ctx.get("torch_device") or "cpu",
                drums_mode=models_ctx.get("drums_mode", "v11_ens"),
                extras_out=drum_extras,
            )

        if use_f3_fusion and f3_comm_res and (f3_comm_res.get("drums") or {}).get("class_times"):
            try:
                from fretformer_v3 import fuse_drums_v12_probs_with_f3

                probs = fuse_drums_v12_probs_with_f3(probs, f3_comm_res["drums"]["class_times"], fps=FPS)
                active_d_mode = "fusion_v12_f3"
            except Exception as exc:
                log.warning("Community drums F3 fusion skipped: %s", exc)

        _prog("quantizing", 82, "Cuantizando al SyncTrack original con corrección anti-flam y EMHX...")
        if active_d_mode in ("v7_ens", "v8_ens", "v10_ens", "v11_ens", "v12_clean", "fusion_v12_f3"):
            hits = probs_to_hits(
                probs,
                active_thresholds,
                sensitivity=int(sensitivity),
                drumsep_envs=drum_extras.get("ds_envs"),
                bpm=med_bpm,
                **get_drum_decoder_cfg("v12_clean" if active_d_mode == "fusion_v12_f3" else active_d_mode),
            )
        else:
            hits = probs_to_hits(probs, active_thresholds, sensitivity=int(sensitivity), bpm=med_bpm)

        if not hits:
            raise RuntimeError("No se detectaron golpes de batería en este audio.")

        expert_q = quantize_drum_hits(hits, to_tick=to_tick, res=RES, to_sec=to_sec)
        if not expert_q:
            raise RuntimeError("La cuantización de Pro Drums quedó vacía.")

    if include_emhx:
        drum_diffs = downchart_pro_drums(expert_q, res=RES)
    else:
        drum_diffs = {"expert": expert_q}
    sp_drums = generate_star_power_phrases([int(tk) for tk, _, _ in expert_q], total_bars, res=RES)

    # 3. Inject into notes.mid and/or notes.chart (+ optional Guitar EMHX + optional Bass AI / Bass EMHX)
    modified_files: list[Path] = []
    injected_targets: list[str] = []
    guitar_emhx_added: list[str] = []
    guitar_emhx_counts: dict[str, int] = {}
    guitar_emhx_targets: list[str] = []
    bass_added = False
    bass_notes_cnt = 0
    bass_mode = "none"
    bass_emhx_added: list[str] = []
    bass_emhx_counts: dict[str, int] = {}

    bass_diffs_new: dict[str, list[dict]] | None = None
    sp_bass_new: list[tuple[int, int]] = []
    if need_new_bass:
        f3_comm_bass = (f3_comm_res or {}).get("bass") if (use_f3_only or use_f3_fusion) else None
        if f3_comm_bass and f3_comm_bass.get("notes"):
            expert_bass = list(f3_comm_bass["notes"])
            bass_mode = "fretformer_v3"
            if include_emhx:
                bass_diffs_new = downchart_guitar_or_bass(expert_bass, bpm=float(med_bpm), downbeat_tick=0, res=RES, is_bass=True)
            else:
                bass_diffs_new = {"expert": expert_bass}
            sp_bass_new = list(f3_comm_bass.get("star_power") or []) or generate_star_power_phrases(
                [int(n["tick"]) for n in expert_bass], total_bars, res=RES
            )
            bass_added = True
            bass_notes_cnt = len(expert_bass)
        else:
            if bass_stereo is None and separate_stems_fn is not None:
                try:
                    if mix_stereo is None:
                        mix_stereo = _decode_and_sum_audio(info["mix_audio"], target_sr=SAMPLE_RATE)
                    _prog("bass_sep", 83, "Separando pista de bajo con IA...")
                    stems_b = separate_stems_fn(mix_stereo)
                    bass_stereo = stems_b.get("bass")
                except Exception as exc:
                    log.warning("Community Bass separation skipped: %s", exc)
            if bass_stereo is not None:
                _prog("bass", 85, "Transcribiendo Bajo IA (EMHX)...")
                expert_bass, bass_mode = _transcribe_community_bass(
                    bass_stereo,
                    bass_v1_sess=models_ctx.get("bass_v1_sess"),
                    to_tick=to_tick,
                    to_sec=to_sec,
                    med_bpm=med_bpm,
                    duration=duration,
                    drum_probs=probs if probs is not None else np.zeros((max(1, int(round(duration * FPS))), 8), dtype=np.float32),
                    sensitivity=int(sensitivity),
                )
                if expert_bass:
                    if include_emhx:
                        bass_diffs_new = downchart_guitar_or_bass(expert_bass, bpm=float(med_bpm), downbeat_tick=0, res=RES, is_bass=True)
                    else:
                        bass_diffs_new = {"expert": expert_bass}
                    sp_bass_new = generate_star_power_phrases([int(n["tick"]) for n in expert_bass], total_bars, res=RES)
                    bass_added = True
                    bass_notes_cnt = len(expert_bass)

    if midi_path is not None and mid_obj is not None:
        if guitar_emhx:
            _prog("guitar_emhx", 86, "Generando dificultades EMHX faltantes para Guitarra en notes.mid...")
            g_added, g_counts = _fill_missing_guitar_emhx_in_midi(mid_obj, bpm=med_bpm, tpb=tpb)
            if g_added:
                guitar_emhx_added = sorted(set(guitar_emhx_added) | set(g_added), key=lambda d: ("easy", "medium", "hard").index(d))
                guitar_emhx_counts.update(g_counts)
                guitar_emhx_targets.append("notes.mid")

        if add_bass:
            if bass_diffs_new is not None:
                mid_obj.tracks = [t for t in mid_obj.tracks if t.name.strip().upper() != "PART BASS"]
                mid_obj.tracks.append(_build_part_bass_track(bass_diffs_new, sp_bass_new, tpb=tpb))
            elif include_emhx and _has_bass_in_midi(mid_obj):
                b_added, b_counts = _fill_missing_instrument_emhx_in_midi(mid_obj, bpm=med_bpm, tpb=tpb, track_kind="bass")
                if b_added:
                    bass_emhx_added = sorted(set(bass_emhx_added) | set(b_added), key=lambda d: ("easy", "medium", "hard").index(d))
                    bass_emhx_counts.update(b_counts)

        mid_obj.tracks = [t for t in mid_obj.tracks if t.name.strip().upper() != "PART DRUMS"]
        mid_obj.tracks.append(_build_part_drums_track(drum_diffs, sp_drums, tpb=tpb))
        tmp_mid = midi_path.with_suffix(".mid.tmp")
        mid_obj.save(str(tmp_mid))
        # Verify MIDI round-trip integrity before replacing
        parsed_check = parse_rock_band_drums(tmp_mid, delay_sec=delay_sec)
        if not parsed_check.get("has_drums_track") or len(parsed_check.get("events", [])) < max(5, len(expert_q) // 4):
            tmp_mid.unlink(missing_ok=True)
            raise RuntimeError("La verificación de notes.mid falló tras inyectar PART DRUMS.")
        tmp_mid.replace(midi_path)
        modified_files.append(midi_path)
        injected_targets.append("notes.mid")

    if chart_path is not None:
        if guitar_emhx:
            _prog("guitar_emhx", 87, "Generando dificultades EMHX faltantes para Guitarra en notes.chart...")
            g_added_c, g_counts_c = _fill_missing_guitar_emhx_in_chart(chart_path, bpm=med_bpm)
            if g_added_c:
                guitar_emhx_added = sorted(set(guitar_emhx_added) | set(g_added_c), key=lambda d: ("easy", "medium", "hard").index(d))
                guitar_emhx_counts.update(g_counts_c)
                guitar_emhx_targets.append("notes.chart")

        if add_bass:
            if bass_diffs_new is not None:
                _inject_bass_into_chart_file(chart_path, bass_diffs_new, sp_bass_new)
            elif include_emhx and _has_bass_in_chart(chart_path):
                b_added_c, b_counts_c = _fill_missing_instrument_emhx_in_chart(chart_path, bpm=med_bpm, track_kind="bass")
                if b_added_c:
                    bass_emhx_added = sorted(set(bass_emhx_added) | set(b_added_c), key=lambda d: ("easy", "medium", "hard").index(d))
                    bass_emhx_counts.update(b_counts_c)

        _inject_drums_into_chart_file(chart_path, drum_diffs, sp_drums, tempo_factor=1.0)
        modified_files.append(chart_path)
        injected_targets.append("notes.chart")

    # 4. Update or create song.ini
    diff_tier = _estimate_drum_tier(expert_q, duration)
    ini_path = info["ini_path"] or (song_dir / "song.ini")
    _ensure_song_ini(
        ini_path,
        name=song_name,
        artist=song_artist,
        diff_tier=diff_tier,
        duration_ms=int(round(duration * 1000)),
    )
    if bass_added:
        bass_nps = float(bass_notes_cnt) / max(10.0, float(duration))
        bass_tier = int(min(6, max(0, round((bass_nps - 0.8) / 0.9))))
        _update_song_ini_bass(ini_path, bass_tier)
    modified_files.append(ini_path)

    # 5. Optional: write separated drums.ogg (+ phase-clean song.ogg residual)
    if save_drums_stem and (not from_stems) and mix_stereo is not None:
        single_mix = info["mix_audio"][0] if len(info["mix_audio"]) == 1 else None
        is_single_song_file = single_mix is not None and single_mix.stem.lower() == "song"
        # In zip_patch mode, only emit drums.ogg when we can cleanly replace song.ogg (avoid double-drums over song.opus/mp3)
        can_replace_backing = is_single_song_file and (
            output_mode in ("zip_full", "sng") or single_mix.name.lower() == "song.ogg"
        )
        if can_replace_backing:
            _prog("encoding", 90, "Guardando pista drums.ogg separada y mezcla residual...")
            n_s = min(mix_stereo.shape[1], drums_stereo.shape[1])
            residual = (mix_stereo[:, :n_s] - drums_stereo[:, :n_s]).astype(np.float32)
            drums_ogg = song_dir / "drums.ogg"
            drums_ogg.write_bytes(encode_ogg_ffmpeg(drums_stereo[:, :n_s], sr=SAMPLE_RATE, quality=6))
            modified_files.append(drums_ogg)
            if single_mix.name.lower() != "song.ogg":
                single_mix.unlink(missing_ok=True)
            song_ogg = song_dir / "song.ogg"
            song_ogg.write_bytes(encode_ogg_ffmpeg(residual, sr=SAMPLE_RATE, quality=6))
            modified_files.append(song_ogg)
        elif output_mode != "zip_patch":
            _prog("encoding", 90, "Guardando pista drums.ogg separada...")
            n_s = min(mix_stereo.shape[1], drums_stereo.shape[1])
            drums_ogg = song_dir / "drums.ogg"
            drums_ogg.write_bytes(encode_ogg_ffmpeg(drums_stereo[:, :n_s], sr=SAMPLE_RATE, quality=6))
            modified_files.append(drums_ogg)

    # 6. Package output
    _prog("packaging", 95, "Empaquetando archivos listos para Clone Hero...")
    base_name = _safe_filename(f"{song_artist} - {song_name}" if song_artist.lower() != "unknown" else song_name, "song_pro_drums")
    cymbals_cnt = sum(1 for _, _, is_cym in expert_q if is_cym)
    toms_cnt = sum(1 for _, ln, is_cym in expert_q if (not is_cym) and ln in (2, 3, 4))
    summary = {
        "name": song_name,
        "artist": song_artist,
        "bpm": round(float(med_bpm), 1),
        "duration": round(float(duration), 1),
        "drumHits": len(expert_q),
        "cymbals": cymbals_cnt,
        "toms": toms_cnt,
        "diffDrums": diff_tier,
        "fromStems": from_stems,
        "tempoSource": tempo_source,
        "injectedTargets": injected_targets,
        "emhx": bool(include_emhx),
        "guitarEmhx": bool(guitar_emhx),
        "guitarEmhxAdded": guitar_emhx_added,
        "guitarEmhxCounts": guitar_emhx_counts,
        "guitarEmhxTargets": guitar_emhx_targets,
        "bassAdded": bool(bass_added),
        "bassNotes": int(bass_notes_cnt),
        "bassMode": bass_mode,
        "bassEmhxAdded": bass_emhx_added,
        "bassEmhxCounts": bass_emhx_counts,
        "drumsMode": active_d_mode,
        "outputMode": output_mode,
        "diffCounts": {k: len(v) for k, v in drum_diffs.items()},
    }

    if output_mode == "sng":
        all_now = sorted(p for p in song_dir.iterdir() if p.is_file() and not p.name.endswith(".tmp"))
        sng_files = [{"name": p.name, "data": p.read_bytes()} for p in all_now if p.name.lower() != "song.ini"]
        sng_meta = _parse_ini_metadata_pairs(ini_path)
        out_bytes = write_sng({"meta": sng_meta, "files": sng_files})
        out_filename = f"{base_name} (Pro Drums).sng"
        media_type = "application/octet-stream"
    elif output_mode == "zip_patch":
        buf = io.BytesIO()
        seen_names: set[str] = set()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for fp in modified_files:
                if fp.is_file() and fp.name not in seen_names:
                    zf.write(fp, arcname=fp.name)
                    seen_names.add(fp.name)
        out_bytes = buf.getvalue()
        out_filename = f"{base_name} - ProDrums_Patch.zip"
        media_type = "application/zip"
    else:
        # zip_full: complete Clone Hero folder ready to extract into Songs/
        buf = io.BytesIO()
        all_now = sorted(p for p in song_dir.iterdir() if p.is_file() and not p.name.endswith(".tmp"))
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
            for fp in all_now:
                zf.write(fp, arcname=f"{base_name}/{fp.name}")
        out_bytes = buf.getvalue()
        out_filename = f"{base_name} (Pro Drums).zip"
        media_type = "application/zip"

    summary["filename"] = out_filename
    return out_bytes, out_filename, media_type, summary
