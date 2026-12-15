"""Phase 2 (V12, CPU-only): Full Rock Band (RB1-RB4 + DLCs + spinoffs) & strict-filtered RBN catalog indexer.

Features:
  - Zero hardcoded Windows paths: resolves songs root via CLI `--songs-root`, `CHB_SONGS_ROOT`,
    or Linux/Unix mount auto-discovery; writes 100% relative POSIX paths into the catalog JSON.
  - Strict Pro Drums filter for RBN: requires genuine MIDI `110/111/112` tom markers AND real
    tom/cymbal variation (rejecting all-cymbal, all-tom, 5-lane, and dummy-marker charts).
  - Zero-leakage exact deduplication by normalized (artist, title) preferring RB Official over RBN.
  - Stratified artist-grouped frozen splits with a 60-song Blind Test:
      * `blind_standard` (20 songs)
      * `blind_toms_rich` (20 songs, >= 250 Floor Toms aggregate)
      * `blind_fast_dense` (20 songs, > 165 BPM + high density)
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import logging
import os
from pathlib import Path
import random
import re
import time
from typing import Any
import unicodedata

import mido

from config import DATA_DIR, DRUM_CLASSES
from guitar_midi_parser import _build_guitar_events_from_raw, parse_chart_guitar
from midi_parser import (
    _build_tempo_segments,
    _is_tom_active,
    _make_tick_to_sec,
    _merge_intervals,
    parse_chart_drums,
    parse_song_ini,
)

log = logging.getLogger("dataset_rb_catalog")

# Canonical Rock Band + RBN pack definitions:
# (pack_code, source, dedup_priority, candidate_folder_names_case_insensitive)
RB_PACK_SPECS: list[tuple[str, str, int, tuple[str, ...]]] = [
    ("RB4", "rb_official", 10, ("Rock Band 4",)),
    ("RB3", "rb_official", 9, ("Rock Band 3",)),
    ("RB3_DLC", "rb_official", 8, ("Rock Band 3 DLC",)),
    ("RB2", "rb_official", 7, ("Rock Band 2",)),
    ("RB2_DLC", "rb_official", 6, ("Rock Band 2 DLC",)),
    ("RB1", "rb_official", 5, ("Rock Band 1",)),
    ("RB1_DLC", "rb_official", 4, ("Rock Band 1 DLC", "Rock band 1 DLC")),
    ("RB_BLITZ", "rb_official", 4, ("Rock Band Blitz",)),
    ("LEGO_RB", "rb_official", 4, ("LEGO Rock Band",)),
    ("GREEN_DAY_RB", "rb_official", 4, ("Green Day Rock Band",)),
    ("BEATLES_RB", "rb_official", 4, ("The Beatles Rock Band",)),
    ("RBN", "rbn", 1, ("Rock Band Network",)),
]

AUDIO_EXTS = {".ogg", ".opus", ".mp3", ".wav", ".flac", ".m4a"}
EXCLUDED_STEM_RE = re.compile(r"^(crowd|preview)(\b|[._-])", re.IGNORECASE)
BACKUP_STEM_RE = re.compile(r"(\s+org$|\s+album2x$|\(backup\)|_orig$)", re.IGNORECASE)
DRUM_STEM_RE = re.compile(r"^drums(?:_([1-4]))?$", re.IGNORECASE)
GUITAR_STEM_RE = re.compile(r"^guitar(?:_([1-2]))?$", re.IGNORECASE)


# ---------------------------------------------------------------------------
# OS-agnostic root discovery (ZERO hardcoded Windows paths)
# ---------------------------------------------------------------------------

def resolve_songs_root(explicit_root: Path | None = None) -> Path:
    """Resolve the Rock Band / Clone Hero library root without hardcoded Windows paths."""
    if explicit_root is not None:
        p = Path(explicit_root).expanduser().resolve()
        if not p.is_dir():
            raise FileNotFoundError(f"Specified --songs-root does not exist: {p}")
        return p

    for env_var in ("CHB_SONGS_ROOT", "CHB_RB_ROOT"):
        val = os.environ.get(env_var)
        if val:
            cand = Path(val).expanduser().resolve()
            if cand.is_dir():
                return cand

    env_drive = os.environ.get("CHB_E_DRIVE")
    if env_drive:
        cand = Path(env_drive).expanduser() / "Canciones Guitar Hero"
        if cand.is_dir():
            return cand.resolve()

    user = os.environ.get("USER") or os.environ.get("USERNAME") or ""
    search_bases: list[Path] = []
    if user:
        search_bases.extend([Path("/run/media") / user, Path("/media") / user])
    search_bases.extend([Path("/mnt"), Path("/media")])

    for base in search_bases:
        if not base.is_dir():
            continue
        try:
            children = sorted(base.iterdir())
        except OSError:
            continue
        for mount in children:
            if not mount.is_dir():
                continue
            gh_sub = mount / "Canciones Guitar Hero"
            if gh_sub.is_dir():
                return gh_sub.resolve()
            if (mount / "Rock Band 1").is_dir() or (mount / "Rock Band 2").is_dir():
                return mount.resolve()

    raise FileNotFoundError(
        "Could not auto-locate the Rock Band library root. "
        "Pass --songs-root /path/to/library or set CHB_SONGS_ROOT."
    )


# ---------------------------------------------------------------------------
# Normalization & Deduplication keys
# ---------------------------------------------------------------------------

def _strip_accents(text: str) -> str:
    nfd = unicodedata.normalize("NFKD", text or "")
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


def normalize_artist(artist: str) -> str:
    """Canonical artist key for zero-leakage artist grouping across splits."""
    s = _strip_accents(artist).lower()
    s = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", s)
    s = re.sub(r"\b(feat\.?|ft\.?|featuring)\b.*$", " ", s)
    s = s.replace("&", " and ")
    s = re.sub(r"^\s*the\s+", "", s)
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s or "unknown"


def normalize_title(title: str) -> str:
    """Canonical song title key stripping chart/edition suffixes for exact dedup."""
    s = _strip_accents(title).lower()
    s = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", s)
    s = re.sub(r"\b2x\s*bass\s*pedal\b", " ", s)
    s = s.replace("&", " and ")
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s or "untitled"


def make_dedup_key(artist: str, title: str) -> str:
    return f"{normalize_artist(artist)}::{normalize_title(title)}"


def make_song_id(pack: str, rel_song_dir: str) -> str:
    folder_name = Path(rel_song_dir).name
    slug = re.sub(r"[^a-z0-9]+", "_", f"{pack}_{folder_name}".lower()).strip("_")[:48]
    digest = hashlib.sha1(rel_song_dir.encode("utf-8", errors="ignore")).hexdigest()[:10]
    return f"{slug}_{digest}"


# ---------------------------------------------------------------------------
# Single-pass MIDI inspection (Drums + Guitar + Tempo BPM stats)
# ---------------------------------------------------------------------------

def _compute_bpm_stats(
    tempos_sec: list[tuple[float, float]],
    duration_sec: float,
) -> dict[str, float]:
    """Compute duration-weighted median, weighted mean, min, and max BPM."""
    if not tempos_sec:
        return {"bpm_median": 120.0, "bpm_mean": 120.0, "bpm_min": 120.0, "bpm_max": 120.0, "tempo_changes": 1}

    end_t = max(duration_sec, tempos_sec[-1][0] + 1.0)
    weighted: list[tuple[float, float]] = []
    for i, (t_start, bpm) in enumerate(tempos_sec):
        if bpm <= 10.0 or bpm > 400.0:
            continue
        t_next = tempos_sec[i + 1][0] if i + 1 < len(tempos_sec) else end_t
        seg_dur = max(0.05, t_next - t_start)
        weighted.append((float(bpm), float(seg_dur)))

    if not weighted:
        return {"bpm_median": 120.0, "bpm_mean": 120.0, "bpm_min": 120.0, "bpm_max": 120.0, "tempo_changes": len(tempos_sec)}

    total_w = sum(w for _, w in weighted)
    w_mean = sum(b * w for b, w in weighted) / total_w
    weighted.sort(key=lambda x: x[0])
    cum = 0.0
    w_med = weighted[0][0]
    for b, w in weighted:
        cum += w
        if cum >= 0.5 * total_w:
            w_med = b
            break

    return {
        "bpm_median": round(w_med, 2),
        "bpm_mean": round(w_mean, 2),
        "bpm_min": round(weighted[0][0], 2),
        "bpm_max": round(weighted[-1][0], 2),
        "tempo_changes": len(tempos_sec),
    }


def inspect_midi_single_pass(midi_path: Path, delay_sec: float = 0.0) -> dict[str, Any]:
    """Parse PART DRUMS (with 110/111/112 marker stats), PART GUITAR, and tempos in one MIDI read."""
    mid = mido.MidiFile(str(midi_path), clip=True)
    tpb = mid.ticks_per_beat or 480
    segments, tempos_sec = _build_tempo_segments(mid)
    tick_to_sec = _make_tick_to_sec(segments, tpb)

    drums_track = None
    guitar_track = None
    for track in mid.tracks:
        tname = ""
        for msg in track:
            if msg.type == "track_name":
                tname = msg.name.strip().upper()
                break
        if tname == "PART DRUMS" and drums_track is None:
            drums_track = track
        elif tname == "PART GUITAR" and guitar_track is None:
            guitar_track = track

    # --- PART DRUMS ---
    drum_counts = {c: 0 for c in DRUM_CLASSES}
    tom_marker_counts = {110: 0, 111: 0, 112: 0}
    has_drums_track = drums_track is not None
    has_five_lane = False
    has_tom_markers = False
    drum_duration = 0.0

    if drums_track is not None:
        abs_tick = 0
        open_toms: dict[int, int] = {}
        tom_intervals: dict[int, list[tuple[int, int]]] = {110: [], 111: [], 112: []}
        raw_hits: list[tuple[int, int]] = []
        valid_notes = {95, 96, 97, 98, 99, 100}

        for msg in drums_track:
            abs_tick += msg.time
            if msg.type == "note_on" and msg.velocity > 0:
                note = msg.note
                if note in tom_intervals:
                    has_tom_markers = True
                    tom_marker_counts[note] += 1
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

        seen_d: set[tuple[float, int]] = set()
        for tick, note in raw_hits:
            t = tick_to_sec(tick) + delay_sec
            if t < 0.0:
                continue
            if note in (95, 96):
                cls = 0
            elif note == 97:
                cls = 1
            elif note == 98:
                cls = 3 if _is_tom_active(tick, merged_toms[110], tom_starts[110]) else 2
            elif note == 99:
                cls = 5 if _is_tom_active(tick, merged_toms[111], tom_starts[111]) else 4
            elif note == 100:
                cls = 7 if _is_tom_active(tick, merged_toms[112], tom_starts[112]) else 6
            else:
                continue
            key = (round(t, 4), cls)
            if key in seen_d:
                continue
            seen_d.add(key)
            drum_counts[DRUM_CLASSES[cls]] += 1
            if t > drum_duration:
                drum_duration = t

    # --- PART GUITAR ---
    has_guitar_track = guitar_track is not None
    guitar_duration = 0.0
    guitar_stats = {
        "total_notes": 0,
        "chord_notes": 0,
        "sustain_notes": 0,
        "hopo_notes": 0,
        "tap_notes": 0,
    }

    if guitar_track is not None:
        abs_tick = 0
        open_notes: dict[int, int] = {}
        raw_g: list[tuple[int, int, int]] = []
        hopo_spans: list[tuple[int, int]] = []
        strum_spans: list[tuple[int, int]] = []
        tap_spans: list[tuple[int, int]] = []
        tap_start = None

        for msg in guitar_track:
            abs_tick += msg.time
            if msg.type == "note_on" and msg.velocity > 0 and 96 <= msg.note <= 102:
                if msg.note not in open_notes:
                    open_notes[msg.note] = abs_tick
            elif (msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0)) and 96 <= msg.note <= 102:
                if msg.note in open_notes:
                    t0 = open_notes.pop(msg.note)
                    t1 = max(t0 + 1, abs_tick)
                    if msg.note <= 100:
                        raw_g.append((t0, t1, msg.note - 96))
                    elif msg.note == 101:
                        hopo_spans.append((t0, t1))
                    elif msg.note == 102:
                        strum_spans.append((t0, t1))
            elif msg.type == "sysex":
                data = getattr(msg, "data", ())
                if len(data) >= 7 and data[0] == 0x50 and data[1] == 0x53 and data[5] == 0x04:
                    if data[6] == 1 and tap_start is None:
                        tap_start = abs_tick
                    elif data[6] == 0 and tap_start is not None:
                        tap_spans.append((tap_start, max(tap_start + 1, abs_tick)))
                        tap_start = None

        for note, t0 in open_notes.items():
            if note <= 100:
                raw_g.append((t0, max(t0 + 1, abs_tick), note - 96))

        if raw_g:
            g_res = _build_guitar_events_from_raw(raw_g, tick_to_sec, tpb, delay_sec, tap_spans=tap_spans or None)
            evs = g_res["events"]
            guitar_duration = float(g_res["duration_midi"])
            guitar_stats = {
                "total_notes": len(evs),
                "chord_notes": sum(1 for e in evs if e["is_chord"]),
                "sustain_notes": sum(1 for e in evs if e["is_sustain"]),
                "hopo_notes": sum(1 for e in evs if e["is_hopo"]),
                "tap_notes": sum(1 for e in evs if e["is_tap"]),
            }

    duration_sec = max(drum_duration, guitar_duration)
    bpm_stats = _compute_bpm_stats(tempos_sec, duration_sec)

    return {
        "has_drums_track": has_drums_track,
        "has_five_lane": has_five_lane,
        "has_tom_markers": has_tom_markers,
        "tom_marker_counts": {str(k): int(v) for k, v in tom_marker_counts.items()},
        "drum_counts": drum_counts,
        "drum_duration_sec": round(drum_duration, 2),
        "has_guitar_track": has_guitar_track,
        "guitar_stats": guitar_stats,
        "guitar_duration_sec": round(guitar_duration, 2),
        "duration_sec": round(duration_sec, 2),
        **bpm_stats,
    }


def validate_pro_drums_quality(
    info: dict[str, Any],
    *,
    source: str,
    has_drum_stem: bool,
    chart_format: str,
) -> tuple[bool, str | None]:
    """Validate Pro Drums quality with strict RBN filtering (110/111/112 markers + real tom/cymbal variation)."""
    if not info.get("has_drums_track"):
        return False, "no_drums_track"
    if info.get("has_five_lane"):
        return False, "five_lane_gh_drums"
    if not has_drum_stem:
        return False, "missing_drum_stem"

    dur = float(info.get("duration_sec", 0.0))
    if dur < 45.0 or dur > 720.0:
        return False, "duration_out_of_range"

    cnt = info["drum_counts"]
    tot_hits = int(sum(cnt.values()))
    if tot_hits < 100:
        return False, "too_few_drum_hits"
    if cnt["kick"] < 10 or cnt["snare"] < 10:
        return False, "missing_kick_or_snare"

    toms_total = cnt["tom1"] + cnt["tom2"] + cnt["floor_tom"]
    cymbals_total = cnt["hihat"] + cnt["ride"] + cnt["crash"]
    tc_total = toms_total + cymbals_total
    if cymbals_total < 15 or tc_total == 0:
        return False, "insufficient_cymbals"

    tom_share = toms_total / float(tc_total)

    if source == "rbn":
        # Strict RBN Pro Drums filter:
        # 1. Must be MIDI with real 110/111/112 Pro Drums markers (or .chart with pro cymbal markers)
        if chart_format == "mid":
            if not info.get("has_tom_markers"):
                return False, "rbn_no_110_111_112_markers"
            marker_events = sum(int(v) for v in info.get("tom_marker_counts", {}).values())
            if marker_events < 4:
                return False, "rbn_too_few_tom_markers"
        else:
            if not info.get("has_tom_markers"):
                return False, "rbn_no_pro_markers"

        # 2. Must have genuine tom & cymbal variation (neither all-cymbals nor all-toms)
        if toms_total < 8 or cymbals_total < 20:
            return False, "rbn_low_tom_or_cymbal_count"
        if tom_share < 0.015 or tom_share > 0.70:
            return False, "rbn_abnormal_tom_cymbal_ratio"

        distinct_toms = sum(1 for k in ("tom1", "tom2", "floor_tom") if cnt[k] >= 2)
        distinct_cyms = sum(1 for k in ("hihat", "ride", "crash") if cnt[k] >= 5)
        if distinct_toms < 2 and toms_total < 20:
            return False, "rbn_no_tom_variety"
        if distinct_cyms < 2:
            return False, "rbn_no_cymbal_variety"
    else:
        # RB Official: Harmonix Pro Drums; still guard against broken all-tom exports
        if tom_share > 0.85:
            return False, "rb_abnormal_tom_ratio"

    return True, None


def validate_guitar_quality(info: dict[str, Any], has_full_mix: bool) -> tuple[bool, str | None]:
    if not has_full_mix:
        return False, "no_audio"
    if not info.get("has_guitar_track"):
        return False, "no_guitar_track"
    dur = float(info.get("duration_sec", 0.0))
    if dur < 45.0 or dur > 720.0:
        return False, "duration_out_of_range"
    g_notes = int(info.get("guitar_stats", {}).get("total_notes", 0))
    if g_notes < 50:
        return False, "too_few_guitar_notes"
    return True, None


def _scan_single_song_worker(task: tuple[str, str, int, str, str]) -> dict[str, Any]:
    """Worker function run in ProcessPoolExecutor to inspect one song directory."""
    pack, source, priority, songs_root_str, rel_dir_str = task
    songs_root = Path(songs_root_str)
    song_dir = songs_root / rel_dir_str

    try:
        files = [f for f in song_dir.iterdir() if f.is_file()]
    except OSError as exc:
        return {"status": "error", "pack": pack, "source": source, "rel_song_dir": rel_dir_str, "reason": f"listdir_error:{exc}"}

    fmap = {f.name.lower(): f for f in files}
    chart_fmt: str | None = None
    chart_path: Path | None = None
    if "notes.mid" in fmap:
        chart_fmt = "mid"
        chart_path = fmap["notes.mid"]
    elif "notes.chart" in fmap:
        chart_fmt = "chart"
        chart_path = fmap["notes.chart"]
    else:
        return {"status": "skip", "pack": pack, "source": source, "rel_song_dir": rel_dir_str, "reason": "no_chart"}

    # Classify audio stems cleanly (excluding crowd.*, preview.*, and backup files)
    drum_numbered: list[Path] = []
    drum_single: list[Path] = []
    guitar_stems: list[Path] = []
    other_valid: list[Path] = []
    excluded_stems: list[Path] = []
    has_crowd = False
    has_preview = False

    for f in sorted(files, key=lambda p: p.name.lower()):
        if f.suffix.lower() not in AUDIO_EXTS:
            continue
        stem_clean = f.stem.strip()
        if EXCLUDED_STEM_RE.match(stem_clean):
            excluded_stems.append(f)
            if stem_clean.lower().startswith("crowd"):
                has_crowd = True
            elif stem_clean.lower().startswith("preview"):
                has_preview = True
            continue
        if BACKUP_STEM_RE.search(stem_clean):
            excluded_stems.append(f)
            continue
        m_drum = DRUM_STEM_RE.match(stem_clean)
        if m_drum:
            if m_drum.group(1) is not None:
                drum_numbered.append(f)
            else:
                drum_single.append(f)
            continue
        if GUITAR_STEM_RE.match(stem_clean):
            guitar_stems.append(f)
            continue
        other_valid.append(f)

    drum_stems = drum_numbered if drum_numbered else drum_single
    if drum_numbered and drum_single:
        excluded_stems.extend(drum_single)
    full_mix_stems = sorted(drum_stems + guitar_stems + other_valid, key=lambda p: p.name.lower())

    if not full_mix_stems:
        return {"status": "skip", "pack": pack, "source": source, "rel_song_dir": rel_dir_str, "reason": "no_valid_audio"}

    ini = parse_song_ini(song_dir)
    artist = (ini.get("artist") or "Unknown").strip()
    name = (ini.get("name") or song_dir.name).strip()
    delay_sec = float(ini.get("delay_sec", 0.0))

    try:
        if chart_fmt == "mid":
            info = inspect_midi_single_pass(chart_path, delay_sec=delay_sec)
        else:
            pd = parse_chart_drums(chart_path, delay_sec=delay_sec)
            pg = parse_chart_guitar(chart_path, delay_sec=delay_sec)
            dur = max(float(pd.get("duration_midi", 0.0)), float(pg.get("duration_midi", 0.0)))
            bpm_stats = _compute_bpm_stats(pd.get("tempos", []), dur)
            evs_g = pg.get("events", [])
            info = {
                "has_drums_track": bool(pd.get("has_drums_track")),
                "has_five_lane": bool(pd.get("has_five_lane")),
                "has_tom_markers": bool(pd.get("has_pro_markers")),
                "tom_marker_counts": {},
                "drum_counts": pd.get("counts", {c: 0 for c in DRUM_CLASSES}),
                "drum_duration_sec": round(float(pd.get("duration_midi", 0.0)), 2),
                "has_guitar_track": bool(pg.get("has_guitar_track")),
                "guitar_stats": {
                    "total_notes": len(evs_g),
                    "chord_notes": sum(1 for e in evs_g if e["is_chord"]),
                    "sustain_notes": sum(1 for e in evs_g if e["is_sustain"]),
                    "hopo_notes": sum(1 for e in evs_g if e["is_hopo"]),
                    "tap_notes": sum(1 for e in evs_g if e["is_tap"]),
                },
                "guitar_duration_sec": round(float(pg.get("duration_midi", 0.0)), 2),
                "duration_sec": round(dur, 2),
                **bpm_stats,
            }
    except Exception as exc:
        return {"status": "error", "pack": pack, "source": source, "rel_song_dir": rel_dir_str, "reason": f"parse_error:{exc}"}

    has_valid_drums, drum_reject = validate_pro_drums_quality(
        info,
        source=source,
        has_drum_stem=bool(drum_stems),
        chart_format=chart_fmt,
    )
    has_valid_guitar, guitar_reject = validate_guitar_quality(info, has_full_mix=bool(full_mix_stems))

    if not has_valid_drums and not has_valid_guitar:
        return {
            "status": "rejected",
            "pack": pack,
            "source": source,
            "rel_song_dir": rel_dir_str,
            "drum_reject": drum_reject,
            "guitar_reject": guitar_reject,
        }

    dur = max(1.0, float(info["duration_sec"]))
    total_drum_hits = int(sum(info["drum_counts"].values()))
    total_guitar_notes = int(info["guitar_stats"]["total_notes"])

    rel_dir_posix = Path(rel_dir_str).as_posix()

    def _to_rel_posix(p: Path) -> str:
        return p.relative_to(songs_root).as_posix()

    entry = {
        "id": make_song_id(pack, rel_dir_posix),
        "pack": pack,
        "source": source,
        "dedup_priority": priority,
        "artist": artist,
        "name": name,
        "artist_key": normalize_artist(artist),
        "dedup_key": make_dedup_key(artist, name),
        "rel_song_dir": rel_dir_posix,
        "chart_format": chart_fmt,
        "rel_chart_path": _to_rel_posix(chart_path),
        "rel_drum_stems": [_to_rel_posix(p) for p in drum_stems],
        "rel_guitar_stems": [_to_rel_posix(p) for p in guitar_stems],
        "rel_full_mix_stems": [_to_rel_posix(p) for p in full_mix_stems],
        "rel_excluded_stems": [_to_rel_posix(p) for p in excluded_stems],
        "has_crowd_stem": has_crowd,
        "has_preview_stem": has_preview,
        "delay_sec": delay_sec,
        "duration_sec": info["duration_sec"],
        "bpm_median": info["bpm_median"],
        "bpm_mean": info["bpm_mean"],
        "bpm_min": info["bpm_min"],
        "bpm_max": info["bpm_max"],
        "tempo_changes": info["tempo_changes"],
        "has_tom_markers": info["has_tom_markers"],
        "tom_marker_counts": info["tom_marker_counts"],
        "has_valid_drums": has_valid_drums,
        "drum_reject_reason": drum_reject,
        "drum_counts": info["drum_counts"],
        "total_drum_hits": total_drum_hits,
        "drum_nps": round(total_drum_hits / dur, 3),
        "has_valid_guitar": has_valid_guitar,
        "guitar_reject_reason": guitar_reject,
        "guitar_stats": info["guitar_stats"],
        "guitar_nps": round(total_guitar_notes / dur, 3),
    }
    return {"status": "ok", "entry": entry}


# ---------------------------------------------------------------------------
# Deduplication & Stratified Frozen Splits (60-song Blind Test)
# ---------------------------------------------------------------------------

def deduplicate_songs(entries: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Remove exact song/artist duplicates (0% leakage), preferring RB Official & higher completeness."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in entries:
        groups[e["dedup_key"]].append(e)

    kept: list[dict[str, Any]] = []
    removed: list[dict[str, Any]] = []

    def _rank(e: dict[str, Any]) -> tuple:
        return (
            1 if e["source"] == "rb_official" else 0,
            1 if (e["has_valid_drums"] and e["has_valid_guitar"]) else 0,
            1 if e["has_valid_drums"] else 0,
            1 if e["rel_drum_stems"] else 0,
            1 if e["rel_guitar_stems"] else 0,
            int(e.get("dedup_priority", 0)),
            1 if e.get("has_tom_markers") else 0,
            int(e.get("total_drum_hits", 0)),
            e["rel_song_dir"],
        )

    for key in sorted(groups.keys()):
        grp = groups[key]
        grp.sort(key=_rank, reverse=True)
        kept.append(grp[0])
        for dup in grp[1:]:
            removed.append({
                "dropped_id": dup["id"],
                "kept_id": grp[0]["id"],
                "dedup_key": key,
                "dropped_pack": dup["pack"],
                "kept_pack": grp[0]["pack"],
            })

    kept.sort(key=lambda e: e["id"])
    return kept, removed


def build_frozen_splits(
    songs: list[dict[str, Any]],
    *,
    seed: int = 20261214,
    blind_per_slice: int = 20,
    min_blind_floor_toms: int = 250,
    fast_bpm_threshold: float = 165.0,
    val_ratio: float = 0.10,
) -> dict[str, Any]:
    """Generate stratified artist-grouped frozen splits with a 60-song Blind Test (0% leakage).

    Blind slices (20 songs each = 60 total):
      - `blind_toms_rich`: Floor-Tom & tom-rich songs totaling >= 250 Floor Toms.
      - `blind_fast_dense`: Fast (>165 BPM) & high-density songs.
      - `blind_standard`: Stratified representative mix across packs/tempos.

    All blind songs have BOTH valid Pro Drums and valid Guitar, max 1 song per artist,
    and ZERO artists from the blind slices are permitted in `train` or `val`.
    """
    rng = random.Random(seed)
    by_artist: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in songs:
        by_artist[s["artist_key"]].append(s)
    artist_freq = {a: len(lst) for a, lst in by_artist.items()}

    # Only songs valid for BOTH drums & guitar with drum stems are eligible for the 60-song blind suite
    both_valid = [
        s for s in songs
        if s["has_valid_drums"] and s["has_valid_guitar"] and bool(s["rel_drum_stems"])
    ]

    used_song_ids: set[str] = set()
    used_artists: set[str] = set()

    def _pick_unique_artist_songs(
        candidates: list[dict[str, Any]],
        n_target: int,
        *,
        max_rbn: int | None = None,
    ) -> list[dict[str, Any]]:
        picked: list[dict[str, Any]] = []
        rbn_count = 0
        for s in candidates:
            if len(picked) >= n_target:
                break
            if s["id"] in used_song_ids or s["artist_key"] in used_artists:
                continue
            if max_rbn is not None and s["source"] == "rbn" and rbn_count >= max_rbn:
                continue
            picked.append(s)
            used_song_ids.add(s["id"])
            used_artists.add(s["artist_key"])
            if s["source"] == "rbn":
                rbn_count += 1
        return picked

    # 1. `blind_toms_rich` (20 songs, >= 250 Floor Toms aggregate)
    # Prefer rich Floor Tom counts + smaller artist catalogs (to minimize excluded sibling songs)
    toms_cands = [
        s for s in both_valid
        if s["drum_counts"]["floor_tom"] >= 15
        and (s["drum_counts"]["tom1"] + s["drum_counts"]["tom2"] + s["drum_counts"]["floor_tom"]) >= 40
    ]
    toms_cands.sort(
        key=lambda s: (
            0 if artist_freq[s["artist_key"]] <= 3 else (1 if artist_freq[s["artist_key"]] <= 6 else 2),
            -(min(s["drum_counts"]["floor_tom"], 120) * 1.5
              + min(s["drum_counts"]["tom1"] + s["drum_counts"]["tom2"], 120) * 0.4),
            rng.random(),
        )
    )
    blind_toms_rich = _pick_unique_artist_songs(toms_cands, blind_per_slice, max_rbn=6)

    # 2. `blind_fast_dense` (20 songs, strictly > 165 BPM & high note density)
    fast_cands = [
        s for s in both_valid
        if float(s["bpm_median"]) > fast_bpm_threshold
        and (float(s["drum_nps"]) >= 5.0 or float(s["guitar_nps"]) >= 3.5)
    ]
    fast_cands.sort(
        key=lambda s: (
            0 if artist_freq[s["artist_key"]] <= 3 else (1 if artist_freq[s["artist_key"]] <= 6 else 2),
            -(float(s["drum_nps"]) + float(s["guitar_nps"])),
            -float(s["bpm_median"]),
            rng.random(),
        )
    )
    blind_fast_dense = _pick_unique_artist_songs(fast_cands, blind_per_slice, max_rbn=6)

    # 3. `blind_standard` (20 songs, stratified across packs, standard tempo 85..165 BPM)
    std_cands = [
        s for s in both_valid
        if 85.0 <= float(s["bpm_median"]) <= fast_bpm_threshold
        and s["id"] not in used_song_ids
        and s["artist_key"] not in used_artists
    ]
    # Round-robin across packs so every major Rock Band era + RBN is represented in blind_standard
    by_pack_std: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in std_cands:
        by_pack_std[s["pack"]].append(s)
    for p_list in by_pack_std.values():
        p_list.sort(
            key=lambda s: (
                0 if artist_freq[s["artist_key"]] <= 2 else (1 if artist_freq[s["artist_key"]] <= 5 else 2),
                rng.random(),
            )
        )
    pack_order = [
        "RB1", "RB2", "RB3", "RB4", "RB1_DLC", "RB2_DLC", "RB3_DLC",
        "RB_BLITZ", "LEGO_RB", "RBN", "RB2_DLC", "RB3_DLC", "RB1_DLC",
        "RB2", "RB3", "RB4", "RBN", "RB1", "RBN", "RB3_DLC",
    ]
    blind_standard: list[dict[str, Any]] = []
    for pk in pack_order:
        if len(blind_standard) >= blind_per_slice:
            break
        for s in by_pack_std.get(pk, []):
            if s["id"] not in used_song_ids and s["artist_key"] not in used_artists:
                blind_standard.append(s)
                used_song_ids.add(s["id"])
                used_artists.add(s["artist_key"])
                break
    # Top up if any pack ran dry
    if len(blind_standard) < blind_per_slice:
        rng.shuffle(std_cands)
        blind_standard.extend(_pick_unique_artist_songs(std_cands, blind_per_slice - len(blind_standard)))

    # 4. Remaining songs: exclude any non-blind songs sharing a blind artist (0% artist leakage!)
    blind_artist_holdout: list[dict[str, Any]] = []
    train_val_by_artist: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in songs:
        if s["id"] in used_song_ids:
            continue
        if s["artist_key"] in used_artists:
            blind_artist_holdout.append(s)
            continue
        train_val_by_artist[s["artist_key"]].append(s)

    # Stratify remaining artists by dominant source ("rb_official" vs "rbn") into train/val
    rb_artists = sorted(
        a for a, lst in train_val_by_artist.items()
        if any(x["source"] == "rb_official" for x in lst)
    )
    rbn_only_artists = sorted(
        a for a, lst in train_val_by_artist.items()
        if all(x["source"] == "rbn" for x in lst)
    )
    rng.shuffle(rb_artists)
    rng.shuffle(rbn_only_artists)

    train_songs: list[dict[str, Any]] = []
    val_songs: list[dict[str, Any]] = []

    for artist_pool in (rb_artists, rbn_only_artists):
        pool_total = sum(len(train_val_by_artist[a]) for a in artist_pool)
        target_val = int(round(pool_total * val_ratio))
        cur_val = 0
        # Assign smaller-catalog artists to val first so val has rich artist diversity
        for a in artist_pool:
            grp = train_val_by_artist[a]
            if cur_val < target_val and len(grp) <= max(12, target_val // 4):
                val_songs.extend(grp)
                cur_val += len(grp)
            else:
                train_songs.extend(grp)

    # Sort deterministically inside each split
    split_lists = {
        "train": sorted(train_songs, key=lambda s: s["id"]),
        "val": sorted(val_songs, key=lambda s: s["id"]),
        "blind_standard": sorted(blind_standard, key=lambda s: s["id"]),
        "blind_toms_rich": sorted(blind_toms_rich, key=lambda s: s["id"]),
        "blind_fast_dense": sorted(blind_fast_dense, key=lambda s: s["id"]),
        "blind_artist_holdout": sorted(blind_artist_holdout, key=lambda s: s["id"]),
    }

    # --- Strict Verification Assertions (0% leakage + Blind constraints) ---
    assert len(split_lists["blind_standard"]) == blind_per_slice, (
        f"blind_standard has {len(split_lists['blind_standard'])} != {blind_per_slice}"
    )
    assert len(split_lists["blind_toms_rich"]) == blind_per_slice, (
        f"blind_toms_rich has {len(split_lists['blind_toms_rich'])} != {blind_per_slice}"
    )
    assert len(split_lists["blind_fast_dense"]) == blind_per_slice, (
        f"blind_fast_dense has {len(split_lists['blind_fast_dense'])} != {blind_per_slice}"
    )

    toms_rich_ft = sum(s["drum_counts"]["floor_tom"] for s in split_lists["blind_toms_rich"])
    assert toms_rich_ft >= min_blind_floor_toms, (
        f"blind_toms_rich Floor Toms ({toms_rich_ft}) < required {min_blind_floor_toms}"
    )
    assert all(float(s["bpm_median"]) > fast_bpm_threshold for s in split_lists["blind_fast_dense"]), (
        "Not all blind_fast_dense songs exceed 165 BPM!"
    )

    # Assert 0% song ID, 0% dedup_key, and 0% artist_key overlap across train / val / blind_*
    active_splits = ("train", "val", "blind_standard", "blind_toms_rich", "blind_fast_dense")
    seen_ids: set[str] = set()
    seen_keys: set[str] = set()
    seen_artists_by_split: dict[str, set[str]] = {}
    for sp in active_splits:
        sp_artists: set[str] = set()
        for s in split_lists[sp]:
            assert s["id"] not in seen_ids, f"Duplicate song id across splits: {s['id']}"
            assert s["dedup_key"] not in seen_keys, f"Duplicate song dedup_key across splits: {s['dedup_key']}"
            seen_ids.add(s["id"])
            seen_keys.add(s["dedup_key"])
            sp_artists.add(s["artist_key"])
        seen_artists_by_split[sp] = sp_artists

    for i, sp_a in enumerate(active_splits):
        for sp_b in active_splits[i + 1 :]:
            overlap = seen_artists_by_split[sp_a] & seen_artists_by_split[sp_b]
            assert not overlap, f"Artist leakage between {sp_a} and {sp_b}: {list(overlap)[:5]}"

    # Annotate split onto each song entry in place
    for sp_name, lst in split_lists.items():
        for s in lst:
            s["split"] = sp_name

    def _slice_summary(lst: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "count": len(lst),
            "unique_artists": len({s["artist_key"] for s in lst}),
            "rb_official": sum(1 for s in lst if s["source"] == "rb_official"),
            "rbn": sum(1 for s in lst if s["source"] == "rbn"),
            "valid_drums": sum(1 for s in lst if s["has_valid_drums"]),
            "valid_guitar": sum(1 for s in lst if s["has_valid_guitar"]),
            "floor_toms_total": sum(int(s["drum_counts"]["floor_tom"]) for s in lst),
            "toms_total": sum(
                int(s["drum_counts"]["tom1"] + s["drum_counts"]["tom2"] + s["drum_counts"]["floor_tom"])
                for s in lst
            ),
            "bpm_min": round(min((float(s["bpm_median"]) for s in lst), default=0.0), 2),
            "bpm_median": round(
                sorted(float(s["bpm_median"]) for s in lst)[len(lst) // 2] if lst else 0.0, 2
            ),
            "bpm_max": round(max((float(s["bpm_median"]) for s in lst), default=0.0), 2),
        }

    return {
        "version": "v12_frozen_splits_v1",
        "seed": seed,
        "created_at": time.time(),
        "blind_total": sum(len(split_lists[k]) for k in ("blind_standard", "blind_toms_rich", "blind_fast_dense")),
        "zero_leakage_verified": True,
        "summary": {k: _slice_summary(v) for k, v in split_lists.items()},
        "splits": {k: [s["id"] for s in v] for k, v in split_lists.items()},
    }


# ---------------------------------------------------------------------------
# Catalog Builder Entrypoint
# ---------------------------------------------------------------------------

def discover_pack_roots(songs_root: Path) -> list[tuple[str, str, int, Path]]:
    """Find all Rock Band + RBN pack directories under `songs_root` case-insensitively."""
    existing_by_low = {p.name.lower(): p for p in songs_root.iterdir() if p.is_dir()}
    found: list[tuple[str, str, int, Path]] = []
    for pack, source, priority, cand_names in RB_PACK_SPECS:
        matched_path = None
        for cname in cand_names:
            cand = existing_by_low.get(cname.lower())
            if cand is not None:
                matched_path = cand
                break
        if matched_path is not None:
            found.append((pack, source, priority, matched_path))
        else:
            log.warning("Pack folder not found under %s: %s (%s)", songs_root, pack, cand_names)
    return found


def build_catalog(
    songs_root: Path,
    *,
    out_dir: Path,
    workers: int = 8,
    seed: int = 20261214,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Scan all RB + RBN folders, apply strict RBN filter + dedup, build frozen splits, and save JSONs."""
    t0 = time.perf_counter()
    pack_roots = discover_pack_roots(songs_root)
    if not pack_roots:
        raise RuntimeError(f"No Rock Band or RBN folders found under {songs_root}")

    # 1. Discover all candidate song directories containing notes.mid or notes.chart
    tasks: list[tuple[str, str, int, str, str]] = []
    discovered_per_pack: Counter[str] = Counter()
    discovered_per_source: Counter[str] = Counter()

    for pack, source, priority, proot in pack_roots:
        for dirpath, dirnames, filenames in os.walk(proot):
            dirnames.sort()
            low_files = {f.lower() for f in filenames}
            if "notes.mid" in low_files or "notes.chart" in low_files:
                rel_dir = Path(dirpath).relative_to(songs_root).as_posix()
                tasks.append((pack, source, priority, str(songs_root), rel_dir))
                discovered_per_pack[pack] += 1
                discovered_per_source[source] += 1

    print(
        f"[Catalog] Discovered {len(tasks)} raw song folders "
        f"(RB official={discovered_per_source['rb_official']}, RBN={discovered_per_source['rbn']}) "
        f"in {time.perf_counter() - t0:.1f}s. Parsing with {workers} CPU workers...",
        flush=True,
    )

    # 2. Parallel CPU parsing & validation
    raw_entries: list[dict[str, Any]] = []
    skip_reasons: dict[str, Counter[str]] = defaultdict(Counter)
    drum_reject_reasons: dict[str, Counter[str]] = defaultdict(Counter)
    guitar_reject_reasons: dict[str, Counter[str]] = defaultdict(Counter)
    parse_errors: list[dict[str, str]] = []

    if workers <= 1:
        results_iter = (_scan_single_song_worker(t) for t in tasks)
        for res in results_iter:
            st = res["status"]
            if st == "ok":
                raw_entries.append(res["entry"])
            elif st == "rejected":
                src = res["source"]
                if res.get("drum_reject"):
                    drum_reject_reasons[src][res["drum_reject"]] += 1
                if res.get("guitar_reject"):
                    guitar_reject_reasons[src][res["guitar_reject"]] += 1
            elif st == "skip":
                skip_reasons[res["source"]][res["reason"]] += 1
            else:
                parse_errors.append(res)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_scan_single_song_worker, t) for t in tasks]
            for fut in as_completed(futs):
                res = fut.result()
                st = res["status"]
                if st == "ok":
                    e = res["entry"]
                    raw_entries.append(e)
                    if not e["has_valid_drums"] and e.get("drum_reject_reason"):
                        drum_reject_reasons[e["source"]][e["drum_reject_reason"]] += 1
                    if not e["has_valid_guitar"] and e.get("guitar_reject_reason"):
                        guitar_reject_reasons[e["source"]][e["guitar_reject_reason"]] += 1
                elif st == "rejected":
                    src = res["source"]
                    if res.get("drum_reject"):
                        drum_reject_reasons[src][res["drum_reject"]] += 1
                    if res.get("guitar_reject"):
                        guitar_reject_reasons[src][res["guitar_reject"]] += 1
                elif st == "skip":
                    skip_reasons[res["source"]][res["reason"]] += 1
                else:
                    parse_errors.append(res)

    # 3. Exact deduplication by normalized (artist, name)
    deduped_songs, duplicates_removed = deduplicate_songs(raw_entries)

    # 4. Stratified frozen splits with 60-song Blind Test
    splits_doc = build_frozen_splits(deduped_songs, seed=seed)

    # 5. Aggregate statistics
    def _source_stats(src_name: str) -> dict[str, Any]:
        sub = [s for s in deduped_songs if s["source"] == src_name]
        class_totals = Counter()
        for s in sub:
            if s["has_valid_drums"]:
                for k, v in s["drum_counts"].items():
                    class_totals[k] += int(v)
        return {
            "raw_folders_discovered": int(discovered_per_source[src_name]),
            "valid_deduped_songs": len(sub),
            "valid_drums_songs": sum(1 for s in sub if s["has_valid_drums"]),
            "valid_guitar_songs": sum(1 for s in sub if s["has_valid_guitar"]),
            "valid_both_songs": sum(1 for s in sub if s["has_valid_drums"] and s["has_valid_guitar"]),
            "drum_class_totals": {c: int(class_totals[c]) for c in DRUM_CLASSES},
            "drum_reject_reasons": dict(drum_reject_reasons[src_name].most_common()),
            "guitar_reject_reasons": dict(guitar_reject_reasons[src_name].most_common()),
            "skip_reasons": dict(skip_reasons[src_name].most_common()),
        }

    pack_summary = {}
    for pack, source, _, _ in pack_roots:
        sub = [s for s in deduped_songs if s["pack"] == pack]
        pack_summary[pack] = {
            "source": source,
            "raw_discovered": int(discovered_per_pack[pack]),
            "kept_deduped": len(sub),
            "valid_drums": sum(1 for s in sub if s["has_valid_drums"]),
            "valid_guitar": sum(1 for s in sub if s["has_valid_guitar"]),
            "valid_both": sum(1 for s in sub if s["has_valid_drums"] and s["has_valid_guitar"]),
        }

    elapsed = round(time.perf_counter() - t0, 2)
    catalog_doc = {
        "version": "v12_rb_catalog_v1",
        "created_at": time.time(),
        "elapsed_sec": elapsed,
        "paths_are_relative": True,
        "total_raw_discovered": len(tasks),
        "total_valid_before_dedup": len(raw_entries),
        "total_duplicates_removed": len(duplicates_removed),
        "total_valid_deduped": len(deduped_songs),
        "total_valid_drums": sum(1 for s in deduped_songs if s["has_valid_drums"]),
        "total_valid_guitar": sum(1 for s in deduped_songs if s["has_valid_guitar"]),
        "total_valid_both": sum(1 for s in deduped_songs if s["has_valid_drums"] and s["has_valid_guitar"]),
        "parse_errors_count": len(parse_errors),
        "by_source": {
            "rb_official": _source_stats("rb_official"),
            "rbn": _source_stats("rbn"),
        },
        "by_pack": pack_summary,
        "duplicates_removed_sample": duplicates_removed[:50],
        "songs": deduped_songs,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    cat_path = out_dir / "v12_catalog.json"
    sp_path = out_dir / "v12_splits.json"
    cat_path.write_text(json.dumps(catalog_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    sp_path.write_text(json.dumps(splits_doc, indent=2, ensure_ascii=False), encoding="utf-8")

    return catalog_doc, splits_doc


def print_catalog_summary(catalog: dict[str, Any], splits: dict[str, Any]) -> None:
    rb = catalog["by_source"]["rb_official"]
    rbn = catalog["by_source"]["rbn"]
    print("\n================ V12 ROCK BAND + RBN CATALOG SUMMARY ================", flush=True)
    print(
        f"Raw discovered: {catalog['total_raw_discovered']} | "
        f"Valid pre-dedup: {catalog['total_valid_before_dedup']} | "
        f"Duplicates removed: {catalog['total_duplicates_removed']} | "
        f"Final unique: {catalog['total_valid_deduped']} ({catalog['elapsed_sec']}s)",
        flush=True,
    )
    print(
        f"  RB Official : discovered={rb['raw_folders_discovered']} -> "
        f"unique={rb['valid_deduped_songs']} | Pro Drums={rb['valid_drums_songs']} | "
        f"Guitar={rb['valid_guitar_songs']} | Both={rb['valid_both_songs']}",
        flush=True,
    )
    print(
        f"  RBN Filtered: discovered={rbn['raw_folders_discovered']} -> "
        f"unique={rbn['valid_deduped_songs']} | Strict Pro Drums={rbn['valid_drums_songs']} | "
        f"Guitar={rbn['valid_guitar_songs']} | Both={rbn['valid_both_songs']}",
        flush=True,
    )
    if rbn["drum_reject_reasons"]:
        print(f"  RBN Drum filter rejections: {rbn['drum_reject_reasons']}", flush=True)

    print("\nPer-pack breakdown:", flush=True)
    for pk, st in catalog["by_pack"].items():
        print(
            f"  {pk:14s} ({st['source']:11s}): raw={st['raw_discovered']:4d} | "
            f"kept={st['kept_deduped']:4d} | drums={st['valid_drums']:4d} | "
            f"guitar={st['valid_guitar']:4d} | both={st['valid_both']:4d}",
            flush=True,
        )

    print("\nFrozen Splits (0% artist & song leakage verified):", flush=True)
    for sp_name, sm in splits["summary"].items():
        print(
            f"  {sp_name:22s}: n={sm['count']:4d} (artists={sm['unique_artists']:4d}, "
            f"RB={sm['rb_official']:4d}, RBN={sm['rbn']:4d}) | "
            f"Drums={sm['valid_drums']:4d} Guitar={sm['valid_guitar']:4d} | "
            f"FloorToms={sm['floor_toms_total']:5d} | BPM=[{sm['bpm_min']}-{sm['bpm_max']}]",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Index Rock Band + strict-filtered RBN catalog and build V12 frozen splits.")
    parser.add_argument("--songs-root", type=Path, default=None, help="Root folder containing Rock Band & RBN packs")
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR / "v12", help="Output directory for v12_catalog.json and v12_splits.json")
    parser.add_argument("--workers", type=int, default=min(8, max(2, os.cpu_count() or 4)), help="CPU worker processes")
    parser.add_argument("--seed", type=int, default=20261214, help="Deterministic RNG seed for frozen splits")
    args = parser.parse_args()

    songs_root = resolve_songs_root(args.songs_root)
    print(f"[Catalog] Resolved songs_root = {songs_root}", flush=True)
    catalog, splits = build_catalog(songs_root, out_dir=args.out_dir, workers=args.workers, seed=args.seed)
    print_catalog_summary(catalog, splits)
    print(f"\nSaved -> {args.out_dir / 'v12_catalog.json'} and {args.out_dir / 'v12_splits.json'}", flush=True)


if __name__ == "__main__":
    main()
