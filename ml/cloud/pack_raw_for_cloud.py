"""Phase 2 (V12, CPU-only): Pack raw Rock Band / RBN stems + MIDI/Chart into cloud-ready .tar shards.

For each valid song in the V12 catalog:
  - Combines drum stems (`drums_1..4` -> `drums.<ext>`) preserving true stereo at 44.1 kHz.
  - Builds full-mix (`full_mix.<ext>`) from all valid stems, strictly excluding `crowd.*` and `preview.*`.
  - Optionally includes isolated `guitar.<ext>` stem when present (for V12 Guitar training).
  - Bundles `notes.mid` / `notes.chart`, `song.ini` (if present), and a self-contained `meta.json`.
  - Uses 100% relative paths inside every `.tar` shard (zero Windows or absolute host paths).
  - Supports `--dry-run` to test and verify 5 diverse songs before packing the full catalog.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any

# Ensure ml/ is importable when invoked as `python ml/cloud/pack_raw_for_cloud.py`
_ML_DIR = Path(__file__).resolve().parent.parent
if str(_ML_DIR) not in sys.path:
    sys.path.insert(0, str(_ML_DIR))

from config import DATA_DIR, SAMPLE_RATE

log = logging.getLogger("pack_raw_for_cloud")

EXCLUDED_STEM_RE = re.compile(r"^(crowd|preview)(\b|[._-])", re.IGNORECASE)
BACKUP_STEM_RE = re.compile(r"(\s+org$|\s+album2x$|\(backup\)|_orig$)", re.IGNORECASE)
DRUM_STEM_RE = re.compile(r"^drums(?:_([1-4]))?$", re.IGNORECASE)
GUITAR_STEM_RE = re.compile(r"^guitar(?:_([1-2]))?$", re.IGNORECASE)
AUDIO_EXTS = {".ogg", ".opus", ".mp3", ".wav", ".flac", ".m4a"}

CODEC_ARGS: dict[str, list[str]] = {
    "ogg": ["-c:a", "libvorbis", "-q:a", "6"],
    "opus": ["-c:a", "libopus", "-b:a", "192k"],
    "flac": ["-c:a", "flac", "-compression_level", "5"],
}


def resolve_ffmpeg() -> str:
    """Locate system ffmpeg binary without hardcoded Windows paths."""
    env_ff = os.environ.get("CHB_FFMPEG")
    if env_ff and Path(env_ff).is_file():
        return env_ff
    found = shutil.which("ffmpeg")
    if not found:
        raise RuntimeError("ffmpeg not found in PATH. Install ffmpeg or set CHB_FFMPEG.")
    return found


def resolve_ffprobe() -> str | None:
    return shutil.which("ffprobe")


def classify_song_audio_files(song_dir: Path) -> dict[str, list[Path]]:
    """Classify audio stems in `song_dir` cleanly, excluding `crowd.*`, `preview.*`, and backups."""
    all_audio: list[Path] = sorted(
        (p for p in song_dir.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS),
        key=lambda p: p.name.lower(),
    )

    excluded: list[Path] = []
    drum_numbered: list[Path] = []
    drum_single: list[Path] = []
    guitar_stems: list[Path] = []
    other_valid: list[Path] = []

    for p in all_audio:
        stem_clean = p.stem.strip()
        if EXCLUDED_STEM_RE.match(stem_clean) or BACKUP_STEM_RE.search(stem_clean):
            excluded.append(p)
            continue

        m_drum = DRUM_STEM_RE.match(stem_clean)
        if m_drum:
            if m_drum.group(1) is not None:
                drum_numbered.append(p)
            else:
                drum_single.append(p)
            continue

        if GUITAR_STEM_RE.match(stem_clean):
            guitar_stems.append(p)
            continue

        other_valid.append(p)

    # Prefer drums_1..4 over drums.ogg if both somehow exist (avoids double-summing drums)
    drum_stems = sorted(drum_numbered, key=lambda p: p.name.lower()) if drum_numbered else drum_single
    if drum_numbered and drum_single:
        excluded.extend(drum_single)

    full_mix_stems = sorted(drum_stems + guitar_stems + other_valid, key=lambda p: p.name.lower())

    return {
        "drum_stems": drum_stems,
        "guitar_stems": sorted(guitar_stems, key=lambda p: p.name.lower()),
        "other_stems": sorted(other_valid, key=lambda p: p.name.lower()),
        "full_mix_stems": full_mix_stems,
        "excluded_stems": sorted(excluded, key=lambda p: p.name.lower()),
    }


def mix_stems_ffmpeg(
    stems: list[Path],
    out_path: Path,
    audio_format: str = "ogg",
    sample_rate: int = SAMPLE_RATE,
    ffmpeg_bin: str | None = None,
    ogg_quality: int = 6,
) -> None:
    """Combine one or more stems into a stereo `sample_rate` audio file at unity gain + soft peak limiter."""
    if not stems:
        raise ValueError("mix_stems_ffmpeg requires at least one stem.")
    if audio_format not in CODEC_ARGS:
        raise ValueError(f"Unsupported audio_format: {audio_format}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ff = ffmpeg_bin or resolve_ffmpeg()

    # Fast lossless copy when a single stem is already in the target .ogg/.opus/.flac format & no down-quality requested
    if (
        len(stems) == 1
        and stems[0].suffix.lower() == f".{audio_format}"
        and (audio_format != "ogg" or int(ogg_quality) >= 6)
    ):
        shutil.copy2(stems[0], out_path)
        return

    cmd: list[str] = [ff, "-v", "error", "-y"]
    for st in stems:
        cmd.extend(["-i", str(st)])

    if len(stems) == 1:
        filter_expr = (
            f"[0:a]aresample={sample_rate},"
            f"aformat=sample_rates={sample_rate}:channel_layouts=stereo[out]"
        )
    else:
        prep = [
            f"[{i}:a]aresample={sample_rate},"
            f"aformat=sample_rates={sample_rate}:channel_layouts=stereo[a{i}]"
            for i in range(len(stems))
        ]
        labels = "".join(f"[a{i}]" for i in range(len(stems)))
        mix = (
            f"{labels}amix=inputs={len(stems)}:duration=longest:dropout_transition=0:normalize=0,"
            f"alimiter=limit=0.97:attack=5:release=50:level=disabled[out]"
        )
        filter_expr = ";".join(prep + [mix])

    codec_args = ["-c:a", "libvorbis", "-q:a", str(int(ogg_quality))] if audio_format == "ogg" else CODEC_ARGS[audio_format]
    out_sr = 48000 if audio_format == "opus" else sample_rate
    cmd.extend([
        "-filter_complex", filter_expr,
        "-map", "[out]",
        "-ar", str(out_sr),
        "-ac", "2",
        *codec_args,
        str(out_path),
    ])
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0 or not out_path.is_file() or out_path.stat().st_size == 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed mixing {len(stems)} stems -> {out_path.name}: {err}")


def _probe_audio(path: Path) -> dict[str, Any] | None:
    ffp = resolve_ffprobe()
    if not ffp or not path.is_file():
        return None
    proc = subprocess.run(
        [
            ffp, "-v", "error",
            "-show_entries", "format=duration,size",
            "-show_entries", "stream=codec_name,sample_rate,channels",
            "-of", "json",
            str(path),
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    try:
        info = json.loads(proc.stdout.decode("utf-8", errors="replace"))
        fmt = info.get("format", {})
        st = (info.get("streams") or [{}])[0]
        return {
            "duration_sec": round(float(fmt.get("duration", 0.0)), 2),
            "size_bytes": int(fmt.get("size", path.stat().st_size)),
            "codec": st.get("codec_name"),
            "sample_rate": int(st.get("sample_rate", 0) or 0),
            "channels": int(st.get("channels", 0) or 0),
        }
    except Exception as exc:
        log.warning("ffprobe JSON parse failed for %s: %s", path, exc)
        return None


def prepare_song_staging(
    entry: dict[str, Any],
    songs_root: Path,
    stage_root: Path,
    *,
    audio_format: str = "ogg",
    include_guitar_stem: bool = True,
    ffmpeg_bin: str | None = None,
    ogg_quality: int = 6,
) -> dict[str, Any]:
    """Build one song's cloud-ready folder `<stage_root>/<song_id>/` using relative filenames only."""
    sid = entry["id"]
    song_dir = songs_root / entry["rel_song_dir"]
    chart_src = songs_root / entry["rel_chart_path"]
    if not song_dir.is_dir() or not chart_src.is_file():
        raise FileNotFoundError(f"Missing song dir or chart for {sid}: {entry['rel_song_dir']}")

    audio_map = classify_song_audio_files(song_dir)
    if not audio_map["full_mix_stems"]:
        raise RuntimeError(f"No valid audio stems left after excluding crowd/preview for {sid}")

    out_dir = stage_root / sid
    out_dir.mkdir(parents=True, exist_ok=True)
    rel_files: dict[str, str] = {}

    # 1. Copy chart (.mid or .chart) & song.ini
    chart_name = f"notes{chart_src.suffix.lower()}"
    shutil.copy2(chart_src, out_dir / chart_name)
    rel_files["chart"] = chart_name

    ini_src = song_dir / "song.ini"
    if ini_src.is_file():
        shutil.copy2(ini_src, out_dir / "song.ini")
        rel_files["song_ini"] = "song.ini"

    # 2. Combine drum stems (drums_1..4 -> drums.<ext>)
    if audio_map["drum_stems"]:
        drums_name = f"drums.{audio_format}"
        mix_stems_ffmpeg(
            audio_map["drum_stems"],
            out_dir / drums_name,
            audio_format=audio_format,
            ffmpeg_bin=ffmpeg_bin,
            ogg_quality=ogg_quality,
        )
        rel_files["drums_audio"] = drums_name

    # 3. Combine full mix (ALL valid stems, strictly excluding crowd.* and preview.*)
    mix_name = f"full_mix.{audio_format}"
    mix_stems_ffmpeg(
        audio_map["full_mix_stems"],
        out_dir / mix_name,
        audio_format=audio_format,
        ffmpeg_bin=ffmpeg_bin,
        ogg_quality=ogg_quality,
    )
    rel_files["full_mix_audio"] = mix_name

    # 4. Optional isolated guitar stem
    if include_guitar_stem and audio_map["guitar_stems"]:
        guitar_name = f"guitar.{audio_format}"
        mix_stems_ffmpeg(
            audio_map["guitar_stems"],
            out_dir / guitar_name,
            audio_format=audio_format,
            ffmpeg_bin=ffmpeg_bin,
            ogg_quality=ogg_quality,
        )
        rel_files["guitar_audio"] = guitar_name

    # 5. Self-contained relative metadata JSON
    meta = {
        "id": sid,
        "artist": entry.get("artist", "Unknown"),
        "name": entry.get("name", sid),
        "pack": entry.get("pack", ""),
        "source": entry.get("source", ""),
        "split": entry.get("split", "train"),
        "delay_sec": float(entry.get("delay_sec", 0.0)),
        "duration_sec": float(entry.get("duration_sec", 0.0)),
        "bpm_median": float(entry.get("bpm_median", 120.0)),
        "has_valid_drums": bool(entry.get("has_valid_drums", False)),
        "has_valid_guitar": bool(entry.get("has_valid_guitar", False)),
        "drum_counts": entry.get("drum_counts", {}),
        "guitar_stats": entry.get("guitar_stats", {}),
        "source_drum_stems_merged": [p.name for p in audio_map["drum_stems"]],
        "source_full_mix_stems_merged": [p.name for p in audio_map["full_mix_stems"]],
        "source_excluded_stems": [p.name for p in audio_map["excluded_stems"]],
        "files": rel_files,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    rel_files["meta"] = "meta.json"

    total_bytes = sum(p.stat().st_size for p in out_dir.iterdir() if p.is_file())
    return {
        "id": sid,
        "stage_dir": out_dir,
        "total_bytes": total_bytes,
        "rel_files": rel_files,
        "meta": meta,
    }


def _select_dry_run_songs(songs: list[dict], songs_root: Path, count: int = 5) -> list[dict]:
    """Pick `count` diverse songs for --dry-run covering multi-stem drums, single drums, crowd exclusion, RB & RBN."""
    picked: list[dict] = []
    picked_ids: set[str] = set()

    def _try_add(predicate) -> None:
        if len(picked) >= count:
            return
        for s in songs:
            if s["id"] in picked_ids:
                continue
            if predicate(s):
                picked.append(s)
                picked_ids.add(s["id"])
                return

    # 1. Song with crowd.ogg to verify strict exclusion + multi-stem drums
    _try_add(
        lambda s: s.get("has_crowd_stem")
        and len(s.get("rel_drum_stems", [])) >= 2
        and (songs_root / s["rel_song_dir"]).is_dir()
    )
    # 2. Blind toms-rich song with multi-stem drums (3+ drum stems)
    _try_add(
        lambda s: s.get("split") == "blind_toms_rich"
        and len(s.get("rel_drum_stems", [])) >= 3
        and (songs_root / s["rel_song_dir"]).is_dir()
    )
    # 3. Single drums.ogg song (e.g. RB4 / Beatles)
    _try_add(
        lambda s: len(s.get("rel_drum_stems", [])) == 1
        and (songs_root / s["rel_song_dir"]).is_dir()
    )
    # 4. Filtered RBN Pro Drums song
    _try_add(
        lambda s: s.get("source") == "rbn"
        and s.get("has_valid_drums")
        and (songs_root / s["rel_song_dir"]).is_dir()
    )
    # 5. Fast dense blind song (>165 BPM)
    _try_add(
        lambda s: s.get("split") == "blind_fast_dense"
        and (songs_root / s["rel_song_dir"]).is_dir()
    )
    # Fill remaining slots if needed
    for s in songs:
        if len(picked) >= count:
            break
        if s["id"] not in picked_ids and (songs_root / s["rel_song_dir"]).is_dir():
            picked.append(s)
            picked_ids.add(s["id"])

    return picked


def verify_tar_shard(tar_path: Path) -> dict[str, Any]:
    """Verify a generated `.tar` shard has 100% relative paths, zero crowd/preview files, and valid audio."""
    issues: list[str] = []
    members_by_song: dict[str, list[str]] = {}
    audio_checks: list[dict[str, Any]] = []

    with tarfile.open(tar_path, "r") as tf:
        for m in tf.getmembers():
            name = m.name
            if name.startswith("/") or name.startswith("\\") or ".." in Path(name).parts or ":" in name:
                issues.append(f"Non-relative or unsafe tar path: {name}")
            parts = Path(name).parts
            if len(parts) < 2:
                issues.append(f"Unexpected top-level tar member: {name}")
                continue
            sid, fname = parts[0], parts[-1]
            members_by_song.setdefault(sid, []).append(fname)
            if EXCLUDED_STEM_RE.match(Path(fname).stem):
                issues.append(f"Excluded file leaked into tar: {name}")

        # Spot-check audio streams by extracting to temp dir
        with tempfile.TemporaryDirectory(prefix="v12_verify_tar_") as td:
            td_path = Path(td)
            for sid, fnames in members_by_song.items():
                if "meta.json" not in fnames:
                    issues.append(f"{sid}: missing meta.json")
                if not any(f in ("notes.mid", "notes.chart") for f in fnames):
                    issues.append(f"{sid}: missing notes.mid/notes.chart")
                if not any(f.startswith("full_mix.") for f in fnames):
                    issues.append(f"{sid}: missing full_mix audio")
                for audio_f in [f for f in fnames if f.startswith(("drums.", "full_mix."))]:
                    member = tf.getmember(f"{sid}/{audio_f}")
                    extracted = td_path / f"{sid}_{audio_f}"
                    fobj = tf.extractfile(member)
                    if fobj is not None:
                        extracted.write_bytes(fobj.read())
                        probe = _probe_audio(extracted)
                        if probe is None or probe["duration_sec"] <= 1.0:
                            issues.append(f"{sid}/{audio_f}: invalid or empty audio ({probe})")
                        else:
                            audio_checks.append({"member": f"{sid}/{audio_f}", **probe})

    return {
        "tar_path": str(tar_path),
        "tar_size_mb": round(tar_path.stat().st_size / (1024 * 1024), 2),
        "n_songs": len(members_by_song),
        "audio_checks": audio_checks,
        "issues": issues,
        "ok": len(issues) == 0,
    }


def pack_catalog_to_shards(
    catalog_path: Path,
    songs_root: Path,
    out_dir: Path,
    *,
    splits_path: Path | None = None,
    splits_filter: set[str] | None = None,
    audio_format: str = "ogg",
    ogg_quality: int = 6,
    drums_only: bool = False,
    include_guitar_stem: bool = True,
    max_shard_mb: float = 2048.0,
    max_songs_per_shard: int = 150,
    workers: int = 4,
    dry_run: bool = False,
    dry_run_count: int = 5,
    resume: bool = False,
) -> dict[str, Any]:
    """Pack raw catalog songs into cloud-ready `.tar` shards using CPU-only ffmpeg mixing."""
    t0 = time.perf_counter()
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    songs = list(catalog["songs"])

    # Attach split labels from splits_path if provided
    if splits_path and splits_path.is_file():
        sp_doc = json.loads(splits_path.read_text(encoding="utf-8"))
        id_to_split = {
            sid: sp_name
            for sp_name, sids in sp_doc.get("splits", {}).items()
            for sid in sids
        }
        for s in songs:
            if s["id"] in id_to_split:
                s["split"] = id_to_split[s["id"]]

    if splits_filter:
        songs = [s for s in songs if s.get("split") in splits_filter]
    if drums_only:
        songs = [s for s in songs if s.get("has_valid_drums")]
        include_guitar_stem = False

    if dry_run:
        songs = _select_dry_run_songs(songs, songs_root, count=dry_run_count)

    out_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = resolve_ffmpeg()
    max_shard_bytes = int(max_shard_mb * 1024 * 1024)

    n_songs_requested = len(songs)
    shard_prefix = "dry_run_shard" if dry_run else "v12_raw_shard"
    shard_idx = 0
    cur_tar: tarfile.TarFile | None = None
    cur_tar_path: Path | None = None
    cur_bytes = 0
    cur_songs: list[str] = []
    shards_meta: list[dict[str, Any]] = []
    failed: list[dict[str, str]] = []
    total_packed_songs = 0
    total_packed_bytes = 0

    if resume and not dry_run:
        req_id_set = {s["id"] for s in songs}
        already_packed_ids: set[str] = set()
        max_valid_idx = -1
        idx_re = re.compile(rf"^{re.escape(shard_prefix)}_(\d+)\.tar$")
        for tp in sorted(out_dir.glob(f"{shard_prefix}_*.tar")):
            m_idx = idx_re.match(tp.name)
            if not m_idx:
                continue
            valid = False
            sids_sorted: list[str] = []
            sz = tp.stat().st_size
            try:
                # Properly closed uncompressed tar files always end with >=1024 zero bytes.
                if sz >= 1024:
                    with open(tp, "rb") as raw_f:
                        raw_f.seek(-1024, os.SEEK_END)
                        eof_ok = raw_f.read(1024) == (b"\x00" * 1024)
                else:
                    eof_ok = False
                if eof_ok:
                    by_song: dict[str, set[str]] = {}
                    max_end = 0
                    with tarfile.open(tp, "r") as tf:
                        for mem in tf.getmembers():
                            end_pos = mem.offset_data + mem.size
                            if end_pos > max_end:
                                max_end = end_pos
                            parts = Path(mem.name).parts
                            if len(parts) >= 2:
                                by_song.setdefault(parts[0], set()).add(parts[-1])
                    if by_song and max_end <= sz:
                        all_complete = True
                        for sid, fnames in by_song.items():
                            if (
                                sid not in req_id_set
                                or sid in already_packed_ids
                                or "meta.json" not in fnames
                                or not ("notes.mid" in fnames or "notes.chart" in fnames)
                                or not any(f.startswith("full_mix.") for f in fnames)
                            ):
                                all_complete = False
                                break
                        if all_complete:
                            valid = True
                            sids_sorted = sorted(by_song.keys())
            except Exception as exc:
                log.warning("[resume] Discarding invalid shard %s: %s", tp.name, exc)

            if valid:
                shards_meta.append({
                    "shard_file": tp.name,
                    "n_songs": len(sids_sorted),
                    "size_bytes": sz,
                    "size_mb": round(sz / (1024 * 1024), 2),
                    "song_ids": sids_sorted,
                })
                already_packed_ids.update(sids_sorted)
                total_packed_songs += len(sids_sorted)
                total_packed_bytes += sz
                max_valid_idx = max(max_valid_idx, int(m_idx.group(1)))
            else:
                print(f"[resume] Removing incomplete/unclosed shard {tp.name} ({sz / (1024**2):.1f} MB)", flush=True)
                tp.unlink(missing_ok=True)

        shard_idx = max_valid_idx + 1
        songs = [s for s in songs if s["id"] not in already_packed_ids]
        print(
            f"[resume] Kept {len(shards_meta)} complete shards ({total_packed_songs}/{n_songs_requested} songs, "
            f"{total_packed_bytes / (1024**3):.2f} GB). Remaining to pack: {len(songs)} songs (next shard={shard_idx:04d}).",
            flush=True,
        )

    def _open_new_shard() -> None:
        nonlocal shard_idx, cur_tar, cur_tar_path, cur_bytes, cur_songs
        cur_tar_path = out_dir / f"{shard_prefix}_{shard_idx:04d}.tar"
        cur_tar = tarfile.open(cur_tar_path, "w")
        cur_bytes = 0
        cur_songs = []

    def _close_shard() -> None:
        nonlocal shard_idx, cur_tar, cur_tar_path, cur_bytes, cur_songs
        if cur_tar is not None and cur_tar_path is not None:
            cur_tar.close()
            sz = cur_tar_path.stat().st_size
            shards_meta.append({
                "shard_file": cur_tar_path.name,
                "n_songs": len(cur_songs),
                "size_bytes": sz,
                "size_mb": round(sz / (1024 * 1024), 2),
                "song_ids": list(cur_songs),
            })
            shard_idx += 1
            cur_tar = None
            cur_tar_path = None
            cur_bytes = 0
            cur_songs = []

    # Process in batches so temporary staging disk usage stays tiny!
    batch_size = max(workers * 2, 8)
    try:
        for b_start in range(0, len(songs), batch_size):
            batch = songs[b_start : b_start + batch_size]
            with tempfile.TemporaryDirectory(prefix="v12_pack_stage_") as td:
                stage_root = Path(td)
                results: list[dict[str, Any]] = []
                with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
                    fut_map = {
                        ex.submit(
                            prepare_song_staging,
                            entry,
                            songs_root,
                            stage_root,
                            audio_format=audio_format,
                            include_guitar_stem=include_guitar_stem,
                            ffmpeg_bin=ffmpeg_bin,
                            ogg_quality=ogg_quality,
                        ): entry
                        for entry in batch
                    }
                    for fut in as_completed(fut_map):
                        entry = fut_map[fut]
                        try:
                            results.append(fut.result())
                        except Exception as exc:
                            log.warning("Failed staging %s: %s", entry["id"], exc)
                            failed.append({"id": entry["id"], "error": str(exc)})

                # Deterministic ordering inside shards
                results.sort(key=lambda r: r["id"])
                for res in results:
                    if cur_tar is None:
                        _open_new_shard()
                    elif (cur_bytes + res["total_bytes"] > max_shard_bytes and cur_songs) or (
                        len(cur_songs) >= max_songs_per_shard
                    ):
                        _close_shard()
                        _open_new_shard()

                    assert cur_tar is not None
                    sid = res["id"]
                    sdir: Path = res["stage_dir"]
                    for fp in sorted(sdir.iterdir(), key=lambda p: p.name):
                        if fp.is_file():
                            # 100% relative archive path: <song_id>/<filename>
                            arcname = f"{sid}/{fp.name}"
                            cur_tar.add(fp, arcname=arcname, recursive=False)
                    cur_bytes += res["total_bytes"]
                    cur_songs.append(sid)
                    total_packed_songs += 1
                    total_packed_bytes += res["total_bytes"]

            if not dry_run and (b_start + len(batch)) % 50 < batch_size:
                elapsed = time.perf_counter() - t0
                print(
                    f"[pack] {total_packed_songs}/{n_songs_requested} songs packed "
                    f"({total_packed_bytes / (1024**3):.2f} GB, {elapsed:.1f}s)",
                    flush=True,
                )
    finally:
        _close_shard()

    verifications: list[dict[str, Any]] = []
    if dry_run:
        for sm in shards_meta:
            verifications.append(verify_tar_shard(out_dir / sm["shard_file"]))

    # Copy relative-path catalog & splits into out_dir for cloud portability
    if not dry_run:
        shutil.copy2(catalog_path, out_dir / "v12_catalog.json")
        if splits_path and splits_path.is_file():
            shutil.copy2(splits_path, out_dir / "v12_splits.json")

    avg_mb = (total_packed_bytes / (1024 * 1024)) / max(1, total_packed_songs)
    full_catalog_count = len(catalog["songs"])
    est_full_gb = (avg_mb * full_catalog_count) / 1024.0

    index_payload = {
        "created_at": time.time(),
        "dry_run": dry_run,
        "audio_format": audio_format,
        "include_guitar_stem": include_guitar_stem,
        "n_songs_requested": n_songs_requested,
        "n_songs_packed": total_packed_songs,
        "n_failed": len(failed),
        "failed": failed,
        "total_size_mb": round(total_packed_bytes / (1024 * 1024), 2),
        "avg_mb_per_song": round(avg_mb, 2),
        "estimated_full_catalog_songs": full_catalog_count,
        "estimated_full_catalog_gb": round(est_full_gb, 2),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "shards": shards_meta,
        "dry_run_verifications": verifications,
    }
    index_name = "dry_run_shards_index.json" if dry_run else "shards_index.json"
    (out_dir / index_name).write_text(json.dumps(index_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return index_payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pack raw Rock Band / RBN stems & charts into cloud-ready .tar shards (CPU only)."
    )
    parser.add_argument("--catalog", type=Path, default=DATA_DIR / "v12" / "v12_catalog.json")
    parser.add_argument("--splits", type=Path, default=DATA_DIR / "v12" / "v12_splits.json")
    parser.add_argument("--songs-root", type=Path, default=None, help="Root folder for relative catalog paths")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for .tar shards")
    parser.add_argument("--audio-format", choices=("ogg", "opus", "flac"), default="ogg")
    parser.add_argument("--ogg-quality", type=int, default=6, help="libvorbis -q:a quality (4=~128k compact, 6=~192k default)")
    parser.add_argument("--drums-only", action="store_true", help="Only pack songs with valid Pro Drums and omit guitar stems")
    parser.add_argument("--no-guitar-stem", action="store_true", help="Skip packing isolated guitar.<ext>")
    parser.add_argument("--max-shard-mb", type=float, default=2048.0, help="Max uncompressed size per .tar shard (MB)")
    parser.add_argument("--max-songs-per-shard", type=int, default=150)
    parser.add_argument("--workers", type=int, default=4, help="CPU worker threads for ffmpeg stem mixing")
    parser.add_argument("--splits-filter", nargs="+", default=None, help="Only pack specific splits (e.g. blind_standard)")
    parser.add_argument("--dry-run", action="store_true", help="Test packing 5 diverse songs and verify the shard")
    parser.add_argument("--dry-run-count", type=int, default=5, help="Number of songs to pack in --dry-run mode")
    parser.add_argument("--resume", action="store_true", help="Keep already-completed valid shards in --out-dir and pack only remaining songs")
    args = parser.parse_args()

    from dataset_rb_catalog import resolve_songs_root

    songs_root = resolve_songs_root(args.songs_root)
    out_dir = args.out_dir or (
        DATA_DIR / "v12" / ("cloud_shards_dry_run" if args.dry_run else "cloud_shards")
    )

    summary = pack_catalog_to_shards(
        catalog_path=args.catalog,
        songs_root=songs_root,
        out_dir=out_dir,
        splits_path=args.splits if args.splits.is_file() else None,
        splits_filter=set(args.splits_filter) if args.splits_filter else None,
        audio_format=args.audio_format,
        ogg_quality=args.ogg_quality,
        drums_only=args.drums_only,
        include_guitar_stem=(not args.no_guitar_stem) and (not args.drums_only),
        max_shard_mb=args.max_shard_mb,
        max_songs_per_shard=args.max_songs_per_shard,
        workers=args.workers,
        dry_run=args.dry_run,
        dry_run_count=args.dry_run_count,
        resume=args.resume,
    )

    mode = "DRY-RUN" if args.dry_run else "FULL PACK"
    print(f"\n=== V12 Cloud Packer ({mode}) ===", flush=True)
    print(
        f"  Packed: {summary['n_songs_packed']}/{summary['n_songs_requested']} songs "
        f"(failed={summary['n_failed']}) in {summary['elapsed_sec']}s",
        flush=True,
    )
    print(
        f"  Size: {summary['total_size_mb']} MB ({summary['avg_mb_per_song']} MB/song) | "
        f"Est. full catalog ({summary['estimated_full_catalog_songs']} songs): ~{summary['estimated_full_catalog_gb']} GB",
        flush=True,
    )
    for sh in summary["shards"]:
        print(f"  Shard: {out_dir / sh['shard_file']} ({sh['n_songs']} songs, {sh['size_mb']} MB)", flush=True)
    if args.dry_run:
        for v in summary["dry_run_verifications"]:
            status = "PASS" if v["ok"] else f"FAIL ({len(v['issues'])} issues)"
            print(f"  Verify {Path(v['tar_path']).name}: {status} ({len(v['audio_checks'])} audio streams probed)", flush=True)
            for iss in v["issues"]:
                print(f"    [ISSUE] {iss}", flush=True)


if __name__ == "__main__":
    main()
