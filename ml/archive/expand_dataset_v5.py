"""Build style-tagged manifest_v5.json by ingesting RB3 DLC, RB Blitz, GH3, and Quality-Gated CSC Monthly packs."""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import random
import re
import time

import librosa
import numpy as np

from config import DATA_DIR, DRUM_CLASSES
from dataset_index import make_song_id, normalize_artist
from eval_uvr import load_stereo_mix
from expand_dataset_v3 import (
    ACCOMP_AUDIO_RE,
    GUITAR_STEM_RE,
    SONG_MIX_RE,
    _is_excluded_user_test_song,
    _iter_chart_dirs,
    _song_dedup_key,
)
from expand_dataset_v4 import GATE_HOP, GATE_SR, _onset_sync_ratio
from guitar_config import MANIFEST_V4_PATH, MANIFEST_V5_PATH
from guitar_midi_parser import parse_chart_guitar, parse_rock_band_guitar
from midi_parser import parse_chart_drums, parse_rock_band_drums, parse_song_ini
from train import DEFAULT_STATUS_PATH, write_status

DATASET_ROOT = Path(r"E:\Canciones Guitar Hero")
DRUM_ANY_AUDIO_RE = re.compile(r"^drums(?:_[1-4])?\.(ogg|opus|mp3|wav)$", re.IGNORECASE)
ANY_AUDIO_RE = re.compile(r"\.(ogg|opus|mp3|wav)$", re.IGNORECASE)
IGNORED_AUDIO_RE = re.compile(r"^(preview|crowd)\.", re.IGNORECASE)

RB_STYLE_PACKS = {"RB1", "RB1_DLC", "RB2", "RB2_DLC", "RB3", "RB3_DLC", "RB4", "RBBlitz", "GDRB", "LRB", "TBRB"}
GH_STYLE_PACKS = {"GH1", "GH2", "GH3", "GH3Drums", "GH80s", "GHWT", "GH5", "GH5DLC", "GH5Hidden", "BandHero", "GHOnTourDecades", "GHOnTourModern"}


def infer_song_style(pack: str) -> str:
    if pack in RB_STYLE_PACKS:
        return "rb"
    if pack in GH_STYLE_PACKS:
        return "gh"
    if pack.startswith("CSC_") or pack == "CHARTS2":
        return "csc"
    return "comm"


def _pack_tag_for_csc(folder_name: str) -> str:
    clean = re.sub(r"^CSC Monthly Pack\s*-\s*", "", folder_name, flags=re.I)
    clean = re.sub(r"[^A-Za-z0-9]+", "_", clean).strip("_")
    return f"CSC_{clean}"


def _evaluate_csc_dir(pack_tag: str, song_dir: Path, fmt: str) -> dict:
    meta = parse_song_ini(song_dir)
    artist = (meta["artist"] or "Unknown").strip()
    name = (meta["name"] or song_dir.name).strip()
    if _is_excluded_user_test_song(artist, name, song_dir):
        return {"status": "excluded_user_test", "pack": pack_tag}

    d_key = _song_dedup_key(artist, name)
    chart_path = song_dir / ("notes.mid" if fmt == "mid" else "notes.chart")
    files = [f for f in song_dir.iterdir() if f.is_file() and ANY_AUDIO_RE.search(f.name) and not IGNORED_AUDIO_RE.match(f.name)]
    if not files:
        return {"status": "no_audio", "pack": pack_tag}

    drum_stems = sorted([f for f in files if DRUM_ANY_AUDIO_RE.match(f.name)], key=lambda p: p.name.lower())
    accomp_stems = sorted([f for f in files if ACCOMP_AUDIO_RE.match(f.name)], key=lambda p: p.name.lower())
    gtr_files = [f for f in files if GUITAR_STEM_RE.match(f.name)]
    song_files = [f for f in files if SONG_MIX_RE.match(f.name)]
    mix_paths = song_files if song_files else (gtr_files or drum_stems or files[:1])

    delay_sec = float(meta["delay_sec"])
    try:
        parsed_g = parse_rock_band_guitar(chart_path, delay_sec=delay_sec) if fmt == "mid" else parse_chart_guitar(chart_path, delay_sec=delay_sec)
    except Exception:
        parsed_g = {"events": [], "has_guitar_track": False, "duration_midi": 0.0}

    try:
        parsed_d = parse_rock_band_drums(chart_path, delay_sec=delay_sec) if fmt == "mid" else parse_chart_drums(chart_path, delay_sec=delay_sec)
    except Exception:
        parsed_d = {"events": [], "counts": {c: 0 for c in DRUM_CLASSES}, "has_drums_track": False, "duration_midi": 0.0}

    g_evs = parsed_g.get("events", [])
    d_evs = parsed_d.get("events", [])
    if len(g_evs) < 40 and len(d_evs) < 80:
        return {"status": "no_valid_tracks", "pack": pack_tag}

    try:
        probe_st = load_stereo_mix(mix_paths if not song_files or drum_stems else files, target_sr=GATE_SR)
    except Exception:
        return {"status": "bad_audio", "pack": pack_tag}

    dur = probe_st.shape[1] / float(GATE_SR)
    if dur < 45.0 or dur > 600.0:
        return {"status": "bad_duration", "pack": pack_tag}

    env = librosa.onset.onset_strength(y=probe_st.mean(axis=0).astype(np.float32), sr=GATE_SR, hop_length=GATE_HOP).astype(np.float32)

    valid_guitar = False
    g_reason = "no_track"
    if parsed_g.get("has_guitar_track") and len(g_evs) >= 40:
        nps = len(g_evs) / max(1.0, dur)
        if not (0.35 <= nps <= 9.5):
            g_reason = "bad_nps"
        else:
            g_env = env
            if gtr_files:
                try:
                    gst = load_stereo_mix(gtr_files[:1], target_sr=GATE_SR)
                    g_env = librosa.onset.onset_strength(y=gst.mean(axis=0).astype(np.float32), sr=GATE_SR, hop_length=GATE_HOP).astype(np.float32)
                except Exception:
                    pass
            sync_g = _onset_sync_ratio(g_env, [e["t"] for e in g_evs])
            if sync_g >= 1.32:
                valid_guitar = True
                g_reason = "ok"
            else:
                g_reason = f"desync({sync_g:.2f})"

    valid_drums = False
    d_reason = "no_track"
    d_counts = parsed_d.get("counts", {c: 0 for c in DRUM_CLASSES})
    if parsed_d.get("has_drums_track") and len(d_evs) >= 80:
        total_d = len(d_evs)
        hps = total_d / max(1.0, dur)
        cymbals = d_counts.get("hihat", 0) + d_counts.get("ride", 0) + d_counts.get("crash", 0)
        toms = d_counts.get("tom1", 0) + d_counts.get("tom2", 0) + d_counts.get("floor_tom", 0)
        cym_ratio = cymbals / max(1, total_d)
        has_five = bool(parsed_d.get("has_five_lane"))
        has_markers = bool(parsed_d.get("has_tom_markers") or parsed_d.get("has_pro_markers") or (toms >= 5 and cym_ratio >= 0.15))

        if has_five:
            d_reason = "five_lane"
        elif d_counts.get("kick", 0) < 15 or d_counts.get("snare", 0) < 15:
            d_reason = "low_kick_snare"
        elif cym_ratio < 0.12:
            d_reason = "low_cymbals"
        elif not has_markers:
            d_reason = "no_pro_markers"
        elif not (0.5 <= hps <= 16.0):
            d_reason = "bad_hps"
        else:
            d_env = env
            if drum_stems:
                try:
                    dst = load_stereo_mix(drum_stems, target_sr=GATE_SR)
                    d_env = librosa.onset.onset_strength(y=dst.mean(axis=0).astype(np.float32), sr=GATE_SR, hop_length=GATE_HOP).astype(np.float32)
                except Exception:
                    pass
            sync_d = _onset_sync_ratio(d_env, [t for t, _ in d_evs])
            if sync_d >= 1.32:
                valid_drums = True
                d_reason = "ok"
            else:
                d_reason = f"desync({sync_d:.2f})"

    if not valid_guitar and not valid_drums:
        return {"status": "rejected_gate", "pack": pack_tag, "g_reason": g_reason, "d_reason": d_reason}

    sid = make_song_id(pack_tag, song_dir.name, song_dir)
    full_mix_path = str(song_files[0]) if song_files else str(files[0])
    return {
        "status": "ok",
        "pack": pack_tag,
        "dedup_key": d_key,
        "dir_key": str(song_dir.resolve()).lower(),
        "entry": {
            "id": sid,
            "pack": pack_tag,
            "style": "csc",
            "folder": song_dir.name,
            "song_dir": str(song_dir),
            "midi_path": str(chart_path),
            "chart_path": str(chart_path),
            "chart_format": fmt,
            "artist": artist,
            "name": name,
            "delay_sec": delay_sec,
            "pro_drums": valid_drums,
            "song_length_ms": meta["song_length_ms"] or round(dur * 1000.0, 1),
            "duration_midi": round(max(float(parsed_g.get("duration_midi", 0.0)), float(parsed_d.get("duration_midi", 0.0))), 3),
            "drum_stems": [str(p) for p in drum_stems],
            "accomp_stems": [str(p) for p in accomp_stems],
            "full_mix_audio": full_mix_path,
            "has_multitrack_drums": bool(drum_stems),
            "has_multitrack_guitar": bool(gtr_files),
            "num_events": len(d_evs) if valid_drums else 0,
            "counts": d_counts if valid_drums else {c: 0 for c in DRUM_CLASSES},
            "has_valid_drums": valid_drums,
            "drum_format": "csc_pro" if valid_drums else None,
            "has_valid_guitar": valid_guitar,
            "has_guitar_stem": bool(valid_guitar and gtr_files),
            "needs_demucs_guitar": bool(valid_guitar and not gtr_files),
        },
        "g_reason": g_reason,
        "d_reason": d_reason,
    }


def _ingest_official_folder(
    pack_tag: str,
    root: Path,
    allow_pro_drums: bool,
    seen_keys: set[str],
    seen_ids: set[str],
    seen_dirs: set[str],
) -> tuple[list[dict], collections.Counter]:
    out: list[dict] = []
    skipped = collections.Counter()
    if not root.is_dir():
        print(f"[WARN] Missing folder: {root}", flush=True)
        return out, skipped

    style = infer_song_style(pack_tag)
    for song_dir, fmt in _iter_chart_dirs(root):
        res_dir = str(song_dir.resolve()).lower()
        if res_dir in seen_dirs:
            skipped["duplicate_dir"] += 1
            continue
        meta = parse_song_ini(song_dir)
        if _is_excluded_user_test_song(meta["artist"], meta["name"], song_dir):
            skipped["excluded_user_test"] += 1
            continue
        d_key = _song_dedup_key(meta["artist"], meta["name"])
        if d_key in seen_keys:
            skipped["duplicate_song"] += 1
            continue

        files = [f for f in song_dir.iterdir() if f.is_file()]
        drum_stems = sorted([f for f in files if DRUM_ANY_AUDIO_RE.match(f.name)], key=lambda p: p.name.lower())
        accomp_stems = sorted([f for f in files if ACCOMP_AUDIO_RE.match(f.name)], key=lambda p: p.name.lower())
        gtr_files = [p for p in accomp_stems if GUITAR_STEM_RE.match(p.name)]
        mix_files = [p for p in accomp_stems if SONG_MIX_RE.match(p.name)]
        if not gtr_files and not drum_stems and not mix_files:
            skipped["no_audio"] += 1
            continue

        chart_path = song_dir / ("notes.mid" if fmt == "mid" else "notes.chart")
        try:
            parsed_g = parse_rock_band_guitar(chart_path, delay_sec=meta["delay_sec"]) if fmt == "mid" else parse_chart_guitar(chart_path, delay_sec=meta["delay_sec"])
        except Exception:
            parsed_g = {"events": [], "has_guitar_track": False, "duration_midi": 0.0}

        parsed_d = None
        valid_drums = False
        if allow_pro_drums and fmt == "mid" and drum_stems:
            try:
                parsed_d = parse_rock_band_drums(chart_path, delay_sec=meta["delay_sec"])
                valid_drums = bool(parsed_d["has_drums_track"] and len(parsed_d["events"]) >= 30 and not parsed_d.get("has_five_lane"))
            except Exception:
                valid_drums = False

        valid_guitar = bool(parsed_g.get("has_guitar_track") and len(parsed_g.get("events", [])) >= 20 and (gtr_files or mix_files))
        if not valid_guitar and not valid_drums:
            skipped["no_valid_tracks"] += 1
            continue

        sid = make_song_id(pack_tag, song_dir.name, song_dir)
        if sid in seen_ids:
            skipped["duplicate_id"] += 1
            continue

        seen_dirs.add(res_dir)
        seen_keys.add(d_key)
        seen_ids.add(sid)

        has_guitar_stem = bool(valid_guitar and gtr_files)
        out.append({
            "id": sid,
            "pack": pack_tag,
            "style": style,
            "folder": song_dir.name,
            "song_dir": str(song_dir),
            "midi_path": str(chart_path),
            "chart_path": str(chart_path),
            "chart_format": fmt,
            "artist": meta["artist"],
            "name": meta["name"],
            "delay_sec": meta["delay_sec"],
            "pro_drums": valid_drums,
            "song_length_ms": meta["song_length_ms"],
            "duration_midi": round(max(float(parsed_g.get("duration_midi", 0.0)), float(parsed_d.get("duration_midi", 0.0)) if parsed_d else 0.0), 3),
            "drum_stems": [str(p) for p in drum_stems],
            "accomp_stems": [str(p) for p in accomp_stems],
            "full_mix_audio": str(mix_files[0]) if mix_files else None,
            "num_events": len(parsed_d["events"]) if (valid_drums and parsed_d) else 0,
            "counts": parsed_d["counts"] if (valid_drums and parsed_d) else {c: 0 for c in DRUM_CLASSES},
            "has_valid_drums": valid_drums,
            "drum_format": "rb_pro" if valid_drums else None,
            "has_valid_guitar": valid_guitar,
            "has_guitar_stem": has_guitar_stem,
            "needs_demucs_guitar": bool(valid_guitar and not has_guitar_stem and mix_files),
        })
    return out, skipped


def build_manifest_v5(
    base_manifest_path: Path = MANIFEST_V4_PATH,
    out_path: Path = MANIFEST_V5_PATH,
    workers: int = 6,
    seed: int = 42,
    status_file: Path = DEFAULT_STATUS_PATH,
) -> dict:
    base = json.loads(base_manifest_path.read_text(encoding="utf-8"))
    songs: list[dict] = []
    seen_keys: set[str] = set()
    seen_ids: set[str] = set()
    seen_dirs: set[str] = set()
    artist_split_map: dict[str, str] = {}

    for raw_s in base["songs"]:
        s = dict(raw_s)
        s["style"] = infer_song_style(s["pack"])
        songs.append(s)
        seen_keys.add(_song_dedup_key(s["artist"], s["name"]))
        seen_ids.add(s["id"])
        seen_dirs.add(str(Path(s["song_dir"]).resolve()).lower())
        artist_split_map.setdefault(normalize_artist(s["artist"]), s["split"])

    new_entries: list[dict] = []
    added_by_pack = collections.Counter()
    skipped_official = collections.Counter()

    # 1. Official libraries (RB3_DLC, RBBlitz -> Pro Drums + Guitar; GH3 -> Guitar only)
    for pack_tag, folder, allow_pro in [
        ("RB3_DLC", DATASET_ROOT / "Rock Band 3 DLC", True),
        ("RBBlitz", DATASET_ROOT / "Rock Band Blitz", True),
        ("GH3", DATASET_ROOT / "Guitar Hero III - Legends of Rock", False),
    ]:
        ents, sk = _ingest_official_folder(pack_tag, folder, allow_pro, seen_keys, seen_ids, seen_dirs)
        new_entries.extend(ents)
        added_by_pack[pack_tag] += len(ents)
        skipped_official.update(sk)
        print(f"[Official {pack_tag}] added={len(ents)} | skipped={dict(sk)}", flush=True)

    # 2. Extracted CSC Monthly packs (strict Quality Gate in parallel)
    csc_jobs: list[tuple[str, Path, str]] = []
    for folder in sorted(DATASET_ROOT.glob("CSC Monthly Pack - *")):
        if not folder.is_dir():
            continue
        pack_tag = _pack_tag_for_csc(folder.name)
        for song_dir, fmt in _iter_chart_dirs(folder):
            if str(song_dir.resolve()).lower() not in seen_dirs:
                csc_jobs.append((pack_tag, song_dir, fmt))

    print(f"[CSC Quality Gate] Scanning {len(csc_jobs)} songs across CSC Monthly folders...", flush=True)
    csc_stats = collections.Counter()
    g_rejects = collections.Counter()
    d_rejects = collections.Counter()
    t0 = time.perf_counter()
    last_st = 0.0

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = {pool.submit(_evaluate_csc_dir, pt, sd, fmt): (pt, sd) for pt, sd, fmt in csc_jobs}
        for idx, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            st = res["status"]
            csc_stats[st] += 1
            if st == "ok":
                ent = res["entry"]
                dk = res["dedup_key"]
                if dk in seen_keys or ent["id"] in seen_ids or res["dir_key"] in seen_dirs:
                    csc_stats["duplicate_song"] += 1
                else:
                    seen_keys.add(dk)
                    seen_ids.add(ent["id"])
                    seen_dirs.add(res["dir_key"])
                    new_entries.append(ent)
                    added_by_pack[ent["pack"]] += 1
            elif st == "rejected_gate":
                if res.get("g_reason"):
                    g_rejects[res["g_reason"]] += 1
                if res.get("d_reason"):
                    d_rejects[res["d_reason"]] += 1

            now = time.perf_counter()
            if now - last_st >= 2.0 or idx == len(csc_jobs):
                last_st = now
                pct = 100.0 * idx / max(1, len(csc_jobs))
                write_status(status_file, {
                    "mode": "quality_gate_v5",
                    "run_name": "quality_gate_v5",
                    "device": "CPU (Audio-Chart Gate)",
                    "phase": "quality_gate_v5",
                    "phase_badge": f"CSC Quality Gate ({idx}/{len(csc_jobs)})",
                    "overall_pct": pct,
                    "overall_label": f"Auditando CSC Monthly ({idx}/{len(csc_jobs)})",
                    "phase_pct": pct,
                    "phase_label": f"CSC aprobadas={csc_stats['ok']} | rechazadas={csc_stats['rejected_gate']}",
                    "elapsed_sec": now - t0,
                    "history": [],
                })

    # Leak-free artist-grouped train/val split (test stays frozen on 76 RB1-4 songs)
    rng = random.Random(seed)
    unmapped = sorted({normalize_artist(e["artist"]) for e in new_entries if normalize_artist(e["artist"]) not in artist_split_map})
    rng.shuffle(unmapped)
    val_n = max(1, int(round(0.11 * len(unmapped)))) if unmapped else 0
    val_artists = set(unmapped[:val_n])

    for e in new_entries:
        an = normalize_artist(e["artist"])
        if an in artist_split_map:
            orig_sp = artist_split_map[an]
            e["split"] = "val" if orig_sp == "test" else orig_sp
        else:
            e["split"] = "val" if an in val_artists else "train"

    songs.extend(new_entries)
    style_counts = collections.Counter(s["style"] for s in songs)
    split_counts = collections.Counter(s["split"] for s in songs)
    summary = {
        "total_valid": len(songs),
        "base_v4": len(base["songs"]),
        "new_v5_added": len(new_entries),
        "new_v5_pro_drums": sum(1 for e in new_entries if e["has_valid_drums"]),
        "new_v5_guitar": sum(1 for e in new_entries if e["has_valid_guitar"]),
        "total_pro_drums_8class": sum(1 for s in songs if s.get("drum_format") in ("rb_pro", "community_pro", "csc_pro")),
        "total_guitar": sum(1 for s in songs if s.get("has_valid_guitar")),
        "added_by_pack": dict(added_by_pack),
        "official_skipped": dict(skipped_official),
        "csc_gate_stats": dict(csc_stats),
        "csc_guitar_rejects": dict(g_rejects),
        "csc_drums_rejects": dict(d_rejects),
        "styles": dict(style_counts),
        "splits": dict(split_counts),
    }
    manifest_v5 = {"summary": summary, "songs": songs}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest_v5, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest_v5


def main() -> None:
    parser = argparse.ArgumentParser(description="Build manifest_v5.json with RB3 DLC, RB Blitz, GH3, and CSC Monthly packs")
    parser.add_argument("--base", type=Path, default=MANIFEST_V4_PATH)
    parser.add_argument("--out", type=Path, default=MANIFEST_V5_PATH)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--status-file", type=Path, default=DEFAULT_STATUS_PATH)
    args = parser.parse_args()

    m5 = build_manifest_v5(args.base, args.out, workers=args.workers, status_file=args.status_file)
    s = m5["summary"]
    print(f"\nSaved {args.out}")
    print(f"Total songs: {s['total_valid']} (base_v4={s['base_v4']}, new_v5={s['new_v5_added']})")
    print(f"Total 8-class Pro Drums: {s['total_pro_drums_8class']} | Total Guitar: {s['total_guitar']}")
    print(f"Added by pack: {s['added_by_pack']}")
    print(f"CSC Gate: {s['csc_gate_stats']}")
    print(f"Styles: {s['styles']} | Splits: {s['splits']}")


if __name__ == "__main__":
    main()
