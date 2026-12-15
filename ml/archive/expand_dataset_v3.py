"""Expand manifest_v2 with ALL unused Guitar Hero / Band Hero / CHARTS 2 / Redonditos / Sueltas songs (leak-free)."""
import argparse
import collections
import json
from pathlib import Path
import random
import re
import unicodedata

from config import DATA_DIR, DRUM_CLASSES
from dataset_index import make_song_id, normalize_artist
from guitar_config import MANIFEST_V2_PATH, MANIFEST_V3_PATH
from guitar_midi_parser import parse_chart_guitar, parse_rock_band_guitar
from midi_parser import parse_gh5_drums, parse_song_ini

DATASET_ROOT = Path(r"E:\Canciones Guitar Hero")

EXTRA_PACKS_V3: list[tuple[str, Path, bool]] = [
    # (pack_tag, folder_path, is_gh5_drums_pack)
    ("BandHero", DATASET_ROOT / "Band Hero", True),
    ("GH5", DATASET_ROOT / "Guitar Hero 5", True),
    ("GH5DLC", DATASET_ROOT / "Guitar Hero 5 DLC", True),
    ("GH5Hidden", DATASET_ROOT / "Guitar Hero 5 Hidden Songs", True),
    ("GHWT", DATASET_ROOT / "Guitar Hero World Tour", True),
    ("GH80s", DATASET_ROOT / "Guitar Hero Encore Rocks the 80s", False),
    ("GHOnTourDecades", DATASET_ROOT / "Guitar Hero On Tour - Decades", False),
    ("GHOnTourModern", DATASET_ROOT / "Guitar Hero On Tour - Modern Hits", False),
    ("GH1", DATASET_ROOT / "Guitar Hero", False),
    ("GH2", DATASET_ROOT / "Guitar Hero II", False),
    ("GH3Drums", DATASET_ROOT / "Guitar Hero III Drums - Copy", False),
    ("CHARTS2", DATASET_ROOT / "CHARTS 2", False),
    ("Redonditos", DATASET_ROOT / "Redonditos Temas", False),
    ("Sueltas", DATASET_ROOT / "canciones sueltas", False),
]

DRUM_AUDIO_RE = re.compile(r"^drums(?:_[1-4])?\.(ogg|opus)$", re.IGNORECASE)
ACCOMP_AUDIO_RE = re.compile(r"^(guitar|rhythm|bass|vocals|keys|song)\.(ogg|opus|mp3|wav)$", re.IGNORECASE)
GUITAR_STEM_RE = re.compile(r"^guitar\.(ogg|opus|mp3|wav)$", re.IGNORECASE)
SONG_MIX_RE = re.compile(r"^song\.(ogg|opus|mp3|wav)$", re.IGNORECASE)


def _song_dedup_key(artist: str, name: str) -> str:
    a = normalize_artist(artist)
    s = unicodedata.normalize("NFD", name or "")
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn").lower()
    s = re.sub(r"\(.*?\)|\[.*?\]", "", s)
    s = re.sub(r"[^a-z0-9]", "", s)
    return f"{a}|{s or 'unknown'}"


def _is_excluded_user_test_song(artist: str, name: str, song_dir: Path) -> bool:
    blob = f"{artist} {name} {song_dir}".lower()
    return ("jaze" in blob) or ("consecuencias" in blob)


def _iter_chart_dirs(root: Path) -> list[tuple[Path, str]]:
    """Find leaf song folders preferring notes.mid over notes.chart."""
    by_dir: dict[Path, str] = {}
    for mid in sorted(root.rglob("notes.mid")):
        if mid.is_file():
            by_dir[mid.parent] = "mid"
    for ch in sorted(root.rglob("notes.chart")):
        if ch.is_file() and ch.parent not in by_dir:
            by_dir[ch.parent] = "chart"
    return sorted(by_dir.items(), key=lambda x: str(x[0]))


def build_manifest_v3(
    base_manifest_path: Path = MANIFEST_V2_PATH,
    out_path: Path = MANIFEST_V3_PATH,
    seed: int = 42,
) -> dict:
    base = json.loads(base_manifest_path.read_text(encoding="utf-8"))
    songs: list[dict] = []

    seen_keys: set[str] = set()
    seen_ids: set[str] = set()
    seen_dirs: set[str] = set()
    artist_split_map: dict[str, str] = {}

    for raw_s in base["songs"]:
        s = dict(raw_s)
        s.setdefault("chart_path", s["midi_path"])
        s.setdefault("chart_format", "mid")
        if s.get("has_valid_drums"):
            s.setdefault("drum_format", "rb_pro")
        else:
            s.setdefault("drum_format", None)
        s["has_guitar_stem"] = bool(s.get("has_valid_guitar"))
        s["needs_demucs_guitar"] = False
        songs.append(s)

        seen_keys.add(_song_dedup_key(s["artist"], s["name"]))
        seen_ids.add(s["id"])
        seen_dirs.add(str(Path(s["song_dir"]).resolve()).lower())
        artist_split_map.setdefault(normalize_artist(s["artist"]), s["split"])

    added_by_pack = collections.Counter()
    skipped = collections.Counter()
    new_entries: list[dict] = []

    for pack, root, is_gh5_drums in EXTRA_PACKS_V3:
        if not root.is_dir():
            print(f"[WARN] Missing folder: {root}")
            continue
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
            drum_stems = sorted([f for f in files if DRUM_AUDIO_RE.match(f.name)], key=lambda p: p.name.lower())
            accomp_stems = sorted([f for f in files if ACCOMP_AUDIO_RE.match(f.name)], key=lambda p: p.name.lower())

            gtr_stem_files = [p for p in accomp_stems if GUITAR_STEM_RE.match(p.name)]
            mix_files = [p for p in accomp_stems if SONG_MIX_RE.match(p.name)]
            if not gtr_stem_files and not mix_files:
                skipped["no_audio"] += 1
                continue

            chart_path = song_dir / ("notes.mid" if fmt == "mid" else "notes.chart")
            try:
                parsed_g = (
                    parse_rock_band_guitar(chart_path, delay_sec=meta["delay_sec"])
                    if fmt == "mid"
                    else parse_chart_guitar(chart_path, delay_sec=meta["delay_sec"])
                )
            except Exception:
                skipped["chart_parse_err"] += 1
                continue

            valid_guitar = bool(parsed_g["has_guitar_track"] and len(parsed_g["events"]) >= 20)
            valid_drums = False
            parsed_d = None
            if is_gh5_drums and fmt == "mid" and drum_stems:
                try:
                    parsed_d = parse_gh5_drums(chart_path, delay_sec=meta["delay_sec"])
                    valid_drums = bool(parsed_d["has_drums_track"] and len(parsed_d["events"]) >= 30)
                except Exception:
                    valid_drums = False

            if not valid_guitar and not valid_drums:
                skipped["no_valid_tracks"] += 1
                continue

            sid = make_song_id(pack, song_dir.name, song_dir)
            if sid in seen_ids:
                skipped["duplicate_id"] += 1
                continue

            seen_dirs.add(res_dir)
            seen_keys.add(d_key)
            seen_ids.add(sid)
            added_by_pack[pack] += 1

            has_guitar_stem = bool(valid_guitar and gtr_stem_files)
            needs_demucs_guitar = bool(valid_guitar and not has_guitar_stem and mix_files)
            dur_midi = max(
                float(parsed_g.get("duration_midi", 0.0)),
                float(parsed_d.get("duration_midi", 0.0)) if parsed_d else 0.0,
            )

            entry = {
                "id": sid,
                "pack": pack,
                "folder": song_dir.name,
                "song_dir": str(song_dir),
                "midi_path": str(chart_path),
                "chart_path": str(chart_path),
                "chart_format": fmt,
                "artist": meta["artist"],
                "name": meta["name"],
                "delay_sec": meta["delay_sec"],
                "pro_drums": False,
                "song_length_ms": meta["song_length_ms"],
                "duration_midi": round(dur_midi, 3),
                "drum_stems": [str(p) for p in drum_stems],
                "accomp_stems": [str(p) for p in accomp_stems],
                "full_mix_audio": str(mix_files[0]) if mix_files else None,
                "num_events": len(parsed_d["events"]) if (valid_drums and parsed_d) else 0,
                "counts": parsed_d["counts"] if (valid_drums and parsed_d) else {c: 0 for c in DRUM_CLASSES},
                "has_valid_drums": valid_drums,
                "drum_format": "gh5" if valid_drums else None,
                "has_valid_guitar": valid_guitar,
                "has_guitar_stem": has_guitar_stem,
                "needs_demucs_guitar": needs_demucs_guitar,
            }
            new_entries.append(entry)

    # Artist-grouped leak-free split: test stays 100% frozen on original 76 RB1-4 songs
    rng = random.Random(seed)
    unmapped_artists = sorted(
        {normalize_artist(e["artist"]) for e in new_entries if normalize_artist(e["artist"]) not in artist_split_map}
    )
    rng.shuffle(unmapped_artists)
    val_cutoff = max(1, int(round(len(unmapped_artists) * 0.10)))
    val_artists = set(unmapped_artists[:val_cutoff])

    for e in new_entries:
        a_norm = normalize_artist(e["artist"])
        if a_norm in artist_split_map:
            orig_sp = artist_split_map[a_norm]
            e["split"] = "val" if orig_sp == "test" else orig_sp
        else:
            e["split"] = "val" if a_norm in val_artists else "train"

    songs.extend(new_entries)

    split_counts = collections.Counter(s["split"] for s in songs)
    new_gtr_stem = sum(1 for e in new_entries if e["has_guitar_stem"])
    new_gtr_mix = sum(1 for e in new_entries if e["needs_demucs_guitar"])
    new_drm_gh5 = sum(1 for e in new_entries if e["has_valid_drums"])

    manifest_v3 = {
        "summary": {
            "total_valid": len(songs),
            "base_songs": len(base["songs"]),
            "new_songs": len(new_entries),
            "new_guitar_stem": new_gtr_stem,
            "new_guitar_fullmix": new_gtr_mix,
            "new_drums_gh5": new_drm_gh5,
            "added_by_pack": dict(added_by_pack),
            "skipped": dict(skipped),
            "splits": dict(split_counts),
        },
        "songs": songs,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest_v3, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest_v3


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leak-free manifest_v3.json across all unused packs")
    parser.add_argument("--base", type=Path, default=MANIFEST_V2_PATH)
    parser.add_argument("--out", type=Path, default=MANIFEST_V3_PATH)
    args = parser.parse_args()

    m = build_manifest_v3(args.base, args.out)
    s = m["summary"]
    print(f"Saved {args.out}")
    print(
        f"Total songs: {s['total_valid']} (base_v2={s['base_songs']}, added_new={s['new_songs']} | "
        f"gtr_stem={s['new_guitar_stem']}, gtr_fullmix={s['new_guitar_fullmix']}, gh5_drums={s['new_drums_gh5']})"
    )
    print(f"Added by pack: {s['added_by_pack']}")
    print(f"Skipped: {s['skipped']}")
    print(f"Splits (original 76 RB test strictly frozen): {s['splits']}")


if __name__ == "__main__":
    main()
