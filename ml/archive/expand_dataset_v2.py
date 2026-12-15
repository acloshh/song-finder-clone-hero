"""Expand RB1-4 manifest with Green Day RB, LEGO RB, and The Beatles RB without leaking existing splits."""
import argparse
import collections
import json
from pathlib import Path
import random
import re
import unicodedata

from config import DATA_DIR, DRUM_CLASSES, MANIFEST_PATH
from dataset_index import ACCOMP_STEM_RE, DRUM_STEM_RE, make_song_id, normalize_artist
from guitar_midi_parser import parse_rock_band_guitar
from midi_parser import parse_rock_band_drums, parse_song_ini

EXTRA_HARMONIX_ROOTS = [
    ("GDRB", Path(r"E:\Canciones Guitar Hero\Green Day Rock Band")),
    ("LRB", Path(r"E:\Canciones Guitar Hero\LEGO Rock Band")),
    ("TBRB", Path(r"E:\Canciones Guitar Hero\The Beatles Rock Band")),
]
MANIFEST_V2_PATH = DATA_DIR / "manifest_v2.json"


def _song_dedup_key(artist: str, name: str) -> str:
    a = normalize_artist(artist)
    s = unicodedata.normalize("NFD", name or "")
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn").lower()
    s = re.sub(r"\(.*?\)|\[.*?\]", "", s)
    s = re.sub(r"[^a-z0-9]", "", s)
    return f"{a}|{s or 'unknown'}"


def _iter_song_dirs(root: Path) -> list[Path]:
    """Find leaf song folders containing notes.mid cleanly across flat or 2-level structures."""
    found: set[Path] = set()
    for mid in sorted(root.rglob("notes.mid")):
        if mid.is_file():
            found.add(mid.parent)
    return sorted(found)


def build_manifest_v2(
    base_manifest_path: Path = MANIFEST_PATH,
    out_path: Path = MANIFEST_V2_PATH,
    seed: int = 42,
) -> dict:
    base = json.loads(base_manifest_path.read_text(encoding="utf-8"))
    songs: list[dict] = [dict(s) for s in base["songs"]]

    seen_keys: set[str] = set()
    seen_ids: set[str] = set()
    artist_split_map: dict[str, str] = {}
    for s in songs:
        seen_keys.add(_song_dedup_key(s["artist"], s["name"]))
        seen_ids.add(s["id"])
        artist_split_map.setdefault(normalize_artist(s["artist"]), s["split"])

    added_by_pack = collections.Counter()
    skipped = collections.Counter()
    new_entries: list[dict] = []

    for pack, root in EXTRA_HARMONIX_ROOTS:
        if not root.is_dir():
            print(f"[WARN] Missing extra library folder: {root}")
            continue
        for song_dir in _iter_song_dirs(root):
            mid_path = song_dir / "notes.mid"
            files = [f for f in song_dir.iterdir() if f.is_file()]
            drum_stems = sorted(
                [f for f in files if DRUM_STEM_RE.match(f.name)],
                key=lambda p: p.name.lower(),
            )
            accomp_stems = sorted(
                [f for f in files if ACCOMP_STEM_RE.match(f.name)],
                key=lambda p: p.name.lower(),
            )
            has_guitar_audio = any(p.name.lower() == "guitar.ogg" for p in accomp_stems)

            meta = parse_song_ini(song_dir)
            d_key = _song_dedup_key(meta["artist"], meta["name"])
            if d_key in seen_keys:
                skipped["duplicate"] += 1
                continue

            try:
                parsed_d = parse_rock_band_drums(mid_path, delay_sec=meta["delay_sec"])
                parsed_g = parse_rock_band_guitar(mid_path, delay_sec=meta["delay_sec"])
            except Exception:
                skipped["midi_error"] += 1
                continue

            valid_drums = bool(drum_stems and parsed_d["has_drums_track"] and parsed_d["events"])
            valid_guitar = bool(has_guitar_audio and parsed_g["has_guitar_track"] and parsed_g["events"])
            if not valid_drums and not valid_guitar:
                skipped["no_valid_tracks"] += 1
                continue

            sid = make_song_id(pack, song_dir.name, song_dir)
            if sid in seen_ids:
                skipped["duplicate_id"] += 1
                continue

            seen_keys.add(d_key)
            seen_ids.add(sid)
            added_by_pack[pack] += 1

            dur_midi = max(parsed_d["duration_midi"], parsed_g["duration_midi"])
            entry = {
                "id": sid,
                "pack": pack,
                "folder": song_dir.name,
                "song_dir": str(song_dir),
                "midi_path": str(mid_path),
                "artist": meta["artist"],
                "name": meta["name"],
                "delay_sec": meta["delay_sec"],
                "pro_drums": meta["pro_drums"],
                "song_length_ms": meta["song_length_ms"],
                "duration_midi": round(dur_midi, 3),
                "drum_stems": [str(p) for p in drum_stems],
                "accomp_stems": [str(p) for p in accomp_stems],
                "num_events": len(parsed_d["events"]) if valid_drums else 0,
                "counts": parsed_d["counts"] if valid_drums else {c: 0 for c in DRUM_CLASSES},
                "has_valid_drums": valid_drums,
                "has_valid_guitar": valid_guitar,
            }
            new_entries.append(entry)

    # Mark existing RB1-4 capability flags while preserving their exact original splits
    for s in songs:
        s["has_valid_drums"] = len(s.get("drum_stems", [])) > 0 and s.get("num_events", 0) > 0
        s["has_valid_guitar"] = any(Path(p).name.lower() == "guitar.ogg" for p in s.get("accomp_stems", []))

    # Assign new Harmonix entries deterministically to train (92%) or val (8%) -- NEVER test
    rng = random.Random(seed)
    unmapped_artists = sorted({normalize_artist(e["artist"]) for e in new_entries if normalize_artist(e["artist"]) not in artist_split_map})
    rng.shuffle(unmapped_artists)
    val_cutoff = max(1, int(round(len(unmapped_artists) * 0.08)))
    val_artists = set(unmapped_artists[:val_cutoff])

    for e in new_entries:
        a_norm = normalize_artist(e["artist"])
        if a_norm in artist_split_map:
            # Never assign new songs to test even if artist was in test; place in val instead of test
            orig_sp = artist_split_map[a_norm]
            e["split"] = "val" if orig_sp == "test" else orig_sp
        else:
            e["split"] = "val" if a_norm in val_artists else "train"

    songs.extend(new_entries)
    pack_counts = collections.Counter(s["pack"] for s in songs)
    split_counts = collections.Counter(s["split"] for s in songs)

    manifest_v2 = {
        "summary": {
            "total_valid": len(songs),
            "base_songs": len(base["songs"]),
            "new_songs": len(new_entries),
            "added_by_pack": dict(added_by_pack),
            "skipped": dict(skipped),
            "packs": dict(pack_counts),
            "splits": dict(split_counts),
        },
        "songs": songs,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest_v2, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest_v2


def main() -> None:
    parser = argparse.ArgumentParser(description="Expand dataset manifest with GDRB, LRB, TBRB (leak-free)")
    parser.add_argument("--base", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--out", type=Path, default=MANIFEST_V2_PATH)
    args = parser.parse_args()

    m = build_manifest_v2(args.base, args.out)
    s = m["summary"]
    print(f"Saved {args.out}")
    print(f"Total songs: {s['total_valid']} (base={s['base_songs']}, added={s['new_songs']})")
    print(f"Added by pack: {s['added_by_pack']} | Skipped: {s['skipped']}")
    print(f"All packs: {s['packs']}")
    print(f"Splits (base test preserved strictly): {s['splits']}")


if __name__ == "__main__":
    main()
