"""Index Rock Band 1-4 folders, build artist-grouped splits, and verify audio/MIDI alignment."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import random
import re
import unicodedata
import numpy as np

from config import DRUM_CLASSES, MANIFEST_PATH, ROCK_BAND_ROOTS, SAMPLE_RATE
from features import load_and_mix_drums, load_mono_audio
from midi_parser import parse_rock_band_drums, parse_song_ini

DRUM_STEM_RE = re.compile(r"^drums(?:_[1-4])?\.ogg$", re.IGNORECASE)
ACCOMP_STEM_RE = re.compile(r"^(guitar|rhythm|bass|vocals|keys|song)\.ogg$", re.IGNORECASE)


def normalize_artist(artist: str) -> str:
    """Normalize artist name to group variants (e.g. WaveGroup covers) into the same split."""
    s = unicodedata.normalize("NFD", artist or "")
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn").lower()
    s = re.sub(r"\(.*?\)|\[.*?\]", "", s)
    s = re.sub(r"[^a-z0-9]", "", s)
    return s or "unknown"


def make_song_id(pack: str, folder_name: str, song_dir: Path) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", f"{pack}_{folder_name}".lower()).strip("_")[:48]
    digest = hashlib.sha1(str(song_dir).encode("utf-8")).hexdigest()[:8]
    return f"{slug}_{digest}"


def assign_artist_splits(entries: list[dict], seed: int = 42) -> None:
    """Assign deterministic 85/10/5 train/val/test split grouped by normalized artist."""
    by_artist: dict[str, list[dict]] = collections.defaultdict(list)
    for e in entries:
        by_artist[normalize_artist(e["artist"])].append(e)

    artists = sorted(by_artist.keys())
    rng = random.Random(seed)
    rng.shuffle(artists)

    total = len(entries)
    target_val = int(round(total * 0.10))
    target_test = int(round(total * 0.05))

    val_n = 0
    test_n = 0
    for a in artists:
        group = by_artist[a]
        if test_n < target_test:
            split = "test"
            test_n += len(group)
        elif val_n < target_val:
            split = "val"
            val_n += len(group)
        else:
            split = "train"
        for e in group:
            e["split"] = split


def build_manifest(save: bool = True) -> dict:
    entries: list[dict] = []
    discarded: list[dict] = []
    discard_reasons = collections.Counter()
    pack_counts = collections.Counter()
    total_class_counts = collections.Counter()

    for pack, root in ROCK_BAND_ROOTS:
        if not root.is_dir():
            print(f"[WARN] Missing root directory: {root}")
            continue

        for song_dir in sorted(root.iterdir()):
            if not song_dir.is_dir():
                continue

            mid_path = song_dir / "notes.mid"
            if not mid_path.is_file():
                discard_reasons["missing_notes_mid"] += 1
                discarded.append({"path": str(song_dir), "reason": "missing_notes_mid"})
                continue

            files = [f for f in song_dir.iterdir() if f.is_file()]
            drum_stems = sorted(
                [f for f in files if DRUM_STEM_RE.match(f.name)],
                key=lambda p: p.name.lower(),
            )
            if not drum_stems:
                discard_reasons["missing_drum_stems"] += 1
                discarded.append({"path": str(song_dir), "reason": "missing_drum_stems"})
                continue

            accomp_stems = sorted(
                [f for f in files if ACCOMP_STEM_RE.match(f.name)],
                key=lambda p: p.name.lower(),
            )
            meta = parse_song_ini(song_dir)

            try:
                parsed = parse_rock_band_drums(mid_path, delay_sec=meta["delay_sec"])
            except Exception as exc:
                discard_reasons["midi_parse_error"] += 1
                discarded.append({"path": str(song_dir), "reason": f"midi_parse_error: {exc}"})
                continue

            if not parsed["has_drums_track"] or not parsed["events"]:
                discard_reasons["empty_part_drums"] += 1
                discarded.append({"path": str(song_dir), "reason": "empty_part_drums"})
                continue

            for cls_name, cnt in parsed["counts"].items():
                total_class_counts[cls_name] += cnt
            pack_counts[pack] += 1

            entries.append(
                {
                    "id": make_song_id(pack, song_dir.name, song_dir),
                    "pack": pack,
                    "folder": song_dir.name,
                    "song_dir": str(song_dir),
                    "midi_path": str(mid_path),
                    "artist": meta["artist"],
                    "name": meta["name"],
                    "delay_sec": meta["delay_sec"],
                    "pro_drums": meta["pro_drums"],
                    "song_length_ms": meta["song_length_ms"],
                    "duration_midi": round(parsed["duration_midi"], 3),
                    "drum_stems": [str(p) for p in drum_stems],
                    "accomp_stems": [str(p) for p in accomp_stems],
                    "num_events": len(parsed["events"]),
                    "counts": parsed["counts"],
                }
            )

    assign_artist_splits(entries)
    split_counts = collections.Counter(e["split"] for e in entries)

    manifest = {
        "summary": {
            "total_valid": len(entries),
            "total_discarded": len(discarded),
            "discard_reasons": dict(discard_reasons),
            "packs": dict(pack_counts),
            "splits": dict(split_counts),
            "class_counts": {c: total_class_counts[c] for c in DRUM_CLASSES},
        },
        "discarded": discarded,
        "songs": entries,
    }

    if save:
        MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
        MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    return manifest


def validate_alignment(manifest: dict, num_songs: int = 12, seed: int = 42) -> None:
    """Measure audio transient peak alignment vs parsed MIDI drum timestamps across RB packs."""
    songs = manifest["songs"]
    by_pack: dict[str, list[dict]] = collections.defaultdict(list)
    for s in songs:
        by_pack[s["pack"]].append(s)

    rng = random.Random(seed)
    sample: list[dict] = []
    packs = sorted(by_pack.keys())
    idx = 0
    while len(sample) < min(num_songs, len(songs)):
        p = packs[idx % len(packs)]
        pool = [s for s in by_pack[p] if s not in sample]
        if pool:
            sample.append(rng.choice(pool))
        idx += 1

    print(f"\n=== Validating MIDI <-> Audio alignment on {len(sample)} songs ===")
    all_offsets_ms = []
    all_ratios = []

    for s in sample:
        parsed = parse_rock_band_drums(Path(s["midi_path"]), delay_sec=s["delay_sec"])
        events = parsed["events"]
        drum_paths = [Path(p) for p in s["drum_stems"]]

        # Prefer checking kick on drums_1 if multi-stem, else full drum mix
        multi = len(drum_paths) >= 2 and drum_paths[0].name.lower() == "drums_1.ogg"
        check_audio = load_mono_audio(drum_paths[0]) if multi else load_and_mix_drums(drum_paths)
        target_cls = 0 if multi else None  # kick on drums_1, or kick+snare on full mix

        hit_times = [t for t, c in events if (c == target_cls if target_cls is not None else c in (0, 1))]
        if not hit_times:
            hit_times = [t for t, _ in events]

        # Sample up to 120 hits spread across the song
        if len(hit_times) > 120:
            step = len(hit_times) // 120
            hit_times = hit_times[::step][:120]

        offsets_ms = []
        ratios = []
        sr = SAMPLE_RATE
        for t in hit_times:
            # Peak onset attack window: [-25ms, +45ms] around MIDI timestamp
            w0 = int((t - 0.025) * sr)
            w1 = int((t + 0.045) * sr)
            pre0 = int((t - 0.070) * sr)
            pre1 = int((t - 0.025) * sr)
            post0 = int(t * sr)
            post1 = int((t + 0.040) * sr)
            if pre0 < 0 or w1 >= len(check_audio):
                continue

            seg = np.abs(check_audio[w0:w1])
            pk_idx = int(np.argmax(seg))
            pk_sec = (w0 + pk_idx) / sr
            offsets_ms.append((pk_sec - t) * 1000.0)

            pre_rms = float(np.sqrt(np.mean(check_audio[pre0:pre1] ** 2))) + 1e-6
            post_rms = float(np.sqrt(np.mean(check_audio[post0:post1] ** 2)))
            ratios.append(post_rms / pre_rms)

        med_off = float(np.median(offsets_ms)) if offsets_ms else 0.0
        med_rat = float(np.median(ratios)) if ratios else 0.0
        all_offsets_ms.append(med_off)
        all_ratios.append(med_rat)
        stem_tag = "drums_1(kick)" if multi else f"{len(drum_paths)}stem_mix"
        print(
            f"  [{s['pack']:7s}] {s['artist'][:20]:20s} - {s['name'][:26]:26s} | "
            f"{stem_tag:13s} | hits={len(offsets_ms):3d} | med_offset={med_off:+5.1f} ms | hit/pre_rms={med_rat:4.2f}x"
        )

    print(
        f"Global median offset: {np.median(all_offsets_ms):+.1f} ms "
        f"(range {min(all_offsets_ms):+.1f}..{max(all_offsets_ms):+.1f} ms) | "
        f"median hit/pre ratio: {np.median(all_ratios):.2f}x"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Index Rock Band 1-4 drum dataset")
    parser.add_argument("--validate-alignment", type=int, default=0, help="Validate MIDI/audio alignment on N songs")
    args = parser.parse_args()

    manifest = build_manifest(save=True)
    s = manifest["summary"]
    print(f"Manifest saved to: {MANIFEST_PATH}")
    print(f"Valid songs: {s['total_valid']} | Discarded: {s['total_discarded']} ({s['discard_reasons']})")
    print(f"Packs: {s['packs']}")
    print(f"Splits: {s['splits']}")
    print("Total Pro Drums hits by class:")
    for cls_name, cnt in s["class_counts"].items():
        print(f"  {cls_name:10s}: {cnt:,}")

    if args.validate_alignment > 0:
        validate_alignment(manifest, num_songs=args.validate_alignment)


if __name__ == "__main__":
    main()

