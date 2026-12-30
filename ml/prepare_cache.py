"""Precompute Log-Mel spectrograms (float16) and sparse Pro Drums event targets into ml/data/cache."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from tqdm import tqdm

from config import CACHE_DIR, FPS, MANIFEST_PATH, SAMPLE_RATE
from features import compute_log_mel, load_and_mix_drums
from midi_parser import parse_rock_band_drums


def process_one_song(song: dict, cache_dir: Path, overwrite: bool = False) -> dict:
    out_path = cache_dir / f"{song['id']}.npz"
    if out_path.is_file() and not overwrite:
        return {"id": song["id"], "status": "skipped", "bytes": out_path.stat().st_size}

    drum_paths = [Path(p) for p in song["drum_stems"]]
    waveform = load_and_mix_drums(drum_paths, target_sr=SAMPLE_RATE)
    if len(waveform) == 0:
        return {"id": song["id"], "status": "empty_audio", "bytes": 0}

    mel = compute_log_mel(waveform, sr=SAMPLE_RATE).astype(np.float16)
    parsed = parse_rock_band_drums(Path(song["midi_path"]), delay_sec=song["delay_sec"])

    num_frames = mel.shape[0]
    ev_frames = []
    ev_classes = []
    for t, cls in parsed["events"]:
        f = int(round(t * FPS))
        if 0 <= f < num_frames:
            ev_frames.append(f)
            ev_classes.append(cls)

    tmp_path = out_path.with_name(out_path.stem + ".tmp.npz")
    np.savez(
        tmp_path,
        mel=mel,
        event_frames=np.asarray(ev_frames, dtype=np.int32),
        event_classes=np.asarray(ev_classes, dtype=np.uint8),
        duration_sec=np.float32(len(waveform) / SAMPLE_RATE),
        fps=np.float32(FPS),
    )
    os.replace(tmp_path, out_path)
    return {
        "id": song["id"],
        "status": "ok",
        "frames": int(num_frames),
        "events": len(ev_frames),
        "bytes": out_path.stat().st_size,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute Log-Mel + Pro Drums target cache")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--splits", type=str, default="train,val,test", help="Comma-separated splits")
    parser.add_argument("--limit", type=int, default=0, help="Process at most N songs (0 = all)")
    parser.add_argument("--workers", type=int, default=2, help="Parallel worker threads")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(4)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    want_splits = {s.strip() for s in args.splits.split(",") if s.strip()}
    songs = [s for s in manifest["songs"] if s["split"] in want_splits]
    if args.limit > 0:
        songs = songs[: args.limit]

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    stats = {"ok": 0, "skipped": 0, "empty_audio": 0, "error": 0}
    total_bytes = 0

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {pool.submit(process_one_song, s, args.cache_dir, args.overwrite): s for s in songs}
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Caching Rock Band drums"):
            s = futs[fut]
            try:
                res = fut.result()
                stats[res["status"]] = stats.get(res["status"], 0) + 1
                total_bytes += res["bytes"]
            except Exception as exc:
                stats["error"] += 1
                print(f"\n[ERR] {s['id']}: {exc}")

    elapsed = time.perf_counter() - t0
    mb = total_bytes / (1024 * 1024)
    per_song = elapsed / max(1, len(songs))
    print(
        f"\nDone in {elapsed:.1f}s ({per_song:.2f}s/song) | "
        f"ok={stats['ok']} skipped={stats['skipped']} empty={stats['empty_audio']} err={stats['error']} | "
        f"size={mb:.1f} MB ({mb / max(1, len(songs)):.2f} MB/song)"
    )


if __name__ == "__main__":
    main()
