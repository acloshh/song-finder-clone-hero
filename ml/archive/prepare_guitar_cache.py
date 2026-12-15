"""Precompute dual-channel guitar Log-Mel cache and accompaniment bleed bank from Rock Band 1-4."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
import re
import time
import numpy as np
import torch
from tqdm import tqdm

from features import load_and_mix_drums
from guitar_config import (
    GUITAR_BLEED_DIR,
    GUITAR_CACHE_DIR,
    GUITAR_FPS,
    GUITAR_SAMPLE_RATE,
    MANIFEST_PATH,
)
from guitar_features import compute_guitar_mel
from guitar_midi_parser import parse_rock_band_guitar
from train import DEFAULT_STATUS_PATH, write_status

NON_GUITAR_BLEED_RE = re.compile(r"^(drums(?:_[1-4])?|rhythm|bass|vocals|keys)\.ogg$", re.IGNORECASE)


def process_one_guitar_bleed(song: dict, out_dir: Path, overwrite: bool = False) -> dict:
    out_path = out_dir / f"{song['id']}.npz"
    if out_path.is_file() and not overwrite:
        return {"id": song["id"], "status": "skipped", "bytes": out_path.stat().st_size}

    sdir = Path(song["song_dir"])
    bleed_files = sorted([f for f in sdir.iterdir() if f.is_file() and NON_GUITAR_BLEED_RE.match(f.name)])
    if not bleed_files:
        return {"id": song["id"], "status": "empty", "bytes": 0}

    wav = load_and_mix_drums(bleed_files, target_sr=GUITAR_SAMPLE_RATE, peak_norm=0.95)
    if len(wav) == 0:
        return {"id": song["id"], "status": "empty", "bytes": 0}

    mel = compute_guitar_mel(wav, sr=GUITAR_SAMPLE_RATE).astype(np.float16)
    tmp = out_path.with_name(out_path.stem + ".tmp.npz")
    np.savez(tmp, mel=mel)
    os.replace(tmp, out_path)
    return {"id": song["id"], "status": "ok", "bytes": out_path.stat().st_size}


def process_one_guitar_song(song: dict, cache_dir: Path, overwrite: bool = False) -> dict:
    out_path = cache_dir / f"{song['id']}.npz"
    if out_path.is_file() and not overwrite:
        return {"id": song["id"], "status": "skipped", "bytes": out_path.stat().st_size}

    gtr_path = Path(song["song_dir"]) / "guitar.ogg"
    if not gtr_path.is_file():
        return {"id": song["id"], "status": "no_audio", "bytes": 0}

    parsed = parse_rock_band_guitar(Path(song["midi_path"]), delay_sec=song["delay_sec"])
    if not parsed["has_guitar_track"] or not parsed["events"]:
        return {"id": song["id"], "status": "empty_midi", "bytes": 0}

    wav = load_and_mix_drums([gtr_path], target_sr=GUITAR_SAMPLE_RATE, peak_norm=0.95)
    if len(wav) == 0:
        return {"id": song["id"], "status": "empty_audio", "bytes": 0}

    mel = compute_guitar_mel(wav, sr=GUITAR_SAMPLE_RATE).astype(np.float16)  # (2, T, 128)
    num_frames = mel.shape[1]

    ev_frames = []
    ev_dur_frames = []
    ev_fret_mask = []
    ev_dir = []
    for ev in parsed["events"]:
        f = int(round(ev["t"] * GUITAR_FPS))
        if not (0 <= f < num_frames):
            continue
        mask = 0
        for fr in ev["frets"]:
            mask |= 1 << int(fr)
        dur_f = int(round(ev["dur"] * GUITAR_FPS)) if ev["is_sustain"] else 0
        ev_frames.append(f)
        ev_dur_frames.append(dur_f)
        ev_fret_mask.append(mask)
        ev_dir.append(int(ev["dir"]))

    if not ev_frames:
        return {"id": song["id"], "status": "empty_midi", "bytes": 0}

    tmp = out_path.with_name(out_path.stem + ".tmp.npz")
    np.savez(
        tmp,
        mel=mel,
        ev_frames=np.asarray(ev_frames, dtype=np.int32),
        ev_dur_frames=np.asarray(ev_dur_frames, dtype=np.int32),
        ev_fret_mask=np.asarray(ev_fret_mask, dtype=np.uint8),
        ev_dir=np.asarray(ev_dir, dtype=np.int8),
        duration_sec=np.float32(len(wav) / GUITAR_SAMPLE_RATE),
        fps=np.float32(GUITAR_FPS),
    )
    os.replace(tmp, out_path)
    return {"id": song["id"], "status": "ok", "bytes": out_path.stat().st_size}


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute Rock Band guitar cache and bleed bank")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--cache-dir", type=Path, default=GUITAR_CACHE_DIR)
    parser.add_argument("--bleed-dir", type=Path, default=GUITAR_BLEED_DIR)
    parser.add_argument("--bleed-count", type=int, default=50)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(4)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    songs = [s for s in manifest["songs"] if (Path(s["song_dir"]) / "guitar.ogg").is_file()]

    # 1. Bleed bank from train split
    args.bleed_dir.mkdir(parents=True, exist_ok=True)
    train_cands = [s for s in songs if s["split"] == "train"]
    rng = random.Random(42)
    rng.shuffle(train_cands)
    bleed_sel = train_cands[: args.bleed_count]
    b_ok = b_skip = b_err = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {pool.submit(process_one_guitar_bleed, s, args.bleed_dir, args.overwrite): s for s in bleed_sel}
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Building guitar bleed bank"):
            try:
                st = fut.result()["status"]
                if st == "ok":
                    b_ok += 1
                elif st == "skipped":
                    b_skip += 1
            except Exception as exc:
                b_err += 1
                print(f"\n[BLEED ERR] {futs[fut]['id']}: {exc}")
    print(f"Guitar bleed bank: ok={b_ok} skipped={b_skip} err={b_err}")

    # 2. Guitar spectrograms & events
    if args.limit > 0:
        songs = songs[: args.limit]
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    last_status_t = 0.0
    total_songs = len(songs)
    existing = sum(1 for s in songs if (args.cache_dir / f"{s['id']}.npz").is_file())
    to_process = max(1, total_songs - existing)
    stats = {"ok": 0, "skipped": 0, "empty_midi": 0, "no_audio": 0, "empty_audio": 0, "error": 0}
    total_bytes = 0

    write_status(
        DEFAULT_STATUS_PATH,
        {
            "mode": "guitar",
            "run_name": "guitar_v1",
            "device": "CPU (torchaudio)",
            "phase": "caching",
            "phase_badge": f"Cacheando guitarras ({existing}/{total_songs})",
            "overall_pct": 100.0 * existing / max(1, total_songs),
            "overall_label": "Preparando caché de guitarras (Rock Band 1-4)",
            "phase_pct": 100.0 * existing / max(1, total_songs),
            "phase_label": f"Guitarras cacheadas: {existing}/{total_songs} (pendientes: {total_songs - existing})",
            "elapsed_sec": 0.0,
            "eta_sec": None,
            "steps_per_sec": 0.0,
            "train_loss": None,
            "best_score": 0.0,
            "history": [],
        },
    )

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {pool.submit(process_one_guitar_song, s, args.cache_dir, args.overwrite): s for s in songs}
        for done_idx, fut in enumerate(tqdm(as_completed(futs), total=len(futs), desc="Caching Rock Band guitars"), 1):
            s = futs[fut]
            try:
                res = fut.result()
                stats[res["status"]] = stats.get(res["status"], 0) + 1
                total_bytes += res["bytes"]
            except Exception as exc:
                stats["error"] += 1
                print(f"\n[ERR] {s['id']}: {exc}")

            now = time.perf_counter()
            if now - last_status_t >= 2.0 or done_idx == total_songs:
                last_status_t = now
                elapsed = now - t0
                new_done = done_idx - stats["skipped"]
                rate = new_done / max(0.5, elapsed) if new_done >= 3 else 0.0
                eta = max(0.0, to_process - new_done) / rate if rate > 0 else None
                pct = 100.0 * done_idx / max(1, total_songs)
                write_status(
                    DEFAULT_STATUS_PATH,
                    {
                        "mode": "guitar",
                        "run_name": "guitar_v1",
                        "device": "CPU (torchaudio)",
                        "phase": "caching",
                        "phase_badge": f"Cacheando guitarras ({done_idx}/{total_songs})",
                        "overall_pct": pct,
                        "overall_label": "Preparando caché de guitarras (Rock Band 1-4)",
                        "phase_pct": pct,
                        "phase_label": f"Guitarras cacheadas: {done_idx}/{total_songs} (nuevas: {stats['ok']}, reutilizadas: {stats['skipped']})",
                        "elapsed_sec": elapsed,
                        "eta_sec": eta,
                        "steps_per_sec": rate,
                        "train_loss": None,
                        "best_score": 0.0,
                        "history": [],
                    },
                )

    dt = time.perf_counter() - t0
    print(
        f"\nDone in {dt:.1f}s | {stats} | size={total_bytes / (1024*1024):.1f} MB"
    )


if __name__ == "__main__":
    main()
