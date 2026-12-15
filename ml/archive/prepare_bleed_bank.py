"""Precompute Log-Mel snippets of Rock Band accompaniment stems for UVR bleed augmentation."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
import numpy as np
import torch
from tqdm import tqdm

from config import DATA_DIR, MANIFEST_PATH, SAMPLE_RATE
from features import compute_log_mel, load_and_mix_drums

BLEED_DIR = DATA_DIR / "bleed_bank"


def process_one_accomp(song: dict, out_dir: Path, overwrite: bool = False) -> dict:
    out_path = out_dir / f"{song['id']}.npz"
    if out_path.is_file() and not overwrite:
        return {"id": song["id"], "status": "skipped", "bytes": out_path.stat().st_size}

    accomp_paths = [Path(p) for p in song["accomp_stems"] if Path(p).name.lower() != "song.ogg"]
    if not accomp_paths:
        accomp_paths = [Path(p) for p in song["accomp_stems"]]
    if not accomp_paths:
        return {"id": song["id"], "status": "empty", "bytes": 0}

    waveform = load_and_mix_drums(accomp_paths, target_sr=SAMPLE_RATE, peak_norm=0.95)
    if len(waveform) == 0:
        return {"id": song["id"], "status": "empty", "bytes": 0}

    mel = compute_log_mel(waveform, sr=SAMPLE_RATE).astype(np.float16)
    tmp_path = out_path.with_name(out_path.stem + ".tmp.npz")
    np.savez(tmp_path, mel=mel)
    os.replace(tmp_path, out_path)
    return {"id": song["id"], "status": "ok", "bytes": out_path.stat().st_size}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build accompaniment bleed bank for UVR augmentation")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--out-dir", type=Path, default=BLEED_DIR)
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(4)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    candidates = [s for s in manifest["songs"] if s["split"] == "train" and s.get("accomp_stems")]
    rng = random.Random(args.seed)
    rng.shuffle(candidates)
    selected = candidates[: args.count]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ok = skipped = empty = err = 0
    total_bytes = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {pool.submit(process_one_accomp, s, args.out_dir, args.overwrite): s for s in selected}
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Building bleed bank"):
            try:
                res = fut.result()
                st = res["status"]
                if st == "ok":
                    ok += 1
                elif st == "skipped":
                    skipped += 1
                else:
                    empty += 1
                total_bytes += res["bytes"]
            except Exception as exc:
                err += 1
                print(f"\n[ERR] {futs[fut]['id']}: {exc}")

    print(f"Bleed bank ready: ok={ok} skipped={skipped} empty={empty} err={err} | size={total_bytes / (1024*1024):.1f} MB")


if __name__ == "__main__":
    main()
