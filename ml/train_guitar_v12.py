"""Minimal Guitar V12 trainer (meant for the cloud, NOT for local long runs).

    python train_guitar_v12.py --songs-root /data/songs --max-steps 60000 --batch-size 16

Uses the frozen V12 splits, the RB 70% / RBN 30% sampler, bf16 autocast and writes
``checkpoints/guitar_transformer_v12_best.pt`` (picked up automatically by ``server.py``).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from guitar_config import CHECKPOINTS_DIR
from guitar_transformer_v12 import GuitarTransformerV12, GuitarV12Config, save_guitar_v12_checkpoint, sequence_loss
from guitar_v12_dataset import GuitarV12Dataset, build_guitar_v12_sampler, collate_guitar_v12, load_split_records

DATA = Path(__file__).resolve().parent / "data" / "v12"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--songs-root", type=Path, required=True)
    ap.add_argument("--ymt3-cache", type=Path, default=None)
    ap.add_argument("--max-steps", type=int, default=60000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    train = load_split_records(DATA / "v12_catalog.json", DATA / "v12_splits.json", "train")
    val = load_split_records(DATA / "v12_catalog.json", DATA / "v12_splits.json", "val")
    n_train = a.max_steps * a.batch_size
    ds = GuitarV12Dataset(train, a.songs_root, ymt3_cache_dir=a.ymt3_cache, epoch_len=n_train)
    sampler = build_guitar_v12_sampler(train, num_samples=n_train)
    # dataset indexes are drawn by the weighted sampler so RB/RBN balance is respected
    dl = DataLoader(ds, batch_size=a.batch_size, sampler=sampler, num_workers=a.workers, collate_fn=collate_guitar_v12, drop_last=True)
    vds = GuitarV12Dataset(val, a.songs_root, ymt3_cache_dir=a.ymt3_cache, epoch_len=256, seed=7)
    vdl = DataLoader(vds, batch_size=a.batch_size, num_workers=a.workers, collate_fn=collate_guitar_v12)

    model = GuitarTransformerV12(GuitarV12Config()).to(dev)
    print("params:", model.count_params(), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.max_steps, pct_start=0.03)
    best = float("inf")
    for step, (feats, toks) in enumerate(dl, 1):
        model.train()
        feats = {k: v.to(dev) for k, v in feats.items()}
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            loss = sequence_loss(model, feats, toks.to(dev))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0:
            print(f"step {step} loss {loss.item():.4f}", flush=True)
        if step % a.eval_every == 0 or step == a.max_steps:
            model.eval()
            tot, n = 0.0, 0
            with torch.no_grad():
                for vf, vt in vdl:
                    vf = {k: v.to(dev) for k, v in vf.items()}
                    tot += sequence_loss(model, vf, vt.to(dev)).item()
                    n += 1
            vl = tot / max(1, n)
            print(f"[eval] step {step} val_loss {vl:.4f}", flush=True)
            if vl < best:
                best = vl
                save_guitar_v12_checkpoint(model, CHECKPOINTS_DIR / "guitar_transformer_v12_best.pt", {"step": step, "val_loss": vl})
        if step >= a.max_steps:
            break


if __name__ == "__main__":
    main()
