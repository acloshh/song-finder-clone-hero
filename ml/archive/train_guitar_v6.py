"""Train GuitarConformerV6 (5-ch CNN + 7-layer TCN + 25Hz Bidirectional Transformer) on ALL 1,858 cached songs."""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
try:
    import torch_directml
except ImportError:
    torch_directml = None
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import WindowedSongBatchSampler
from guitar_config import (
    CHECKPOINTS_DIR,
    GUITAR_FPS,
    GUITAR_N_MELS,
    GUITAR_V2_BLEED_DIR,
    GUITAR_V4_CACHE_DIR,
    GUITAR_V6_NORM_STATS_PATH,
    MANIFEST_V5_PATH,
)
from guitar_decoder import GUITAR_STATES, evaluate_guitar_v2_predictions, tune_guitar_onset_threshold
from guitar_v4_features import V4_IN_CH
from guitar_v4_model import GUITAR_V4_NUM_OUTPUTS
from guitar_v6_model import GuitarConformerV6
from model import gpu_bce_with_logits
from train import DEFAULT_STATUS_PATH, write_status
from train_guitar_v2 import _masked_ce
from train_guitar_v4 import (
    GuitarV4Dataset,
    _masked_bce,
    predict_guitar_v4_probs,
)


class SafeGuitarV6Dataset(GuitarV4Dataset):
    """GuitarV4Dataset with safe try/except cache loader and configurable fallback chunk length."""

    def _load(self, path: Path):
        if path in self._ram:
            self._ram.move_to_end(path)
            return self._ram[path]
        try:
            return super()._load(path)
        except Exception as exc:
            print(f"[GuitarV6 WARN] Skipping corrupt cache {path.name}: {exc}", flush=True)
            L = self.chunk_frames
            item = (
                np.zeros((V4_IN_CH, L, GUITAR_N_MELS), dtype=np.float16),
                np.zeros(0, dtype=np.int32),
                np.zeros(0, dtype=np.int32),
                np.zeros(0, dtype=np.uint8),
                np.zeros(0, dtype=np.uint8),
                np.zeros(0, dtype=np.uint8),
                np.zeros(0, dtype=np.uint8),
                np.zeros(0, dtype=np.uint8),
            )
            if self.max_ram_cache > 0:
                self._ram[path] = item
                if len(self._ram) > self.max_ram_cache:
                    self._ram.popitem(last=False)
            return item


def compute_guitar_v6_norm_stats(paths: list[Path], sample_songs: int = 250, seed: int = 606) -> tuple[np.ndarray, np.ndarray]:
    rng = random.Random(seed)
    sel = rng.sample(paths, min(sample_songs, len(paths)))
    total_frames = 0
    s1 = np.zeros((V4_IN_CH, GUITAR_N_MELS), dtype=np.float64)
    s2 = np.zeros((V4_IN_CH, GUITAR_N_MELS), dtype=np.float64)
    for p in sel:
        with np.load(p) as d:
            feat = d["feat"].astype(np.float64)
        total_frames += feat.shape[1]
        s1 += feat.sum(axis=1)
        s2 += (feat * feat).sum(axis=1)
    mean = (s1 / max(1, total_frames)).astype(np.float32)
    var = np.maximum(s2 / max(1, total_frames) - mean.astype(np.float64) ** 2, 1e-6)
    std = np.sqrt(var).astype(np.float32)
    # Keep Basic Pitch piano-roll channels unshifted (mean=0, std=1)
    mean[3:] = 0.0
    std[3:] = 1.0
    GUITAR_V6_NORM_STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(GUITAR_V6_NORM_STATS_PATH, mean=mean, std=std)
    return mean, std


def main() -> None:
    parser = argparse.ArgumentParser(description="Train GuitarConformerV6 on ALL 1,858 cached 5-ch songs")
    parser.add_argument("--cache-dir", type=Path, default=GUITAR_V4_CACHE_DIR)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_V5_PATH)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--chunk-frames", type=int, default=1000)
    parser.add_argument("--chunks-per-song", type=int, default=6)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--save-name", type=str, default="guitar_v6")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--status-file", type=Path, default=DEFAULT_STATUS_PATH)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    by_id = {s["id"]: s for s in manifest["songs"]}

    train_stu, train_sep, train_csc_comm = [], [], []
    val_rb_gh, val_csc_comm = [], []
    for p in sorted(args.cache_dir.glob("*.npz")):
        base_id = p.stem[:-7] if p.stem.endswith("_demucs") else p.stem
        meta = by_id.get(base_id)
        if not meta or meta.get("split") == "test":
            continue
        sp = meta.get("split")
        is_csc_comm = meta.get("style") in ("csc", "comm")
        is_dem = p.stem.endswith("_demucs")
        if sp == "val":
            if is_csc_comm:
                val_csc_comm.append(p)
            else:
                val_rb_gh.append(p)
        elif sp == "train":
            if is_csc_comm:
                train_csc_comm.append((p, is_dem))
            elif is_dem:
                train_sep.append((p, True))
            else:
                train_stu.append((p, False))

    if not (train_stu or train_sep or train_csc_comm):
        raise RuntimeError(f"No cached v5/v6 songs found in {args.cache_dir}")

    rng = random.Random(606)
    all_train = list(train_stu) + list(train_sep) * 2 + list(train_csc_comm)
    rng.shuffle(all_train)

    rng.shuffle(val_rb_gh)
    rng.shuffle(val_csc_comm)
    val_paths = val_rb_gh[:60] + val_csc_comm[:40]

    unique_tr_paths = [p for p, _ in (train_stu + train_sep + train_csc_comm)]
    mean, std = compute_guitar_v6_norm_stats(unique_tr_paths, sample_songs=250, seed=606)
    bleed_paths = sorted(GUITAR_V2_BLEED_DIR.glob("*.npz")) if GUITAR_V2_BLEED_DIR.is_dir() else []

    print(
        f"[Guitar v6] Studio={len(train_stu)} | OfficialSep={len(train_sep)} (x2) | CSC/Comm={len(train_csc_comm)} "
        f"| TrainEntries={len(all_train)} | Val={len(val_paths)} (RB/GH={min(60, len(val_rb_gh))}, CSC/Comm={min(40, len(val_csc_comm))})",
        flush=True,
    )

    train_ds = SafeGuitarV6Dataset(
        all_train,
        norm_mean=mean,
        norm_std=std,
        bleed_paths=bleed_paths,
        chunk_frames=args.chunk_frames,
        chunks_per_song=args.chunks_per_song,
        max_ram_cache=64,
    )
    train_sampler = WindowedSongBatchSampler(
        num_songs=len(all_train),
        chunks_per_song=args.chunks_per_song,
        batch_size=args.batch_size,
        window_songs=32,
        seed=606,
    )
    train_loader = DataLoader(train_ds, batch_sampler=train_sampler, num_workers=0, pin_memory=False)

    device = torch_directml.device()
    dev_name = torch_directml.device_name(0).strip().replace("\x00", "")
    model = GuitarConformerV6(in_ch=V4_IN_CH, n_outputs=GUITAR_V4_NUM_OUTPUTS).to(device)
    print(f"GuitarConformerV6 params={sum(p.numel() for p in model.parameters()):,} | device={dev_name} | chunk={args.chunk_frames}", flush=True)

    pw_on = torch.tensor(4.0, dtype=torch.float32, device=device)
    pw_su = torch.tensor(2.2, dtype=torch.float32, device=device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4, foreach=False)

    # 1-epoch linear warmup (0.2 -> 1.0) followed by cosine decay down to 1.5e-5
    min_ratio = 1.5e-5 / max(1e-8, args.lr)

    def _lr_lambda(ep_idx: int) -> float:
        if ep_idx == 0:
            return 0.5
        tot = max(1, args.epochs - 1)
        prog = min(1.0, ep_idx / tot)
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    last_ckpt = CHECKPOINTS_DIR / f"{args.save_name}_last.pt"
    best_ckpt = CHECKPOINTS_DIR / f"{args.save_name}_best.pt"
    hist_path = CHECKPOINTS_DIR / f"{args.save_name}_history.json"
    start_epoch = 1
    best_score = -1.0
    history = []

    if args.resume and last_ckpt.is_file():
        ckpt = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch = ckpt["epoch"] + 1
        best_score = ckpt.get("best_score", -1.0)
        history = ckpt.get("history", [])

    val_items = []
    for vp in val_paths:
        with np.load(vp) as d:
            feat = d["feat"].astype(np.float32)
            ev_f = d["ev_frames"].astype(np.int32)
            ev_d = d["ev_dur_frames"].astype(np.int32)
            ev_s15 = d["ev_state15"].astype(np.uint8)
            fps = float(d["fps"]) if "fps" in d.files else GUITAR_FPS
        evs = []
        for f, df, s15 in zip(ev_f, ev_d, ev_s15):
            frets = GUITAR_STATES[int(s15)]
            dur_s = float(df) / fps
            evs.append({"t": float(f) / fps, "dur": dur_s, "frets": frets, "is_chord": len(frets) >= 2, "is_sustain": df > 0})
        x_norm = (feat - mean[:, None, :]) / (std[:, None, :] + 1e-5)
        val_items.append((x_norm, evs))

    batches_per_epoch = len(train_loader)
    run_start = time.perf_counter()
    avg_ep_sec = None

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.perf_counter()
        last_st = t0
        model.train()
        running_loss = 0.0
        steps = 0

        for x, y_on, y_su, y_m, y_ch, y_st, y_d7, y_hp, y_tp in tqdm(train_loader, desc=f"Guitar v6 Ep {epoch}/{args.epochs}"):
            x = x.to(device)
            y_on, y_su, y_m = y_on.to(device), y_su.to(device), y_m.to(device)
            y_ch, y_st, y_d7 = y_ch.to(device), y_st.to(device), y_d7.to(device)
            y_hp, y_tp = y_hp.to(device), y_tp.to(device)

            y_st_smooth = y_st * 0.97 + (0.03 / 15.0)
            optimizer.zero_grad(set_to_none=True)
            l_on, l_su, l_ch, l_st, l_d7, l_hp, l_tp = model(x)
            loss = (
                1.5 * gpu_bce_with_logits(l_on, y_on, pos_weight=pw_on)
                + 1.0 * gpu_bce_with_logits(l_su, y_su, pos_weight=pw_su)
                + 1.25 * _masked_ce(l_ch, y_ch, y_m)
                + 1.6 * _masked_ce(l_st, y_st_smooth, y_m)
                + 1.6 * _masked_ce(l_d7, y_d7, y_m)
                + 0.45 * _masked_bce(l_hp, y_hp, y_m)
                + 0.25 * _masked_bce(l_tp, y_tp, y_m)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 4.0)
            optimizer.step()
            running_loss += float(loss.detach().cpu())
            steps += 1

            now = time.perf_counter()
            if now - last_st >= 3.0 or steps == batches_per_epoch:
                last_st = now
                ep_frac = steps / max(1, batches_per_epoch)
                ov_frac = ((epoch - 1) + 0.90 * ep_frac) / max(1, args.epochs)
                sps = steps / max(1e-3, now - t0)
                eta = ((args.epochs - epoch) + (1.0 - 0.90 * ep_frac)) * avg_ep_sec if avg_ep_sec else None
                write_status(args.status_file, {
                    "mode": "guitar_v6", "run_name": args.save_name, "device": dev_name,
                    "phase": "training", "phase_badge": f"Guitar Conformer v6 ({epoch}/{args.epochs})",
                    "overall_pct": ov_frac * 100.0,
                    "overall_label": f"Entrenando GuitarConformerV6 (1,858 canciones · 25Hz Transformer) · Época {epoch}/{args.epochs}",
                    "phase_pct": ep_frac * 100.0,
                    "phase_label": f"Época {epoch}/{args.epochs} · Batch {steps}/{batches_per_epoch}",
                    "epoch": epoch, "total_epochs": args.epochs, "elapsed_sec": now - run_start,
                    "eta_sec": eta, "steps_per_sec": sps, "train_loss": running_loss / steps,
                    "best_score": max(0.0, best_score), "history": history,
                })

        scheduler.step()
        train_loss = running_loss / max(1, steps)

        model.eval()
        song_probs, song_refs = [], []
        for x_norm, evs in val_items:
            p29 = predict_guitar_v4_probs(model, x_norm, device)
            song_probs.append(p29[:, :27])
            song_refs.append(evs)

        onset_th = tune_guitar_onset_threshold(song_probs, song_refs, fps=GUITAR_FPS)
        metrics = evaluate_guitar_v2_predictions(song_probs, song_refs, onset_th=onset_th, fps=GUITAR_FPS)
        del song_probs, song_refs
        gc.collect()

        score = (
            0.30 * metrics["onset_f1"]
            + 0.25 * metrics["chord_f1"]
            + 0.20 * metrics["dir_acc"]
            + 0.15 * metrics["fret_jaccard"]
            + 0.10 * metrics["sustain_f1"]
        )
        dt = time.perf_counter() - t0
        avg_ep_sec = dt if avg_ep_sec is None else 0.7 * avg_ep_sec + 0.3 * dt
        print(
            f"[GtrV6 Ep {epoch:02d}/{args.epochs}] {dt:.1f}s | loss={train_loss:.4f} | score={score:.4f} | "
            f"OnsetF1={metrics['onset_f1']:.4f} | ChordF1={metrics['chord_f1']:.4f} | "
            f"SustF1={metrics['sustain_f1']:.4f} | DirAcc={metrics['dir_acc']:.4f} | "
            f"FretExact={metrics['fret_exact']:.4f} | FretJacc={metrics['fret_jaccard']:.4f}",
            flush=True,
        )

        rec = {"epoch": epoch, "time_sec": round(dt, 1), "train_loss": round(train_loss, 5), "score": round(score, 4), "onset_th": onset_th, "metrics": metrics}
        history.append(rec)
        hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

        state = {
            "epoch": epoch,
            "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "best_score": max(best_score, score),
            "onset_th": onset_th,
            "metrics": metrics,
            "norm_mean": mean,
            "norm_std": std,
            "history": history,
        }
        torch.save(state, last_ckpt)
        if score > best_score:
            best_score = score
            torch.save(state, best_ckpt)
            print(f"  -> New best Guitar Conformer v6 saved: {best_ckpt} (score={best_score:.4f})", flush=True)

    print(f"[Guitar v6] Training complete! Best score={best_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
