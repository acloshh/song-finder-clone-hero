"""Train GuitarNetV3 across ALL RB + GH + BandHero + Full-Mix HTDemucs 6s songs (10.2s TCN + Context Gate)."""
import argparse
import gc
import json
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
try:
    import torch_directml
except ImportError:
    torch_directml = None
from tqdm import tqdm

from dataset import WindowedSongBatchSampler
from guitar_config import (
    CHECKPOINTS_DIR,
    DEMUCS_ADAPT_GUITAR_DIR,
    GUITAR_FPS,
    GUITAR_N_MELS,
    GUITAR_V2_BLEED_DIR,
    GUITAR_V2_CACHE_DIR,
    GUITAR_V3_NORM_STATS_PATH,
    MANIFEST_V3_PATH,
)
from guitar_decoder import evaluate_guitar_v2_predictions, tune_guitar_onset_threshold
from guitar_midi_parser import parse_guitar_chart_any
from guitar_v2_features import V2_IN_CH
from guitar_v2_model import GUITAR_V2_NUM_OUTPUTS
from guitar_v3_model import GuitarNetV3
from model import gpu_bce_with_logits
from train import DEFAULT_STATUS_PATH, write_status
from train_guitar_v2 import MixedGuitarV2Dataset, _masked_ce, predict_guitar_v2_probs


def compute_guitar_v3_norm_stats(cache_paths: list[Path], sample_songs: int = 220, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = random.Random(seed)
    paths = rng.sample(cache_paths, min(sample_songs, len(cache_paths)))
    total_frames = 0
    sum_vec = np.zeros((V2_IN_CH, GUITAR_N_MELS), dtype=np.float64)
    sum_sq = np.zeros((V2_IN_CH, GUITAR_N_MELS), dtype=np.float64)
    for p in paths:
        with np.load(p) as d:
            feat = d["feat"].astype(np.float64)
        total_frames += feat.shape[1]
        sum_vec += feat.sum(axis=1)
        sum_sq += (feat * feat).sum(axis=1)
    mean = (sum_vec / max(1, total_frames)).astype(np.float32)
    var = np.maximum(sum_sq / max(1, total_frames) - mean.astype(np.float64) ** 2, 1e-6)
    std = np.sqrt(var).astype(np.float32)
    GUITAR_V3_NORM_STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(GUITAR_V3_NORM_STATS_PATH, mean=mean, std=std)
    return mean, std


def main() -> None:
    parser = argparse.ArgumentParser(description="Train GuitarNetV3 on RB + GH/BandHero + HTDemucs 6s")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_V3_PATH)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--chunk-frames", type=int, default=600)
    parser.add_argument("--chunks-per-song", type=int, default=8)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--max-val-songs", type=int, default=140)
    parser.add_argument("--save-name", type=str, default="guitar_v3")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-epoch", type=int, default=0, help="Stop cleanly after this epoch number (for staged runs)")
    parser.add_argument("--recompute-stats", action="store_true")
    parser.add_argument("--status-file", type=Path, default=DEFAULT_STATUS_PATH)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    songs = manifest["songs"]
    train_songs = [s for s in songs if s["split"] == "train" and (GUITAR_V2_CACHE_DIR / f"{s['id']}.npz").is_file()]
    val_all = [s for s in songs if s["split"] == "val" and (GUITAR_V2_CACHE_DIR / f"{s['id']}.npz").is_file()]
    if not train_songs:
        raise RuntimeError(f"No cached v3 guitar songs in {GUITAR_V2_CACHE_DIR}")

    # Balance val between Rock Band and newly added GH/Band Hero pop/indie packs
    rb_val = [s for s in val_all if s["pack"] in ("RB1", "RB2", "RB3", "RB4", "GDRB", "LRB", "TBRB")]
    new_val = [s for s in val_all if s["pack"] not in ("RB1", "RB2", "RB3", "RB4", "GDRB", "LRB", "TBRB")]
    cap = args.max_val_songs if args.max_val_songs > 0 else len(val_all)
    n_new = min(len(new_val), max(40, cap // 2))
    n_rb = min(len(rb_val), cap - n_new)
    val_songs = rb_val[:n_rb] + new_val[:n_new]

    train_paths = [GUITAR_V2_CACHE_DIR / f"{s['id']}.npz" for s in train_songs]
    demucs_paths = sorted(DEMUCS_ADAPT_GUITAR_DIR.glob("*.npz")) if DEMUCS_ADAPT_GUITAR_DIR.is_dir() else []

    if GUITAR_V3_NORM_STATS_PATH.is_file() and not args.recompute_stats:
        with np.load(GUITAR_V3_NORM_STATS_PATH) as d:
            norm_mean, norm_std = d["mean"], d["std"]
    else:
        print("Computing Guitar v3 3-ch normalization stats across all packs + HTDemucs...", flush=True)
        norm_mean, norm_std = compute_guitar_v3_norm_stats(train_paths + demucs_paths, sample_songs=220)

    studio_entries = [(p, False) for p in train_paths]
    demucs_entries: list[tuple[Path, bool]] = []
    if demucs_paths:
        rep = max(1, int(round(0.39 * len(studio_entries) / len(demucs_paths))))
        for _ in range(rep):
            for dp in demucs_paths:
                demucs_entries.append((dp, True))
    all_entries = studio_entries + demucs_entries
    random.Random(42).shuffle(all_entries)

    bleed_paths = sorted(GUITAR_V2_BLEED_DIR.glob("*.npz")) if GUITAR_V2_BLEED_DIR.is_dir() else []
    print(
        f"[Guitar v3] Studio={len(studio_entries)} | Demucs_bank={len(demucs_paths)} "
        f"({len(demucs_entries)} entries = {100*len(demucs_entries)/max(1,len(all_entries)):.1f}%) | "
        f"Val={len(val_songs)} (RB={n_rb}, GH/BH={n_new})",
        flush=True,
    )

    train_ds = MixedGuitarV2Dataset(
        entries=all_entries,
        norm_mean=norm_mean,
        norm_std=norm_std,
        bleed_paths=bleed_paths,
        chunk_frames=args.chunk_frames,
        chunks_per_song=args.chunks_per_song,
        max_ram_cache=16,
    )
    train_sampler = WindowedSongBatchSampler(
        num_songs=len(all_entries),
        chunks_per_song=args.chunks_per_song,
        batch_size=args.batch_size,
        window_songs=16,
    )
    train_loader = DataLoader(train_ds, batch_sampler=train_sampler, num_workers=0, pin_memory=False)

    device = torch_directml.device()
    dev_name = torch_directml.device_name(0).strip().replace("\x00", "")
    model = GuitarNetV3(in_ch=V2_IN_CH, n_outputs=GUITAR_V2_NUM_OUTPUTS).to(device)
    pw_onset = torch.tensor(4.0, dtype=torch.float32, device=device)
    pw_sust = torch.tensor(2.0, dtype=torch.float32, device=device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4, foreach=False)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=1e-5)

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    last_ckpt = CHECKPOINTS_DIR / f"{args.save_name}_last.pt"
    best_ckpt = CHECKPOINTS_DIR / f"{args.save_name}_best.pt"
    hist_path = CHECKPOINTS_DIR / f"{args.save_name}_history.json"
    start_epoch = 1
    best_score = -1.0
    history = []

    if args.resume and last_ckpt.is_file():
        ckpt = torch.load(last_ckpt, map_location="cpu")
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch = ckpt["epoch"] + 1
        best_score = ckpt.get("best_score", -1.0)
        history = ckpt.get("history", [])

    val_items = []
    for s in val_songs:
        vp = GUITAR_V2_CACHE_DIR / f"{s['id']}.npz"
        evs = parse_guitar_chart_any(s)["events"]
        if evs:
            val_items.append((vp, evs))

    batches_per_epoch = len(train_loader)
    run_start = time.perf_counter()
    avg_ep_sec = None
    end_epoch = min(args.epochs, args.stop_epoch) if args.stop_epoch > 0 else args.epochs

    for epoch in range(start_epoch, end_epoch + 1):
        t0 = time.perf_counter()
        last_st = t0
        model.train()
        running_loss = 0.0
        steps = 0

        for x, y_on, y_su, y_mask, y_ch, y_st, y_d7 in tqdm(train_loader, desc=f"Guitar v3 Ep {epoch}/{args.epochs}"):
            x = x.to(device)
            y_on = y_on.to(device)
            y_su = y_su.to(device)
            y_mask = y_mask.to(device)
            y_ch = y_ch.to(device)
            y_st = y_st.to(device)
            y_d7 = y_d7.to(device)

            optimizer.zero_grad(set_to_none=True)
            l_on_h, l_su_h, l_ch_h, l_st_h, l_d7_h = model(x)
            l_on = gpu_bce_with_logits(l_on_h, y_on, pos_weight=pw_onset)
            l_su = gpu_bce_with_logits(l_su_h, y_su, pos_weight=pw_sust)
            ce_ch = _masked_ce(l_ch_h, y_ch, y_mask)
            ce_st = _masked_ce(l_st_h, y_st, y_mask)
            ce_d7 = _masked_ce(l_d7_h, y_d7, y_mask)
            loss = 1.5 * l_on + 0.6 * l_su + 1.0 * ce_ch + 1.2 * ce_st + 1.2 * ce_d7

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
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
                    "mode": "guitar", "run_name": args.save_name, "device": dev_name,
                    "phase": "training", "phase_badge": f"Guitar v3 ({epoch}/{args.epochs})",
                    "overall_pct": ov_frac * 100.0,
                    "overall_label": f"Entrenando Guitarra v3 (Conformer-TCN + GH5/BandHero) · Época {epoch}/{args.epochs}",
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
        for vp, evs in val_items:
            with np.load(vp) as d:
                feat = d["feat"].astype(np.float32)
            x_norm = (feat - norm_mean[:, None, :]) / (norm_std[:, None, :] + 1e-5)
            song_probs.append(predict_guitar_v2_probs(model, x_norm, device))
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
            f"[GtrV3 Ep {epoch:02d}] {dt:.1f}s | loss={train_loss:.4f} | score={score:.4f} | "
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
            "norm_mean": norm_mean,
            "norm_std": norm_std,
            "history": history,
        }
        torch.save(state, last_ckpt)
        if score > best_score:
            best_score = score
            torch.save(state, best_ckpt)
            print(f"  -> Saved new best Guitar v3 checkpoint: {best_ckpt} (score={best_score:.4f})", flush=True)

    print(f"[Guitar v3] Training complete! Best score={best_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
