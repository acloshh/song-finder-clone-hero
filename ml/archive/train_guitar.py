"""Train GuitarTCN on Rock Band 1-4 cached dual-channel spectrograms using AMD RX 6600 (DirectML)."""
import argparse
import gc
import json
from pathlib import Path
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
    GUITAR_BLEED_DIR,
    GUITAR_CACHE_DIR,
    GUITAR_FPS,
    GUITAR_NORM_STATS_PATH,
    GUITAR_NUM_TARGETS,
    MANIFEST_PATH,
)
from guitar_dataset import (
    RockBandGuitarDataset,
    compute_guitar_norm_stats,
    compute_guitar_pos_weights,
    load_full_guitar_for_eval,
)
from guitar_decoder import evaluate_guitar_predictions, tune_guitar_onset_threshold
from guitar_model import GuitarTCN
from train import DEFAULT_STATUS_PATH, write_status


def guitar_composite_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pos_weights: torch.Tensor,
    onset_boost: torch.Tensor,
) -> torch.Tensor:
    """DML-native BCE loss emphasizing frets, chords, and contour direction right at note onsets."""
    log_weight = 1.0 + (pos_weights.view(1, 1, -1) - 1.0) * targets
    per_elem = (1.0 - targets) * logits + log_weight * (
        torch.log1p(torch.exp(-logits.abs())) + torch.clamp(-logits, min=0)
    )
    frame_w = 1.0 + targets[:, :, 0:1] * onset_boost.view(1, 1, -1)
    return (per_elem * frame_w).mean()


@torch.no_grad()
def predict_guitar_probs(
    model: GuitarTCN,
    x_norm: np.ndarray,
    device: torch.device,
    chunk_frames: int = 1600,
    overlap: int = 128,
) -> np.ndarray:
    """Overlap-windowed full-song inference returning (T, 11) probabilities."""
    total_t = x_norm.shape[1]
    if total_t == 0:
        return np.zeros((0, GUITAR_NUM_TARGETS), dtype=np.float32)

    out = np.zeros((total_t, GUITAR_NUM_TARGETS), dtype=np.float32)
    stride = max(1, chunk_frames - 2 * overlap)
    start = 0
    while start < total_t:
        end = min(total_t, start + chunk_frames)
        win = x_norm[:, start:end, :]
        pad_t = 0
        if win.shape[1] < 64:
            pad_t = 64 - win.shape[1]
            win = np.pad(win, ((0, 0), (0, pad_t), (0, 0)), mode="edge")
        xt = torch.from_numpy(win).unsqueeze(0).to(device)
        probs = torch.sigmoid(model(xt)).squeeze(0).cpu().numpy()
        if pad_t:
            probs = probs[:-pad_t]

        keep_lo = 0 if start == 0 else overlap
        keep_hi = probs.shape[0] if end == total_t else probs.shape[0] - overlap
        out[start + keep_lo : start + keep_hi] = probs[keep_lo:keep_hi]
        if end == total_t:
            break
        start += stride
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Train GuitarTCN on DirectML")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--cache-dir", type=Path, default=GUITAR_CACHE_DIR)
    parser.add_argument("--bleed-dir", type=Path, default=GUITAR_BLEED_DIR)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--chunk-frames", type=int, default=400)
    parser.add_argument("--chunks-per-song", type=int, default=14)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-val-songs", type=int, default=120)
    parser.add_argument("--spread-sigma", type=float, default=0.75)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save-name", type=str, default="guitar_v1")
    parser.add_argument("--status-file", type=Path, default=DEFAULT_STATUS_PATH)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    songs = manifest["songs"]
    train_paths = [
        args.cache_dir / f"{s['id']}.npz"
        for s in songs
        if s["split"] == "train" and (args.cache_dir / f"{s['id']}.npz").is_file()
    ]
    val_paths = [
        args.cache_dir / f"{s['id']}.npz"
        for s in songs
        if s["split"] == "val" and (args.cache_dir / f"{s['id']}.npz").is_file()
    ]
    if args.max_val_songs > 0:
        val_paths = val_paths[: args.max_val_songs]
    if not train_paths:
        raise RuntimeError("No cached guitar songs found in " + str(args.cache_dir))

    if not val_paths:
        val_paths = train_paths[:2]
    bleed_paths = sorted(args.bleed_dir.glob("*.npz")) if args.bleed_dir.is_dir() else []

    if GUITAR_NORM_STATS_PATH.is_file():
        with np.load(GUITAR_NORM_STATS_PATH) as d:
            norm_mean, norm_std = d["mean"], d["std"]
    else:
        print("Computing guitar normalization stats...", flush=True)
        norm_mean, norm_std = compute_guitar_norm_stats(train_paths)

    pos_weights_np = compute_guitar_pos_weights(train_paths)
    print(f"Train guitar songs: {len(train_paths)} | Val: {len(val_paths)} | Bleed bank: {len(bleed_paths)}", flush=True)
    print("Pos weights:", [round(float(w), 2) for w in pos_weights_np], flush=True)

    train_ds = RockBandGuitarDataset(
        train_paths,
        norm_mean=norm_mean,
        norm_std=norm_std,
        chunk_frames=args.chunk_frames,
        chunks_per_song=args.chunks_per_song,
        spread_sigma=args.spread_sigma,
        augment=True,
        bleed_paths=bleed_paths,
        max_ram_cache=16,
    )
    train_sampler = WindowedSongBatchSampler(
        num_songs=len(train_paths),
        chunks_per_song=args.chunks_per_song,
        batch_size=args.batch_size,
        window_songs=16,
    )
    train_loader = DataLoader(
        train_ds,
        batch_sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=False,
    )

    device = torch_directml.device()
    dev_name = torch_directml.device_name(0).strip().replace("\x00", "")
    print(f"Using device: {device} ({dev_name})", flush=True)

    model = GuitarTCN(in_ch=2, n_targets=GUITAR_NUM_TARGETS).to(device)
    pos_weight_t = torch.from_numpy(pos_weights_np).to(device)
    onset_boost_t = torch.tensor([0.0, 3.0, 0.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0], dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, foreach=False)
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
        print(f"Resumed guitar from epoch {ckpt['epoch']} (best_score={best_score:.4f})", flush=True)

    batches_per_epoch = len(train_loader)
    run_start = time.perf_counter()
    avg_epoch_sec = None

    write_status(
        args.status_file,
        {
            "mode": "guitar",
            "run_name": args.save_name,
            "device": dev_name,
            "phase": "training",
            "phase_badge": f"Entrenando Guitarra ({start_epoch}/{args.epochs})",
            "overall_pct": 0.0,
            "overall_label": f"Entrenamiento Guitarra: Época {start_epoch} de {args.epochs}",
            "phase_pct": 0.0,
            "phase_label": f"Época {start_epoch}/{args.epochs} · Iniciando...",
            "epoch": start_epoch,
            "total_epochs": args.epochs,
            "elapsed_sec": 0.0,
            "eta_sec": None,
            "steps_per_sec": 0.0,
            "train_loss": None,
            "best_score": max(0.0, best_score),
            "history": history,
        },
    )

    try:
        for epoch in range(start_epoch, args.epochs + 1):
            t0 = time.perf_counter()
            last_status_t = t0
            model.train()
            running_loss = 0.0
            steps = 0
            print_every = max(1, batches_per_epoch // 10)
            pbar = tqdm(train_loader, desc=f"Guitar Epoch {epoch}/{args.epochs}")

            for x, y in pbar:
                x = x.to(device)
                y = y.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(x)
                loss = guitar_composite_loss(logits, y, pos_weight_t, onset_boost_t)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                running_loss += float(loss.detach().cpu())
                steps += 1

                now = time.perf_counter()
                if steps % 10 == 0:
                    pbar.set_postfix(loss=f"{running_loss / steps:.4f}")
                if steps % print_every == 0 or steps == batches_per_epoch:
                    sps = steps / max(1e-3, now - t0)
                    print(
                        f"  [Gtr Ep {epoch}/{args.epochs}] {steps}/{batches_per_epoch} "
                        f"({100.0 * steps / batches_per_epoch:.0f}%) | loss={running_loss / steps:.4f} | {sps:.2f} b/s",
                        flush=True,
                    )

                if now - last_status_t >= 3.0 or steps == batches_per_epoch:
                    last_status_t = now
                    elapsed = now - run_start
                    ep_elapsed = now - t0
                    sps = steps / max(1e-3, ep_elapsed)
                    ep_frac = steps / max(1, batches_per_epoch)
                    overall_frac = ((epoch - 1) + 0.90 * ep_frac) / max(1, args.epochs)
                    if avg_epoch_sec is not None:
                        eta = ((args.epochs - epoch) + (1.0 - 0.90 * ep_frac)) * avg_epoch_sec
                    elif steps >= 15:
                        est_ep = (batches_per_epoch / sps) + 55.0
                        eta = (est_ep - ep_elapsed) + (args.epochs - epoch) * est_ep
                    else:
                        eta = None

                    write_status(
                        args.status_file,
                        {
                            "mode": "guitar",
                            "run_name": args.save_name,
                            "device": dev_name,
                            "phase": "training",
                            "phase_badge": f"Entrenando Guitarra ({epoch}/{args.epochs})",
                            "overall_pct": overall_frac * 100.0,
                            "overall_label": f"Entrenamiento Guitarra: Época {epoch} de {args.epochs}",
                            "phase_pct": ep_frac * 100.0,
                            "phase_label": f"Época {epoch}/{args.epochs} · Batch {steps}/{batches_per_epoch}",
                            "epoch": epoch,
                            "total_epochs": args.epochs,
                            "elapsed_sec": elapsed,
                            "eta_sec": eta,
                            "steps_per_sec": sps,
                            "train_loss": running_loss / steps,
                            "best_score": max(0.0, best_score),
                            "history": history,
                        },
                    )

            scheduler.step()
            train_loss = running_loss / max(1, steps)

            model.eval()
            song_probs, song_refs = [], []
            n_val = len(val_paths)
            for v_idx, val_p in enumerate(val_paths, 1):
                x_norm, refs = load_full_guitar_for_eval(val_p, norm_mean, norm_std)
                song_probs.append(predict_guitar_probs(model, x_norm, device))
                song_refs.append(refs)
                del x_norm
                if v_idx % 10 == 0 or v_idx == n_val:
                    v_frac = v_idx / max(1, n_val)
                    ov_frac = ((epoch - 1) + 0.90 + 0.10 * v_frac) / max(1, args.epochs)
                    write_status(
                        args.status_file,
                        {
                            "mode": "guitar",
                            "run_name": args.save_name,
                            "device": dev_name,
                            "phase": "validating",
                            "phase_badge": f"Validando Guitarra ({epoch}/{args.epochs})",
                            "overall_pct": ov_frac * 100.0,
                            "overall_label": f"Entrenamiento Guitarra: Época {epoch} de {args.epochs}",
                            "phase_pct": v_frac * 100.0,
                            "phase_label": f"Validando época {epoch}: {v_idx}/{n_val} canciones",
                            "epoch": epoch,
                            "total_epochs": args.epochs,
                            "elapsed_sec": time.perf_counter() - run_start,
                            "eta_sec": ((args.epochs - epoch) * avg_epoch_sec) if avg_epoch_sec else None,
                            "steps_per_sec": steps / max(1e-3, time.perf_counter() - t0),
                            "train_loss": train_loss,
                            "best_score": max(0.0, best_score),
                            "history": history,
                        },
                    )

            onset_th = tune_guitar_onset_threshold(song_probs, song_refs, fps=GUITAR_FPS)
            metrics = evaluate_guitar_predictions(song_probs, song_refs, onset_th=onset_th, fps=GUITAR_FPS)
            del song_probs, song_refs
            gc.collect()

            score = (
                0.45 * metrics["onset_f1"]
                + 0.25 * metrics["chord_f1"]
                + 0.15 * metrics["dir_acc"]
                + 0.15 * metrics["sustain_f1"]
            )
            dt = time.perf_counter() - t0
            avg_epoch_sec = dt if avg_epoch_sec is None else 0.7 * avg_epoch_sec + 0.3 * dt

            print(
                f"[Gtr Epoch {epoch:02d}] {dt:.1f}s | loss={train_loss:.4f} | score={score:.4f} | "
                f"OnsetF1={metrics['onset_f1']:.4f} | ChordF1={metrics['chord_f1']:.4f} | "
                f"SustF1={metrics['sustain_f1']:.4f} | DirAcc={metrics['dir_acc']:.4f} | FretJacc={metrics['fret_jaccard']:.4f}",
                flush=True,
            )

            record = {
                "epoch": epoch,
                "time_sec": round(dt, 1),
                "train_loss": round(train_loss, 5),
                "score": round(score, 4),
                "onset_th": onset_th,
                "metrics": metrics,
            }
            history.append(record)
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
                print(f"  -> Saved best guitar checkpoint to {best_ckpt} (score={best_score:.4f})", flush=True)

            write_status(
                args.status_file,
                {
                    "mode": "guitar",
                    "run_name": args.save_name,
                    "device": dev_name,
                    "phase": "training",
                    "phase_badge": f"Época {epoch}/{args.epochs} completa",
                    "overall_pct": (epoch / max(1, args.epochs)) * 100.0,
                    "overall_label": f"Entrenamiento Guitarra: {epoch}/{args.epochs} épocas",
                    "phase_pct": 100.0,
                    "phase_label": f"Época {epoch} finalizada (Score={score:.4f})",
                    "epoch": epoch,
                    "total_epochs": args.epochs,
                    "elapsed_sec": time.perf_counter() - run_start,
                    "eta_sec": (args.epochs - epoch) * avg_epoch_sec,
                    "steps_per_sec": steps / max(1e-3, dt),
                    "train_loss": train_loss,
                    "best_score": best_score,
                    "history": history,
                },
            )
    except Exception as exc:
        write_status(
            args.status_file,
            {
                "mode": "guitar",
                "run_name": args.save_name,
                "device": dev_name,
                "phase": "error",
                "phase_badge": f"Error: {exc}",
                "overall_pct": 0.0,
                "phase_pct": 0.0,
                "phase_label": str(exc),
                "elapsed_sec": time.perf_counter() - run_start,
                "best_score": max(0.0, best_score),
                "history": history,
            },
        )
        raise


if __name__ == "__main__":
    main()
