"""Train DrumNetV4 (7-ch native DrumSep + Context Gate) exclusively on verified 8-class Pro Drums."""
from __future__ import annotations

import argparse
from collections import OrderedDict
import gc
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
try:
    import torch_directml
except ImportError:
    torch_directml = None
from tqdm import tqdm

from config import CHECKPOINTS_DIR, DRUM_CLASSES, FPS, N_MELS, NUM_CLASSES
from dataset import WindowedSongBatchSampler
from drums_v4_model import DRUMS_V4_IN_CH, DrumNetV4
from guitar_config import DRUMS_V4_CACHE_DIR, DRUMS_V4_NORM_STATS_PATH, MANIFEST_V4_PATH
from metrics import evaluate_predictions, _prf, pick_peaks, match_onsets, MIN_GAP_FRAMES
from midi_parser import events_to_frame_targets
from model import gpu_bce_with_logits
from train import DEFAULT_STATUS_PATH, write_status


def compute_drums_v4_norm_stats(paths: list[Path], sample_songs: int = 160, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = random.Random(seed)
    sel = rng.sample(paths, min(sample_songs, len(paths)))
    total_frames = 0
    s1 = np.zeros((DRUMS_V4_IN_CH, N_MELS), dtype=np.float64)
    s2 = np.zeros((DRUMS_V4_IN_CH, N_MELS), dtype=np.float64)
    for p in sel:
        with np.load(p) as d:
            feat = d["feat"].astype(np.float64)
        total_frames += feat.shape[1]
        s1 += feat.sum(axis=1)
        s2 += (feat * feat).sum(axis=1)
    mean = (s1 / max(1, total_frames)).astype(np.float32)
    var = np.maximum(s2 / max(1, total_frames) - mean.astype(np.float64) ** 2, 1e-6)
    std = np.sqrt(var).astype(np.float32)
    DRUMS_V4_NORM_STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(DRUMS_V4_NORM_STATS_PATH, mean=mean, std=std)
    return mean, std


def compute_v4_pos_weights(paths: list[Path]) -> np.ndarray:
    total_frames = 0.0
    pos = np.zeros(NUM_CLASSES, dtype=np.float64)
    for p in paths:
        with np.load(p) as d:
            total_frames += float(d["feat"].shape[1])
            cls = d["event_classes"]
        for c in range(NUM_CLASSES):
            pos[c] += float(np.sum(cls == c)) * 2.5
    weights = np.ones(NUM_CLASSES, dtype=np.float32)
    for c in range(NUM_CLASSES):
        pc = max(1.0, pos[c])
        nc = max(1.0, total_frames - pc)
        weights[c] = float(np.clip(np.sqrt(nc / pc), 1.5, 10.0))
    return weights


def tune_thresholds_tom_safe(
    song_probs_list: list[np.ndarray],
    song_refs_list: list[list[np.ndarray]],
    fps: float = FPS,
    min_tom_prec: float = 0.54,
) -> list[float]:
    """Grid-search thresholds maximizing F1 while keeping precision >= min_tom_prec on tom classes (3, 5, 7)."""
    grid = [round(0.20 + 0.05 * k, 2) for k in range(14)]  # 0.20 .. 0.85
    out = []
    for c in range(NUM_CLASSES):
        gap = MIN_GAP_FRAMES[c]
        best_th = 0.45
        best_f1 = -1.0
        fb_th, fb_f1 = 0.55, -1.0
        min_prec = float(min_tom_prec) if c in (3, 5, 7) else 0.0
        for th in grid:
            tp_c = fp_c = fn_c = 0
            for probs, refs in zip(song_probs_list, song_refs_list):
                preds = pick_peaks(probs[:, c], th, gap, fps=fps)
                tp, fp, fn = match_onsets(preds, refs[c], tolerance_sec=0.050)
                tp_c += tp
                fp_c += fp
                fn_c += fn
            prec, _, f1 = _prf(tp_c, fp_c, fn_c)
            if f1 > fb_f1:
                fb_f1, fb_th = f1, th
            if prec >= min_prec and f1 > best_f1:
                best_f1, best_th = f1, th
        out.append(best_th if best_f1 > 0.0 else fb_th)
    return out


class DrumsV4Dataset(Dataset):
    """7-channel DrumSep Pro Drums dataset with channel-aware augmentations."""

    def __init__(
        self,
        entries: list[tuple[Path, bool]],
        mean: np.ndarray,
        std: np.ndarray,
        chunk_frames: int = 450,
        chunks_per_song: int = 6,
        max_ram_cache: int = 24,
    ):
        self.entries = list(entries)
        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)
        self.chunk_frames = int(chunk_frames)
        self.chunks_per_song = int(chunks_per_song)
        self.max_ram_cache = int(max_ram_cache)
        self._ram: OrderedDict[Path, tuple[np.ndarray, np.ndarray, np.ndarray]] = OrderedDict()
        self._rng = None

    def _get_rng(self) -> np.random.Generator:
        if self._rng is None:
            self._rng = np.random.default_rng(1404)
        return self._rng

    def _load(self, path: Path):
        if path in self._ram:
            self._ram.move_to_end(path)
            return self._ram[path]
        with np.load(path) as d:
            item = (
                d["feat"].astype(np.float16),
                d["event_frames"].astype(np.int32),
                d["event_classes"].astype(np.uint8),
            )
        if self.max_ram_cache > 0:
            self._ram[path] = item
            if len(self._ram) > self.max_ram_cache:
                self._ram.popitem(last=False)
        return item

    def __len__(self) -> int:
        return len(self.entries) * self.chunks_per_song

    def _augment(self, feat: np.ndarray, is_demucs: bool, rng: np.random.Generator) -> np.ndarray:
        if rng.random() < 0.70:
            axis = np.linspace(-1.0, 1.0, N_MELS, dtype=np.float32)
            tilt = float(rng.uniform(-0.7, 0.7)) * axis
            feat = feat + tilt[None, None, :]
        if rng.random() < 0.75:
            feat = feat + float(rng.uniform(-1.1, 1.1))
        # Per-sub-stem gain jitter across Ch 1..6 (+-0.4 log units)
        if rng.random() < 0.65:
            jitter = rng.uniform(-0.40, 0.40, size=(DRUMS_V4_IN_CH - 1, 1, 1)).astype(np.float32)
            feat[1:] = feat[1:] + jitter
        # Occasional sub-stem dropout so Ch 0 keeps strong standalone backbone
        if rng.random() < 0.12:
            drop_c = int(rng.integers(1, DRUMS_V4_IN_CH))
            feat[drop_c] = float(feat[drop_c].mean())
        # Mild studio Ch 0 floor noise when studio slice
        if not is_demucs and rng.random() < 0.35:
            feat[0] = feat[0] + rng.normal(0.0, 0.15, size=feat[0].shape).astype(np.float32)
        return feat

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        path, is_demucs = self.entries[idx // self.chunks_per_song]
        feat_full, ev_f, ev_c = self._load(path)
        T = feat_full.shape[1]
        rng = self._get_rng()
        if T <= self.chunk_frames:
            start = 0
            feat = np.pad(feat_full.astype(np.float32), ((0, 0), (0, self.chunk_frames - T), (0, 0)), mode="edge")
        elif len(ev_f) > 0 and rng.random() < 0.85:
            anchor = int(ev_f[int(rng.integers(0, len(ev_f)))])
            jitter = int(rng.integers(-self.chunk_frames + 32, -16))
            start = max(0, min(T - self.chunk_frames, anchor + jitter))
            feat = feat_full[:, start : start + self.chunk_frames, :].astype(np.float32)
        else:
            start = int(rng.integers(0, T - self.chunk_frames + 1))
            feat = feat_full[:, start : start + self.chunk_frames, :].astype(np.float32)

        feat = self._augment(feat, is_demucs=is_demucs, rng=rng)
        feat = (feat - self.mean[:, None, :]) / (self.std[:, None, :] + 1e-5)

        mask = (ev_f >= start - 4) & (ev_f < start + self.chunk_frames + 4)
        local_ev = [((int(f) - start) / FPS, int(c)) for f, c in zip(ev_f[mask], ev_c[mask])]
        target = events_to_frame_targets(local_ev, num_frames=self.chunk_frames, fps=FPS, spread_sigma_frames=0.75)
        return torch.from_numpy(feat.astype(np.float32, copy=False)), torch.from_numpy(target)


@torch.no_grad()
def predict_drums_v4_probs(model: DrumNetV4, x_norm: np.ndarray, device: torch.device, chunk_frames: int = 1600, overlap: int = 100) -> np.ndarray:
    total_t = x_norm.shape[1]
    if total_t == 0:
        return np.zeros((0, NUM_CLASSES), dtype=np.float32)
    out = np.zeros((total_t, NUM_CLASSES), dtype=np.float32)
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
        k0 = 0 if start == 0 else overlap
        k1 = probs.shape[0] if end == total_t else probs.shape[0] - overlap
        out[start + k0 : start + k1] = probs[k0:k1]
        if end == total_t:
            break
        start += stride
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DrumNetV4 (7-ch native DrumSep Pro Drums)")
    parser.add_argument("--cache-dir", type=Path, default=DRUMS_V4_CACHE_DIR)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_V4_PATH)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--chunk-frames", type=int, default=450)
    parser.add_argument("--chunks-per-song", type=int, default=6)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--save-name", type=str, default="drums_pro_v4")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--status-file", type=Path, default=DEFAULT_STATUS_PATH)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    split_by_id = {s["id"]: s["split"] for s in manifest["songs"]}

    train_studio, train_sep, val_paths = [], [], []
    for p in sorted(args.cache_dir.glob("*.npz")):
        sid = p.stem
        sp = split_by_id.get(sid)
        if sp not in ("train", "val"):
            with np.load(p) as d:
                sp = str(d["split"]) if "split" in d.files else "train"
        if sp == "val":
            val_paths.append(p)
        elif sp == "train":
            with np.load(p) as d:
                is_dem = bool(d["is_demucs"]) if "is_demucs" in d.files else False
                is_comm = bool(d["is_community"]) if "is_community" in d.files else False
            if is_dem or is_comm:
                train_sep.append((p, is_dem))
            else:
                train_studio.append((p, False))

    if not (train_studio or train_sep):
        raise RuntimeError(f"No training slices in {args.cache_dir}")

    # Balance real-separated/community songs (~50%) vs studio RB slices
    all_train = list(train_studio)
    if train_sep:
        rep = max(1, int(round(max(len(train_studio), 1) / len(train_sep))))
        for _ in range(rep):
            all_train.extend(train_sep)
    random.Random(42).shuffle(all_train)

    all_paths = [p for p, _ in (train_studio + train_sep)]
    mean, std = compute_drums_v4_norm_stats(all_paths, sample_songs=180)
    pos_weights_np = compute_v4_pos_weights(all_paths)

    print(
        f"[Drums v4] Studio={len(train_studio)} | RealSep/Comm={len(train_sep)} (upsampled={len(all_train)-len(train_studio)}) | Val={len(val_paths)}",
        flush=True,
    )

    train_ds = DrumsV4Dataset(all_train, mean=mean, std=std, chunk_frames=args.chunk_frames, chunks_per_song=args.chunks_per_song, max_ram_cache=24)
    train_sampler = WindowedSongBatchSampler(num_songs=len(all_train), chunks_per_song=args.chunks_per_song, batch_size=args.batch_size, window_songs=18)
    train_loader = DataLoader(train_ds, batch_sampler=train_sampler, num_workers=0, pin_memory=False)

    device = torch_directml.device()
    dev_name = torch_directml.device_name(0).strip().replace("\x00", "")
    model = DrumNetV4(n_classes=NUM_CLASSES).to(device)
    pw_t = torch.from_numpy(pos_weights_np).to(device)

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
    for vp in val_paths:
        with np.load(vp) as d:
            feat = d["feat"].astype(np.float32)
            ev_f = d["event_frames"].astype(np.int32)
            ev_c = d["event_classes"].astype(np.uint8)
            fps = float(d["fps"]) if "fps" in d.files else FPS
        refs = [np.asarray([float(f) / fps for f, c in zip(ev_f, ev_c) if c == ci], dtype=np.float64) for ci in range(NUM_CLASSES)]
        x_norm = (feat - mean[:, None, :]) / (std[:, None, :] + 1e-5)
        val_items.append((x_norm, refs))

    batches_per_epoch = len(train_loader)
    run_start = time.perf_counter()
    avg_ep_sec = None

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.perf_counter()
        last_st = t0
        model.train()
        running_loss = 0.0
        steps = 0

        for x, y in tqdm(train_loader, desc=f"Drums v4 Ep {epoch}/{args.epochs}"):
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = gpu_bce_with_logits(logits, y, pos_weight=pw_t)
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
                    "mode": "drums_v4", "run_name": args.save_name, "device": dev_name,
                    "phase": "training", "phase_badge": f"Drums v4 ({epoch}/{args.epochs})",
                    "overall_pct": ov_frac * 100.0,
                    "overall_label": f"Entrenando Pro Drums v4 (7ch DrumSep Nativo) · Época {epoch}/{args.epochs}",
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
        for x_norm, refs in val_items:
            song_probs.append(predict_drums_v4_probs(model, x_norm, device))
            song_refs.append(refs)

        thresholds = tune_thresholds_tom_safe(song_probs, song_refs, fps=FPS)
        metrics = evaluate_predictions(song_probs, song_refs, thresholds, fps=FPS)
        del song_probs, song_refs
        gc.collect()

        score = 0.55 * metrics["macro_f1"] + 0.45 * metrics["micro_f1"]
        dt = time.perf_counter() - t0
        avg_ep_sec = dt if avg_ep_sec is None else 0.7 * avg_ep_sec + 0.3 * dt
        f1s = " | ".join(f"{c}:{metrics['per_class'][c]['f1']:.3f}" for c in DRUM_CLASSES)
        print(f"[DrumsV4 Ep {epoch:02d}] {dt:.1f}s | loss={train_loss:.4f} | macro={metrics['macro_f1']:.4f} | micro={metrics['micro_f1']:.4f}\n  {f1s}", flush=True)

        rec = {"epoch": epoch, "time_sec": round(dt, 1), "train_loss": round(train_loss, 5), "score": round(score, 4), "thresholds": thresholds, "metrics": metrics}
        history.append(rec)
        hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

        state = {
            "epoch": epoch,
            "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "best_score": max(best_score, score),
            "thresholds": thresholds,
            "metrics": metrics,
            "norm_mean": mean,
            "norm_std": std,
            "history": history,
        }
        torch.save(state, last_ckpt)
        if score > best_score:
            best_score = score
            torch.save(state, best_ckpt)
            print(f"  -> New best Drums v4 saved: {best_ckpt} (score={best_score:.4f})", flush=True)

    print(f"[Drums v4] Training complete! Best score={best_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
