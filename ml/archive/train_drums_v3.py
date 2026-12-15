"""Fine-tune DrumTCN (drums_pro_v3) on ALL RB1-4/GDRB/LRB/TBRB + Masked GH5/WT/BandHero + Real-Demucs."""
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

from config import CACHE_DIR, CHECKPOINTS_DIR, DRUM_CLASSES, FPS, N_MELS, NUM_CLASSES
from dataset import WindowedSongBatchSampler, compute_pos_weights, load_full_song_for_eval
from guitar_config import DEMUCS_ADAPT_DRUMS_DIR, MANIFEST_V3_PATH
from metrics import evaluate_predictions, tune_thresholds
from midi_parser import events_to_frame_targets
from model import DrumTCN
from train import BLEED_DIR, DEFAULT_STATUS_PATH, predict_song_probs, write_status


def masked_gpu_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    class_mask: torch.Tensor,  # (B, 8)
    pos_weight: torch.Tensor,  # (8,)
) -> torch.Tensor:
    """Numerically stable masked BCEWithLogits using pure DML-native elementwise ops."""
    log_weight = 1.0 + (pos_weight - 1.0) * targets
    loss = (1.0 - targets) * logits + log_weight * (
        torch.log1p(torch.exp(-logits.abs())) + torch.clamp(-logits, min=0)
    )
    m = class_mask.unsqueeze(1)  # (B, 1, 8)
    return (loss * m).sum() / (m.sum() * logits.shape[1] + 1.0)


class MaskedMixedDrumDatasetV3(Dataset):
    """Mixes RB Pro (all 8 classes), GH5 (masked kick/snare/floor_tom), and Real-Demucs slices."""

    def __init__(
        self,
        entries: list[tuple[Path, bool]],  # (npz_path, is_real_demucs)
        norm_mean: np.ndarray,
        norm_std: np.ndarray,
        bleed_paths: list[Path],
        chunk_frames: int = 400,
        chunks_per_song: int = 6,
        spread_sigma: float = 0.75,
        fps: float = FPS,
        max_ram_cache: int = 48,
    ):
        self.entries = list(entries)
        self.mean = norm_mean.astype(np.float32)
        self.std = norm_std.astype(np.float32)
        self.bleed_paths = [Path(p) for p in bleed_paths]
        self.chunk_frames = int(chunk_frames)
        self.chunks_per_song = int(chunks_per_song)
        self.spread_sigma = float(spread_sigma)
        self.fps = float(fps)
        self.max_ram_cache = int(max_ram_cache)
        self._ram: OrderedDict[Path, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = OrderedDict()
        self._bleed_ram: OrderedDict[Path, np.ndarray] = OrderedDict()
        self._rng = None

    def _get_rng(self) -> np.random.Generator:
        if self._rng is None:
            self._rng = np.random.default_rng(777)
        return self._rng

    def _load(self, path: Path):
        if path in self._ram:
            self._ram.move_to_end(path)
            return self._ram[path]
        with np.load(path) as d:
            cm = d["class_mask"].astype(np.float32) if "class_mask" in d.files else np.ones(NUM_CLASSES, dtype=np.float32)
            item = (
                d["mel"].astype(np.float16),
                d["event_frames"].astype(np.int32),
                d["event_classes"].astype(np.uint8),
                cm,
            )
        if self.max_ram_cache > 0:
            self._ram[path] = item
            if len(self._ram) > self.max_ram_cache:
                self._ram.popitem(last=False)
        return item

    def _load_bleed(self, path: Path) -> np.ndarray:
        if path in self._bleed_ram:
            self._bleed_ram.move_to_end(path)
            return self._bleed_ram[path]
        with np.load(path) as d:
            mel = d["mel"].astype(np.float16)
        if mel.shape[0] > 3000:
            mid = (mel.shape[0] - 3000) // 2
            mel = mel[mid : mid + 3000].copy()
        self._bleed_ram[path] = mel
        if len(self._bleed_ram) > 64:
            self._bleed_ram.popitem(last=False)
        return mel

    def __len__(self) -> int:
        return len(self.entries) * self.chunks_per_song

    def _augment_studio(self, mel: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if self.bleed_paths and rng.random() < 0.55:
            bp = self.bleed_paths[int(rng.integers(0, len(self.bleed_paths)))]
            b = self._load_bleed(bp)
            s = int(rng.integers(0, max(1, b.shape[0] - mel.shape[0] + 1))) if b.shape[0] >= mel.shape[0] else 0
            sl = b[s : s + mel.shape[0]].astype(np.float32) if b.shape[0] >= mel.shape[0] else np.resize(b.astype(np.float32), mel.shape)
            db = float(rng.uniform(-24.0, -10.0))
            mel = np.logaddexp(mel, sl + np.float32(np.log(10.0 ** (db / 10.0))))
        if rng.random() < 0.70:
            axis = np.linspace(-1.0, 1.0, N_MELS, dtype=np.float32)
            mel = mel + (float(rng.uniform(-1.5, 1.5)) * axis + float(rng.uniform(-1.0, 1.0)) * (axis ** 2))[None, :]
        if rng.random() < 0.25:
            shift = -1 if rng.random() < 0.5 else 1
            sh = mel.copy()
            if shift == 1:
                sh[:, 21:] = mel[:, 20:-1]
            else:
                sh[:, 20:-1] = mel[:, 21:]
            mel = sh
        if rng.random() < 0.80:
            mel = mel + float(rng.uniform(-1.5, 1.5))
        return mel

    def _augment_demucs(self, mel: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if rng.random() < 0.50:
            axis = np.linspace(-1.0, 1.0, N_MELS, dtype=np.float32)
            mel = mel + (float(rng.uniform(-0.8, 0.8)) * axis)[None, :]
        if rng.random() < 0.70:
            mel = mel + float(rng.uniform(-1.0, 1.0))
        return mel

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        path, is_demucs = self.entries[idx // self.chunks_per_song]
        mel_full, ev_frames, ev_classes, class_mask = self._load(path)
        total_t = mel_full.shape[0]
        rng = self._get_rng()

        if total_t <= self.chunk_frames:
            start = 0
            mel = np.pad(mel_full.astype(np.float32), ((0, self.chunk_frames - total_t), (0, 0)), mode="edge")
        elif len(ev_frames) > 0 and rng.random() < 0.85:
            anchor = int(ev_frames[int(rng.integers(0, len(ev_frames)))])
            jitter = int(rng.integers(-self.chunk_frames + 32, -16))
            start = max(0, min(total_t - self.chunk_frames, anchor + jitter))
            mel = mel_full[start : start + self.chunk_frames].astype(np.float32)
        else:
            start = int(rng.integers(0, total_t - self.chunk_frames + 1))
            mel = mel_full[start : start + self.chunk_frames].astype(np.float32)

        mel = self._augment_demucs(mel, rng) if is_demucs else self._augment_studio(mel, rng)
        mel = (mel - self.mean[None, :]) / (self.std[None, :] + 1e-5)

        pad_ev = 4
        mask = (ev_frames >= start - pad_ev) & (ev_frames < start + self.chunk_frames + pad_ev)
        local_ev = [((int(f) - start) / self.fps, int(c)) for f, c in zip(ev_frames[mask], ev_classes[mask])]
        target = events_to_frame_targets(local_ev, num_frames=self.chunk_frames, fps=self.fps, spread_sigma_frames=self.spread_sigma)
        return (
            torch.from_numpy(mel.astype(np.float32, copy=False)).unsqueeze(0),
            torch.from_numpy(target),
            torch.from_numpy(class_mask),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Pro Drums v3 (masked RB+GH5 + Real-Demucs)")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_V3_PATH)
    parser.add_argument("--base-ckpt", type=Path, default=CHECKPOINTS_DIR / "drums_pro_v1_best.pt")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--chunk-frames", type=int, default=400)
    parser.add_argument("--chunks-per-song", type=int, default=6)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--max-val-songs", type=int, default=147)
    parser.add_argument("--save-name", type=str, default="drums_pro_v3")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--status-file", type=Path, default=DEFAULT_STATUS_PATH)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    songs = manifest["songs"]
    rb_train = [
        s for s in songs
        if s["split"] == "train" and s.get("drum_format") == "rb_pro" and (CACHE_DIR / f"{s['id']}.npz").is_file()
    ]
    gh_train = [
        s for s in songs
        if s["split"] == "train" and s.get("drum_format") == "gh5" and (CACHE_DIR / f"{s['id']}.npz").is_file()
    ]
    val_songs = [
        s for s in songs
        if s["split"] == "val" and s.get("drum_format") == "rb_pro" and (CACHE_DIR / f"{s['id']}.npz").is_file()
    ]
    if args.max_val_songs > 0:
        val_songs = val_songs[: args.max_val_songs]
    val_paths = [CACHE_DIR / f"{s['id']}.npz" for s in val_songs]

    # Natural 1x frequency (no aggressive tom oversampling!)
    studio_entries: list[tuple[Path, bool]] = [(CACHE_DIR / f"{s['id']}.npz", False) for s in (rb_train + gh_train)]
    demucs_paths = sorted(DEMUCS_ADAPT_DRUMS_DIR.glob("*.npz")) if DEMUCS_ADAPT_DRUMS_DIR.is_dir() else []
    demucs_entries: list[tuple[Path, bool]] = []
    if demucs_paths:
        rep = max(1, int(round(0.33 * len(studio_entries) / len(demucs_paths))))
        for _ in range(rep):
            for dp in demucs_paths:
                demucs_entries.append((dp, True))

    all_entries = studio_entries + demucs_entries
    random.Random(42).shuffle(all_entries)
    bleed_paths = sorted(BLEED_DIR.glob("*.npz")) if BLEED_DIR.is_dir() else []

    base_ckpt = torch.load(args.base_ckpt, map_location="cpu")
    norm_mean = np.asarray(base_ckpt["norm_mean"], dtype=np.float32)
    norm_std = np.asarray(base_ckpt["norm_std"], dtype=np.float32)
    pos_weights_np = compute_pos_weights(rb_train, fps=FPS, spread_sigma=0.75)

    print(
        f"[Drums v3] RB_train={len(rb_train)} GH5_masked={len(gh_train)} | Demucs_bank={len(demucs_paths)} "
        f"({len(demucs_entries)} entries = {100*len(demucs_entries)/max(1,len(all_entries)):.1f}%) | RB_Val={len(val_paths)}",
        flush=True,
    )

    train_ds = MaskedMixedDrumDatasetV3(
        entries=all_entries,
        norm_mean=norm_mean,
        norm_std=norm_std,
        bleed_paths=bleed_paths,
        chunk_frames=args.chunk_frames,
        chunks_per_song=args.chunks_per_song,
        spread_sigma=0.75,
        max_ram_cache=48,
    )
    train_sampler = WindowedSongBatchSampler(
        num_songs=len(all_entries),
        chunks_per_song=args.chunks_per_song,
        batch_size=args.batch_size,
        window_songs=24,
    )
    train_loader = DataLoader(train_ds, batch_sampler=train_sampler, num_workers=0, pin_memory=False)

    device = torch_directml.device()
    dev_name = torch_directml.device_name(0).strip().replace("\x00", "")
    model = DrumTCN(n_classes=NUM_CLASSES)
    model.load_state_dict(base_ckpt["model_state"])
    model = model.to(device)
    pos_weight_t = torch.from_numpy(pos_weights_np).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4, foreach=False)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=1e-5)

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

    batches_per_epoch = len(train_loader)
    run_start = time.perf_counter()
    avg_ep_sec = None

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.perf_counter()
        last_st = t0
        model.train()
        running_loss = 0.0
        steps = 0

        for x, y, cm in tqdm(train_loader, desc=f"Drums v3 Ep {epoch}/{args.epochs}"):
            x = x.to(device)
            y = y.to(device)
            cm = cm.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = masked_gpu_bce_with_logits(logits, y, cm, pos_weight_t)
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
                    "mode": "drums", "run_name": args.save_name, "device": dev_name,
                    "phase": "training", "phase_badge": f"Drums v3 ({epoch}/{args.epochs})",
                    "overall_pct": ov_frac * 100.0,
                    "overall_label": f"Entrenando Pro Drums v3 (RB + GH5 + HTDemucs) · Época {epoch}/{args.epochs}",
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
        for val_p in val_paths:
            x_norm, refs = load_full_song_for_eval(val_p, norm_mean, norm_std)
            song_probs.append(predict_song_probs(model, x_norm, device))
            song_refs.append(refs)
        thresholds = tune_thresholds(song_probs, song_refs, fps=FPS)
        metrics = evaluate_predictions(song_probs, song_refs, thresholds, fps=FPS)
        del song_probs, song_refs
        gc.collect()

        score = 0.5 * metrics["macro_f1"] + 0.5 * metrics["micro_f1"]
        dt = time.perf_counter() - t0
        avg_ep_sec = dt if avg_ep_sec is None else 0.7 * avg_ep_sec + 0.3 * dt
        f1s = " | ".join(f"{c}:{metrics['per_class'][c]['f1']:.3f}" for c in DRUM_CLASSES)
        print(f"[DrumsV3 Ep {epoch:02d}] {dt:.1f}s | loss={train_loss:.4f} | macro={metrics['macro_f1']:.4f} | micro={metrics['micro_f1']:.4f}\n  {f1s}", flush=True)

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
            "norm_mean": norm_mean,
            "norm_std": norm_std,
            "history": history,
        }
        torch.save(state, last_ckpt)
        if score > best_score:
            best_score = score
            torch.save(state, best_ckpt)
            print(f"  -> New best Drums v3 saved: {best_ckpt} (score={best_score:.4f})", flush=True)

    print(f"[Drums v3] Training complete! Best score={best_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
