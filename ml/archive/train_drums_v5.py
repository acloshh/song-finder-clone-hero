"""Train DrumTransformerV5 (7-ch native DrumSep + Strided Temporal Transformer) on massive 8-class Pro Drums."""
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
from drums_v4_model import DRUMS_V4_IN_CH
from drums_v5_model import DrumTransformerV5
from guitar_config import DRUMS_V4_CACHE_DIR, DRUMS_V5_NORM_STATS_PATH, MANIFEST_V5_PATH
from metrics import evaluate_predictions
from midi_parser import events_to_frame_targets
from train import DEFAULT_STATUS_PATH, write_status
from train_drums_v4 import compute_v4_pos_weights, tune_thresholds_tom_safe


def compute_drums_v5_norm_stats(paths: list[Path], sample_songs: int = 240, seed: int = 505) -> tuple[np.ndarray, np.ndarray]:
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
    DRUMS_V5_NORM_STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(DRUMS_V5_NORM_STATS_PATH, mean=mean, std=std)
    return mean, std


class DrumsV5Dataset(Dataset):
    """8-second (800-frame) multi-bar 7-channel DrumSep Pro Drums dataset."""

    def __init__(
        self,
        entries: list[tuple[Path, bool]],
        mean: np.ndarray,
        std: np.ndarray,
        chunk_frames: int = 800,
        chunks_per_song: int = 4,
        max_ram_cache: int = 64,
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
            self._rng = np.random.default_rng(5051)
        return self._rng

    def _load(self, path: Path):
        if path in self._ram:
            self._ram.move_to_end(path)
            return self._ram[path]
        try:
            with np.load(path) as d:
                item = (
                    d["feat"].astype(np.float16),
                    d["event_frames"].astype(np.int32),
                    d["event_classes"].astype(np.uint8),
                )
        except Exception as exc:
            print(f"[DrumsV5 WARN] Skipping corrupt cache {path.name}: {exc}", flush=True)
            item = (
                np.zeros((DRUMS_V4_IN_CH, self.chunk_frames, N_MELS), dtype=np.float16),
                np.zeros(0, dtype=np.int32),
                np.zeros(0, dtype=np.uint8),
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
            feat = feat + (float(rng.uniform(-0.7, 0.7)) * axis)[None, None, :]
        if rng.random() < 0.75:
            feat = feat + float(rng.uniform(-1.1, 1.1))
        if rng.random() < 0.65:
            feat[1:] = feat[1:] + rng.uniform(-0.40, 0.40, size=(DRUMS_V4_IN_CH - 1, 1, 1)).astype(np.float32)
        if rng.random() < 0.12:
            dc = int(rng.integers(1, DRUMS_V4_IN_CH))
            feat[dc] = float(feat[dc].mean())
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


def tom_safe_bce_with_logits(
    logits: torch.Tensor,
    target: torch.Tensor,
    pos_weight: torch.Tensor,
    tom_neg: torch.Tensor,
    is_tom_mask: torch.Tensor,
) -> torch.Tensor:
    """BCE with extra negative weight on tom frames & zero-tom chunks to eliminate phantom toms."""
    loss_pos = pos_weight.view(1, 1, -1) * target * torch.log1p(torch.exp(-logits.clamp(min=-20.0, max=20.0)))
    has_cls = (target.amax(dim=1, keepdim=True) > 0.25).to(logits.dtype)
    neg_w = tom_neg + 0.30 * is_tom_mask * (1.0 - has_cls)
    loss_neg = neg_w * (1.0 - target) * torch.log1p(torch.exp(logits.clamp(min=-20.0, max=20.0)))
    return (loss_pos + loss_neg).mean()


@torch.no_grad()
def predict_drums_v5_probs(model: DrumTransformerV5, x_norm: np.ndarray, device: torch.device, chunk_frames: int = 1600, overlap: int = 128) -> np.ndarray:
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
        probs = torch.sigmoid(model(torch.from_numpy(win).unsqueeze(0).to(device))).squeeze(0).cpu().numpy()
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
    parser = argparse.ArgumentParser(description="Train DrumTransformerV5 (7-ch + Strided Transformer) on Pro Drums 8-class")
    parser.add_argument("--cache-dir", type=Path, default=DRUMS_V4_CACHE_DIR)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_V5_PATH)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--chunk-frames", type=int, default=800)
    parser.add_argument("--chunks-per-song", type=int, default=4)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--save-name", type=str, default="drums_pro_v5")
    parser.add_argument("--status-file", type=Path, default=DEFAULT_STATUS_PATH)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    split_by_id = {s["id"]: s["split"] for s in manifest["songs"]}

    all_npz = sorted(args.cache_dir.glob("*.npz"))
    train_studio, train_sep, val_files = [], [], []
    for p in all_npz:
        sp = split_by_id.get(p.stem)
        if sp == "test":
            continue
        with np.load(p) as d:
            is_d = bool(d["is_demucs"])
            is_c = bool(d["is_community"])
            sp_f = sp or str(d["split"])
        if sp_f == "val":
            val_files.append(p)
        elif sp_f == "train":
            if is_d or is_c:
                train_sep.append((p, is_d))
            else:
                train_studio.append((p, False))

    # Balance Studio (~1300) vs RealSep/Comm/CSC (~2x oversampled so domain generalizes well)
    train_entries = list(train_studio) + list(train_sep) * 2
    random.Random(505).shuffle(train_entries)

    all_train_paths = [p for p, _ in train_studio + train_sep]
    print(f"[Train Drums v5] Studio={len(train_studio)} | RealSep/Comm/CSC={len(train_sep)} (x2) | Val={len(val_files)}", flush=True)

    mean, std = compute_drums_v5_norm_stats(all_train_paths)
    pos_w_np = compute_v4_pos_weights(all_train_paths)
    print("Mean pos_weights:", [round(float(x), 2) for x in pos_w_np], flush=True)

    train_ds = DrumsV5Dataset(train_entries, mean, std, chunk_frames=args.chunk_frames, chunks_per_song=args.chunks_per_song)
    sampler = WindowedSongBatchSampler(len(train_entries), args.chunks_per_song, args.batch_size, seed=505)
    train_loader = DataLoader(train_ds, batch_sampler=sampler, num_workers=0)

    device = torch_directml.device()
    model = DrumTransformerV5().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"DrumTransformerV5 params={n_params:,} | device=DirectML RX 6600 | chunk={args.chunk_frames}", flush=True)

    pos_w = torch.from_numpy(pos_w_np).to(device)
    tom_neg = torch.tensor([1.0, 1.0, 1.0, 1.35, 1.0, 1.35, 1.0, 1.40], device=device, dtype=torch.float32).view(1, 1, -1)
    is_tom_mask = torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0], device=device, dtype=torch.float32).view(1, 1, -1)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    warmup = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.25, end_factor=1.0, total_iters=1)
    cos = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs - 1), eta_min=2e-5)
    sched = torch.optim.lr_scheduler.SequentialLR(opt, schedulers=[warmup, cos], milestones=[1])

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    best_score = -1.0
    history = []
    t_start = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        tot_loss = 0.0
        n_b = 0
        for xb, yb in tqdm(train_loader, desc=f"Drums v5 Ep {ep}/{args.epochs}", leave=False):
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = tom_safe_bce_with_logits(model(xb), yb, pos_w, tom_neg, is_tom_mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            tot_loss += float(loss.detach().cpu())
            n_b += 1
        sched.step()
        avg_loss = tot_loss / max(1, n_b)

        model.eval()
        val_probs, val_refs = [], []
        for p in val_files:
            with np.load(p) as d:
                feat = d["feat"].astype(np.float32)
                ev_f = d["event_frames"].astype(np.int32)
                ev_c = d["event_classes"].astype(np.uint8)
            x_norm = ((feat - mean[:, None, :]) / (std[:, None, :] + 1e-5)).astype(np.float32, copy=False)
            val_probs.append(predict_drums_v5_probs(model, x_norm, device))
            val_refs.append([np.asarray([f / FPS for f, c in zip(ev_f, ev_c) if c == ci], dtype=np.float64) for ci in range(NUM_CLASSES)])

        ths = tune_thresholds_tom_safe(val_probs, val_refs, fps=FPS, min_tom_prec=0.58)
        metrics = evaluate_predictions(val_probs, val_refs, ths, fps=FPS)
        score = round(0.55 * metrics["macro_f1"] + 0.45 * metrics["micro_f1"], 4)
        ep_sec = time.perf_counter() - ep_t0

        per_cls = " | ".join(f"{c}:{metrics['per_class'][c]['f1']:.3f}" for c in DRUM_CLASSES)
        print(f"Ep {ep:02d}/{args.epochs} ({ep_sec:.1f}s) loss={avg_loss:.4f} score={score:.4f} Macro={metrics['macro_f1']:.4f} Micro={metrics['micro_f1']:.4f} | {per_cls}", flush=True)

        history.append({"epoch": ep, "loss": round(avg_loss, 4), "score": score, "macro_f1": metrics["macro_f1"], "micro_f1": metrics["micro_f1"]})
        if score > best_score:
            best_score = score
            torch.save({"epoch": ep, "model_state": model.state_dict(), "thresholds": ths, "val_metrics": metrics, "best_score": best_score}, CHECKPOINTS_DIR / f"{args.save_name}_best.pt")

        elapsed = time.perf_counter() - t_start
        eta = (elapsed / ep) * (args.epochs - ep)
        write_status(args.status_file, {
            "mode": "drums_v5_train",
            "run_name": args.save_name,
            "device": "RX 6600 DirectML",
            "phase": "training_drums_v5",
            "phase_badge": f"Drums Transformer v5 (Ep {ep}/{args.epochs})",
            "overall_pct": 100.0 * ep / args.epochs,
            "overall_label": f"Best Score={best_score:.4f} | Macro={metrics['macro_f1']:.4f} Micro={metrics['micro_f1']:.4f}",
            "phase_pct": 100.0 * ep / args.epochs,
            "phase_label": per_cls,
            "elapsed_sec": elapsed,
            "eta_sec": eta,
            "history": history,
        })
        gc.collect()

    print(f"[Train Drums v5] Done! Best score={best_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
