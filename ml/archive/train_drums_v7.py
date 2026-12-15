"""Fine-tune DrumTransformerV5 -> drums_pro_v7 fixing floor_tom/tom2 confusion and HTDemucs domain gap."""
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
from train_drums_v5 import predict_drums_v5_probs

DEFAULT_BENCH_INDEX_PATH = Path(
    r"C:\Users\santi\.gemini\antigravity\brain\08ea58dc-1843-4431-89e6-af144cca4a8c\scratch\v7_bench_cache\index.json"
)
BLIND_SLICES = ("test_rb_legacy", "test_rb_diverse", "test_comm_legacy", "test_comm_diverse")


def load_blind_ids(index_path: Path) -> set[str]:
    if not index_path.is_file():
        return set()
    idx = json.loads(index_path.read_text(encoding="utf-8"))
    blind: set[str] = set()
    for sk in BLIND_SLICES:
        blind.update(idx.get(sk, []))
    return blind


class DrumsV7Dataset(Dataset):
    """7-channel DrumSep dataset with tom-focused anchoring and realistic HTDemucs bleed simulation."""

    def __init__(
        self,
        entries: list[tuple[Path, bool]],
        all_paths: list[Path],
        mean: np.ndarray,
        std: np.ndarray,
        chunk_frames: int = 800,
        chunks_per_song: int = 3,
        max_ram_cache: int = 64,
    ):
        self.entries = list(entries)
        self.all_paths = list(all_paths)
        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)
        self.chunk_frames = int(chunk_frames)
        self.chunks_per_song = int(chunks_per_song)
        self.max_ram_cache = int(max_ram_cache)
        self._ram: OrderedDict[Path, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = OrderedDict()
        self._bleed_ram: OrderedDict[Path, np.ndarray] = OrderedDict()
        self._rng = None

    def _get_rng(self) -> np.random.Generator:
        if self._rng is None:
            self._rng = np.random.default_rng(7071)
        return self._rng

    def _load(self, path: Path):
        if path in self._ram:
            self._ram.move_to_end(path)
            return self._ram[path]
        try:
            with np.load(path) as d:
                feat = d["feat"].astype(np.float16)
                ev_f = d["event_frames"].astype(np.int32)
                ev_c = d["event_classes"].astype(np.uint8)
            ft_frames = ev_f[ev_c == 7]
            t12_frames = ev_f[(ev_c == 3) | (ev_c == 5)]
            item = (feat, ev_f, ev_c, ft_frames, t12_frames)
        except Exception as exc:
            print(f"[DrumsV7 WARN] Skipping corrupt cache {path.name}: {exc}", flush=True)
            empty = np.zeros(0, dtype=np.int32)
            item = (
                np.zeros((DRUMS_V4_IN_CH, self.chunk_frames, N_MELS), dtype=np.float16),
                empty,
                np.zeros(0, dtype=np.uint8),
                empty,
                empty,
            )
        if self.max_ram_cache > 0:
            self._ram[path] = item
            if len(self._ram) > self.max_ram_cache:
                self._ram.popitem(last=False)
        return item

    def _load_bleed_ch0(self, path: Path) -> np.ndarray | None:
        if path in self._bleed_ram:
            self._bleed_ram.move_to_end(path)
            return self._bleed_ram[path]
        try:
            with np.load(path) as d:
                ch0 = d["feat"][0].astype(np.float16)
        except Exception:
            return None
        self._bleed_ram[path] = ch0
        if len(self._bleed_ram) > 64:
            self._bleed_ram.popitem(last=False)
        return ch0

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

        if not is_demucs:
            if self.all_paths and rng.random() < 0.45:
                bp = self.all_paths[int(rng.integers(0, len(self.all_paths)))]
                b0 = self._load_bleed_ch0(bp)
                if b0 is not None and len(b0) > 0:
                    if b0.shape[0] >= self.chunk_frames:
                        s = int(rng.integers(0, b0.shape[0] - self.chunk_frames + 1))
                        sl = b0[s : s + self.chunk_frames].astype(np.float32)
                    else:
                        reps = (self.chunk_frames + b0.shape[0] - 1) // b0.shape[0]
                        sl = np.tile(b0, (reps, 1))[: self.chunk_frames].astype(np.float32)
                    db = float(rng.uniform(-22.0, -11.0))
                    gain_log = np.float32(np.log(10.0 ** (db / 10.0)))
                    feat[0] = np.logaddexp(feat[0], sl + gain_log)
            if rng.random() < 0.45:
                feat[0] = feat[0] + rng.normal(0.0, 0.12, size=feat[0].shape).astype(np.float32)
                hf_tilt = np.zeros(N_MELS, dtype=np.float32)
                hf_tilt[-32:] = np.linspace(0.0, float(rng.uniform(-0.8, 0.0)), 32, dtype=np.float32)
                feat = feat + hf_tilt[None, None, :]
        return feat

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        path, is_demucs = self.entries[idx // self.chunks_per_song]
        feat_full, ev_f, ev_c, ft_frames, t12_frames = self._load(path)
        T = feat_full.shape[1]
        rng = self._get_rng()
        if T <= self.chunk_frames:
            start = 0
            feat = np.pad(feat_full.astype(np.float32), ((0, 0), (0, self.chunk_frames - T), (0, 0)), mode="edge")
        else:
            p_draw = rng.random()
            anchor = None
            if p_draw < 0.30 and len(ft_frames) > 0:
                anchor = int(ft_frames[int(rng.integers(0, len(ft_frames)))])
            elif p_draw < 0.45 and len(t12_frames) > 0:
                anchor = int(t12_frames[int(rng.integers(0, len(t12_frames)))])
            elif p_draw < 0.85 and len(ev_f) > 0:
                anchor = int(ev_f[int(rng.integers(0, len(ev_f)))])

            if anchor is not None:
                jitter = int(rng.integers(-self.chunk_frames + 32, -16))
                start = max(0, min(T - self.chunk_frames, anchor + jitter))
            else:
                start = int(rng.integers(0, T - self.chunk_frames + 1))
            feat = feat_full[:, start : start + self.chunk_frames, :].astype(np.float32)

        feat = self._augment(feat, is_demucs=is_demucs, rng=rng)
        feat = (feat - self.mean[:, None, :]) / (self.std[:, None, :] + 1e-5)
        mask = (ev_f >= start - 4) & (ev_f < start + self.chunk_frames + 4)
        local_ev = [((int(f) - start) / FPS, int(c)) for f, c in zip(ev_f[mask], ev_c[mask])]
        target = events_to_frame_targets(local_ev, num_frames=self.chunk_frames, fps=FPS, spread_sigma_frames=0.75)
        return torch.from_numpy(feat.astype(np.float32, copy=False)), torch.from_numpy(target)


def tom_disambig_bce_with_logits(
    logits: torch.Tensor,
    target: torch.Tensor,
    pos_weight: torch.Tensor,
    tom_neg: torch.Tensor,
    is_tom_mask: torch.Tensor,
) -> torch.Tensor:
    """Tom-safe BCE + explicit 3-way Tom Subclass Cross-Entropy (tom1 vs tom2 vs floor_tom)."""
    loss_pos = pos_weight.view(1, 1, -1) * target * torch.log1p(torch.exp(-logits.clamp(min=-20.0, max=20.0)))
    has_cls = (target.amax(dim=1, keepdim=True) > 0.25).to(logits.dtype)
    neg_w = tom_neg + 0.25 * is_tom_mask * (1.0 - has_cls)
    loss_neg = neg_w * (1.0 - target) * torch.log1p(torch.exp(logits.clamp(min=-20.0, max=20.0)))
    bce_loss = (loss_pos + loss_neg).mean()

    t_toms = target[:, :, [3, 5, 7]]
    l_toms = logits[:, :, [3, 5, 7]]
    tom_max = t_toms.amax(dim=-1)
    active = (tom_max > 0.45).to(logits.dtype)
    tom_probs = t_toms / (t_toms.sum(dim=-1, keepdim=True) + 1e-6)
    log_p = torch.log_softmax(l_toms, dim=-1)
    tom_ce = -(tom_probs * log_p).sum(dim=-1)
    tom_ce_loss = (tom_ce * active).sum() / active.sum().clamp(min=1.0)
    return bce_loss + 0.40 * tom_ce_loss


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune DrumTransformerV5 -> drums_pro_v7")
    parser.add_argument("--cache-dir", type=Path, default=DRUMS_V4_CACHE_DIR)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_V5_PATH)
    parser.add_argument("--bench-index", type=Path, default=DEFAULT_BENCH_INDEX_PATH)
    parser.add_argument("--init-ckpt", type=Path, default=CHECKPOINTS_DIR / "drums_pro_v5_best.pt")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--chunk-frames", type=int, default=800)
    parser.add_argument("--chunks-per-song", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--save-name", type=str, default="drums_pro_v7")
    parser.add_argument("--status-file", type=Path, default=DEFAULT_STATUS_PATH)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    split_by_id = {s["id"]: s["split"] for s in manifest["songs"]}
    blind_ids = load_blind_ids(args.bench_index)

    all_npz = sorted(args.cache_dir.glob("*.npz"))
    train_studio, train_sep, val_files = [], [], []
    excluded_blind = 0
    for p in all_npz:
        base_id = p.stem[:-7] if p.stem.endswith("_demucs") else p.stem
        if base_id in blind_ids:
            excluded_blind += 1
            continue
        sp = split_by_id.get(base_id) or split_by_id.get(p.stem)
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

    if not DRUMS_V5_NORM_STATS_PATH.is_file():
        raise FileNotFoundError(f"Missing v5 norm stats at {DRUMS_V5_NORM_STATS_PATH}")
    stats = np.load(DRUMS_V5_NORM_STATS_PATH)
    mean = stats["mean"].astype(np.float32)
    std = stats["std"].astype(np.float32)

    train_entries = list(train_studio) + list(train_sep) * 3
    random.Random(707).shuffle(train_entries)
    all_train_paths = [p for p, _ in train_studio + train_sep]

    print(
        f"[Train Drums v7] Studio={len(train_studio)} | RealSep/Comm={len(train_sep)} (x3={len(train_sep)*3}) "
        f"| Val={len(val_files)} | ExcludedBlind={excluded_blind}",
        flush=True,
    )

    pos_w_np = compute_v4_pos_weights(all_train_paths)
    print("Mean pos_weights:", [round(float(x), 2) for x in pos_w_np], flush=True)

    train_ds = DrumsV7Dataset(
        train_entries,
        all_paths=all_train_paths,
        mean=mean,
        std=std,
        chunk_frames=args.chunk_frames,
        chunks_per_song=args.chunks_per_song,
    )
    sampler = WindowedSongBatchSampler(len(train_entries), args.chunks_per_song, args.batch_size, seed=707)
    train_loader = DataLoader(train_ds, batch_sampler=sampler, num_workers=0)

    device = torch_directml.device()
    model = DrumTransformerV5()
    if args.init_ckpt.is_file():
        init_ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(init_ckpt["model_state"])
        print(f"Warm-started from {args.init_ckpt.name} (epoch={init_ckpt.get('epoch')})", flush=True)
    else:
        raise FileNotFoundError(f"Missing warm-start checkpoint {args.init_ckpt}")
    model = model.to(device)

    pos_w = torch.from_numpy(pos_w_np).to(device)
    tom_neg = torch.tensor([1.0, 1.0, 1.0, 1.25, 1.0, 1.32, 1.0, 1.15], device=device, dtype=torch.float32).view(1, 1, -1)
    is_tom_mask = torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0], device=device, dtype=torch.float32).view(1, 1, -1)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4, foreach=False)
    warmup = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.5, end_factor=1.0, total_iters=1)
    cos = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs - 1), eta_min=1.5e-5)
    sched = torch.optim.lr_scheduler.SequentialLR(opt, schedulers=[warmup, cos], milestones=[1])

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    best_path = CHECKPOINTS_DIR / f"{args.save_name}_best.pt"
    hist_path = CHECKPOINTS_DIR / f"{args.save_name}_history.json"
    best_score = -1.0
    history = []
    t_start = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        tot_loss = 0.0
        n_b = 0
        for xb, yb in tqdm(train_loader, desc=f"Drums v7 Ep {ep}/{args.epochs}", leave=False):
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = tom_disambig_bce_with_logits(model(xb), yb, pos_w, tom_neg, is_tom_mask)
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

        ths = tune_thresholds_tom_safe(val_probs, val_refs, fps=FPS, min_tom_prec=0.52)
        metrics = evaluate_predictions(val_probs, val_refs, ths, fps=FPS)
        del val_probs, val_refs
        score = round(0.55 * metrics["macro_f1"] + 0.45 * metrics["micro_f1"], 4)
        ep_sec = time.perf_counter() - ep_t0

        per_cls = " | ".join(f"{c}:{metrics['per_class'][c]['f1']:.3f}" for c in DRUM_CLASSES)
        print(
            f"Ep {ep:02d}/{args.epochs} ({ep_sec:.1f}s) loss={avg_loss:.4f} score={score:.4f} "
            f"Macro={metrics['macro_f1']:.4f} Micro={metrics['micro_f1']:.4f} | {per_cls}",
            flush=True,
        )

        rec = {
            "epoch": ep,
            "time_sec": round(ep_sec, 1),
            "loss": round(avg_loss, 4),
            "score": score,
            "macro_f1": metrics["macro_f1"],
            "micro_f1": metrics["micro_f1"],
            "thresholds": ths,
            "per_class": {c: metrics["per_class"][c]["f1"] for c in DRUM_CLASSES},
        }
        history.append(rec)
        hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

        if score > best_score:
            best_score = score
            torch.save(
                {
                    "epoch": ep,
                    "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "thresholds": ths,
                    "val_metrics": metrics,
                    "best_score": best_score,
                },
                best_path,
            )
            print(f"  -> New best Drums v7 saved: {best_path.name} (score={best_score:.4f})", flush=True)

        elapsed = time.perf_counter() - t_start
        eta = (elapsed / ep) * (args.epochs - ep)
        write_status(
            args.status_file,
            {
                "mode": "drums_v7_train",
                "run_name": args.save_name,
                "device": "RX 6600 DirectML",
                "phase": "training_drums_v7",
                "phase_badge": f"Drums Transformer v7 (Ep {ep}/{args.epochs})",
                "overall_pct": 100.0 * ep / args.epochs,
                "overall_label": f"Best Score={best_score:.4f} | Macro={metrics['macro_f1']:.4f} Micro={metrics['micro_f1']:.4f}",
                "phase_pct": 100.0 * ep / args.epochs,
                "phase_label": per_cls,
                "elapsed_sec": elapsed,
                "eta_sec": eta,
                "history": history,
            },
        )
        gc.collect()

    print(f"[Train Drums v7] Done! Best score={best_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
