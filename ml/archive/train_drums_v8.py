"""Phase 3c-1: Train Drums V8 (DrumTransformerV5) 100% on real BS-Roformer-SW + DrumSep separated mixes on ROCm GPU."""
from __future__ import annotations

import argparse
from collections import OrderedDict
import gc
import json
from pathlib import Path
import random
import time

import numpy as np
import onnxruntime as ort
import torch
from torch.utils.data import DataLoader, Dataset

from config import CHECKPOINTS_DIR, DRUM_CLASSES, FPS, ML_ROOT, N_MELS, NUM_CLASSES
from dataset import WindowedSongBatchSampler
from device_utils import get_ort_providers, get_torch_device
from drums_v4_model import DRUMS_V4_IN_CH
from drums_v5_model import DrumTransformerV5, DrumTransformerV5Inference
from metrics import evaluate_predictions
from train_drums_v4 import compute_v4_pos_weights, tune_thresholds_tom_safe
from train_drums_v5 import predict_drums_v5_probs
from train_drums_v7 import tom_disambig_bce_with_logits
from v8_limits import apply_resource_limits, gpu_cooldown, make_safe_ort_session
import v8_progress as vp

DEFAULT_REAL_DIR = ML_ROOT / "data_v8_ext4" / "real_train_cache"


def _frames_to_targets(
    ev_f: np.ndarray,
    ev_c: np.ndarray,
    start: int,
    length: int,
    num_classes: int = NUM_CLASSES,
    sigma: float = 0.75,
) -> np.ndarray:
    """Build (length, num_classes) Gaussian-spread frame targets from integer frame indices."""
    y = np.zeros((length, num_classes), dtype=np.float32)
    radius = max(1, int(round(2.0 * sigma))) if sigma > 0.0 else 0
    sel = (ev_f >= start - radius) & (ev_f < start + length + radius)
    if not np.any(sel):
        return y
    fs = ev_f[sel] - start
    cs = ev_c[sel]
    if sigma <= 0.0:
        valid = (fs >= 0) & (fs < length) & (cs < num_classes)
        y[fs[valid], cs[valid]] = 1.0
        return y
    offsets = np.arange(-radius, radius + 1, dtype=np.int32)
    weights = np.exp(-0.5 * (offsets.astype(np.float32) / float(sigma)) ** 2).astype(np.float32)
    for off, w in zip(offsets, weights):
        f_off = fs + int(off)
        valid = (f_off >= 0) & (f_off < length) & (cs < num_classes)
        if np.any(valid):
            fv = f_off[valid]
            cv = cs[valid]
            np.maximum.at(y, (fv, cv), w)
    return y


class DrumsV8RealDataset(Dataset):
    """100% real BS-Roformer-SW + DrumSep dataset with tom/floor_tom anchored windows and mild spectral aug."""

    def __init__(self, paths: list[Path], mean: np.ndarray, std: np.ndarray, chunk_frames: int = 800, chunks_per_song: int = 12):
        self.paths = list(paths)
        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)
        self.chunk_frames = int(chunk_frames)
        self.chunks_per_song = int(chunks_per_song)
        self._ram: OrderedDict[Path, tuple] = OrderedDict()
        self._rng = np.random.default_rng(8081)

    def _load(self, p: Path):
        if p in self._ram:
            self._ram.move_to_end(p)
            return self._ram[p]
        with np.load(p) as d:
            feat = d["feat"].astype(np.float16)
            ev_f = d["event_frames"].astype(np.int32)
            ev_c = d["event_classes"].astype(np.uint8)
        ft = ev_f[ev_c == 7]
        t12 = ev_f[(ev_c == 3) | (ev_c == 5)]
        item = (feat, ev_f, ev_c, ft, t12)
        self._ram[p] = item
        if len(self._ram) > 16:
            self._ram.popitem(last=False)
        return item

    def __len__(self) -> int:
        return len(self.paths) * self.chunks_per_song

    def __getitem__(self, idx: int):
        p = self.paths[idx // self.chunks_per_song]
        feat_full, ev_f, ev_c, ft_f, t12_f = self._load(p)
        T = feat_full.shape[1]
        rng = self._rng
        if T <= self.chunk_frames:
            start = 0
            feat = np.pad(feat_full.astype(np.float32), ((0, 0), (0, self.chunk_frames - T), (0, 0)), mode="edge")
        else:
            r = rng.random()
            if len(ft_f) > 0 and r < 0.30:
                anc = int(ft_f[int(rng.integers(0, len(ft_f)))])
                start = max(0, min(T - self.chunk_frames, anc + int(rng.integers(-self.chunk_frames + 48, -24))))
            elif len(t12_f) > 0 and r < 0.55:
                anc = int(t12_f[int(rng.integers(0, len(t12_f)))])
                start = max(0, min(T - self.chunk_frames, anc + int(rng.integers(-self.chunk_frames + 48, -24))))
            else:
                start = int(rng.integers(0, T - self.chunk_frames + 1))
            feat = feat_full[:, start : start + self.chunk_frames, :].astype(np.float32)

        # Mild real-domain augmentations (gain + tilt + light time/freq mask)
        if rng.random() < 0.65:
            feat = feat + float(rng.uniform(-0.85, 0.85))
        if rng.random() < 0.50:
            axis = np.linspace(-1.0, 1.0, N_MELS, dtype=np.float32)
            feat = feat + (float(rng.uniform(-0.55, 0.55)) * axis)[None, None, :]
        if rng.random() < 0.30:
            # Random slight per-stem gain jitter (ch 1..6)
            jit = rng.uniform(-0.35, 0.35, size=(DRUMS_V4_IN_CH, 1, 1)).astype(np.float32)
            jit[0] = 0.0
            feat = feat + jit

        feat = (feat - self.mean[:, None, :]) / (self.std[:, None, :] + 1e-5)
        y = _frames_to_targets(ev_f, ev_c, start, self.chunk_frames, num_classes=NUM_CLASSES, sigma=0.75)
        return torch.from_numpy(feat.astype(np.float32, copy=False)), torch.from_numpy(y.astype(np.float32, copy=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Drums V8 100% on real BS-Roformer separated mixes")
    parser.add_argument("--real-dir", type=Path, default=DEFAULT_REAL_DIR)
    parser.add_argument("--init-ckpt", type=Path, default=CHECKPOINTS_DIR / "drums_pro_v7_best.pt")
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--chunk-frames", type=int, default=800)
    parser.add_argument("--chunks-per-song", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.4e-4)
    args = parser.parse_args()
    apply_resource_limits(cpu_threads=4, vram_fraction=0.68, nice_delta=15)

    drums_dir = args.real_dir / "drums_v8"
    stats = np.load(args.real_dir / "drums_v8_norm_stats.npz")
    mean, std = stats["mean"].astype(np.float32), stats["std"].astype(np.float32)

    train_paths, val_paths = [], []
    for p in sorted(drums_dir.glob("*.npz")):
        with np.load(p) as z:
            sp = str(z["split"])
        if sp == "val":
            val_paths.append(p)
        else:
            train_paths.append(p)

    print(f"[Train Drums V8] 100% Real BS-Roformer Mixes | Train={len(train_paths)} | Val={len(val_paths)}", flush=True)
    vp.update_phase(
        3,
        pct=65.0,
        detail=f"Fase 3c-1: entrenando Drums V8 ({len(train_paths)} train / {len(val_paths)} val reales)",
        substep="Entrenando DrumTransformerV5 V8 en GPU ROCm...",
        item_cur=0,
        item_total=args.epochs,
        log_msg=f"Iniciando Fase 3c-1: Drums V8 sobre {len(train_paths)} train + {len(val_paths)} val 100% mezclas reales",
    )

    pos_w_np = compute_v4_pos_weights(train_paths)
    # Slightly strengthen floor_tom positive weight without collapsing precision
    pos_w_np[7] = min(22.0, float(pos_w_np[7]) * 1.15)
    print("Pos weights:", [round(float(x), 2) for x in pos_w_np], flush=True)

    train_ds = DrumsV8RealDataset(train_paths, mean, std, chunk_frames=args.chunk_frames, chunks_per_song=args.chunks_per_song)
    sampler = WindowedSongBatchSampler(len(train_paths), args.chunks_per_song, args.batch_size, seed=808)
    train_loader = DataLoader(train_ds, batch_sampler=sampler, num_workers=0)

    device, dev_name = get_torch_device()
    model = DrumTransformerV5()
    if args.init_ckpt.is_file():
        ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state"])
        print(f"Warm-started from {args.init_ckpt.name}", flush=True)
    model = model.to(device)

    pos_w = torch.from_numpy(pos_w_np).to(device)
    tom_neg = torch.tensor([1.0, 1.0, 1.0, 1.25, 1.0, 1.30, 1.0, 1.15], device=device, dtype=torch.float32).view(1, 1, -1)
    is_tom_mask = torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0], device=device, dtype=torch.float32).view(1, 1, -1)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2.5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1.2e-5)

    best_path = CHECKPOINTS_DIR / "drums_pro_v8_best.pt"
    hist_path = CHECKPOINTS_DIR / "drums_pro_v8_history.json"
    best_score = -1.0
    history = []
    t_start = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        tot_loss, n_b = 0.0, 0
        opt.zero_grad(set_to_none=True)
        accum = max(1, int(args.grad_accum))
        for step_i, (xb, yb) in enumerate(train_loader, 1):
            xb, yb = xb.to(device), yb.to(device)
            loss = tom_disambig_bce_with_logits(model(xb), yb, pos_w, tom_neg, is_tom_mask)
            (loss / accum).backward()
            if step_i % accum == 0 or step_i == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
                opt.zero_grad(set_to_none=True)
            tot_loss += float(loss.detach().cpu())
            n_b += 1
        sched.step()
        avg_loss = tot_loss / max(1, n_b)

        model.eval()
        val_probs, val_refs = [], []
        for p in val_paths:
            with np.load(p) as d:
                feat = d["feat"].astype(np.float32)
                ev_f = d["event_frames"].astype(np.int32)
                ev_c = d["event_classes"].astype(np.uint8)
            x_norm = ((feat - mean[:, None, :]) / (std[:, None, :] + 1e-5)).astype(np.float32, copy=False)
            val_probs.append(predict_drums_v5_probs(model, x_norm, device))
            val_refs.append([np.asarray([f / FPS for f, c in zip(ev_f, ev_c) if c == ci], dtype=np.float64) for ci in range(NUM_CLASSES)])

        ths = tune_thresholds_tom_safe(val_probs, val_refs, fps=FPS, min_tom_prec=0.50)
        metrics = evaluate_predictions(val_probs, val_refs, ths, fps=FPS)
        del val_probs, val_refs
        ft_f1 = metrics["per_class"]["floor_tom"]["f1"]
        score = round(0.50 * metrics["macro_f1"] + 0.40 * metrics["micro_f1"] + 0.10 * ft_f1, 4)
        ep_sec = time.perf_counter() - ep_t0

        per_cls = " | ".join(f"{c}:{metrics['per_class'][c]['f1']:.3f}" for c in DRUM_CLASSES)
        print(f"  [DrumsV8 Ep {ep:02d}/{args.epochs}] {ep_sec:.1f}s loss={avg_loss:.4f} score={score:.4f} Mac={metrics['macro_f1']:.4f} Mic={metrics['micro_f1']:.4f} | {per_cls}", flush=True)

        history.append({"epoch": ep, "time_sec": round(ep_sec, 1), "loss": round(avg_loss, 4), "score": score, "macro_f1": metrics["macro_f1"], "micro_f1": metrics["micro_f1"], "thresholds": ths, "per_class": {c: metrics["per_class"][c]["f1"] for c in DRUM_CLASSES}})
        hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

        if score > best_score:
            best_score = score
            torch.save(
                {"epoch": ep, "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "thresholds": ths, "val_metrics": metrics, "best_score": best_score, "norm_mean": mean, "norm_std": std},
                best_path,
            )

        elapsed = time.perf_counter() - t_start
        vp.update_phase(
            3,
            pct=65.0 + 17.0 * (ep / args.epochs),
            detail=f"Fase 3c-1 Drums V8 Ep {ep}/{args.epochs} (best={best_score:.4f})",
            substep=f"Drums V8 Val: Mac={metrics['macro_f1']:.3f} Mic={metrics['micro_f1']:.3f} FT={ft_f1:.3f}",
            item_cur=ep,
            item_total=args.epochs,
            eta_sec=(elapsed / ep) * (args.epochs - ep),
            write_md=(ep % 3 == 0 or ep == args.epochs),
        )
        gpu_cooldown(0.5)

    # Export ONNX with embedded mean/std + parity verification
    ck = torch.load(best_path, map_location="cpu", weights_only=False)
    m_cpu = DrumTransformerV5()
    m_cpu.load_state_dict(ck["model_state"])
    m_cpu.eval()
    wrap = DrumTransformerV5Inference(m_cpu, torch.from_numpy(mean), torch.from_numpy(std)).eval()

    onnx_path = CHECKPOINTS_DIR / "drums_pro_v8.onnx"
    dummy = torch.randn(1, DRUMS_V4_IN_CH, 500, N_MELS)
    torch.onnx.export(
        wrap,
        dummy,
        str(onnx_path),
        input_names=["mel"],
        output_names=["probs"],
        dynamic_axes={"mel": {0: "batch", 2: "time"}, "probs": {0: "batch", 1: "time"}},
        opset_version=17,
        dynamo=False,
    )
    sess = make_safe_ort_session(onnx_path, get_ort_providers())
    with torch.no_grad():
        ref = wrap(dummy).numpy()
    got = sess.run(["probs"], {"mel": dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(ref - got)))
    print(f"[DrumsV8] Exported {onnx_path.name} (max_diff={max_diff:.2e}) | best_score={best_score:.4f}", flush=True)

    meta = {
        "name": "drums_pro_v8",
        "version": 8,
        "in_ch": DRUMS_V4_IN_CH,
        "checkpoint": best_path.name,
        "epoch": ck["epoch"],
        "classes": DRUM_CLASSES,
        "thresholds": ck["thresholds"],
        "val_metrics": ck["val_metrics"],
        "onnx_parity_max_diff": max_diff,
    }
    (CHECKPOINTS_DIR / "drums_pro_v8_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    vp.update_phase(
        3,
        pct=82.0,
        detail=f"Fase 3c-1 Drums V8 listo (best={best_score:.4f}) · Iniciando Guitar V8",
        substep="Drums V8 exportado a ONNX · pasando a entrenamiento Guitar V8",
        log_msg=f"Fase 3c-1 COMPLETA: Drums V8 Val Mac={ck['val_metrics']['macro_f1']:.4f} Mic={ck['val_metrics']['micro_f1']:.4f} FT={ck['val_metrics']['per_class']['floor_tom']['f1']:.4f} (ONNX diff={max_diff:.1e})",
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
