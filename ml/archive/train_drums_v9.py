"""Phase 2b (V9): Train Drums V9 (DrumTransformerV5) on Mixed Real BS-Roformer (3x) + Studio Corpus."""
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

from config import CHECKPOINTS_DIR, DRUM_CLASSES, FPS, ML_ROOT, N_MELS, NUM_CLASSES
from device_utils import get_ort_providers, get_torch_device
from drums_v4_model import DRUMS_V4_IN_CH
from drums_v5_model import DrumTransformerV5, DrumTransformerV5Inference
from metrics import evaluate_predictions
from train_drums_v4 import compute_v4_pos_weights, tune_thresholds_tom_safe
from train_drums_v5 import predict_drums_v5_probs
from train_drums_v7 import tom_disambig_bce_with_logits
from train_drums_v8 import _frames_to_targets
from v8_limits import apply_resource_limits, gpu_cooldown, make_safe_ort_session
import v9_progress as vp

DEFAULT_V9_DIR = ML_ROOT / "data" / "v9_real_cache"
DEFAULT_STUDIO_DIR = ML_ROOT / "data" / "drums_v4_cache"
DEFAULT_BENCH_INDEX = ML_ROOT / "data_v8_ext4" / "v8_bench_cache" / "index.json"


class MixedDrumsV9Dataset(Dataset):
    """Mixed Real (BS-Roformer-SW + DrumSep, oversampled) + Studio (drums_v4_cache) dataset with RAM cap."""

    def __init__(
        self,
        real_paths: list[Path],
        studio_paths: list[Path],
        mean: np.ndarray,
        std: np.ndarray,
        chunk_frames: int = 800,
        chunks_per_epoch: int = 2400,
        real_prob: float = 0.65,
    ):
        self.real_paths = list(real_paths)
        self.studio_paths = list(studio_paths)
        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)
        self.chunk_frames = int(chunk_frames)
        self.chunks_per_epoch = int(chunks_per_epoch)
        self.real_prob = float(real_prob) if studio_paths else 1.0
        self._ram: OrderedDict[Path, tuple] = OrderedDict()
        self._rng = np.random.default_rng(9092)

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
        if len(self._ram) > 20:
            self._ram.popitem(last=False)
        return item

    def __len__(self) -> int:
        return self.chunks_per_epoch

    def __getitem__(self, idx: int):
        rng = self._rng
        use_real = (rng.random() < self.real_prob) or (not self.studio_paths)
        pool = self.real_paths if use_real else self.studio_paths
        p = pool[int(rng.integers(0, len(pool)))]
        feat_full, ev_f, ev_c, ft_f, t12_f = self._load(p)
        T = feat_full.shape[1]

        if T <= self.chunk_frames:
            start = 0
            feat = np.pad(feat_full.astype(np.float32), ((0, 0), (0, self.chunk_frames - T), (0, 0)), mode="edge")
        else:
            r = rng.random()
            if len(ft_f) > 0 and r < 0.25:
                anc = int(ft_f[int(rng.integers(0, len(ft_f)))])
                start = max(0, min(T - self.chunk_frames, anc + int(rng.integers(-self.chunk_frames + 48, -24))))
            elif len(t12_f) > 0 and r < 0.45:
                anc = int(t12_f[int(rng.integers(0, len(t12_f)))])
                start = max(0, min(T - self.chunk_frames, anc + int(rng.integers(-self.chunk_frames + 48, -24))))
            else:
                start = int(rng.integers(0, T - self.chunk_frames + 1))
            feat = feat_full[:, start : start + self.chunk_frames, :].astype(np.float32)

        # Mild real-domain augmentations (stronger tilt/gain on studio samples)
        if rng.random() < 0.65:
            feat = feat + float(rng.uniform(-0.9, 0.9))
        if rng.random() < 0.50:
            axis = np.linspace(-1.0, 1.0, N_MELS, dtype=np.float32)
            amp = 0.55 if use_real else 0.85
            feat = feat + (float(rng.uniform(-amp, amp)) * axis)[None, None, :]
        if rng.random() < 0.35:
            jit = rng.uniform(-0.40, 0.40, size=(DRUMS_V4_IN_CH, 1, 1)).astype(np.float32)
            jit[0] = 0.0
            feat = feat + jit

        feat = (feat - self.mean[:, None, :]) / (self.std[:, None, :] + 1e-5)
        y = _frames_to_targets(ev_f, ev_c, start, self.chunk_frames, num_classes=NUM_CLASSES, sigma=0.75)
        return torch.from_numpy(feat.astype(np.float32, copy=False)), torch.from_numpy(y.astype(np.float32, copy=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Drums V9 on Mixed Real BS-Roformer + Studio corpus")
    parser.add_argument("--v9-dir", type=Path, default=DEFAULT_V9_DIR)
    parser.add_argument("--studio-dir", type=Path, default=DEFAULT_STUDIO_DIR)
    parser.add_argument("--bench-index", type=Path, default=DEFAULT_BENCH_INDEX)
    parser.add_argument("--init-ckpt", type=Path, default=CHECKPOINTS_DIR / "drums_pro_v7_best.pt")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--chunk-frames", type=int, default=800)
    parser.add_argument("--chunks-per-epoch", type=int, default=2200)
    parser.add_argument("--lr", type=float, default=1.2e-4)
    args = parser.parse_args()
    apply_resource_limits(cpu_threads=4, vram_fraction=0.72, nice_delta=15)

    drums_dir = args.v9_dir / "drums_v9"
    stats = np.load(args.v9_dir / "drums_v9_norm_stats.npz")
    mean, std = stats["mean"].astype(np.float32), stats["std"].astype(np.float32)

    bench_idx = json.loads(args.bench_index.read_text(encoding="utf-8"))
    excluded: set[str] = set()
    for v in bench_idx.values():
        excluded.update(v)

    real_train, real_val = [], []
    val_ids: set[str] = set()
    for p in sorted(drums_dir.glob("*.npz")):
        with np.load(p) as z:
            sp = str(z["split"])
        if sp == "val":
            real_val.append(p)
            val_ids.add(p.stem)
        else:
            real_train.append(p)

    studio_train = []
    if args.studio_dir.is_dir():
        for p in sorted(args.studio_dir.glob("*.npz")):
            sid = p.stem[:-7] if p.stem.endswith("_demucs") else p.stem
            if sid in excluded or sid in val_ids:
                continue
            studio_train.append(p)

    print(
        f"[Train Drums V9 Mixed] RealTrain={len(real_train)} | StudioTrain={len(studio_train)} | RealVal={len(real_val)}",
        flush=True,
    )
    vp.update_phase(
        2,
        pct=32.0,
        detail=f"Fase 2b: entrenando Drums V9 ({len(real_train)} reales + {len(studio_train)} studio)",
        substep="Entrenando DrumTransformerV5 V9 mixto en GPU ROCm...",
        item_cur=0,
        item_total=args.epochs,
        log_msg=f"Iniciando Fase 2b: Drums V9 mixto ({len(real_train)} reales + {len(studio_train)} studio, val={len(real_val)} reales)",
    )

    pos_w_np = compute_v4_pos_weights(real_train)
    pos_w_np[7] = min(18.0, float(pos_w_np[7]) * 1.05)
    print("Pos weights:", [round(float(x), 2) for x in pos_w_np], flush=True)

    train_ds = MixedDrumsV9Dataset(
        real_train, studio_train, mean, std,
        chunk_frames=args.chunk_frames, chunks_per_epoch=args.chunks_per_epoch, real_prob=0.65,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)

    device, _ = get_torch_device()
    model = DrumTransformerV5()
    if args.init_ckpt.is_file():
        ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state"])
        print(f"Warm-started from {args.init_ckpt.name}", flush=True)
    model = model.to(device)

    pos_w = torch.from_numpy(pos_w_np).to(device)
    tom_neg = torch.tensor([1.0, 1.0, 1.0, 1.30, 1.0, 1.35, 1.0, 1.25], device=device, dtype=torch.float32).view(1, 1, -1)
    is_tom_mask = torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0], device=device, dtype=torch.float32).view(1, 1, -1)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2.5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1.0e-5)

    best_path = CHECKPOINTS_DIR / "drums_pro_v9_best.pt"
    hist_path = CHECKPOINTS_DIR / "drums_pro_v9_history.json"
    best_score = -1.0
    history = []
    t_start = time.perf_counter()

    # Cap validation set to 36 real val songs per epoch for fast epochs, keeping full diversity
    val_eval_paths = real_val[:36] if len(real_val) > 36 else real_val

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
        for p in val_eval_paths:
            with np.load(p) as d:
                feat = d["feat"].astype(np.float32)
                ev_f = d["event_frames"].astype(np.int32)
                ev_c = d["event_classes"].astype(np.uint8)
            x_norm = ((feat - mean[:, None, :]) / (std[:, None, :] + 1e-5)).astype(np.float32, copy=False)
            val_probs.append(predict_drums_v5_probs(model, x_norm, device))
            val_refs.append([np.asarray([f / FPS for f, c in zip(ev_f, ev_c) if c == ci], dtype=np.float64) for ci in range(NUM_CLASSES)])

        ths = tune_thresholds_tom_safe(val_probs, val_refs, fps=FPS, min_tom_prec=0.55)
        metrics = evaluate_predictions(val_probs, val_refs, ths, fps=FPS)
        del val_probs, val_refs
        ft_f1 = metrics["per_class"]["floor_tom"]["f1"]
        score = round(0.50 * metrics["macro_f1"] + 0.42 * metrics["micro_f1"] + 0.08 * ft_f1, 4)
        ep_sec = time.perf_counter() - ep_t0

        per_cls = " | ".join(f"{c}:{metrics['per_class'][c]['f1']:.3f}" for c in DRUM_CLASSES)
        print(f"  [DrumsV9 Ep {ep:02d}/{args.epochs}] {ep_sec:.1f}s loss={avg_loss:.4f} score={score:.4f} Mac={metrics['macro_f1']:.4f} Mic={metrics['micro_f1']:.4f} | {per_cls}", flush=True)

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
            2,
            pct=32.0 + 66.0 * (ep / args.epochs),
            detail=f"Fase 2b Drums V9 Ep {ep}/{args.epochs} (best={best_score:.4f})",
            substep=f"Drums V9 RealVal: Mac={metrics['macro_f1']:.3f} Mic={metrics['micro_f1']:.3f} FT={ft_f1:.3f}",
            item_cur=ep,
            item_total=args.epochs,
            eta_sec=(elapsed / ep) * (args.epochs - ep),
            write_md=(ep % 2 == 0 or ep == args.epochs),
        )
        gpu_cooldown(0.5)

    ck = torch.load(best_path, map_location="cpu", weights_only=False)
    m_cpu = DrumTransformerV5()
    m_cpu.load_state_dict(ck["model_state"])
    wrap = DrumTransformerV5Inference(m_cpu.eval(), torch.from_numpy(mean), torch.from_numpy(std)).eval()

    onnx_path = CHECKPOINTS_DIR / "drums_pro_v9.onnx"
    dummy = torch.randn(1, DRUMS_V4_IN_CH, 500, N_MELS)
    torch.onnx.export(
        wrap, dummy, str(onnx_path),
        input_names=["mel"], output_names=["probs"],
        dynamic_axes={"mel": {0: "batch", 2: "time"}, "probs": {0: "batch", 1: "time"}},
        opset_version=17, dynamo=False,
    )
    sess = make_safe_ort_session(onnx_path, get_ort_providers())
    with torch.no_grad():
        ref = wrap(dummy).numpy()
    got = sess.run(["probs"], {"mel": dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(ref - got)))
    print(f"[DrumsV9] Exported {onnx_path.name} (max_diff={max_diff:.2e}) | best_score={best_score:.4f}", flush=True)

    meta = {
        "name": "drums_pro_v9",
        "version": 9,
        "in_ch": DRUMS_V4_IN_CH,
        "checkpoint": best_path.name,
        "epoch": ck["epoch"],
        "classes": DRUM_CLASSES,
        "thresholds": ck["thresholds"],
        "val_metrics": ck["val_metrics"],
        "onnx_parity_max_diff": max_diff,
    }
    (CHECKPOINTS_DIR / "drums_pro_v9_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    vp.update_phase(
        2,
        status="done",
        pct=100.0,
        detail=f"Completa · TomCQTNetV9 + Drums V9 (best={best_score:.4f})",
        substep="Fase 2 completa · pasando a Fase 3 (Guitar V9 mixto Mel-Band + Studio)",
        log_msg=f"Fase 2 COMPLETA: Drums V9 RealVal Mac={ck['val_metrics']['macro_f1']:.4f} Mic={ck['val_metrics']['micro_f1']:.4f} FT={ck['val_metrics']['per_class']['floor_tom']['f1']:.4f}",
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
