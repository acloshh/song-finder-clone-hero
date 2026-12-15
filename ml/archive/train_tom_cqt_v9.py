"""Phase 2a (V9): Train TomCQTNetV9 on 450 real BS-Roformer + DrumSep songs (float16 RAM-safe)."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from config import CHECKPOINTS_DIR, FPS, ML_ROOT
from device_utils import get_ort_providers, get_torch_device
from tom_cqt_model import (
    TOM_CLASSES,
    TOM_CQT_CH,
    TOM_CTX_DIM,
    TOM_NUM_CLASSES,
    TOM_PATCH_T,
    TomCQTNetV8,
    TomCQTNetV8Inference,
)
from train_tom_cqt_v8 import collect_song_tom_samples, eval_tom_metrics
from v8_limits import apply_resource_limits, gpu_cooldown, make_safe_ort_session
import v9_progress as vp
from v8_utils import TOM_CQT_N_BINS

DEFAULT_DRUMS_V9_DIR = ML_ROOT / "data" / "v9_real_cache" / "drums_v9"


class TomPatchDatasetF16(Dataset):
    """RAM-safe float16 patch dataset casting per-sample to float32."""

    def __init__(self, patches_f16: np.ndarray, ctx: np.ndarray, labels: np.ndarray, augment: bool = False):
        self.patches = patches_f16
        self.ctx = ctx
        self.labels = labels
        self.augment = augment
        self.rng = np.random.default_rng(9091)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        p = self.patches[idx].astype(np.float32)
        c = self.ctx[idx].astype(np.float32)
        y = int(self.labels[idx])
        if self.augment:
            p = p + float(self.rng.uniform(-0.18, 0.18))
            if self.rng.random() < 0.35:
                shift = int(self.rng.integers(-1, 2))
                if shift != 0:
                    p = np.roll(p, shift, axis=1)
        return torch.from_numpy(p), torch.from_numpy(c), torch.tensor(y, dtype=torch.long)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TomCQTNetV9 on 450 real BS-Roformer songs")
    parser.add_argument("--drums-dir", type=Path, default=DEFAULT_DRUMS_V9_DIR)
    parser.add_argument("--epochs", type=int, default=26)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--max-neg-per-song", type=int, default=120)
    args = parser.parse_args()
    apply_resource_limits(cpu_threads=4, vram_fraction=0.72, nice_delta=15)

    vp.update_phase(
        2,
        status="running",
        pct=2.0,
        detail="Fase 2a: extrayendo parches CQT de 450 temas reales para TomCQTNetV9...",
        substep="Cargando parches CQT float16 (RAM-safe)...",
        log_msg="Iniciando Fase 2a: entrenamiento de TomCQTNetV9 sobre el caché real de 450 temas",
    )

    tr_p, tr_c, tr_y = [], [], []
    va_p, va_c, va_y = [], [], []
    rng = np.random.default_rng(909)
    paths = sorted(args.drums_dir.glob("*.npz"))
    for idx_p, p in enumerate(paths, 1):
        try:
            with np.load(p) as z:
                sp = str(z["split"])
            is_tr = sp != "val"
            patches, ctx, labels = collect_song_tom_samples(p, is_train=is_tr)
            if len(labels) == 0:
                continue
            # Cap non-tom negatives per song to keep total RAM < 3 GB across 450 songs
            neg_idx = np.where(labels == 0)[0]
            pos_idx = np.where(labels > 0)[0]
            if len(neg_idx) > args.max_neg_per_song:
                neg_idx = rng.choice(neg_idx, size=args.max_neg_per_song, replace=False)
            keep = np.concatenate([pos_idx, neg_idx])
            patches_16 = patches[keep].astype(np.float16)
            ctx_32 = ctx[keep].astype(np.float32)
            lbl_64 = labels[keep].astype(np.int64)
            if is_tr:
                tr_p.append(patches_16); tr_c.append(ctx_32); tr_y.append(lbl_64)
            else:
                va_p.append(patches_16); va_c.append(ctx_32); va_y.append(lbl_64)
        except Exception as exc:
            print(f"  [WARN TomCQT V9] {p.stem}: {exc}", flush=True)
        if idx_p % 50 == 0:
            vp.update_phase(2, pct=2.0 + 10.0 * (idx_p / max(1, len(paths))), substep=f"Extrayendo parches CQT ({idx_p}/{len(paths)})...", item_cur=idx_p, item_total=len(paths), write_md=False)

    X_tr_p = np.concatenate(tr_p); X_tr_c = np.concatenate(tr_c); y_tr = np.concatenate(tr_y)
    X_va_p = np.concatenate(va_p); X_va_c = np.concatenate(va_c); y_va = np.concatenate(va_y)
    del tr_p, tr_c, tr_y, va_p, va_c, va_y
    gc.collect()

    counts_tr = [int((y_tr == i).sum()) for i in range(TOM_NUM_CLASSES)]
    counts_va = [int((y_va == i).sum()) for i in range(TOM_NUM_CLASSES)]
    print(f"[TomCQTNetV9] Train samples={len(y_tr)} {dict(zip(TOM_CLASSES, counts_tr))} | RAM={X_tr_p.nbytes/1e9:.2f} GB", flush=True)
    print(f"[TomCQTNetV9] Val   samples={len(y_va)} {dict(zip(TOM_CLASSES, counts_va))}", flush=True)

    w_cls = np.array([1.0 / np.sqrt(max(1, c)) for c in counts_tr], dtype=np.float32)
    w_cls = w_cls / w_cls.mean()
    w_cls[3] *= 1.25
    print("Class weights:", [round(float(x), 3) for x in w_cls], flush=True)

    tr_loader = DataLoader(TomPatchDatasetF16(X_tr_p, X_tr_c, y_tr, augment=True), batch_size=args.batch_size, shuffle=True, drop_last=False)
    va_loader = DataLoader(TomPatchDatasetF16(X_va_p, X_va_c, y_va, augment=False), batch_size=256, shuffle=False)

    device, dev_name = get_torch_device()
    model = TomCQTNetV8().to(device)
    init_p = CHECKPOINTS_DIR / "tom_cqt_v8_best.pt"
    if init_p.is_file():
        ck = torch.load(init_p, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state"])
        print("Warm-started TomCQTNetV9 from tom_cqt_v8_best.pt", flush=True)

    weight_t = torch.from_numpy(w_cls).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=2e-5)

    best_score = -1.0
    best_path = CHECKPOINTS_DIR / "tom_cqt_v9_best.pt"
    best_metrics = {}
    t0 = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        model.train()
        tot_loss, n_b = 0.0, 0
        for bp, bc, by in tr_loader:
            bp, bc, by = bp.to(device), bc.to(device), by.to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(bp, bc), by, weight=weight_t, label_smoothing=0.04)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot_loss += float(loss.detach().cpu())
            n_b += 1
        sched.step()

        model.eval()
        all_preds = []
        with torch.no_grad():
            for bp, bc, _ in va_loader:
                all_preds.append(model(bp.to(device), bc.to(device)).argmax(dim=-1).cpu().numpy())
        m = eval_tom_metrics(np.concatenate(all_preds), y_va)
        ft_f1 = m["per_class"]["floor_tom"]["f1"]
        score = round(0.55 * m["tom_macro_f1"] + 0.30 * ft_f1 + 0.15 * m["per_class"]["not_tom"]["f1"], 4)
        if score > best_score:
            best_score = score
            best_metrics = m
            torch.save(
                {"epoch": ep, "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "val_metrics": m, "score": score},
                best_path,
            )
        if ep == 1 or ep % 4 == 0 or ep == args.epochs:
            print(
                f"  [TomCQT V9 Ep {ep:02d}/{args.epochs}] loss={tot_loss/max(1,n_b):.4f} score={score:.4f} | "
                f"not_tom={m['per_class']['not_tom']['f1']:.3f} tom1={m['per_class']['tom1']['f1']:.3f} "
                f"tom2={m['per_class']['tom2']['f1']:.3f} floor_tom={ft_f1:.3f}",
                flush=True,
            )
        vp.update_phase(
            2,
            pct=12.0 + 18.0 * (ep / args.epochs),
            detail=f"Fase 2a TomCQTNetV9 Ep {ep}/{args.epochs} (best={best_score:.4f})",
            substep=f"CQT Toms Val: tom1={m['per_class']['tom1']['f1']:.3f} tom2={m['per_class']['tom2']['f1']:.3f} ft={ft_f1:.3f}",
            item_cur=ep,
            item_total=args.epochs,
            write_md=(ep % 6 == 0 or ep == args.epochs),
        )
        gpu_cooldown(0.3)

    ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
    model_cpu = TomCQTNetV8()
    model_cpu.load_state_dict(ckpt["model_state"])
    wrapper = TomCQTNetV8Inference(model_cpu.eval()).eval()

    onnx_path = CHECKPOINTS_DIR / "tom_cqt_v9.onnx"
    dp = torch.randn(4, TOM_CQT_CH, TOM_PATCH_T, TOM_CQT_N_BINS)
    dc = torch.randn(4, TOM_CTX_DIM)
    torch.onnx.export(
        wrapper, (dp, dc), str(onnx_path),
        input_names=["patch", "ctx"], output_names=["probs"],
        dynamic_axes={"patch": {0: "batch"}, "ctx": {0: "batch"}, "probs": {0: "batch"}},
        opset_version=17, dynamo=False,
    )
    sess = make_safe_ort_session(onnx_path, get_ort_providers())
    with torch.no_grad():
        ref = wrapper(dp, dc).numpy()
    got = sess.run(["probs"], {"patch": dp.numpy(), "ctx": dc.numpy()})[0]
    max_diff = float(np.max(np.abs(ref - got)))
    print(f"[TomCQTNetV9] Exported {onnx_path.name} (max_diff={max_diff:.2e}) in {time.perf_counter()-t0:.1f}s", flush=True)

    meta = {
        "name": "tom_cqt_v9",
        "version": 9,
        "classes": TOM_CLASSES,
        "best_epoch": ckpt["epoch"],
        "best_score": best_score,
        "val_metrics": best_metrics,
        "n_train": int(len(y_tr)),
        "n_val": int(len(y_va)),
        "onnx_parity_max_diff": max_diff,
    }
    (CHECKPOINTS_DIR / "tom_cqt_v9_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    vp.update_phase(
        2,
        pct=30.0,
        detail=f"TomCQTNetV9 listo (best={best_score:.4f}) · Iniciando Drums V9 mixto",
        substep="TomCQTNetV9 exportado a ONNX · pasando a entrenamiento Drums V9 mixto",
        log_msg=f"Fase 2a COMPLETA: TomCQTNetV9 Val tom1={best_metrics['per_class']['tom1']['f1']:.3f} tom2={best_metrics['per_class']['tom2']['f1']:.3f} floor_tom={best_metrics['per_class']['floor_tom']['f1']:.3f} (n_train={len(y_tr):,})",
    )
    del X_tr_p, X_tr_c, y_tr, X_va_p, X_va_c, y_va
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
