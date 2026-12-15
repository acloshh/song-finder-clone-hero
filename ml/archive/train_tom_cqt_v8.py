"""Phase 3b: Train TomCQTNetV8 (not_tom / tom1 / tom2 / floor_tom) on 100% real BS-Roformer + DrumSep mixes."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import random
import time

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from config import CHECKPOINTS_DIR, FPS, ML_ROOT
from device_utils import get_ort_providers, get_torch_device
from metrics import pick_peaks
from tom_cqt_model import (
    TOM_CLASSES,
    TOM_CQT_CH,
    TOM_CTX_DIM,
    TOM_NUM_CLASSES,
    TOM_PATCH_T,
    TomCQTNetV8,
    TomCQTNetV8Inference,
    build_song_tom_contexts,
    extract_tom_patch,
)
from v8_limits import apply_resource_limits, gpu_cooldown, make_safe_ort_session
import v8_progress as vp
from v8_utils import TOM_CQT_N_BINS

DEFAULT_DRUMS_V8_DIR = ML_ROOT / "data_v8_ext4" / "real_train_cache" / "drums_v8"


def collect_song_tom_samples(npz_path: Path, is_train: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract all GT toms (tom1=1, tom2=2, floor_tom=3) + hard-negative non-tom peaks (0) from one real-mix song."""
    with np.load(npz_path) as z:
        tom_cqt = z["tom_cqt"].astype(np.float32)  # (3, T, 96)
        ds_envs = z["ds_envs"].astype(np.float32)  # (6, T)
        p_base = z["p_base"].astype(np.float32)    # (T, 8)
        ev_f = z["event_frames"].astype(np.int32)
        ev_c = z["event_classes"].astype(np.uint8)

    T = p_base.shape[0]
    gt_toms: list[tuple[int, int]] = []  # (frame, label 1..3)
    gt_tom_frames: list[int] = []
    cls_to_label = {3: 1, 5: 2, 7: 3}
    for f, c in zip(ev_f, ev_c):
        ci = int(c)
        if ci in cls_to_label and 0 <= int(f) < T:
            gt_toms.append((int(f), cls_to_label[ci]))
            gt_tom_frames.append(int(f))
    gt_arr = np.asarray(gt_tom_frames, dtype=np.int32)

    # Hard negatives: any frame where base model fires tom >= 0.16 OR DrumSep toms env >= 0.22 without GT tom in +-5 frames
    tom_max_p = np.max(p_base[:, [3, 5, 7]], axis=1)
    cand_p = pick_peaks(tom_max_p, threshold=0.16, min_gap_frames=5, fps=FPS)
    cand_e = pick_peaks(ds_envs[2], threshold=0.22, min_gap_frames=5, fps=FPS)
    cand_frames = sorted({int(round(t * FPS)) for t in cand_p} | {int(round(t * FPS)) for t in cand_e})

    hard_negs: list[int] = []
    for f in cand_frames:
        if not (0 <= f < T):
            continue
        if len(gt_arr) > 0 and np.min(np.abs(gt_arr - f)) <= 5:
            continue
        hard_negs.append(f)

    # Also add a few strong kick/snare hits as explicit anti-bleed negatives
    if is_train:
        ks_frames = [int(f) for f, c in zip(ev_f, ev_c) if int(c) in (0, 1) and 0 <= int(f) < T]
        if ks_frames:
            rng = random.Random(hash(npz_path.stem) & 0xFFFFFFFF)
            rng.shuffle(ks_frames)
            added = 0
            for f in ks_frames:
                if len(gt_arr) > 0 and np.min(np.abs(gt_arr - f)) <= 5:
                    continue
                hard_negs.append(f)
                added += 1
                if added >= 25:
                    break

    all_frames: list[int] = []
    all_labels: list[int] = []
    for f, lbl in gt_toms:
        all_frames.append(f)
        all_labels.append(lbl)
    for f in hard_negs:
        all_frames.append(f)
        all_labels.append(0)

    if not all_frames:
        return (
            np.zeros((0, TOM_CQT_CH, TOM_PATCH_T, TOM_CQT_N_BINS), dtype=np.float32),
            np.zeros((0, TOM_CTX_DIM), dtype=np.float32),
            np.zeros(0, dtype=np.int64),
        )

    frames_np = np.asarray(all_frames, dtype=np.int32)
    labels_np = np.asarray(all_labels, dtype=np.int64)
    ctx_np = build_song_tom_contexts(tom_cqt, p_base, ds_envs, frames_np)
    patches = np.stack([extract_tom_patch(tom_cqt, int(f)) for f in frames_np], axis=0)
    return patches, ctx_np, labels_np


class TomPatchDataset(Dataset):
    def __init__(self, patches: np.ndarray, ctx: np.ndarray, labels: np.ndarray, augment: bool = False):
        self.patches = patches
        self.ctx = ctx
        self.labels = labels
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        p = self.patches[idx].copy()
        c = self.ctx[idx].copy()
        y = int(self.labels[idx])
        if self.augment:
            # Mild time shift (-1..+1 frame) and amplitude jitter
            shift = random.randint(-1, 1)
            if shift != 0:
                p = np.roll(p, shift, axis=1)
            p *= float(random.uniform(0.85, 1.15))
            # Mild Gaussian noise on context probabilities to avoid overfitting to base detector
            c[:14] = np.clip(c[:14] + np.random.normal(0.0, 0.03, size=14).astype(np.float32), 0.0, 1.0)
        return torch.from_numpy(p), torch.from_numpy(c), torch.tensor(y, dtype=torch.long)


def eval_tom_metrics(preds: np.ndarray, targets: np.ndarray) -> dict:
    per_cls = {}
    f1_toms = []
    for ci, name in enumerate(TOM_CLASSES):
        tp = int(((preds == ci) & (targets == ci)).sum())
        fp = int(((preds == ci) & (targets != ci)).sum())
        fn = int(((preds != ci) & (targets == ci)).sum())
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        per_cls[name] = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4), "tp": tp, "fp": fp, "fn": fn}
        if ci >= 1:
            f1_toms.append(f1)
    tom_macro = float(np.mean(f1_toms)) if f1_toms else 0.0
    acc = float((preds == targets).mean()) if len(targets) else 0.0
    return {"acc": round(acc, 4), "tom_macro_f1": round(tom_macro, 4), "per_class": per_cls}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TomCQTNetV8 on 100% real separated mixes")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_DRUMS_V8_DIR)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    args = parser.parse_args()
    apply_resource_limits(cpu_threads=4, vram_fraction=0.68, nice_delta=15)

    vp.update_phase(
        3,
        pct=57.0,
        detail="Fase 3b: recolectando parches CQT reales de toms",
        substep="Extrayendo parches CQT tom1/tom2/floor_tom + hard negatives...",
        log_msg="Iniciando Fase 3b: entrenamiento de clasificador CQT TomCQTNetV8",
    )

    tr_p, tr_c, tr_y = [], [], []
    va_p, va_c, va_y = [], [], []
    for p in sorted(args.cache_dir.glob("*.npz")):
        with np.load(p) as z:
            sp = str(z["split"])
        patches, ctx, labels = collect_song_tom_samples(p, is_train=(sp == "train"))
        if len(labels) == 0:
            continue
        if sp == "val":
            va_p.append(patches); va_c.append(ctx); va_y.append(labels)
        else:
            tr_p.append(patches); tr_c.append(ctx); tr_y.append(labels)

    X_tr_p, X_tr_c, y_tr = np.concatenate(tr_p), np.concatenate(tr_c), np.concatenate(tr_y)
    X_va_p, X_va_c, y_va = np.concatenate(va_p), np.concatenate(va_c), np.concatenate(va_y)

    counts_tr = [int((y_tr == i).sum()) for i in range(TOM_NUM_CLASSES)]
    counts_va = [int((y_va == i).sum()) for i in range(TOM_NUM_CLASSES)]
    print(f"[TomCQTNetV8] Train samples={len(y_tr)} {dict(zip(TOM_CLASSES, counts_tr))}", flush=True)
    print(f"[TomCQTNetV8] Val   samples={len(y_va)} {dict(zip(TOM_CLASSES, counts_va))}", flush=True)

    # Balanced inverse-sqrt class weights with extra emphasis on rare floor_tom
    w_cls = np.array([1.0 / np.sqrt(max(1, c)) for c in counts_tr], dtype=np.float32)
    w_cls = w_cls / w_cls.mean()
    w_cls[3] *= 1.30  # extra boost for floor_tom recall/precision balance
    print("Class weights:", [round(float(x), 3) for x in w_cls], flush=True)

    tr_loader = DataLoader(TomPatchDataset(X_tr_p, X_tr_c, y_tr, augment=True), batch_size=args.batch_size, shuffle=True, drop_last=False)
    va_loader = DataLoader(TomPatchDataset(X_va_p, X_va_c, y_va, augment=False), batch_size=256, shuffle=False)

    device, dev_name = get_torch_device()
    model = TomCQTNetV8().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[TomCQTNetV8] params={n_params:,} | device={dev_name}", flush=True)

    weight_t = torch.from_numpy(w_cls).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=2e-5)

    best_score = -1.0
    best_path = CHECKPOINTS_DIR / "tom_cqt_v8_best.pt"
    best_metrics = {}
    t0 = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        model.train()
        tot_loss = 0.0
        n_b = 0
        for bp, bc, by in tr_loader:
            bp, bc, by = bp.to(device), bc.to(device), by.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(bp, bc)
            loss = F.cross_entropy(logits, by, weight=weight_t, label_smoothing=0.04)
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
                logits = model(bp.to(device), bc.to(device))
                all_preds.append(logits.argmax(dim=-1).cpu().numpy())
        preds_np = np.concatenate(all_preds)
        m = eval_tom_metrics(preds_np, y_va)
        ft_f1 = m["per_class"]["floor_tom"]["f1"]
        score = round(0.55 * m["tom_macro_f1"] + 0.30 * ft_f1 + 0.15 * m["per_class"]["not_tom"]["f1"], 4)
        if score > best_score:
            best_score = score
            best_metrics = m
            torch.save(
                {"epoch": ep, "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "val_metrics": m, "score": score},
                best_path,
            )
        if ep == 1 or ep % 5 == 0 or ep == args.epochs:
            print(
                f"  Ep {ep:02d}/{args.epochs} loss={tot_loss/max(1,n_b):.4f} score={score:.4f} | "
                f"not_tom={m['per_class']['not_tom']['f1']:.3f} tom1={m['per_class']['tom1']['f1']:.3f} "
                f"tom2={m['per_class']['tom2']['f1']:.3f} floor_tom={ft_f1:.3f}",
                flush=True,
            )
        vp.update_phase(
            3,
            pct=57.0 + 7.0 * (ep / args.epochs),
            detail=f"Fase 3b TomCQTNetV8 Ep {ep}/{args.epochs} (best={best_score:.4f})",
            substep=f"CQT Toms Val: tom1={m['per_class']['tom1']['f1']:.3f} tom2={m['per_class']['tom2']['f1']:.3f} ft={ft_f1:.3f}",
            item_cur=ep,
            item_total=args.epochs,
            write_md=(ep % 10 == 0 or ep == args.epochs),
        )

    # Export ONNX + parity verification
    ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
    model_cpu = TomCQTNetV8()
    model_cpu.load_state_dict(ckpt["model_state"])
    model_cpu.eval()
    wrapper = TomCQTNetV8Inference(model_cpu).eval()

    onnx_path = CHECKPOINTS_DIR / "tom_cqt_v8.onnx"
    dp = torch.randn(4, TOM_CQT_CH, TOM_PATCH_T, TOM_CQT_N_BINS)
    dc = torch.randn(4, TOM_CTX_DIM)
    torch.onnx.export(
        wrapper,
        (dp, dc),
        str(onnx_path),
        input_names=["patch", "ctx"],
        output_names=["probs"],
        dynamic_axes={"patch": {0: "batch"}, "ctx": {0: "batch"}, "probs": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    sess = make_safe_ort_session(onnx_path, get_ort_providers())
    with torch.no_grad():
        ref = wrapper(dp, dc).numpy()
    got = sess.run(["probs"], {"patch": dp.numpy(), "ctx": dc.numpy()})[0]
    max_diff = float(np.max(np.abs(ref - got)))
    print(f"[TomCQTNetV8] Exported {onnx_path.name} (max_diff={max_diff:.2e}) in {time.perf_counter()-t0:.1f}s", flush=True)

    meta = {
        "name": "tom_cqt_v8",
        "classes": list(TOM_CLASSES),
        "best_epoch": ckpt["epoch"],
        "best_score": best_score,
        "val_metrics": best_metrics,
        "onnx_parity_max_diff": max_diff,
    }
    (CHECKPOINTS_DIR / "tom_cqt_v8_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    vp.update_phase(
        3,
        pct=64.0,
        detail=f"Fase 3b completa (TomCQT best={best_score:.4f}) · Iniciando 3c",
        substep="TomCQTNetV8 exportado a ONNX · pasando a entrenamiento Drums V8",
        log_msg=f"Fase 3b COMPLETA: TomCQTNetV8 Val tom1={best_metrics['per_class']['tom1']['f1']:.3f} tom2={best_metrics['per_class']['tom2']['f1']:.3f} floor_tom={best_metrics['per_class']['floor_tom']['f1']:.3f} (ONNX diff={max_diff:.1e})",
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
