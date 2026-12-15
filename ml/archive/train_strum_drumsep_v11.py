"""Fase 2 (V11): Train StrumDrumSepV11 (42.5M STRUM Phase 3 + ControlNet 6-Stem DrumSep Adapter) at 100 FPS.

Two-stage curriculum on RX 6600 ROCm (< 6 GB VRAM, < 4.5 GB RAM):
  Stage A: Massive multi-domain adaptation on drums_v4_cache (1,568 clips) + ALL real BS-Roformer+DrumSep full songs
           (3x oversampled) with Zero-Init warmup (epoch 1) + differential LR full fine-tuning + EMA.
  Stage B: Pure real-mix BS-Roformer+DrumSep specialization on all ~700 real full songs with real event-F1 validation.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import CHECKPOINTS_DIR, FPS, ML_ROOT, NUM_CLASSES
from device_utils import get_torch_device
from eval_v7_tune import evaluate_drum_hits
from metrics import MIN_GAP_FRAMES, pick_peaks
from strum_drumsep_v11 import (
    V11_STRUM_CKPT,
    StrumDrumSepV11,
    build_strum_drumsep_v11,
    infer_strum_drumsep_v11_probs,
)
from v8_limits import apply_resource_limits, gpu_cooldown
import v11_progress as vp

DRUMS_V4_DIR = ML_ROOT / "data" / "drums_v4_cache"
DRUMS_V9_DIR = ML_ROOT / "data" / "v9_real_cache" / "drums_v9"
DRUMS_V11_DIR = Path("/run/media/santi/1TB 1/ch_v11_drums_cache")
BENCH_INDEX = ML_ROOT / "data_v8_ext4" / "v8_bench_cache" / "index.json"
MANIFEST_V5 = ML_ROOT / "data" / "manifest_v5.json"

CLS_NAMES = ("kick", "snare", "hihat", "tom1", "ride", "tom2", "crash", "floor_tom")
SEG_FRAMES = 1024  # 10.24 seconds @ 100 FPS

# Balanced class weights & positive weights (emphasizing rare toms & ride without hurting kick/snare/hihat)
CLASS_LOSS_W = [1.0, 1.15, 1.35, 2.20, 1.75, 2.30, 1.45, 2.60]
CLASS_POS_W = [1.8, 2.0, 2.0, 3.2, 2.4, 3.4, 2.3, 3.6]


def _get_blocked_ids() -> set[str]:
    bench_idx = json.loads(BENCH_INDEX.read_text(encoding="utf-8"))
    blocked = {s for v in bench_idx.values() if isinstance(v, list) for s in v}
    if MANIFEST_V5.is_file():
        m = json.loads(MANIFEST_V5.read_text(encoding="utf-8"))
        songs = m["songs"] if isinstance(m, dict) and "songs" in m else m
        for s in songs:
            if s.get("split") == "test" or "pleymo" in (s.get("artist", "") + s.get("name", "") + s["id"]).lower():
                blocked.add(s["id"])
    return blocked


def _collect_song_lists(include_v4: bool = True) -> tuple[list[dict], list[dict], list[dict]]:
    """Return (real_train, v4_train, real_val) with strict zero-leakage guarantee."""
    blocked = _get_blocked_ids()
    real_train: list[dict] = []
    real_val: list[dict] = []
    v4_train: list[dict] = []

    for src_name, d in (("v9_real", DRUMS_V9_DIR), ("v11_real", DRUMS_V11_DIR)):
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.npz")):
            if p.name.endswith(".tmp.npz") or p.stem in blocked:
                continue
            try:
                with np.load(p) as z:
                    sp = str(z["split"])
                    ev_f = z["event_frames"].astype(np.int32)
                    ev_c = z["event_classes"].astype(np.uint8)
                if sp == "test" or len(ev_f) < 50:
                    continue
                rec = {"path": p, "src": src_name, "split": sp, "is_real": True, "ev_f": ev_f, "ev_c": ev_c}
                if sp == "val":
                    real_val.append(rec)
                else:
                    real_train.append(rec)
            except Exception:
                continue

    if include_v4 and DRUMS_V4_DIR.is_dir():
        real_ids = {r["path"].stem for r in real_train} | {r["path"].stem for r in real_val}
        for p in sorted(DRUMS_V4_DIR.glob("*.npz")):
            if p.stem in blocked or p.stem in real_ids:
                continue
            try:
                with np.load(p) as z:
                    sp = str(z["split"])
                    ev_f = z["event_frames"].astype(np.int32)
                    ev_c = z["event_classes"].astype(np.uint8)
                if sp != "train" or len(ev_f) < 30:
                    continue
                v4_train.append({"path": p, "src": "v4_clip", "split": "train", "is_real": False, "ev_f": ev_f, "ev_c": ev_c})
            except Exception:
                continue

    return real_train, v4_train, real_val


def _compute_f7_norm_stats(entries: list[dict], max_songs: int = 120) -> tuple[np.ndarray, np.ndarray]:
    rng = random.Random(42)
    sample = list(entries)
    rng.shuffle(sample)
    sample = sample[:max_songs]
    s_sum = np.zeros((7, 128), dtype=np.float64)
    s_sq = np.zeros((7, 128), dtype=np.float64)
    n_tot = 0
    for e in sample:
        with np.load(e["path"]) as z:
            f = z["feat"].astype(np.float64)  # (7, T, 128)
        s_sum += f.sum(axis=1)
        s_sq += (f * f).sum(axis=1)
        n_tot += f.shape[1]
    mean = (s_sum / max(1, n_tot)).astype(np.float32)
    std = np.sqrt(np.maximum(1e-5, s_sq / max(1, n_tot) - mean.astype(np.float64) ** 2)).astype(np.float32)
    return mean, std


def _build_soft_targets(ev_f: np.ndarray, ev_c: np.ndarray, t_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Create (T, 8) Gaussian-soft targets ([0.35, 1.0, 0.35]) and (T, 8) exact onset mask."""
    y_soft = np.zeros((t_len, NUM_CLASSES), dtype=np.float32)
    y_hard = np.zeros((t_len, NUM_CLASSES), dtype=np.float32)
    for f, c in zip(ev_f, ev_c):
        fi, ci = int(f), int(c)
        if not (0 <= fi < t_len and 0 <= ci < NUM_CLASSES):
            continue
        y_hard[fi, ci] = 1.0
        y_soft[fi, ci] = 1.0
        if fi - 1 >= 0:
            y_soft[fi - 1, ci] = max(y_soft[fi - 1, ci], 0.35)
        if fi + 1 < t_len:
            y_soft[fi + 1, ci] = max(y_soft[fi + 1, ci], 0.35)
    return y_soft, y_hard


def _augment_f7_segment(seg_7ft: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply realistic log-mel augmentations on (7, 128, T) without corrupting onset timing."""
    x = seg_7ft.copy()
    # Global level jitter in log-mel domain
    if rng.random() < 0.7:
        x += float(rng.uniform(-0.35, 0.35))
    # Independent per-stem DrumSep gain jitter (teaches robustness to variable separation SNR)
    if rng.random() < 0.7:
        for ch in range(1, 7):
            x[ch] += float(rng.uniform(-0.25, 0.25))
    # Mild cross-stem bleed simulation on stems 1..6 (30% chance)
    if rng.random() < 0.30:
        alpha = float(rng.uniform(0.03, 0.12))
        x[1:7] = (1.0 - alpha) * x[1:7] + alpha * x[0:1]
    # Mild frequency masking (1 band of 4..10 mel bins)
    if rng.random() < 0.45:
        bw = int(rng.integers(4, 11))
        f0 = int(rng.integers(0, 128 - bw))
        x[:, f0 : f0 + bw, :] = x[:, f0 : f0 + bw, :].mean(axis=(1, 2), keepdims=True)
    return x


def _iter_sharded_crops(
    entries: list[dict],
    *,
    crops_per_song: int,
    shard_size: int = 16,
    batch_size: int = 4,
    rng: np.random.Generator,
):
    """Stream song-sharded 10.24s crops sequentially from HDD -> < 2.5 GB RAM, zero thrashing!"""
    order = list(entries)
    rng.shuffle(order)

    for s0 in range(0, len(order), shard_size):
        shard = order[s0 : s0 + shard_size]
        loaded_crops: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for e in shard:
            try:
                with np.load(e["path"]) as z:
                    feat = z["feat"].astype(np.float32)  # (7, T, 128)
            except Exception:
                continue
            t_len = feat.shape[1]
            if t_len < 128:
                continue
            y_soft, y_hard = _build_soft_targets(e["ev_f"], e["ev_c"], t_len)
            rare_frames = e["ev_f"][(e["ev_c"] == 3) | (e["ev_c"] == 4) | (e["ev_c"] == 5) | (e["ev_c"] == 6) | (e["ev_c"] == 7)]

            n_crops = crops_per_song if e["is_real"] else max(2, crops_per_song // 2)
            for k in range(n_crops):
                if t_len <= SEG_FRAMES:
                    st = 0
                elif len(rare_frames) > 0 and k < int(round(n_crops * 0.55)):
                    center = int(rare_frames[int(rng.integers(0, len(rare_frames)))])
                    jitter = int(rng.integers(-SEG_FRAMES // 3, SEG_FRAMES // 3))
                    st = max(0, min(t_len - SEG_FRAMES, center - SEG_FRAMES // 2 + jitter))
                else:
                    st = int(rng.integers(0, max(1, t_len - SEG_FRAMES + 1)))
                en = min(t_len, st + SEG_FRAMES)
                seg_f = np.transpose(feat[:, st:en, :], (0, 2, 1))  # (7, 128, L)
                seg_ys = y_soft[st:en]
                seg_yh = y_hard[st:en]
                if seg_f.shape[-1] < SEG_FRAMES:
                    pad = SEG_FRAMES - seg_f.shape[-1]
                    seg_f = np.pad(seg_f, ((0, 0), (0, 0), (0, pad)), mode="edge")
                    seg_ys = np.pad(seg_ys, ((0, pad), (0, 0)), mode="constant")
                    seg_yh = np.pad(seg_yh, ((0, pad), (0, 0)), mode="constant")
                seg_f = _augment_f7_segment(seg_f, rng)
                loaded_crops.append((seg_f.astype(np.float16), seg_ys.astype(np.float16), seg_yh.astype(np.float16)))
            del feat, y_soft, y_hard

        if not loaded_crops:
            continue
        perm = rng.permutation(len(loaded_crops))
        for b0 in range(0, len(perm) - batch_size + 1, batch_size):
            idxs = perm[b0 : b0 + batch_size]
            xb = np.stack([loaded_crops[i][0] for i in idxs], axis=0).astype(np.float32)
            ysb = np.stack([loaded_crops[i][1] for i in idxs], axis=0).astype(np.float32)
            yhb = np.stack([loaded_crops[i][2] for i in idxs], axis=0).astype(np.float32)
            yield xb, ysb, yhb
        del loaded_crops


def _compute_loss(
    out: dict[str, torch.Tensor],
    y_soft: torch.Tensor,
    y_hard: torch.Tensor,
    cls_w: torch.Tensor,
    pos_w: torch.Tensor,
) -> torch.Tensor:
    # 1. Primary multi-class onset focal BCE with soft Gaussian targets (±10ms tolerance)
    mc_lg = out["mc_onset_logits"].float()
    mc_p = torch.sigmoid(mc_lg)
    bce = F.binary_cross_entropy_with_logits(mc_lg, y_soft, reduction="none")
    pt = torch.where(y_soft >= 0.5, mc_p, 1.0 - mc_p)
    focal = ((1.0 - pt).clamp(min=1e-4) ** 1.5) * bce
    pw = torch.where(y_soft >= 0.5, pos_w.view(1, 1, 8), torch.ones_like(y_soft))
    loss_mc = (focal * pw * cls_w.view(1, 1, 8)).mean()

    # 2. Auxiliary binary onset loss (sharper temporal peak localization)
    y_any = y_soft.amax(dim=-1, keepdim=True)
    on_lg = out["onset_logits"].float()
    on_bce = F.binary_cross_entropy_with_logits(on_lg, y_any, reduction="none")
    on_pw = torch.where(y_any >= 0.5, torch.full_like(y_any, 2.5), torch.ones_like(y_any))
    loss_on = (on_bce * on_pw).mean()

    # 3. Auxiliary class-at-onset loss (keeps stage-2 classifier sharp on active frames)
    onset_mask = (y_hard.amax(dim=-1, keepdim=True) > 0.5).float()
    cl_lg = out["class_logits"].float()
    cl_bce = F.binary_cross_entropy_with_logits(cl_lg, y_hard, reduction="none") * cls_w.view(1, 1, 8)
    loss_cl = (cl_bce * onset_mask).sum() / (onset_mask.sum() * NUM_CLASSES + 1e-5)

    return loss_mc + 0.25 * loss_on + 0.25 * loss_cl


def _eval_real_val(model: StrumDrumSepV11, val_entries: list[dict], device: str, max_val: int = 40) -> dict:
    model.eval()
    sub = val_entries[:max_val]
    pred_hits = []
    gt_refs = []
    ths = [0.45, 0.42, 0.42, 0.48, 0.45, 0.48, 0.45, 0.48]
    for e in sub:
        with np.load(e["path"]) as z:
            f7 = z["feat"].astype(np.float32)
        probs = infer_strum_drumsep_v11_probs(f7, model=model, device=device, seg_frames=SEG_FRAMES, overlap=0.5)
        hits = []
        from config import CLASS_TO_CH
        for c in range(NUM_CLASSES):
            lane, is_cym = CLASS_TO_CH[c]
            for t in pick_peaks(probs[:, c], ths[c], MIN_GAP_FRAMES[c], fps=FPS):
                hits.append({"t": float(t), "lane": lane, "cymbal": is_cym, "cls": CLS_NAMES[c]})
        pred_hits.append(hits)
        refs = [np.sort(e["ev_f"][e["ev_c"] == c].astype(np.float64) / FPS) for c in range(NUM_CLASSES)]
        gt_refs.append(refs)
    return evaluate_drum_hits(pred_hits, gt_refs)


def _update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.994) -> None:
    with torch.no_grad():
        for ep, mp in zip(ema_model.parameters(), model.parameters()):
            ep.data.mul_(decay).add_(mp.data, alpha=1.0 - decay)
        for eb, mb in zip(ema_model.buffers(), model.buffers()):
            eb.data.copy_(mb.data)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-a-epochs", type=int, default=8)
    ap.add_argument("--stage-b-epochs", type=int, default=6)
    ap.add_argument("--crops-per-song", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    apply_resource_limits(cpu_threads=4, vram_fraction=0.78, nice_delta=10)
    dev_obj, dev_name = get_torch_device()
    device = str(dev_obj)
    print(f"[V11 Train] Device={device} ({dev_name})", flush=True)

    vp.update_phase(2, status="running", pct=2.0, detail="Indexando canciones reales + v4_cache (cero fuga)...", substep="Preparando dataset V11")
    real_train, v4_train, real_val = _collect_song_lists(include_v4=True)
    print(f"[V11 Train] real_train={len(real_train)}, v4_train={len(v4_train)}, real_val={len(real_val)}", flush=True)
    if len(real_train) < 100:
        raise RuntimeError(f"Expected >=100 real_train songs, got {len(real_train)}")

    model = build_strum_drumsep_v11(dropout=0.25)
    if args.resume and V11_STRUM_CKPT.is_file():
        ck = torch.load(V11_STRUM_CKPT, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state_dict"], strict=True)
        print(f"[V11 Train] Resumed from {V11_STRUM_CKPT}", flush=True)
    else:
        mean, std = _compute_f7_norm_stats(real_train, max_songs=140)
        model.f7_mean.copy_(torch.from_numpy(mean).view(1, 7, 128, 1))
        model.f7_std.copy_(torch.from_numpy(std).view(1, 7, 128, 1))
        print(f"[V11 Train] Computed real-mix f7 norm stats (ch0 mean={mean[0].mean():.2f}, std={std[0].mean():.2f})", flush=True)

    model.to(device)
    ema_model = copy.deepcopy(model).to(device).eval()

    cls_w = torch.tensor(CLASS_LOSS_W, dtype=torch.float32, device=device)
    pos_w = torch.tensor(CLASS_POS_W, dtype=torch.float32, device=device)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    rng = np.random.default_rng(11011)

    total_epochs = args.stage_a_epochs + args.stage_b_epochs
    best_score = -1.0
    history = []

    def _make_optimizer(stage: str, ep_in_stage: int):
        adapter_params, head_params, back_params = [], [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if "drumsep_adapter" in name or name in ("ch0_scale", "ch0_bias"):
                adapter_params.append(p)
            elif any(k in name for k in ("multiclass_onset_detector", "classifier", "onset_detector", "feature_proj")):
                head_params.append(p)
            else:
                back_params.append(p)
        if stage == "A" and ep_in_stage == 0:
            groups = [
                {"params": adapter_params, "lr": 4e-4},
                {"params": head_params, "lr": 3e-4},
            ]
        elif stage == "A":
            groups = [
                {"params": adapter_params, "lr": 2.5e-4},
                {"params": head_params, "lr": 2.0e-4},
                {"params": back_params, "lr": 4.0e-5},
            ]
        else:
            groups = [
                {"params": adapter_params, "lr": 8.0e-5},
                {"params": head_params, "lr": 8.0e-5},
                {"params": back_params, "lr": 1.5e-5},
            ]
        return torch.optim.AdamW(groups, weight_decay=1e-4)

    global_ep = 0
    for stage_name, n_eps in (("A", args.stage_a_epochs), ("B", args.stage_b_epochs)):
        if n_eps <= 0:
            continue
        if stage_name == "B" and V11_STRUM_CKPT.is_file():
            # Reload best EMA from Stage A before specializing on 100% real-mix!
            ck = torch.load(V11_STRUM_CKPT, map_location="cpu", weights_only=False)
            model.load_state_dict(ck["ema_state_dict"], strict=True)
            ema_model.load_state_dict(ck["ema_state_dict"], strict=True)
            print(f"[V11 Stage B] Reloaded best Stage-A EMA (val_total={ck.get('best_val_total', 0):.4f})", flush=True)

        for ep in range(n_eps):
            global_ep += 1
            t_ep = time.perf_counter()
            if stage_name == "A" and ep == 0:
                model.set_backbone_frozen(True)
                opt = _make_optimizer("A", 0)
            elif stage_name == "A" and ep == 1:
                model.set_backbone_frozen(False)
                opt = _make_optimizer("A", 1)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_eps - 1), eta_min=5e-6)
            elif stage_name == "B" and ep == 0:
                model.set_backbone_frozen(False)
                opt = _make_optimizer("B", 0)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_eps), eta_min=2e-6)

            # Build epoch song pool
            if stage_name == "A":
                # 3x real BS-Roformer+DrumSep + 1x v4_cache clips (~65% real-mix batches!)
                pool = real_train * 2 + random.Random(1000 + global_ep).sample(v4_train, min(len(v4_train), len(real_train)))
                cps = args.crops_per_song
            else:
                pool = real_train
                cps = args.crops_per_song + 2

            model.train()
            opt.zero_grad(set_to_none=True)
            loss_sum = 0.0
            n_steps = 0
            for step_i, (xb, ysb, yhb) in enumerate(
                _iter_sharded_crops(pool, crops_per_song=cps, shard_size=14, batch_size=args.batch_size, rng=rng)
            ):
                xt = torch.from_numpy(xb).to(device, non_blocking=True)
                yst = torch.from_numpy(ysb).to(device, non_blocking=True)
                yht = torch.from_numpy(yhb).to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                    out = model(xt)
                    loss = _compute_loss(out, yst, yht, cls_w, pos_w) / args.grad_accum
                scaler.scale(loss).backward()
                if (step_i + 1) % args.grad_accum == 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    _update_ema(ema_model, model, decay=0.992 if stage_name == "A" else 0.995)
                loss_sum += float(loss.item()) * args.grad_accum
                n_steps += 1
                if n_steps % 200 == 0:
                    print(f"  [St{stage_name} Ep {global_ep:02d}/{total_epochs}] step={n_steps} loss={loss_sum/n_steps:.4f}", flush=True)

            if not (stage_name == "A" and ep == 0):
                sched.step()

            # Evaluate EMA model on real BS-Roformer+DrumSep val set (full songs!)
            val_res = _eval_real_val(ema_model, real_val, device=device, max_val=40)
            val_tot = float(val_res["total"])
            val_mac = float(val_res["macro_f1"])
            val_mic = float(val_res["micro_f1"])
            pcs = {c: round(val_res["per_class"][c]["f1"], 3) for c in CLS_NAMES}
            tom_f1 = round((pcs["tom1"] + pcs["tom2"] + pcs["floor_tom"]) / 3.0, 4)
            ep_sec = round(time.perf_counter() - t_ep, 1)

            rec = {
                "stage": stage_name,
                "epoch": global_ep,
                "train_loss": round(loss_sum / max(1, n_steps), 4),
                "val_total": round(val_tot, 4),
                "val_macro": round(val_mac, 4),
                "val_micro": round(val_mic, 4),
                "val_tom_f1": tom_f1,
                "per_class": pcs,
                "elapsed_sec": ep_sec,
            }
            history.append(rec)
            print(
                f"[St{stage_name} Ep {global_ep:02d}/{total_epochs}] loss={rec['train_loss']:.4f} | "
                f"RealVal Total={val_tot*100:.2f}% (Mac={val_mac*100:.2f}%, Mic={val_mic*100:.2f}%, TomF1={tom_f1*100:.2f}%) | "
                f"{pcs} ({ep_sec:.0f}s)",
                flush=True,
            )

            is_best = val_tot > best_score
            if is_best:
                best_score = val_tot
                torch.save(
                    {
                        "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                        "ema_state_dict": {k: v.cpu() for k, v in ema_model.state_dict().items()},
                        "use_ema": True,
                        "best_val_total": best_score,
                        "best_val_macro": val_mac,
                        "best_val_micro": val_mic,
                        "best_per_class": pcs,
                        "epoch": global_ep,
                        "stage": stage_name,
                    },
                    V11_STRUM_CKPT,
                )
                print(f"  >>> NEW BEST StrumDrumSepV11 saved! RealVal={best_score*100:.2f}% (TomF1={tom_f1*100:.2f}%) <<<", flush=True)

            (CHECKPOINTS_DIR / "strum_drumsep_v11_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            pct = round(100.0 * global_ep / max(1, total_epochs), 1)
            vp.update_phase(
                2,
                status="running" if global_ep < total_epochs else "done",
                pct=pct,
                detail=f"Stage {stage_name} Ep {global_ep}/{total_epochs} · Best RealVal={best_score*100:.2f}% (Mic={val_mic*100:.2f}%, TomF1={tom_f1*100:.2f}%)",
                substep=f"STRUM-DrumSep-V11 Ep {global_ep}/{total_epochs}: Total={val_tot*100:.2f}% K={pcs['kick']:.2f} S={pcs['snare']:.2f} H={pcs['hihat']:.2f} T1={pcs['tom1']:.2f} R={pcs['ride']:.2f} T2={pcs['tom2']:.2f} Cr={pcs['crash']:.2f} FT={pcs['floor_tom']:.2f}",
                log_msg=f"Fase 2 [St{stage_name} Ep {global_ep}/{total_epochs}]: RealVal={val_tot*100:.2f}% (Mic={val_mic*100:.2f}%, TomF1={tom_f1*100:.2f}%)" + (" [BEST]" if is_best else ""),
                write_md=True,
            )
            gpu_cooldown(1.0)


if __name__ == "__main__":
    main()

