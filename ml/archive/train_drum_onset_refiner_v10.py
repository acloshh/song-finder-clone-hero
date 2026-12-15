"""Phase 3 (V10): Train DrumOnsetRefinerV10 on all 450 real BS-Roformer + MDX23C-DrumSep songs."""
from __future__ import annotations

import argparse
from collections import OrderedDict
import gc
import json
from pathlib import Path
import time

import numpy as np
from scipy.signal import find_peaks
import torch
from torch.utils.data import DataLoader, Dataset

from config import CHECKPOINTS_DIR, ML_ROOT, NUM_CLASSES
from device_utils import get_ort_providers, get_torch_device
from drum_onset_refiner_v10 import (
    CQT_BINS,
    CTX_DIM,
    MEL_POOLED_BINS,
    WIN_FRAMES,
    DrumOnsetRefinerV10,
    DrumOnsetRefinerV10Inference,
    extract_candidate_context,
    extract_onset_patch,
)
from v8_limits import apply_resource_limits, gpu_cooldown, make_safe_ort_session
import v10_progress as vp

DEFAULT_DRUMS_V9_DIR = ML_ROOT / "data" / "v9_real_cache" / "drums_v9"
CLS_NAMES = ("kick", "snare", "hihat", "tom1", "ride", "tom2", "crash", "floor_tom")


def _index_song_candidates(npz_path: Path) -> dict:
    """Build lightweight candidate table (frame indices + 8-bit targets + sampling weights) for one song."""
    with np.load(npz_path) as z:
        p_base = z["p_base"].astype(np.float32)
        ev_f = z["event_frames"].astype(np.int32)
        ev_c = z["event_classes"].astype(np.uint8)
        split = str(z["split"])
    t_len = p_base.shape[0]

    # Group simultaneous ground truth hits within ±2 frames (20ms)
    order = np.argsort(ev_f)
    ev_f, ev_c = ev_f[order], ev_c[order]
    gt_frames: list[int] = []
    gt_labels: list[np.ndarray] = []
    for f, c in zip(ev_f, ev_c):
        fi, ci = int(f), int(c)
        if not (0 <= fi < t_len and 0 <= ci < NUM_CLASSES):
            continue
        if gt_frames and (fi - gt_frames[-1]) <= 2:
            gt_labels[-1][ci] = 1.0
        else:
            gt_frames.append(fi)
            lbl = np.zeros(NUM_CLASSES, dtype=np.float32)
            lbl[ci] = 1.0
            gt_labels.append(lbl)

    gt_arr = np.asarray(gt_frames, dtype=np.int32)

    # Hard-negative mining: frames where p_base has a peak >= 0.22 with NO GT hit within ±5 frames (50ms)
    neg_set: set[int] = set()
    for c in range(NUM_CLASSES):
        pks, _ = find_peaks(p_base[:, c], height=0.22, distance=4)
        for pk in pks:
            neg_set.add(int(pk))

    # Merge nearby candidate peaks and filter those within ±5 frames of GT
    neg_frames: list[int] = []
    for f in sorted(neg_set):
        if neg_frames and (f - neg_frames[-1]) <= 2:
            continue
        if len(gt_arr) > 0:
            ix = int(np.searchsorted(gt_arr, f))
            near = False
            for j in (ix - 1, ix):
                if 0 <= j < len(gt_arr) and abs(int(gt_arr[j]) - f) <= 5:
                    near = True
                    break
            if near:
                continue
        neg_frames.append(f)

    # Combine & sort all candidates so neighbor context sees the true dense candidate stream!
    all_f = list(gt_frames) + neg_frames
    all_y = list(gt_labels) + [np.zeros(NUM_CLASSES, dtype=np.float32) for _ in neg_frames]
    if not all_f:
        return {"path": npz_path, "split": split, "frames": np.zeros(0, np.int32), "labels": np.zeros((0, 8), np.float32), "rare_idx": np.zeros(0, np.int32), "neg_idx": np.zeros(0, np.int32)}

    perm = np.argsort(all_f)
    frames = np.asarray(all_f, dtype=np.int32)[perm]
    labels = np.stack(all_y, axis=0)[perm].astype(np.float32)
    is_rare = (labels[:, 3] > 0.5) | (labels[:, 4] > 0.5) | (labels[:, 5] > 0.5) | (labels[:, 6] > 0.5) | (labels[:, 7] > 0.5)
    is_neg = labels.sum(axis=1) < 0.5
    return {
        "path": npz_path,
        "split": split,
        "frames": frames,
        "labels": labels,
        "rare_idx": np.flatnonzero(is_rare).astype(np.int32),
        "neg_idx": np.flatnonzero(is_neg).astype(np.int32),
    }


def _compute_norm_stats(entries: list[dict], max_songs: int = 80) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mel_sum = np.zeros(7, dtype=np.float64)
    mel_sq = np.zeros(7, dtype=np.float64)
    mel_n = 0
    cqt_sum = np.zeros(3, dtype=np.float64)
    cqt_sq = np.zeros(3, dtype=np.float64)
    cqt_n = 0
    for e in entries[:max_songs]:
        with np.load(e["path"]) as z:
            f = z["feat"].astype(np.float32)
            q = z["tom_cqt"].astype(np.float32)
        mel_sum += f.sum(axis=(1, 2))
        mel_sq += (f * f).sum(axis=(1, 2))
        mel_n += f.shape[1] * f.shape[2]
        cqt_sum += q.sum(axis=(1, 2))
        cqt_sq += (q * q).sum(axis=(1, 2))
        cqt_n += q.shape[1] * q.shape[2]
    m_mean = (mel_sum / max(1, mel_n)).astype(np.float32)
    m_std = np.sqrt(np.maximum(1e-5, mel_sq / max(1, mel_n) - m_mean.astype(np.float64) ** 2)).astype(np.float32)
    q_mean = (cqt_sum / max(1, cqt_n)).astype(np.float32)
    q_std = np.sqrt(np.maximum(1e-5, cqt_sq / max(1, cqt_n) - q_mean.astype(np.float64) ** 2)).astype(np.float32)
    return m_mean, m_std, q_mean, q_std


def _iter_song_sharded_batches(
    entries: list[dict],
    m_mean: np.ndarray,
    m_std: np.ndarray,
    q_mean: np.ndarray,
    q_std: np.ndarray,
    *,
    rng: np.random.Generator,
    shard_songs: int = 16,
    patches_per_song: int = 140,
    batch_size: int = 128,
):
    """Read each .npz ONCE per epoch in shuffled shards -> 120x less disk I/O, < 1.5 GB RAM!"""
    order = rng.permutation(len(entries))
    mm = m_mean.reshape(1, 7, 1, 1)
    ms = m_std.reshape(1, 7, 1, 1)
    qm = q_mean.reshape(1, 3, 1, 1)
    qs = q_std.reshape(1, 3, 1, 1)

    for sh_start in range(0, len(order), shard_songs):
        sh_idx = order[sh_start : sh_start + shard_songs]
        mel_list, cqt_list, ctx_list, y_list = [], [], [], []
        for idx in sh_idx:
            e = entries[int(idx)]
            n_all = len(e["frames"])
            if n_all < 10:
                continue
            with np.load(e["path"]) as z:
                feat = z["feat"]
                cqt = z["tom_cqt"]
                ds = z["ds_envs"].astype(np.float32)
                pb = z["p_base"].astype(np.float32)
            ctx_all = extract_candidate_context(e["frames"], ds, pb)
            n_pick = min(patches_per_song, n_all)
            rare = e["rare_idx"]
            neg = e["neg_idx"]
            chosen = []
            # 45% rare (toms/ride/crash), 30% hard-negatives, 25% uniform
            n_rare = int(round(n_pick * 0.45))
            n_neg = int(round(n_pick * 0.30))
            if len(rare) > 0:
                chosen.append(rng.choice(rare, size=n_rare, replace=(len(rare) < n_rare)))
            if len(neg) > 0:
                chosen.append(rng.choice(neg, size=n_neg, replace=(len(neg) < n_neg)))
            n_rem = max(1, n_pick - sum(len(c) for c in chosen))
            chosen.append(rng.integers(0, n_all, size=n_rem))
            c_idx = np.concatenate(chosen)

            t_len = feat.shape[1]
            m_arr = np.empty((len(c_idx), 7, WIN_FRAMES, MEL_POOLED_BINS), dtype=np.float32)
            q_arr = np.empty((len(c_idx), 3, WIN_FRAMES, CQT_BINS), dtype=np.float32)
            for k, ci in enumerate(c_idx):
                fr = int(e["frames"][int(ci)])
                if rng.random() < 0.50:
                    fr = max(0, min(t_len - 1, fr + int(rng.integers(-1, 2))))
                m_arr[k], q_arr[k] = extract_onset_patch(feat, cqt, fr)
            c_arr = ctx_all[c_idx].copy()
            y_arr = e["labels"][c_idx].copy()

            # Gain augmentation + random p_base dropout (35%) so audio+CQT drives decisions!
            gain_mask = rng.random(len(c_idx)) < 0.55
            if gain_mask.any():
                m_arr[gain_mask] += rng.uniform(-0.6, 0.6, size=(int(gain_mask.sum()), 1, 1, 1)).astype(np.float32)
            drop_pb = rng.random(len(c_idx)) < 0.35
            if drop_pb.any():
                c_arr[drop_pb, 24:32] = 0.0
            drop_nb = rng.random(len(c_idx)) < 0.15
            if drop_nb.any():
                c_arr[drop_nb, 32:] = 0.0

            mel_list.append(m_arr)
            cqt_list.append(q_arr)
            ctx_list.append(c_arr)
            y_list.append(y_arr)
            del feat, cqt, ds, pb, ctx_all

        if not mel_list:
            continue
        mel_sh = (np.concatenate(mel_list, axis=0) - mm) / (ms + 1e-5)
        cqt_sh = (np.concatenate(cqt_list, axis=0) - qm) / (qs + 1e-5)
        ctx_sh = np.concatenate(ctx_list, axis=0)
        y_sh = np.concatenate(y_list, axis=0)
        del mel_list, cqt_list, ctx_list, y_list

        perm = rng.permutation(len(y_sh))
        for st in range(0, len(perm) - batch_size + 1, batch_size):
            bi = perm[st : st + batch_size]
            yield (
                torch.from_numpy(mel_sh[bi]),
                torch.from_numpy(cqt_sh[bi]),
                torch.from_numpy(ctx_sh[bi]),
                torch.from_numpy(y_sh[bi]),
            )
        del mel_sh, cqt_sh, ctx_sh, y_sh


def _prebuild_val_cache(
    val_entries: list[dict],
    m_mean: np.ndarray,
    m_std: np.ndarray,
    q_mean: np.ndarray,
    q_std: np.ndarray,
    max_per_song: int = 450,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Pre-extract float16 val patches ONCE (~350 MB RAM) so every epoch validates in ~2 seconds!"""
    mm = m_mean.reshape(1, 7, 1, 1)
    ms = m_std.reshape(1, 7, 1, 1)
    qm = q_mean.reshape(1, 3, 1, 1)
    qs = q_std.reshape(1, 3, 1, 1)
    cache = []
    rng = np.random.default_rng(777)
    for e in val_entries:
        frames = e["frames"]
        if len(frames) == 0:
            continue
        with np.load(e["path"]) as z:
            feat = z["feat"]
            cqt = z["tom_cqt"]
            ds = z["ds_envs"].astype(np.float32)
            pb = z["p_base"].astype(np.float32)
        ctx = extract_candidate_context(frames, ds, pb)
        if len(frames) > max_per_song:
            # Always keep ALL rare + hard-neg + uniform subsample of common
            keep = set(e["rare_idx"].tolist()) | set(e["neg_idx"].tolist())
            if len(keep) < max_per_song:
                rem = [i for i in range(len(frames)) if i not in keep]
                extra = rng.choice(rem, size=min(len(rem), max_per_song - len(keep)), replace=False)
                keep.update(extra.tolist())
            idx = np.asarray(sorted(keep)[:max_per_song], dtype=np.int32)
        else:
            idx = np.arange(len(frames), dtype=np.int32)
        mel_b = np.empty((len(idx), 7, WIN_FRAMES, MEL_POOLED_BINS), dtype=np.float32)
        cqt_b = np.empty((len(idx), 3, WIN_FRAMES, CQT_BINS), dtype=np.float32)
        for k, i in enumerate(idx):
            mel_b[k], cqt_b[k] = extract_onset_patch(feat, cqt, int(frames[int(i)]))
        mel_b = ((mel_b - mm) / (ms + 1e-5)).astype(np.float16)
        cqt_b = ((cqt_b - qm) / (qs + 1e-5)).astype(np.float16)
        cache.append((mel_b, cqt_b, ctx[idx].astype(np.float16), e["labels"][idx].astype(np.uint8)))
    return cache


def _eval_val_cached(model: DrumOnsetRefinerV10, val_cache: list[tuple], device) -> tuple[float, dict]:
    model.eval()
    tp = np.zeros(NUM_CLASSES, dtype=np.int64)
    fp = np.zeros(NUM_CLASSES, dtype=np.int64)
    fn = np.zeros(NUM_CLASSES, dtype=np.int64)
    with torch.no_grad():
        for mel16, cqt16, ctx16, y8 in val_cache:
            n = len(y8)
            preds = np.empty((n, NUM_CLASSES), dtype=np.float32)
            for st in range(0, n, 256):
                en = min(n, st + 256)
                tm = torch.from_numpy(mel16[st:en].astype(np.float32)).to(device)
                tq = torch.from_numpy(cqt16[st:en].astype(np.float32)).to(device)
                tc = torch.from_numpy(ctx16[st:en].astype(np.float32)).to(device)
                preds[st:en] = torch.sigmoid(model(tm, tq, tc)).cpu().numpy()
            p_bin = preds >= 0.50
            y_bin = y8 >= 1
            tp += (p_bin & y_bin).sum(axis=0)
            fp += (p_bin & ~y_bin).sum(axis=0)
            fn += (~p_bin & y_bin).sum(axis=0)

    per_cls = {}
    f1s = []
    for c, name in enumerate(CLS_NAMES):
        p = float(tp[c] / max(1, tp[c] + fp[c]))
        r = float(tp[c] / max(1, tp[c] + fn[c]))
        f1 = 2 * p * r / max(1e-8, p + r)
        per_cls[name] = {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}
        f1s.append(f1)
    mac = float(np.mean(f1s))
    tot_tp, tot_fp, tot_fn = int(tp.sum()), int(fp.sum()), int(fn.sum())
    mp = tot_tp / max(1, tot_tp + tot_fp)
    mr = tot_tp / max(1, tot_tp + tot_fn)
    mic = 2 * mp * mr / max(1e-8, mp + mr)
    tom_f1 = float(np.mean([per_cls["tom1"]["f1"], per_cls["tom2"]["f1"], per_cls["floor_tom"]["f1"]]))
    score = round(0.40 * mac + 0.35 * mic + 0.25 * tom_f1, 4)
    return score, {"macro_f1": round(mac, 4), "micro_f1": round(mic, 4), "tom_f1": round(tom_f1, 4), "per_class": per_cls}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Two-Stage DrumOnsetRefinerV10 on 450 real BS-Roformer songs")
    parser.add_argument("--drums-dir", type=Path, default=DEFAULT_DRUMS_V9_DIR)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--patches-per-song", type=int, default=140)
    parser.add_argument("--lr", type=float, default=7.0e-4)
    args = parser.parse_args()
    apply_resource_limits(cpu_threads=4, vram_fraction=0.72, nice_delta=15)

    vp.update_phase(
        3,
        status="running",
        pct=2.0,
        detail="Indexando candidatos positivos y hard-negatives en 450 temas reales BS-Roformer+DrumSep...",
        substep="Preparando índice Stage-2 (positivos + hard-negative bleed mining)...",
        log_msg="Iniciando Fase 3 V10: DrumOnsetRefinerV10 (Song-Sharded 120x más rápido sobre 450 temas reales)",
    )

    all_paths = sorted(args.drums_dir.glob("*.npz"))
    train_entries, val_entries = [], []
    tot_pos = tot_neg = 0
    for i, p in enumerate(all_paths, 1):
        e = _index_song_candidates(p)
        if len(e["frames"]) < 10:
            continue
        tot_neg += len(e["neg_idx"])
        tot_pos += len(e["frames"]) - len(e["neg_idx"])
        if e["split"] == "val":
            val_entries.append(e)
        else:
            train_entries.append(e)
        if i % 90 == 0:
            vp.update_phase(3, pct=2.0 + 6.0 * (i / len(all_paths)), detail=f"Indexando 450 temas reales ({i}/{len(all_paths)})")

    print(
        f"[DrumOnsetRefinerV10] Songs: train={len(train_entries)}, val={len(val_entries)} | "
        f"Total candidates: pos={tot_pos:,}, hard_neg={tot_neg:,}",
        flush=True,
    )
    m_mean, m_std, q_mean, q_std = _compute_norm_stats(train_entries, max_songs=60)
    val_subset = val_entries[:30] if len(val_entries) > 30 else val_entries
    val_cache = _prebuild_val_cache(val_subset, m_mean, m_std, q_mean, q_std, max_per_song=420)
    print(f"[DrumOnsetRefinerV10] Pre-cached {len(val_cache)} val songs ({sum(len(v[3]) for v in val_cache):,} patches)", flush=True)

    device, _ = get_torch_device()
    model = DrumOnsetRefinerV10(dropout=0.25).to(device)
    print(f"[DrumOnsetRefinerV10] params={sum(p.numel() for p in model.parameters()):,}", flush=True)

    pos_w = torch.tensor([1.0, 1.1, 1.1, 1.6, 1.4, 1.8, 1.3, 2.0], device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=2e-5)

    best_path = CHECKPOINTS_DIR / "drum_onset_refiner_v10_best.pt"
    best_score = -1.0
    t_start = time.perf_counter()
    rng = np.random.default_rng(10103)

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        tot_loss, n_b = 0.0, 0
        for mel_p, cqt_p, ctx, y in _iter_song_sharded_batches(
            train_entries, m_mean, m_std, q_mean, q_std,
            rng=rng, shard_songs=16, patches_per_song=args.patches_per_song, batch_size=args.batch_size,
        ):
            mel_p = mel_p.to(device)
            cqt_p = cqt_p.to(device)
            ctx = ctx.to(device)
            y = y.to(device)

            opt.zero_grad(set_to_none=True)
            logits = model(mel_p, cqt_p, ctx)
            y_s = y * 0.99 + 0.005
            bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, y_s, pos_weight=pos_w, reduction="none")
            pt = torch.exp(-bce)
            loss = (((1.0 - pt) ** 1.0) * bce).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            tot_loss += float(loss.detach().cpu())
            n_b += 1
        sched.step()
        avg_loss = tot_loss / max(1, n_b)

        val_sc, val_m = _eval_val_cached(model, val_cache, device)
        ep_sec = time.perf_counter() - ep_t0
        pc = val_m["per_class"]
        print(
            f"  [RefinerV10 Ep {ep:02d}/{args.epochs}] {ep_sec:.1f}s loss={avg_loss:.4f} sc={val_sc:.4f} | "
            f"Mac={val_m['macro_f1']:.4f} Mic={val_m['micro_f1']:.4f} TomF1={val_m['tom_f1']:.4f} | "
            f"K={pc['kick']['f1']:.3f} S={pc['snare']['f1']:.3f} H={pc['hihat']['f1']:.3f} "
            f"T1={pc['tom1']['f1']:.3f} R={pc['ride']['f1']:.3f} T2={pc['tom2']['f1']:.3f} "
            f"Cr={pc['crash']['f1']:.3f} FT={pc['floor_tom']['f1']:.3f}",
            flush=True,
        )
        if val_sc > best_score:
            best_score = val_sc
            torch.save(
                {
                    "epoch": ep,
                    "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "best_score": best_score,
                    "val_metrics": val_m,
                    "mel_mean": m_mean,
                    "mel_std": m_std,
                    "cqt_mean": q_mean,
                    "cqt_std": q_std,
                },
                best_path,
            )

        elapsed = time.perf_counter() - t_start
        vp.update_phase(
            3,
            pct=10.0 + 86.0 * (ep / args.epochs),
            detail=f"DrumOnsetRefinerV10 Ep {ep}/{args.epochs} (best={best_score:.4f}, TomF1={val_m['tom_f1']:.3f})",
            substep=f"RefinerV10 Val: Mac={val_m['macro_f1']:.3f} Mic={val_m['micro_f1']:.3f} T1={pc['tom1']['f1']:.3f} T2={pc['tom2']['f1']:.3f} FT={pc['floor_tom']['f1']:.3f}",
            item_cur=ep,
            item_total=args.epochs,
            eta_sec=(elapsed / ep) * (args.epochs - ep),
            write_md=(ep % 2 == 0 or ep == args.epochs),
        )
        gpu_cooldown(0.3)

    # Export ONNX & verify parity
    ck = torch.load(best_path, map_location="cpu", weights_only=False)
    m_cpu = DrumOnsetRefinerV10(dropout=0.0)
    m_cpu.load_state_dict(ck["model_state"])
    wrap = DrumOnsetRefinerV10Inference(
        m_cpu.eval(),
        torch.from_numpy(ck["mel_mean"]),
        torch.from_numpy(ck["mel_std"]),
        torch.from_numpy(ck["cqt_mean"]),
        torch.from_numpy(ck["cqt_std"]),
    ).eval()

    onnx_path = CHECKPOINTS_DIR / "drum_onset_refiner_v10.onnx"
    dm = torch.randn(4, 7, WIN_FRAMES, MEL_POOLED_BINS)
    dq = torch.randn(4, 3, WIN_FRAMES, CQT_BINS)
    dc = torch.randn(4, CTX_DIM)
    torch.onnx.export(
        wrap,
        (dm, dq, dc),
        str(onnx_path),
        input_names=["mel_p", "cqt_p", "ctx"],
        output_names=["probs"],
        dynamic_axes={"mel_p": {0: "batch"}, "cqt_p": {0: "batch"}, "ctx": {0: "batch"}, "probs": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    sess = make_safe_ort_session(onnx_path, get_ort_providers())
    with torch.no_grad():
        ref = wrap(dm, dq, dc).numpy()
    got = sess.run(["probs"], {"mel_p": dm.numpy(), "cqt_p": dq.numpy(), "ctx": dc.numpy()})[0]
    max_diff = float(np.max(np.abs(ref - got)))
    print(f"[DrumOnsetRefinerV10] Exported {onnx_path.name} (max_diff={max_diff:.2e}) | best_score={best_score:.4f}", flush=True)

    meta = {
        "name": "drum_onset_refiner_v10",
        "version": 10,
        "epoch": ck["epoch"],
        "best_score": best_score,
        "val_metrics": ck["val_metrics"],
        "onnx_parity_max_diff": max_diff,
    }
    (CHECKPOINTS_DIR / "drum_onset_refiner_v10_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    vp.update_phase(
        3,
        status="done",
        pct=100.0,
        detail=f"Completa · DrumOnsetRefinerV10 exportado (Val best={best_score:.4f}, TomF1={ck['val_metrics']['tom_f1']:.3f})",
        substep="Fase 3 completa · calibrando Super-Ensamble V10 en Dev/Blind y pasando a Fase 4 (EMHX)",
        log_msg=f"Fase 3 COMPLETA: DrumOnsetRefinerV10 ONNX listo (Mac={ck['val_metrics']['macro_f1']:.3f}, Mic={ck['val_metrics']['micro_f1']:.3f}, TomF1={ck['val_metrics']['tom_f1']:.3f})",
        write_md=True,
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
