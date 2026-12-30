"""Fase 3 (V11): Train DrumOnsetRefinerV11 (Song-Relative TomCQT + 108-dim Context + 2-Pass) on ALL ~800 real full songs."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time

import numpy as np
from scipy.signal import find_peaks
import torch
import torch.nn as nn

from config import CHECKPOINTS_DIR, ML_ROOT, NUM_CLASSES
from device_utils import get_ort_providers, get_torch_device
from drum_onset_refiner_v11 import (
    CQT_BINS,
    CQT_IN_CH,
    CTX_DIM,
    MEL_POOLED_BINS,
    WIN_FRAMES,
    DrumOnsetRefinerV11,
    DrumOnsetRefinerV11Inference,
    compute_song_tom_stats,
    extract_candidate_context_v11,
    extract_onset_patch_v11,
)
from drums_conformer_v11 import (
    V11_CONF_CKPT,
    infer_drums_conformer_v11_probs,
    load_drums_conformer_v11,
)
from v8_limits import apply_resource_limits, gpu_cooldown, make_safe_ort_session
import v11_progress as vp

DRUMS_V9_DIR = ML_ROOT / "data" / "v9_real_cache" / "drums_v9"
DRUMS_V11_DIR = Path("/run/media/santi/1TB 1/ch_v11_drums_cache")
PBASE_CACHE_DIR = Path("/run/media/santi/1TB 1/ch_v11_pbase_cache")
BENCH_INDEX = ML_ROOT / "data_v8_ext4" / "v8_bench_cache" / "index.json"
CLS_NAMES = ("kick", "snare", "hihat", "tom1", "ride", "tom2", "crash", "floor_tom")


def _ensure_pbase_for_song(npz_path: Path, conf_model, device: str) -> np.ndarray:
    """Return (T, 8) float32 DrumsConformerV11 predictions (cached on 1TB 1 so repeated runs are instant)."""
    PBASE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_p = PBASE_CACHE_DIR / f"{npz_path.stem}.npy"
    if cache_p.is_file():
        return np.load(cache_p).astype(np.float32)
    with np.load(npz_path) as z:
        f7 = z["feat"].astype(np.float32)
        cqt = z["tom_cqt"].astype(np.float32)
    probs = infer_drums_conformer_v11_probs(f7, cqt, model=conf_model, device=device, seg_frames=1024, overlap=0.5)
    np.save(cache_p, probs.astype(np.float16))
    return probs


def _index_song(npz_path: Path, p_base: np.ndarray) -> dict:
    with np.load(npz_path) as z:
        ev_f = z["event_frames"].astype(np.int32)
        ev_c = z["event_classes"].astype(np.uint8)
        split = str(z["split"])
    t_len = p_base.shape[0]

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

    neg_set: set[int] = set()
    for c in range(NUM_CLASSES):
        pks, _ = find_peaks(p_base[:, c], height=0.18, distance=4)
        for pk in pks:
            neg_set.add(int(pk))

    neg_frames: list[int] = []
    for f in sorted(neg_set):
        if neg_frames and (f - neg_frames[-1]) <= 2:
            continue
        if len(gt_arr) > 0:
            ix = int(np.searchsorted(gt_arr, f))
            if any(0 <= j < len(gt_arr) and abs(int(gt_arr[j]) - f) <= 5 for j in (ix - 1, ix)):
                continue
        neg_frames.append(f)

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


def _build_song_arrays(e: dict, rng: np.random.Generator | None, is_train: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with np.load(e["path"]) as z:
        f7 = z["feat"].astype(np.float32)
        cqt3 = z["tom_cqt"].astype(np.float32)
        ds_envs = z["ds_envs"].astype(np.float32)
    p_base = np.load(PBASE_CACHE_DIR / f"{e['path'].stem}.npy").astype(np.float32)
    frames = e["frames"]
    labels = e["labels"]
    s_mean, s_std, cents = compute_song_tom_stats(cqt3, ds_envs, frames, p_base)
    ctx = extract_candidate_context_v11(
        frames, ds_envs, p_base, cents,
        p_base_drop_prob=0.35 if is_train else 0.0,
        rng=rng,
    )

    if is_train and rng is not None:
        # Balanced sampling: keep 100% of rare (toms/ride/crash) + 100% hard negatives + 55% common hits
        keep_mask = np.zeros(len(frames), dtype=bool)
        keep_mask[e["rare_idx"]] = True
        keep_mask[e["neg_idx"]] = True
        common = np.flatnonzero(~keep_mask)
        if len(common) > 0:
            n_c = max(1, int(round(len(common) * 0.55)))
            keep_mask[rng.choice(common, size=n_c, replace=False)] = True
        sel = np.flatnonzero(keep_mask)
    else:
        sel = np.arange(len(frames))

    n = len(sel)
    mel_arr = np.empty((n, 7, WIN_FRAMES, MEL_POOLED_BINS), dtype=np.float32)
    cqt_arr = np.empty((n, CQT_IN_CH, WIN_FRAMES, CQT_BINS), dtype=np.float32)
    for k, idx in enumerate(sel):
        f_idx = int(frames[idx])
        if is_train and rng is not None and rng.random() < 0.45:
            f_idx += int(rng.integers(-1, 2))
        mel_arr[k], cqt_arr[k] = extract_onset_patch_v11(f7, cqt3, s_mean, s_std, f_idx)
    return mel_arr, cqt_arr, ctx[sel], labels[sel]


def _compute_norm_stats(entries: list[dict], max_songs: int = 80) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ms = np.zeros(7, dtype=np.float64)
    msq = np.zeros(7, dtype=np.float64)
    qs = np.zeros(CQT_IN_CH, dtype=np.float64)
    qsq = np.zeros(CQT_IN_CH, dtype=np.float64)
    mn = qn = 0
    for e in entries[:max_songs]:
        m, q, _, _ = _build_song_arrays(e, None, is_train=False)
        ms += m.sum(axis=(0, 2, 3))
        msq += (m * m).sum(axis=(0, 2, 3))
        mn += m.shape[0] * m.shape[2] * m.shape[3]
        qs += q.sum(axis=(0, 2, 3))
        qsq += (q * q).sum(axis=(0, 2, 3))
        qn += q.shape[0] * q.shape[2] * q.shape[3]
    mm = (ms / max(1, mn)).astype(np.float32)
    mstd = np.sqrt(np.maximum(1e-5, msq / max(1, mn) - mm.astype(np.float64) ** 2)).astype(np.float32)
    qm = (qs / max(1, qn)).astype(np.float32)
    qstd = np.sqrt(np.maximum(1e-5, qsq / max(1, qn) - qm.astype(np.float64) ** 2)).astype(np.float32)
    return mm, mstd, qm, qstd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()

    apply_resource_limits(cpu_threads=4, vram_fraction=0.75, nice_delta=10)
    dev_obj, dev_name = get_torch_device()
    device = str(dev_obj)
    print(f"[RefinerV11] Device={device} ({dev_name})", flush=True)

    bench_idx = json.loads(BENCH_INDEX.read_text(encoding="utf-8"))
    blocked = {s for v in bench_idx.values() if isinstance(v, list) for s in v}

    all_paths = []
    for d in (DRUMS_V9_DIR, DRUMS_V11_DIR):
        if d.is_dir():
            for p in sorted(d.glob("*.npz")):
                if not p.name.endswith(".tmp.npz") and p.stem not in blocked:
                    all_paths.append(p)
    print(f"[RefinerV11] Found {len(all_paths)} real full songs; caching DrumsConformerV11 p_base...", flush=True)
    vp.update_phase(3, status="running", pct=5.0, detail=f"Extrayendo candidatos base con DrumsConformerV11 en {len(all_paths)} canciones...", substep="Pre-computando p_base V11")

    conf_model = load_drums_conformer_v11(V11_CONF_CKPT, device=device)
    train_entries, val_entries = [], []
    for i, p in enumerate(all_paths):
        try:
            pb = _ensure_pbase_for_song(p, conf_model, device=device)
            e = _index_song(p, pb)
            if len(e["frames"]) < 50 or e["split"] == "test":
                continue
            if e["split"] == "val":
                val_entries.append(e)
            else:
                train_entries.append(e)
        except Exception:
            continue
        if (i + 1) % 100 == 0:
            print(f"  Indexed {i+1}/{len(all_paths)} songs (train={len(train_entries)}, val={len(val_entries)})", flush=True)

    conf_model.to("cpu")
    del conf_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"[RefinerV11] Ready: train={len(train_entries)} songs, val={len(val_entries)} songs", flush=True)
    mm, mstd, qm, qstd = _compute_norm_stats(train_entries, max_songs=70)

    # Prebuild compact validation cache in RAM (float16, capped to 30 full songs ~35k cands -> ~2.1 GB RAM)
    val_m, val_q, val_c, val_y = [], [], [], []
    for e in val_entries[:30]:
        m, q, c, y = _build_song_arrays(e, None, is_train=False)
        val_m.append(m.astype(np.float16))
        val_q.append(q.astype(np.float16))
        val_c.append(c.astype(np.float16))
        val_y.append(y.astype(np.float16))
    val_m = np.concatenate(val_m, axis=0)
    val_q = np.concatenate(val_q, axis=0)
    val_c = np.concatenate(val_c, axis=0)
    val_y = np.concatenate(val_y, axis=0)
    gc.collect()
    print(f"[RefinerV11] Val cache built: {len(val_y):,} candidates", flush=True)

    mm_t = torch.from_numpy(mm).view(1, 7, 1, 1).to(device)
    ms_t = torch.from_numpy(mstd).view(1, 7, 1, 1).to(device)
    qm_t = torch.from_numpy(qm).view(1, CQT_IN_CH, 1, 1).to(device)
    qs_t = torch.from_numpy(qstd).view(1, CQT_IN_CH, 1, 1).to(device)

    model = DrumOnsetRefinerV11(dropout=0.25).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    cls_w = torch.tensor([1.0, 1.1, 1.3, 2.4, 1.8, 2.5, 1.4, 2.8], dtype=torch.float32, device=device)
    rng = np.random.default_rng(11033)
    best_sc = -1.0
    best_pt = CHECKPOINTS_DIR / "drum_onset_refiner_v11_best.pt"
    onnx_out = CHECKPOINTS_DIR / "drum_onset_refiner_v11.onnx"

    for ep in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        order = list(train_entries)
        rng.shuffle(order)
        loss_sum = 0.0
        n_b = 0

        for s0 in range(0, len(order), 6):
            shard = order[s0 : s0 + 6]
            ms_l, qs_l, cs_l, ys_l = [], [], [], []
            for e in shard:
                try:
                    m, q, c, y = _build_song_arrays(e, rng, is_train=True)
                    ms_l.append(m.astype(np.float16))
                    qs_l.append(q.astype(np.float16))
                    cs_l.append(c.astype(np.float16))
                    ys_l.append(y.astype(np.float16))
                except Exception:
                    continue
            if not ms_l:
                continue
            M = np.concatenate(ms_l, axis=0)
            Q = np.concatenate(qs_l, axis=0)
            C = np.concatenate(cs_l, axis=0)
            Y = np.concatenate(ys_l, axis=0)
            del ms_l, qs_l, cs_l, ys_l
            perm = rng.permutation(len(Y))
            for b0 in range(0, len(perm), args.batch_size):
                idx = perm[b0 : b0 + args.batch_size]
                if len(idx) < 8:
                    continue
                mt = (torch.from_numpy(M[idx].astype(np.float32)).to(device) - mm_t) / (ms_t + 1e-5)
                qt = (torch.from_numpy(Q[idx].astype(np.float32)).to(device) - qm_t) / (qs_t + 1e-5)
                ct = torch.from_numpy(C[idx].astype(np.float32)).to(device)
                yt = torch.from_numpy(Y[idx].astype(np.float32)).to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                    lg = model(mt, qt, ct)
                    bce = nn.functional.binary_cross_entropy_with_logits(lg, yt, reduction="none")
                    p = torch.sigmoid(lg)
                    pt = torch.where(yt >= 0.5, p, 1.0 - p)
                    loss = (((1.0 - pt).clamp(min=1e-4) ** 1.5) * bce * cls_w.view(1, 8)).mean()
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                loss_sum += float(loss.item())
                n_b += 1
            del M, Q, C, Y

        sched.step()

        # Validation
        model.eval()
        preds = np.empty((len(val_y), NUM_CLASSES), dtype=np.float32)
        with torch.no_grad():
            for b0 in range(0, len(val_y), 512):
                b1 = min(len(val_y), b0 + 512)
                mt = (torch.from_numpy(val_m[b0:b1].astype(np.float32)).to(device) - mm_t) / (ms_t + 1e-5)
                qt = (torch.from_numpy(val_q[b0:b1].astype(np.float32)).to(device) - qm_t) / (qs_t + 1e-5)
                ct = torch.from_numpy(val_c[b0:b1].astype(np.float32)).to(device)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                    preds[b0:b1] = torch.sigmoid(model(mt, qt, ct)).float().cpu().numpy()

        yt_np = val_y.astype(np.float32)
        f1s = {}
        tp_all = fp_all = fn_all = 0
        for ci, cn in enumerate(CLS_NAMES):
            pb = preds[:, ci] >= 0.5
            yb = yt_np[:, ci] >= 0.5
            tp = int((pb & yb).sum())
            fp = int((pb & ~yb).sum())
            fn = int((~pb & yb).sum())
            tp_all += tp; fp_all += fp; fn_all += fn
            f1s[cn] = round(2 * tp / max(1, 2 * tp + fp + fn), 4)
        mac = float(np.mean(list(f1s.values())))
        mic = float(2 * tp_all / max(1, 2 * tp_all + fp_all + fn_all))
        tom_f1 = float((f1s["tom1"] + f1s["tom2"] + f1s["floor_tom"]) / 3.0)
        sc = 0.45 * mac + 0.30 * mic + 0.25 * tom_f1
        ep_s = round(time.perf_counter() - t_ep, 1)

        is_best = sc > best_sc
        if is_best:
            best_sc = sc
            torch.save(
                {
                    "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                    "mel_mean": mm,
                    "mel_std": mstd,
                    "cqt_mean": qm,
                    "cqt_std": qstd,
                    "best_score": best_sc,
                    "val_macro": mac,
                    "val_micro": mic,
                    "val_tom_f1": tom_f1,
                    "per_class": f1s,
                    "epoch": ep,
                },
                best_pt,
            )

        print(
            f"[RefinerV11 Ep {ep:02d}/{args.epochs}] loss={loss_sum/max(1,n_b):.4f} | "
            f"sc={sc:.4f} (Mac={mac*100:.2f}%, Mic={mic*100:.2f}%, TomF1={tom_f1*100:.2f}%) | {f1s} ({ep_s:.0f}s)"
            + (" [BEST]" if is_best else ""),
            flush=True,
        )
        vp.update_phase(
            3,
            status="running" if ep < args.epochs else "done",
            pct=round(10.0 + 90.0 * ep / args.epochs, 1),
            detail=f"Ep {ep}/{args.epochs} · Best sc={best_sc:.4f} (TomF1={tom_f1*100:.2f}%, Mac={mac*100:.2f}%)",
            substep=f"DrumOnsetRefinerV11 Ep {ep}/{args.epochs}: TomF1={tom_f1*100:.2f}% T1={f1s['tom1']:.2f} T2={f1s['tom2']:.2f} FT={f1s['floor_tom']:.2f} R={f1s['ride']:.2f}",
            log_msg=f"Fase 3 Ep {ep}/{args.epochs}: sc={sc:.4f}, TomF1={tom_f1*100:.2f}%, Mac={mac*100:.2f}%" + (" [BEST]" if is_best else ""),
            write_md=True,
        )
        gpu_cooldown(0.5)

    # Export best checkpoint to ONNX and verify parity
    ck = torch.load(best_pt, map_location="cpu", weights_only=False)
    m_cpu = DrumOnsetRefinerV11(dropout=0.0).eval()
    m_cpu.load_state_dict(ck["model_state_dict"], strict=True)
    wrapper = DrumOnsetRefinerV11Inference(
        m_cpu,
        torch.from_numpy(ck["mel_mean"]),
        torch.from_numpy(ck["mel_std"]),
        torch.from_numpy(ck["cqt_mean"]),
        torch.from_numpy(ck["cqt_std"]),
    ).eval()

    dm = torch.randn(4, 7, WIN_FRAMES, MEL_POOLED_BINS)
    dq = torch.randn(4, CQT_IN_CH, WIN_FRAMES, CQT_BINS)
    dc = torch.randn(4, CTX_DIM)
    torch.onnx.export(
        wrapper,
        (dm, dq, dc),
        str(onnx_out),
        input_names=["mel_p", "cqt_p", "ctx"],
        output_names=["probs"],
        dynamic_axes={"mel_p": {0: "B"}, "cqt_p": {0: "B"}, "ctx": {0: "B"}, "probs": {0: "B"}},
        opset_version=17,
        dynamo=False,
    )
    sess = make_safe_ort_session(onnx_out, get_ort_providers())
    with torch.no_grad():
        ref = wrapper(dm, dq, dc).numpy()
    got = sess.run(["probs"], {"mel_p": dm.numpy(), "cqt_p": dq.numpy(), "ctx": dc.numpy()})[0]
    diff = float(np.max(np.abs(ref - got)))
    print(f"[RefinerV11 ONNX] Exported {onnx_out} | max_diff={diff:.2e}", flush=True)
    assert diff < 1e-4, f"ONNX parity failed: {diff}"

    meta = {
        "best_score": ck["best_score"],
        "val_macro": ck["val_macro"],
        "val_micro": ck["val_micro"],
        "val_tom_f1": ck["val_tom_f1"],
        "per_class": ck["per_class"],
        "epoch": ck["epoch"],
        "onnx_max_diff": diff,
    }
    (CHECKPOINTS_DIR / "drum_onset_refiner_v11_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    vp.update_phase(
        3,
        status="done",
        pct=100.0,
        detail=f"Listo · Best sc={ck['best_score']:.4f} · TomF1={ck['val_tom_f1']*100:.2f}% · ONNX diff={diff:.1e}",
        log_msg=f"Fase 3 completada: DrumOnsetRefinerV11 ONNX exportado (TomF1={ck['val_tom_f1']*100:.2f}%, diff={diff:.1e})",
    )


if __name__ == "__main__":
    main()

