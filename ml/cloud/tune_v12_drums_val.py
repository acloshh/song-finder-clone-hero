#!/usr/bin/env python3
"""Strict val-only tuning of V12_DRUM_REF11_WEIGHTS + post-refiner thresholds, then 1-shot Blind verification.

Zero blind-set leakage: all weight & threshold selection happens strictly on `splits['val'][:150]`.
After locking the val winner, evaluates ONCE on the 60 frozen blind songs using exact production code.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.signal import find_peaks
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
ML_DIR = REPO_ROOT / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from config import CHECKPOINTS_DIR, DRUM_CLASSES, FPS, NUM_CLASSES
from drum_onset_refiner_v11 import (
    CQT_BINS,
    CQT_IN_CH,
    MEL_POOLED_BINS,
    WIN_FRAMES,
    DrumOnsetRefinerV11,
    DrumOnsetRefinerV11Inference,
    compute_song_tom_stats,
    extract_candidate_context_v11,
    extract_onset_patch_v11,
    refine_drum_probs_with_v11_refiner,
)
from drums_conformer_v11 import infer_drums_conformer_v11_probs, load_drums_conformer_v11
from eval_v12_suite import evaluate_pro_drums
from metrics import MIN_GAP_FRAMES
from pipeline.drums_pipeline import (
    V12_DRUM_DECODER_CFG,
    V12_DRUM_REF11_WEIGHTS,
    V12_DRUM_THRESHOLDS,
    hits_to_class_times,
    probs_to_hits,
)

DS_TAGS = ("kick", "snare", "toms", "hh", "ride", "crash")
BLIND_SLICES = ("blind_standard", "blind_toms_rich", "blind_fast_dense")


def _gt_from_npz(z) -> list[np.ndarray]:
    ev_f = z["event_frames"].astype(np.int64)
    ev_c = z["event_classes"].astype(np.int64)
    buckets: list[list[float]] = [[] for _ in range(NUM_CLASSES)]
    for f, c in zip(ev_f, ev_c):
        if 0 <= int(c) < NUM_CLASSES:
            buckets[int(c)].append(float(f) / float(FPS))
    return [np.sort(np.asarray(b, dtype=np.float64)) for b in buckets]


def _load_refiner(pt_path: Path, device: str) -> DrumOnsetRefinerV11Inference:
    ck = torch.load(pt_path, map_location="cpu", weights_only=False)
    m = DrumOnsetRefinerV11(dropout=0.0)
    sd = ck.get("ema_state_dict") if (ck.get("use_ema") and ck.get("ema_state_dict")) else ck.get("model_state_dict")
    m.load_state_dict(sd)
    inf = DrumOnsetRefinerV11Inference(
        m,
        torch.as_tensor(ck["mel_mean"], dtype=torch.float32),
        torch.as_tensor(ck["mel_std"], dtype=torch.float32),
        torch.as_tensor(ck["cqt_mean"], dtype=torch.float32),
        torch.as_tensor(ck["cqt_std"], dtype=torch.float32),
    ).to(device)
    inf.eval()
    return inf


@torch.no_grad()
def _compute_refiner_preds(
    p_base: np.ndarray,
    f7: np.ndarray,
    cqt: np.ndarray,
    ds_mat: np.ndarray,
    ref_mod: DrumOnsetRefinerV11Inference,
    device: str,
    cand_min_prob: float = 0.18,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    t_len = min(len(p_base), f7.shape[1], cqt.shape[1], ds_mat.shape[1])
    out = p_base[:t_len].astype(np.float32, copy=False)
    cand_set: set[int] = set()
    for c in range(NUM_CLASSES):
        dist = max(2, int(MIN_GAP_FRAMES[c]))
        pks, _ = find_peaks(out[:, c], height=cand_min_prob, distance=dist)
        for pk in pks:
            cand_set.add(int(pk))
    if not cand_set:
        return np.zeros(0, dtype=np.int32), np.zeros((0, NUM_CLASSES), dtype=np.float32)

    sorted_raw = sorted(cand_set)
    cands: list[int] = []
    for f in sorted_raw:
        if cands and (f - cands[-1]) <= 1:
            if float(out[f].max()) > float(out[cands[-1]].max()):
                cands[-1] = f
        else:
            cands.append(f)
    cand_arr = np.asarray(cands, dtype=np.int32)
    n = len(cand_arr)
    s_mean, s_std, centroids = compute_song_tom_stats(cqt[:, :t_len, :], ds_mat[:, :t_len], cand_arr, out)
    mel_batch = np.empty((n, 7, WIN_FRAMES, MEL_POOLED_BINS), dtype=np.float32)
    cqt_batch = np.empty((n, CQT_IN_CH, WIN_FRAMES, CQT_BINS), dtype=np.float32)
    for i, f in enumerate(cand_arr):
        mel_batch[i], cqt_batch[i] = extract_onset_patch_v11(f7[:, :t_len, :], cqt[:, :t_len, :], s_mean, s_std, int(f))

    def _run(ctx_mat: np.ndarray) -> np.ndarray:
        res = np.empty((n, NUM_CLASSES), dtype=np.float32)
        for st in range(0, n, batch_size):
            en = min(n, st + batch_size)
            mp = torch.from_numpy(mel_batch[st:en]).to(device)
            qp = torch.from_numpy(cqt_batch[st:en]).to(device)
            cp = torch.from_numpy(ctx_mat[st:en]).to(device)
            res[st:en] = ref_mod(mp, qp, cp).float().cpu().numpy()
        return res

    ctx1 = extract_candidate_context_v11(cand_arr, ds_mat[:, :t_len], out, centroids)
    pred = _run(ctx1)
    nb_blended = (0.5 * ctx1[:, 36:44] + 0.5 * pred).astype(np.float32)
    ctx2 = extract_candidate_context_v11(cand_arr, ds_mat[:, :t_len], out, centroids, neighbor_probs=nb_blended)
    pred = _run(ctx2)
    return cand_arr, pred


def _splice_exact(p_base: np.ndarray, cand_arr: np.ndarray, pred: np.ndarray, weights: list[float]) -> np.ndarray:
    t_len = len(p_base)
    out = p_base.copy()
    for i, f0 in enumerate(cand_arr):
        f = int(f0)
        for c in range(NUM_CLASSES):
            w = float(weights[c])
            if w <= 0.0:
                continue
            p_ref = float(pred[i, c])
            for df, g in ((-2, 0.35), (-1, 0.75), (0, 1.0), (1, 0.75), (2, 0.35)):
                fi = f + df
                if 0 <= fi < t_len:
                    we = w * g
                    out[fi, c] = (1.0 - we) * out[fi, c] + we * p_ref
    return np.clip(out, 0.0, 1.0)


def _eval_config(items: list[dict[str, Any]], weights: list[float], ths: list[float]) -> dict[str, Any]:
    preds = []
    refs = []
    for it in items:
        p = _splice_exact(it["p_base"], it["cands"], it["pred"], weights)
        h = hits_to_class_times(
            probs_to_hits(p, ths, sensitivity=2, drumsep_envs=it["ds_dict"], bpm=it["bpm"], **V12_DRUM_DECODER_CFG)
        )
        preds.append(h)
        refs.append(it["gt"])
    return evaluate_pro_drums(preds, refs, tolerance_sec=0.05)


def _fmt(label: str, r: dict[str, Any]) -> str:
    pc = r["per_class"]
    pieces = " | ".join(f"{c}:{pc[c]['f1']*100:.1f}%" for c in DRUM_CLASSES)
    return (
        f"{label:24s} | Total={r['total']*100:5.2f}% "
        f"(Mic={r['micro_f1']*100:5.2f}%, Mac={r['macro_f1']*100:5.2f}%, "
        f"Toms={r['toms_macro_f1']*100:5.2f}%, Cym={r['cymbals_macro_f1']*100:5.2f}%)\n"
        f"    -> {pieces}"
    )


def main() -> None:
    t0 = time.perf_counter()
    cache_dir = Path("/run/media/santi/1TB 1/v12_drums_cache/drums")
    pbase_dir = Path("/run/media/santi/1TB 1/v12_work/drums_v12_auto/pbase_v12")
    catalog = json.loads((ML_DIR / "data" / "v12" / "v12_catalog.json").read_text(encoding="utf-8"))
    splits = json.loads((ML_DIR / "data" / "v12" / "v12_splits.json").read_text(encoding="utf-8"))["splits"]
    by_id = {s["id"]: s for s in catalog.get("songs", [])}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    v12_conf_path = CHECKPOINTS_DIR / "drums_conformer_v12_best.pt"
    v12_ref_pt = CHECKPOINTS_DIR / "drum_onset_refiner_v11_best.pt"
    ck_v12 = torch.load(v12_conf_path, map_location="cpu", weights_only=False)
    base_ths = [float(x) for x in (ck_v12.get("val_thresholds") or V12_DRUM_THRESHOLDS)]
    base_w = [float(x) for x in V12_DRUM_REF11_WEIGHTS]

    conf_v12 = None
    ref_mod = _load_refiner(v12_ref_pt, device=device)

    # 1. Load 100 validation songs (strictly splits['val'], zero blind songs!)
    val_ids = [sid for sid in splits.get("val", []) if (cache_dir / f"{sid}.npz").is_file()][:100]
    print(f"=== VAL-ONLY POST-REFINER TUNING ({len(val_ids)} val songs, device={device}) ===", flush=True)
    val_items: list[dict[str, Any]] = []
    for idx, sid in enumerate(val_ids, 1):
        with np.load(cache_dir / f"{sid}.npz") as z:
            f7 = z["feat"].astype(np.float32)
            cqt = z["tom_cqt"].astype(np.float32)
            ds_mat = z["ds_envs"].astype(np.float32)
            gt = _gt_from_npz(z)
        pb_file = pbase_dir / f"{sid}.npy"
        if pb_file.is_file():
            p_base = np.load(pb_file).astype(np.float32)
        else:
            if conf_v12 is None:
                conf_v12 = load_drums_conformer_v11(v12_conf_path, device=device)
            p_base = infer_drums_conformer_v11_probs(f7, cqt, model=conf_v12, device=device, seg_frames=1024, overlap=0.5, apply_temperature=True)
        n = min(len(p_base), f7.shape[1], cqt.shape[1], ds_mat.shape[1])
        p_base = p_base[:n]
        cands, pred = _compute_refiner_preds(p_base, f7[:, :n, :], cqt[:, :n, :], ds_mat[:, :n], ref_mod, device)
        ds_dict = {tag: ds_mat[i, :n] for i, tag in enumerate(DS_TAGS)}
        bpm = float((by_id.get(sid) or {}).get("bpm_median") or 120.0)
        val_items.append({"sid": sid, "p_base": p_base, "cands": cands, "pred": pred, "ds_dict": ds_dict, "bpm": bpm, "gt": gt})
        if idx % 25 == 0 or idx == len(val_ids):
            print(f"  Prepared {idx}/{len(val_ids)} val songs ({time.perf_counter()-t0:.1f}s)...", flush=True)

    r_val_base = _eval_config(val_items, base_w, base_ths)
    print("\n--- VAL BASELINE (current default weights + pre-refiner ths) ---", flush=True)
    print(_fmt("val_baseline", r_val_base), flush=True)

    # Fast alternating coordinate search strictly on VAL (2 passes: sweep w, then sweep th)
    best_w = list(base_w)
    best_ths = list(base_ths)
    w_grid = [0.0, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90]
    th_grid = [0.40, 0.44, 0.48, 0.52, 0.56, 0.60, 0.64, 0.68, 0.72, 0.76]

    for rnd in range(1, 3):
        print(f"\n--- VAL Coordinate Search Pass {rnd}/2 ---", flush=True)
        for ci, cname in enumerate(DRUM_CLASSES):
            # 1) Sweep weight w_ci
            best_obj = -1.0
            bw = best_w[ci]
            for w in w_grid:
                cur_w = list(best_w)
                cur_w[ci] = w
                r = _eval_config(val_items, cur_w, best_ths)
                obj = r["total"] + 0.05 * r["per_class"][cname]["f1"]
                if obj > best_obj:
                    best_obj = obj
                    bw = w
            best_w[ci] = bw
            # 2) Sweep threshold th_ci with best_w[ci]
            best_obj = -1.0
            bth = best_ths[ci]
            for th in th_grid:
                cur_th = list(best_ths)
                cur_th[ci] = th
                r = _eval_config(val_items, best_w, cur_th)
                obj = r["total"] + 0.05 * r["per_class"][cname]["f1"]
                if obj > best_obj:
                    best_obj = obj
                    bth = th
            best_ths[ci] = bth
            print(f"  {cname:10s}: w={best_w[ci]:.2f}, th={best_ths[ci]:.2f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    r_val_tuned = _eval_config(val_items, best_w, best_ths)
    print("\n--- VAL TUNED RESULT ---", flush=True)
    print(_fmt("val_tuned", r_val_tuned), flush=True)
    print(f"  Tuned weights   : {best_w}", flush=True)
    print(f"  Tuned thresholds: {best_ths}", flush=True)

    # 2. ONE-SHOT HONEST BLIND VERIFICATION on frozen 60 blind songs
    print("\n=== ONE-SHOT FROZEN 60-SONG BLIND VERIFICATION ===", flush=True)
    if conf_v12 is None:
        conf_v12 = load_drums_conformer_v11(v12_conf_path, device=device)
    blind_cache = Path("/run/media/santi/1TB 1/v12_work/blind_probs_cache")
    all_preds_base, all_preds_tuned, all_refs = [], [], []
    sl_preds_tuned: dict[str, list[Any]] = {sl: [] for sl in BLIND_SLICES}
    sl_refs: dict[str, list[Any]] = {sl: [] for sl in BLIND_SLICES}

    for sl in BLIND_SLICES:
        for sid in splits.get(sl, []):
            npz_p = cache_dir / f"{sid}.npz"
            if not npz_p.is_file():
                continue
            with np.load(npz_p) as z:
                f7 = z["feat"].astype(np.float32)
                cqt = z["tom_cqt"].astype(np.float32)
                ds_mat = z["ds_envs"].astype(np.float32)
                gt = _gt_from_npz(z)
            pc_file = blind_cache / f"{sid}.npz"
            if pc_file.is_file():
                with np.load(pc_file) as pz:
                    p_base = pz["p_v12_base"].astype(np.float32)
            else:
                p_base = infer_drums_conformer_v11_probs(f7, cqt, model=conf_v12, device=device, seg_frames=1024, overlap=0.5, apply_temperature=True)
            n = min(len(p_base), f7.shape[1], cqt.shape[1], ds_mat.shape[1])
            ds_dict = {tag: ds_mat[i, :n] for i, tag in enumerate(DS_TAGS)}
            bpm = float((by_id.get(sid) or {}).get("bpm_median") or 120.0)

            p_b = refine_drum_probs_with_v11_refiner(
                p_base[:n], f7[:, :n, :], cqt[:, :n, :], ds_mat[:, :n], ref_mod,
                class_weights=base_w, cand_min_prob=0.18, two_pass=True, fps=FPS, device=device,
            )
            p_t = refine_drum_probs_with_v11_refiner(
                p_base[:n], f7[:, :n, :], cqt[:, :n, :], ds_mat[:, :n], ref_mod,
                class_weights=best_w, cand_min_prob=0.18, two_pass=True, fps=FPS, device=device,
            )
            hb = hits_to_class_times(probs_to_hits(p_b, base_ths, sensitivity=2, drumsep_envs=ds_dict, bpm=bpm, **V12_DRUM_DECODER_CFG))
            ht = hits_to_class_times(probs_to_hits(p_t, best_ths, sensitivity=2, drumsep_envs=ds_dict, bpm=bpm, **V12_DRUM_DECODER_CFG))
            all_preds_base.append(hb)
            all_preds_tuned.append(ht)
            all_refs.append(gt)
            sl_preds_tuned[sl].append(ht)
            sl_refs[sl].append(gt)

    r_b_base = evaluate_pro_drums(all_preds_base, all_refs, tolerance_sec=0.05)
    r_b_tuned = evaluate_pro_drums(all_preds_tuned, all_refs, tolerance_sec=0.05)
    print(_fmt("blind_v12_baseline", r_b_base), flush=True)
    print(_fmt("blind_v12_val_tuned", r_b_tuned), flush=True)
    for sl in BLIND_SLICES:
        rs = evaluate_pro_drums(sl_preds_tuned[sl], sl_refs[sl], tolerance_sec=0.05)
        print(_fmt(f"  {sl}", rs), flush=True)

    out = {
        "val_baseline": r_val_base,
        "val_tuned": r_val_tuned,
        "tuned_weights": best_w,
        "tuned_thresholds": best_ths,
        "blind_baseline": r_b_base,
        "blind_tuned": r_b_tuned,
        "blind_slices_tuned": {sl: evaluate_pro_drums(sl_preds_tuned[sl], sl_refs[sl], tolerance_sec=0.05) for sl in BLIND_SLICES},
    }
    out_p = CHECKPOINTS_DIR / "v12_drums_val_tune_report.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_p} (elapsed {time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
