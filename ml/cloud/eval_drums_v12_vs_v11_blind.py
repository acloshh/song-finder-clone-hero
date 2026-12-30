#!/usr/bin/env python3
"""Honest Frozen 60-Song Blind Test: Pro Drums V12 (`v12_clean`) vs Pro Drums V11.

Evaluates on the frozen zero-leakage V12 Blind Test slices (`blind_standard`, `blind_toms_rich`,
`blind_fast_dense`) using exact `evaluate_pro_drums` from `ml/eval_v12_suite.py` (±50 ms tolerance).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import onnxruntime as ort
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
ML_DIR = REPO_ROOT / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from config import CHECKPOINTS_DIR, DRUM_CLASSES, FPS, NUM_CLASSES
from drum_onset_refiner_v10 import refine_drum_probs_with_v10_refiner
from drum_onset_refiner_v11 import (
    DrumOnsetRefinerV11,
    DrumOnsetRefinerV11Inference,
    refine_drum_probs_with_v11_refiner,
)
from drums_conformer_v11 import infer_drums_conformer_v11_probs, load_drums_conformer_v11
from eval_v12_suite import evaluate_pro_drums
from pipeline.audio_io import predict_multichannel_onnx
from pipeline.drums_pipeline import (
    V7_DRUM_CLASS_WEIGHTS,
    V7_DRUM_DECODER_CFG,
    V8_DRUM_BLEND_WEIGHTS,
    V8_TOM_CQT_CFG,
    V11_CONF_GAMMA,
    V11_DRUM_REF10_WEIGHTS,
    V11_DRUM_REF11_WEIGHTS,
    V11_DRUM_THRESHOLDS,
    V12_DRUM_DECODER_CFG,
    V12_DRUM_REF11_WEIGHTS,
    V12_DRUM_THRESHOLDS,
    blend_drums_v7_quad,
    hits_to_class_times,
    probs_to_hits,
)
from tom_cqt_model import refine_probs_with_tom_cqt
from v8_limits import apply_resource_limits, make_safe_ort_session

DS_TAGS = ("kick", "snare", "toms", "hh", "ride", "crash")
BLIND_SLICES = ("blind_standard", "blind_toms_rich", "blind_fast_dense")


def _load_refiner_v11_torch(pt_path: Path, device: str) -> DrumOnsetRefinerV11Inference:
    ck = torch.load(pt_path, map_location="cpu", weights_only=False)
    m = DrumOnsetRefinerV11(dropout=0.0)
    sd = ck.get("ema_state_dict") if (ck.get("use_ema") and ck.get("ema_state_dict")) else ck.get("model_state_dict", ck.get("model"))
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


def _gt_from_npz(z) -> list[np.ndarray]:
    ev_f = z["event_frames"].astype(np.int64)
    ev_c = z["event_classes"].astype(np.int64)
    buckets: list[list[float]] = [[] for _ in range(NUM_CLASSES)]
    for f, c in zip(ev_f, ev_c):
        if 0 <= int(c) < NUM_CLASSES:
            buckets[int(c)].append(float(f) / float(FPS))
    return [np.sort(np.asarray(b, dtype=np.float64)) for b in buckets]


def _fmt_res(label: str, res: dict[str, Any]) -> str:
    pc = res["per_class"]
    pieces = " | ".join(f"{c}:{pc[c]['f1']*100:.1f}%" for c in DRUM_CLASSES)
    return (
        f"{label:26s} | Total={res['total']*100:5.2f}% "
        f"(Mic={res['micro_f1']*100:5.2f}%, Mac={res['macro_f1']*100:5.2f}%, "
        f"Toms={res['toms_macro_f1']*100:5.2f}%, Cym={res['cymbals_macro_f1']*100:5.2f}%)\n"
        f"    -> {pieces}"
    )


def main() -> None:
    t0 = time.perf_counter()
    cache_dir = Path("/run/media/santi/1TB 1/v12_drums_cache/drums")
    catalog = json.loads((ML_DIR / "data" / "v12" / "v12_catalog.json").read_text(encoding="utf-8"))
    splits = json.loads((ML_DIR / "data" / "v12" / "v12_splits.json").read_text(encoding="utf-8"))["splits"]
    by_id = {s["id"]: s for s in catalog.get("songs", [])}

    apply_resource_limits(cpu_threads=6, vram_fraction=0.85, nice_delta=0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== FROZEN 60-SONG BLIND TEST: Pro Drums V12 vs V11 (device={device}) ===", flush=True)
    probs_cache = Path("/run/media/santi/1TB 1/v12_work/blind_probs_cache")
    probs_cache.mkdir(parents=True, exist_ok=True)

    # Load V12 models (GPU PyTorch for Conformer + Refiner — verified max_diff 3.7e-7 vs ONNX)
    v12_conf_path = CHECKPOINTS_DIR / "drums_conformer_v12_best.pt"
    v12_ref_pt = CHECKPOINTS_DIR / "drum_onset_refiner_v11_best.pt"
    assert v12_conf_path.is_file(), f"Missing {v12_conf_path}"
    assert v12_ref_pt.is_file(), f"Missing {v12_ref_pt}"

    ck_v12 = torch.load(v12_conf_path, map_location="cpu", weights_only=False)
    v12_ths = [float(x) for x in (ck_v12.get("val_thresholds") or V12_DRUM_THRESHOLDS)]
    conf_v12 = load_drums_conformer_v11(v12_conf_path, device=device)
    ref_v12_mod = _load_refiner_v11_torch(v12_ref_pt, device=device)

    # Load V11 models (using backed-up V11 refiner!)
    v11_conf_path = CHECKPOINTS_DIR / "drums_conformer_v11_best.pt"
    v11_ref_pt = CHECKPOINTS_DIR / "v11_backup" / "drum_onset_refiner_v11_best.pt"
    conf_v11 = load_drums_conformer_v11(v11_conf_path, device=device)
    sess_v4 = make_safe_ort_session(CHECKPOINTS_DIR / "drums_pro_v4.onnx", providers=["CPUExecutionProvider"])
    sess_v5 = make_safe_ort_session(CHECKPOINTS_DIR / "drums_pro_v5.onnx", providers=["CPUExecutionProvider"])
    sess_v7 = make_safe_ort_session(CHECKPOINTS_DIR / "drums_pro_v7.onnx", providers=["CPUExecutionProvider"])
    sess_v8 = make_safe_ort_session(CHECKPOINTS_DIR / "drums_pro_v8.onnx", providers=["CPUExecutionProvider"])
    sess_cqt = make_safe_ort_session(CHECKPOINTS_DIR / "tom_cqt_v8.onnx", providers=["CPUExecutionProvider"])
    sess_ref10 = make_safe_ort_session(CHECKPOINTS_DIR / "drum_onset_refiner_v10.onnx", providers=["CPUExecutionProvider"])
    ref_v11_old_mod = _load_refiner_v11_torch(v11_ref_pt, device=device)

    # Collect per-slice and overall predictions
    models = ("v11_conformer", "v11_ensemble", "v12_conformer", "v12_clean_full")
    all_preds: dict[str, list[Any]] = {m: [] for m in models}
    all_refs: list[Any] = []
    slice_preds: dict[str, dict[str, list[Any]]] = {sl: {m: [] for m in models} for sl in BLIND_SLICES}
    slice_refs: dict[str, list[Any]] = {sl: [] for sl in BLIND_SLICES}

    song_list: list[tuple[str, str]] = []
    for sl in BLIND_SLICES:
        for sid in splits.get(sl, []):
            song_list.append((sl, sid))

    for idx, (sl, sid) in enumerate(song_list, 1):
        npz_p = cache_dir / f"{sid}.npz"
        if not npz_p.is_file():
            continue
        bpm = float((by_id.get(sid) or {}).get("bpm_median") or 120.0)
        with np.load(npz_p) as z:
            f7 = z["feat"].astype(np.float32)
            cqt = z["tom_cqt"].astype(np.float32) if "tom_cqt" in z.files else None
            ds_mat = z["ds_envs"].astype(np.float32) if "ds_envs" in z.files else None
            gt = _gt_from_npz(z)

        ds_dict = {tag: ds_mat[i] for i, tag in enumerate(DS_TAGS)} if (ds_mat is not None and ds_mat.shape[0] >= 6) else None

        pc_file = probs_cache / f"{sid}.npz"
        if pc_file.is_file():
            with np.load(pc_file) as pz:
                p_c11_raw = pz["p_c11_raw"].astype(np.float32)
                p_v11 = pz["p_v11"].astype(np.float32)
                p_v12_base = pz["p_v12_base"].astype(np.float32)
                p_v12_full = pz["p_v12_full"].astype(np.float32)
        else:
            # --- 1. V11 Conformer solo ---
            p_c11_raw = infer_drums_conformer_v11_probs(f7, cqt, model=conf_v11, device=device, seg_frames=1024, overlap=0.5, apply_temperature=False)
            p_c11 = np.power(np.clip(p_c11_raw, 0.0, 1.0), V11_CONF_GAMMA).astype(np.float32)

            # --- 2. V11 Ensemble (v4+v5+v7+v8 + ConformerV11 + TomCQT + RefinerV10 + RefinerV11_old) ---
            p4 = predict_multichannel_onnx(f7, sess_v4, NUM_CLASSES)
            p5 = predict_multichannel_onnx(f7, sess_v5, NUM_CLASSES)
            p7 = predict_multichannel_onnx(f7, sess_v7, NUM_CLASSES)
            p8 = predict_multichannel_onnx(f7, sess_v8, NUM_CLASSES)
            p_v11 = blend_drums_v7_quad(p4, p4, p5, p7=p7, class_weights=V7_DRUM_CLASS_WEIGHTS)
            n8 = min(len(p_v11), len(p8), len(p_c11))
            p_v11 = p_v11[:n8].copy()
            for ci in range(NUM_CLASSES):
                w = float(V8_DRUM_BLEND_WEIGHTS[ci])
                if w > 0.0:
                    p_v11[:, ci] = (1.0 - w) * p_v11[:, ci] + w * p8[:n8, ci]
                wc = 0.25 if ci in (0, 2, 4, 7) else 0.15
                p_v11[:, ci] = (1.0 - wc) * p_v11[:, ci] + wc * p_c11[:n8, ci]
            if cqt is not None and ds_dict is not None:
                p_v11 = refine_probs_with_tom_cqt(p_v11, cqt[:, :n8, :], ds_dict, sess_cqt, fps=FPS, **V8_TOM_CQT_CFG)
            if cqt is not None and ds_mat is not None and n8 >= 16:
                p_v11 = refine_drum_probs_with_v10_refiner(p_v11, f7[:, :n8, :], cqt[:, :n8, :], ds_mat[:, :n8], sess_ref10, class_weights=V11_DRUM_REF10_WEIGHTS, cand_min_prob=0.22, fps=FPS)
                p_v11 = refine_drum_probs_with_v11_refiner(p_v11, f7[:, :n8, :], cqt[:, :n8, :], ds_mat[:, :n8], ref_v11_old_mod, class_weights=V11_DRUM_REF11_WEIGHTS, cand_min_prob=0.18, two_pass=True, fps=FPS, device=device)

            # --- 3. V12 Conformer solo (calibrated) ---
            p_v12_base = infer_drums_conformer_v11_probs(f7, cqt, model=conf_v12, device=device, seg_frames=1024, overlap=0.5, apply_temperature=True)

            # --- 4. V12 Clean Full (Conformer V12 + Refiner V12 2-pass) ---
            p_v12_full = p_v12_base
            if cqt is not None and ds_mat is not None and len(p_v12_base) >= 16:
                n12 = min(len(p_v12_base), ds_mat.shape[1], cqt.shape[1], f7.shape[1])
                p_v12_full = refine_drum_probs_with_v11_refiner(
                    p_v12_base[:n12],
                    f7[:, :n12, :],
                    cqt[:, :n12, :],
                    ds_mat[:, :n12],
                    ref_v12_mod,
                    class_weights=V12_DRUM_REF11_WEIGHTS,
                    cand_min_prob=0.18,
                    two_pass=True,
                    fps=FPS,
                    device=device,
                )
            np.savez_compressed(
                pc_file,
                p_c11_raw=p_c11_raw.astype(np.float16),
                p_v11=p_v11.astype(np.float16),
                p_v12_base=p_v12_base.astype(np.float16),
                p_v12_full=p_v12_full.astype(np.float16),
            )

        h_v11_c = hits_to_class_times(probs_to_hits(p_c11_raw, V11_DRUM_THRESHOLDS, sensitivity=2, drumsep_envs=ds_dict, bpm=bpm, **V7_DRUM_DECODER_CFG))
        h_v11_ens = hits_to_class_times(probs_to_hits(p_v11, V11_DRUM_THRESHOLDS, sensitivity=2, drumsep_envs=ds_dict, bpm=bpm, **V7_DRUM_DECODER_CFG))
        h_v12_c = hits_to_class_times(probs_to_hits(p_v12_base, v12_ths, sensitivity=2, drumsep_envs=ds_dict, bpm=bpm, **V12_DRUM_DECODER_CFG))
        h_v12_full = hits_to_class_times(probs_to_hits(p_v12_full, v12_ths, sensitivity=2, drumsep_envs=ds_dict, bpm=bpm, **V12_DRUM_DECODER_CFG))

        all_refs.append(gt)
        slice_refs[sl].append(gt)
        for m, h in (
            ("v11_conformer", h_v11_c),
            ("v11_ensemble", h_v11_ens),
            ("v12_conformer", h_v12_c),
            ("v12_clean_full", h_v12_full),
        ):
            all_preds[m].append(h)
            slice_preds[sl][m].append(h)

        if idx % 10 == 0 or idx == len(song_list):
            print(f"  Evaluated {idx}/{len(song_list)} blind songs ({time.perf_counter()-t0:.1f}s)...", flush=True)

    report: dict[str, Any] = {"n_songs": len(all_refs), "v12_ths": v12_ths, "v12_ref_weights": list(V12_DRUM_REF11_WEIGHTS), "overall": {}, "slices": {}}
    print("\n================ OVERALL 60-SONG BLIND TEST ================", flush=True)
    for m in models:
        r = evaluate_pro_drums(all_preds[m], all_refs, tolerance_sec=0.05)
        report["overall"][m] = r
        print(_fmt_res(m, r), flush=True)

    for sl in BLIND_SLICES:
        report["slices"][sl] = {}
        print(f"\n--- SLICE: {sl} ({len(slice_refs[sl])} songs) ---", flush=True)
        for m in models:
            r = evaluate_pro_drums(slice_preds[sl][m], slice_refs[sl], tolerance_sec=0.05)
            report["slices"][sl][m] = r
            print(_fmt_res(m, r), flush=True)

    out_p = CHECKPOINTS_DIR / "v12_drums_blind_report.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full report -> {out_p} (elapsed {time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
