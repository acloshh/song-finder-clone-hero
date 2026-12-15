"""Phase 3b (V10): Dev calibration + Frozen 4-Slice Blind eval of Grand Drums V10 Super-Ensemble.

Stacks our brand-new Stage-2 DrumOnsetRefinerV10 ONNX on top of our verified Phase 2 record
(V8 Pro Drums + STRUM Phase3/V14 Surgical Snare/Hi-Hat = 78.41% Div / 87.39% Micro / Pleymo=20).
"""
from __future__ import annotations

import json
import numpy as np

from chart_builder import (
    V7_DRUM_CLASS_WEIGHTS,
    V7_DRUM_DECODER_CFG,
    blend_drums_v7_quad,
    hits_to_class_times,
    probs_to_hits,
)
from config import CHECKPOINTS_DIR, FPS, NUM_CLASSES
from device_utils import get_ort_providers
from drum_onset_refiner_v10 import refine_drum_probs_with_v10_refiner
from eval_v10_phase2_drums_sota import CLS, load_phase2_slice
from eval_v7_tune import DS_TAGS, evaluate_drum_hits
from eval_v8_phase1 import BLIND_SLICES, DEFAULT_V8_BENCH_DIR
from tom_cqt_model import refine_probs_with_tom_cqt
from v8_limits import apply_resource_limits, make_safe_ort_session
import v10_progress as vp

REPORT_OUT = CHECKPOINTS_DIR / "v10_phase3_drums_super_report.json"

# Phase 2 verified record config (78.41% Div / 87.39% Micro / 77.92% Leg / Pleymo=20)
P2_W_V8 = (1.00, 0.25, 0.40, 1.00, 1.00, 1.00, 0.85, 1.00)
P2_W_P3 = (0.00, 0.75, 0.45, 0.00, 0.00, 0.00, 0.15, 0.00)
P2_W_V14 = (0.00, 0.00, 0.15, 0.00, 0.00, 0.00, 0.00, 0.00)
P2_THS = [0.55, 0.34, 0.46, 0.675, 0.60, 0.63, 0.58, 0.60]


def load_super_slice(sids: list[str]) -> list[dict]:
    items = load_phase2_slice(sids)
    for it in items:
        sid = it["meta"]["id"]
        with np.load(DEFAULT_V8_BENCH_DIR / f"{sid}.npz") as z:
            it["drums_f7"] = z["drums_f7"].astype(np.float16)
            it["ds_envs_arr"] = z["ds_envs"].astype(np.float32)
    return items


def decode_super(it: dict, ref_weights: list[float], cqt8_sess, ref_sess, use_cqt: bool = True, ths=None) -> list[dict]:
    p_base = blend_drums_v7_quad(it["p_d1_ds"], it["p_d4"], it["p_d5"], p7=it["p_d7"], class_weights=V7_DRUM_CLASS_WEIGHTS)
    n = min(len(p_base), len(it["p_d8"]), len(it["p_p3_mc"]), len(it["p_v14_cls"]))
    p_v8 = (0.85 * p_base[:n] + 0.15 * it["p_d8"][:n]).astype(np.float32)

    probs = np.empty((n, NUM_CLASSES), dtype=np.float32)
    for c in range(NUM_CLASSES):
        a, b, d = P2_W_V8[c], P2_W_P3[c], P2_W_V14[c]
        probs[:, c] = (a * p_v8[:, c] + b * it["p_p3_mc"][:n, c] + d * it["p_v14_cls"][:n, c]) / (a + b + d)

    if use_cqt and cqt8_sess is not None:
        probs = refine_probs_with_tom_cqt(
            probs, it["tom_cqt"], it["ds_envs"], cqt8_sess, fps=FPS, alpha_cqt=0.30, suppress_w=0.50, ft_rescue_boost=0.0
        )

    if ref_sess is not None and any(w > 0 for w in ref_weights):
        probs = refine_drum_probs_with_v10_refiner(
            probs,
            it["drums_f7"],
            it["tom_cqt"],
            it["ds_envs_arr"],
            ref_sess,
            class_weights=ref_weights,
            cand_min_prob=0.22,
            fps=FPS,
        )

    return probs_to_hits(
        probs,
        ths or P2_THS,
        sensitivity=2,
        fps=FPS,
        drumsep_envs=it["ds_envs"],
        **V7_DRUM_DECODER_CFG,
    )


def eval_super(items: list[dict], ref_weights: list[float], cqt8_sess, ref_sess, use_cqt: bool = True, ths=None) -> dict:
    hs = [decode_super(it, ref_weights, cqt8_sess, ref_sess, use_cqt=use_cqt, ths=ths) for it in items]
    refs = [[np.asarray(arr, dtype=np.float64) for arr in it["meta"]["drum_refs"]] for it in items]
    return evaluate_drum_hits(hs, refs)


def main() -> None:
    apply_resource_limits(cpu_threads=4, vram_fraction=0.60, nice_delta=15)
    index = json.loads((DEFAULT_V8_BENCH_DIR / "index.json").read_text(encoding="utf-8"))
    prov = get_ort_providers()
    cqt8 = make_safe_ort_session(CHECKPOINTS_DIR / "tom_cqt_v8.onnx", prov)
    ref_p = CHECKPOINTS_DIR / "drum_onset_refiner_v10.onnx"
    ref_sess = make_safe_ort_session(ref_p, prov)

    dev_rb = load_super_slice(index["dev_rb"])
    dev_cm = load_super_slice(index["dev_comm"])

    cands = [
        ("p2_record_ref",       [0.00]*8),
        ("ref_toms25",          [0.00, 0.00, 0.00, 0.25, 0.00, 0.25, 0.00, 0.30]),
        ("ref_toms40",          [0.00, 0.00, 0.00, 0.40, 0.00, 0.40, 0.00, 0.45]),
        ("ref_toms_rc25",       [0.00, 0.00, 0.00, 0.25, 0.25, 0.25, 0.25, 0.30]),
        ("ref_toms_rc40",       [0.00, 0.00, 0.00, 0.35, 0.35, 0.35, 0.35, 0.45]),
        ("ref_all20",           [0.15, 0.10, 0.15, 0.25, 0.25, 0.25, 0.25, 0.30]),
        ("ref_all35",           [0.20, 0.15, 0.20, 0.35, 0.35, 0.35, 0.35, 0.40]),
        ("ref_cym30_toms20",    [0.00, 0.00, 0.15, 0.20, 0.30, 0.20, 0.30, 0.25]),
    ]
    dev_log = {}
    best = None
    for name, rw in cands:
        r1 = eval_super(dev_rb, rw, cqt8, ref_sess)
        r2 = eval_super(dev_cm, rw, cqt8, ref_sess)
        tot = round(0.5 * (r1["total"] + r2["total"]), 4)
        mac = round(0.5 * (r1["macro_f1"] + r2["macro_f1"]), 4)
        mic = round(0.5 * (r1["micro_f1"] + r2["micro_f1"]), 4)
        tp = round(sum(0.5 * (r1["per_class"][k]["precision"] + r2["per_class"][k]["precision"]) for k in ("tom1", "tom2", "floor_tom")) / 3.0, 4)
        sc = round(tot + 0.03 * tp, 4)
        pcs = {c: round(0.5 * (r1["per_class"][c]["f1"] + r2["per_class"][c]["f1"]), 3) for c in CLS}
        dev_log[name] = {"tot": tot, "mac": mac, "mic": mic, "tomP": tp, "sc": sc, "per_class": pcs, "ref_weights": rw}
        print(f"  [DEV Super {name:18s}] tot={tot:.4f} mac={mac:.4f} mic={mic:.4f} tomP={tp:.4f} | {pcs}", flush=True)
        if best is None or sc > best[0]:
            best = (sc, name, rw)

    print(f"\n>>> DEV SUPER WINNER: {best[1]} (sc={best[0]:.4f}) <<<", flush=True)

    # Single Frozen 4-Slice Blind Evaluation on Dev Winner!
    blind_res = {}
    pleymo_toms = None
    for sk in BLIND_SLICES:
        items = load_super_slice(index[sk])
        dr = eval_super(items, best[2], cqt8, ref_sess)
        blind_res[sk] = dr
        print(
            f"[BLIND Super {sk:18s}] Total={dr['total']:.4f} (Mac={dr['macro_f1']:.4f}, Mic={dr['micro_f1']:.4f}) | "
            f"{ {c: round(dr['per_class'][c]['f1'], 3) for c in CLS} }",
            flush=True,
        )
        if sk == "test_rb_legacy":
            for it in items:
                if "pleymo" in it["meta"]["id"].lower():
                    hs = decode_super(it, best[2], cqt8, ref_sess)
                    pleymo_toms = int(sum(len(hits_to_class_times(hs)[c]) for c in (3, 5, 7)))

    d_leg = round(0.5 * (blind_res["test_rb_legacy"]["total"] + blind_res["test_comm_legacy"]["total"]), 4)
    d_div = round(0.5 * (blind_res["test_rb_diverse"]["total"] + blind_res["test_comm_diverse"]["total"]), 4)
    d_mac = round(0.5 * (blind_res["test_rb_diverse"]["macro_f1"] + blind_res["test_comm_diverse"]["macro_f1"]), 4)
    d_mic = round(0.5 * (blind_res["test_rb_diverse"]["micro_f1"] + blind_res["test_comm_diverse"]["micro_f1"]), 4)
    pcs_div = {c: round(0.5 * (blind_res["test_rb_diverse"]["per_class"][c]["f1"] + blind_res["test_comm_diverse"]["per_class"][c]["f1"]), 3) for c in CLS}

    promote_refiner = bool(d_div > 0.7841 and (pleymo_toms is None or pleymo_toms <= 80))
    summary = {
        "best_dev_name": best[1],
        "best_ref_weights": best[2],
        "drums_diverse_total": d_div,
        "drums_diverse_macro": d_mac,
        "drums_diverse_micro": d_mic,
        "drums_legacy_total": d_leg,
        "pleymo_toms": pleymo_toms,
        "per_class_diverse": pcs_div,
        "phase2_record_diverse": 0.7841,
        "phase2_record_micro": 0.8739,
        "promote_refiner_v10": promote_refiner,
    }
    REPORT_OUT.write_text(json.dumps({"dev": dev_log, "blind_slices": blind_res, "summary": summary}, indent=2), encoding="utf-8")
    print(f"\n=== PHASE 3 DRUMS SUPER SUMMARY ===\n{json.dumps(summary, indent=2)}", flush=True)

    if promote_refiner:
        st = vp.load_status()
        v10m = dict(st.get("metrics", {}).get("v10_final") or {})
        v10m.update({
            "drums_diverse_total": d_div,
            "drums_diverse_macro": d_mac,
            "drums_diverse_micro": d_mic,
            "drums_legacy_total": d_leg,
            "pleymo_toms": pleymo_toms,
        })
        vp.update_phase(
            3,
            status="done",
            pct=100.0,
            detail=f"RÉCORD · Super-Ensamble V10 ({best[1]}): Div={d_div*100:.2f}% (Micro={d_mic*100:.2f}%, Pleymo={pleymo_toms})",
            metrics_key="v10_final",
            metrics_val=v10m,
            log_msg=f"Fase 3 RÉCORD BLIND ({best[1]}): Drums Div={d_div*100:.2f}% (Micro={d_mic*100:.2f}%), Leg={d_leg*100:.2f}%, Pleymo={pleymo_toms}!",
            write_md=True,
        )


if __name__ == "__main__":
    main()
