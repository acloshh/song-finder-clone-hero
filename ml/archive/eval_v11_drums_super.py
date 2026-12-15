"""Fase 4 (V11 Final Fast): Focal-calibrated DrumsConformerV11 + STRUM + V8 + RefinerV10/V11 Dev polish + single Frozen 4-Slice Blind eval."""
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
from config import CHECKPOINTS_DIR, FPS, ML_ROOT, NUM_CLASSES
from device_utils import get_ort_providers
from drum_onset_refiner_v10 import refine_drum_probs_with_v10_refiner
from drum_onset_refiner_v11 import refine_drum_probs_with_v11_refiner
from eval_v10_phase2_drums_sota import CLS, load_phase2_slice
from eval_v7_tune import evaluate_drum_hits
from eval_v8_phase1 import BLIND_SLICES, DEFAULT_V8_BENCH_DIR
from tom_cqt_model import refine_probs_with_tom_cqt
from v8_limits import apply_resource_limits, make_safe_ort_session
import v11_progress as vp

V10_CACHE_DIR = ML_ROOT / "data_v8_ext4" / "v10_bench_cache"
REPORT_OUT = CHECKPOINTS_DIR / "v11_drums_super_report.json"

V10_W_V8 = (1.00, 0.25, 0.40, 1.00, 1.00, 1.00, 0.85, 1.00)
V10_W_P3 = (0.00, 0.75, 0.45, 0.00, 0.00, 0.00, 0.15, 0.00)
V10_W_V14 = (0.00, 0.00, 0.15, 0.00, 0.00, 0.00, 0.00, 0.00)
V10_THS = [0.55, 0.34, 0.46, 0.675, 0.60, 0.63, 0.58, 0.60]


def load_v11_slice(sids: list[str]) -> list[dict]:
    items = load_phase2_slice(sids)
    for it in items:
        sid = it["meta"]["id"]
        with np.load(DEFAULT_V8_BENCH_DIR / f"{sid}.npz") as z:
            it["drums_f7"] = z["drums_f7"].astype(np.float16)
            it["ds_envs_arr"] = z["ds_envs"].astype(np.float32)
        it["p_conf11"] = np.load(V10_CACHE_DIR / f"{sid}_conf11.npy").astype(np.float32)
    return items


def build_probs(it: dict, cfg: dict, cqt8_sess, ref10_sess, ref11_sess) -> np.ndarray:
    p_base = blend_drums_v7_quad(it["p_d1_ds"], it["p_d4"], it["p_d5"], p7=it["p_d7"], class_weights=V7_DRUM_CLASS_WEIGHTS)
    n = min(len(p_base), len(it["p_d8"]), len(it["p_p3_mc"]), len(it["p_v14_cls"]), len(it["p_conf11"]))
    p_v8 = (0.85 * p_base[:n] + 0.15 * it["p_d8"][:n]).astype(np.float32)
    gamma = float(cfg.get("conf11_gamma", 1.0))
    p_c11 = np.power(np.clip(it["p_conf11"][:n], 0.0, 1.0), gamma).astype(np.float32)

    probs = np.empty((n, NUM_CLASSES), dtype=np.float32)
    for c in range(NUM_CLASSES):
        wc, w8, wp, w4 = float(cfg["w_c11"][c]), float(cfg["w_v8"][c]), float(cfg["w_p3"][c]), float(cfg["w_v14"][c])
        s = wc + w8 + wp + w4
        probs[:, c] = p_c11[:, c] if s <= 1e-6 else (wc * p_c11[:, c] + w8 * p_v8[:, c] + wp * it["p_p3_mc"][:n, c] + w4 * it["p_v14_cls"][:n, c]) / s

    if cqt8_sess is not None:
        probs = refine_probs_with_tom_cqt(
            probs, it["tom_cqt"], it["ds_envs"], cqt8_sess, fps=FPS, alpha_cqt=0.30, suppress_w=0.50, ft_rescue_boost=0.0
        )

    if ref10_sess is not None and any(w > 0 for w in cfg["ref10_w"]):
        probs = refine_drum_probs_with_v10_refiner(
            probs, it["drums_f7"], it["tom_cqt"], it["ds_envs_arr"], ref10_sess,
            class_weights=cfg["ref10_w"], cand_min_prob=0.22, fps=FPS,
        )

    if ref11_sess is not None and any(w > 0 for w in cfg["ref11_w"]):
        probs = refine_drum_probs_with_v11_refiner(
            probs, it["drums_f7"], it["tom_cqt"], it["ds_envs_arr"], ref11_sess,
            class_weights=cfg["ref11_w"], cand_min_prob=0.20, two_pass=True, fps=FPS,
        )
    return probs


def _eval_pre(items: list[dict], probs_list: list[np.ndarray], ths: list[float], dec_cfg: dict) -> dict:
    hs = [probs_to_hits(p, ths, sensitivity=2, fps=FPS, drumsep_envs=it["ds_envs"], **dec_cfg) for p, it in zip(probs_list, items)]
    refs = [[np.asarray(arr, dtype=np.float64) for arr in it["meta"]["drum_refs"]] for it in items]
    return evaluate_drum_hits(hs, refs)


def _score_dev(r1: dict, r2: dict) -> tuple[float, float, float, float, dict]:
    tot = 0.5 * (r1["total"] + r2["total"])
    mac = 0.5 * (r1["macro_f1"] + r2["macro_f1"])
    mic = 0.5 * (r1["micro_f1"] + r2["micro_f1"])
    tp = sum(0.5 * (r1["per_class"][k]["precision"] + r2["per_class"][k]["precision"]) for k in ("tom1", "tom2", "floor_tom")) / 3.0
    pcs = {c: round(0.5 * (r1["per_class"][c]["f1"] + r2["per_class"][c]["f1"]), 3) for c in CLS}
    return round(tot + 0.03 * tp, 4), round(tot, 4), round(mac, 4), round(mic, 4), pcs


def _make_cfg(alphas: list[float], gamma: float, r10w: list[float], r11w: list[float]) -> dict:
    w_v8, w_p3, w_v14 = [], [], []
    for ci, a in enumerate(alphas):
        rem = 1.0 - a
        w_v8.append(round(rem * V10_W_V8[ci], 4))
        w_p3.append(round(rem * V10_W_P3[ci], 4))
        w_v14.append(round(rem * V10_W_V14[ci], 4))
    return {
        "conf11_gamma": gamma,
        "w_c11": list(alphas), "w_v8": w_v8, "w_p3": w_p3, "w_v14": w_v14,
        "ref10_w": list(r10w), "ref11_w": list(r11w),
        "ths": list(V10_THS), "dec_cfg": dict(V7_DRUM_DECODER_CFG),
    }


def main() -> None:
    apply_resource_limits(cpu_threads=4, vram_fraction=0.70, nice_delta=10)
    index = json.loads((DEFAULT_V8_BENCH_DIR / "index.json").read_text(encoding="utf-8"))
    prov = get_ort_providers()
    cqt8 = make_safe_ort_session(CHECKPOINTS_DIR / "tom_cqt_v8.onnx", prov)
    ref10 = make_safe_ort_session(CHECKPOINTS_DIR / "drum_onset_refiner_v10.onnx", prov)
    ref11 = make_safe_ort_session(CHECKPOINTS_DIR / "drum_onset_refiner_v11.onnx", prov)

    dev_rb = load_v11_slice(index["dev_rb"])
    dev_cm = load_v11_slice(index["dev_comm"])

    candidates = [
        ("A_v10_ref",         _make_cfg([0.00]*8, 1.0, [0,0,0,0.40,0,0.40,0,0.45], [0]*8)),
        ("B_v11_cal65_full",  _make_cfg([0.25, 0.15, 0.30, 0.25, 0.25, 0.25, 0.10, 0.20], 0.65, [0,0,0,0.35,0,0.35,0,0.30], [0,0,0,0.10,0.35,0.10,0.10,0.20])),
        ("C_v11_cal65_surg",  _make_cfg([0.20, 0.10, 0.30, 0.15, 0.20, 0.15, 0.05, 0.15], 0.65, [0,0,0,0.40,0,0.40,0,0.40], [0,0,0,0.00,0.35,0.00,0.00,0.15])),
        ("D_v11_cal70_hhft",  _make_cfg([0.25, 0.10, 0.35, 0.20, 0.25, 0.10, 0.00, 0.25], 0.70, [0,0,0,0.40,0,0.40,0,0.45], [0,0,0,0.00,0.35,0.00,0.00,0.00])),
    ]

    vp.update_phase(4, status="running", pct=25.0, detail="Calibrando 4 candidatos V11 Focal-calibrados + umbrales en Dev...", substep="Precalculando probs en Dev")
    dev_log = {}
    best = None

    for name, cfg in candidates:
        p_rb = [build_probs(it, cfg, cqt8, ref10, ref11) for it in dev_rb]
        p_cm = [build_probs(it, cfg, cqt8, ref10, ref11) for it in dev_cm]

        # Score raw
        r1 = _eval_pre(dev_rb, p_rb, cfg["ths"], cfg["dec_cfg"])
        r2 = _eval_pre(dev_cm, p_cm, cfg["ths"], cfg["dec_cfg"])
        sc0, tot0, mac0, mic0, pcs0 = _score_dev(r1, r2)

        # Fast per-class threshold polish on precomputed probs (takes ~1s!)
        cur_ths = list(cfg["ths"])
        cur_sc = sc0
        for _p in range(2):
            for ci in range(NUM_CLASSES):
                lo, hi = (0.30, 0.66) if ci in (1, 2, 4, 6) else (0.48, 0.74)
                for th in np.arange(lo, hi + 1e-6, 0.025):
                    ct = list(cur_ths)
                    ct[ci] = round(float(th), 3)
                    sc, _, _, _, _ = _score_dev(_eval_pre(dev_rb, p_rb, ct, cfg["dec_cfg"]), _eval_pre(dev_cm, p_cm, ct, cfg["dec_cfg"]))
                    if sc > cur_sc + 1e-4:
                        cur_sc = sc
                        cur_ths = ct

        # Fast Viterbi polish on Dev
        cur_dc = dict(cfg["dec_cfg"])
        for gsb in (1.5, 2.0, 2.6):
            for cdw in (1.2, 1.5, 2.0):
                dc = dict(cur_dc, groove_stay_bonus=gsb, cymbal_ds_w=cdw)
                sc, _, _, _, _ = _score_dev(_eval_pre(dev_rb, p_rb, cur_ths, dc), _eval_pre(dev_cm, p_cm, cur_ths, dc))
                if sc > cur_sc + 1e-4:
                    cur_sc = sc
                    cur_dc = dc

        r1f = _eval_pre(dev_rb, p_rb, cur_ths, cur_dc)
        r2f = _eval_pre(dev_cm, p_cm, cur_ths, cur_dc)
        scf, totf, macf, micf, pcsf = _score_dev(r1f, r2f)
        cfg["ths"] = cur_ths
        cfg["dec_cfg"] = cur_dc
        dev_log[name] = {"raw_sc": sc0, "sc": scf, "tot": totf, "mac": macf, "mic": micf, "per_class": pcsf, "ths": cur_ths, "dec_cfg": cur_dc}
        print(f"  [DEV {name:18s}] raw={sc0:.4f} -> polished sc={scf:.4f} tot={totf:.4f} mac={macf:.4f} mic={micf:.4f} | {pcsf}", flush=True)
        if best is None or scf > best[0]:
            best = (scf, name, cfg)

    best_sc, best_name, win_cfg = best
    print(f"\n>>> V11 DEV WINNER: {best_name} (sc={best_sc:.4f}) <<<\n{json.dumps(win_cfg, indent=2)}", flush=True)
    vp.update_phase(4, pct=70.0, detail=f"Evaluando ganador Dev ({best_name}, sc={best_sc:.4f}) UNA VEZ en Blind 4-Slice + Pleymo...", substep="Evaluación oficial Blind 4-Slice")

    blind_res = {}
    pleymo_toms = None
    for sk in BLIND_SLICES:
        items = load_v11_slice(index[sk])
        ps = [build_probs(it, win_cfg, cqt8, ref10, ref11) for it in items]
        dr = _eval_pre(items, ps, win_cfg["ths"], win_cfg["dec_cfg"])
        blind_res[sk] = dr
        print(
            f"[BLIND V11 {sk:18s}] Total={dr['total']:.4f} (Mac={dr['macro_f1']:.4f}, Mic={dr['micro_f1']:.4f}) | "
            f"{ {c: round(dr['per_class'][c]['f1'], 3) for c in CLS} }",
            flush=True,
        )
        if sk == "test_rb_legacy":
            for it, p in zip(items, ps):
                if "pleymo" in it["meta"]["id"].lower():
                    hs = probs_to_hits(p, win_cfg["ths"], sensitivity=2, fps=FPS, drumsep_envs=it["ds_envs"], **win_cfg["dec_cfg"])
                    pleymo_toms = int(sum(len(hits_to_class_times(hs)[c]) for c in (3, 5, 7)))

    d_leg = round(0.5 * (blind_res["test_rb_legacy"]["total"] + blind_res["test_comm_legacy"]["total"]), 4)
    d_div = round(0.5 * (blind_res["test_rb_diverse"]["total"] + blind_res["test_comm_diverse"]["total"]), 4)
    d_mac = round(0.5 * (blind_res["test_rb_diverse"]["macro_f1"] + blind_res["test_comm_diverse"]["macro_f1"]), 4)
    d_mic = round(0.5 * (blind_res["test_rb_diverse"]["micro_f1"] + blind_res["test_comm_diverse"]["micro_f1"]), 4)
    pcs_div = {c: round(0.5 * (blind_res["test_rb_diverse"]["per_class"][c]["f1"] + blind_res["test_comm_diverse"]["per_class"][c]["f1"]), 3) for c in CLS}
    pcs_leg = {c: round(0.5 * (blind_res["test_rb_legacy"]["per_class"][c]["f1"] + blind_res["test_comm_legacy"]["per_class"][c]["f1"]), 3) for c in CLS}

    promote_v11 = bool(d_div > 0.7846 and (pleymo_toms is None or pleymo_toms <= 80))
    summary = {
        "best_dev_name": best_name,
        "best_dev_score": best_sc,
        "best_cfg": win_cfg,
        "drums_diverse_total": d_div,
        "drums_diverse_macro": d_mac,
        "drums_diverse_micro": d_mic,
        "drums_legacy_total": d_leg,
        "pleymo_toms": pleymo_toms,
        "per_class_diverse": pcs_div,
        "per_class_legacy": pcs_leg,
        "v10_record_diverse": 0.7846,
        "v10_record_micro": 0.8745,
        "v10_record_legacy": 0.7801,
        "promote_v11_drums": promote_v11,
    }
    REPORT_OUT.write_text(json.dumps({"dev": dev_log, "blind_slices": blind_res, "summary": summary}, indent=2), encoding="utf-8")
    print(f"\n=== PHASE 4 V11 PRO DRUMS SUMMARY ===\n{json.dumps(summary, indent=2)}", flush=True)

    vp.update_phase(
        4,
        status="done",
        pct=100.0,
        detail=f"{'RÉCORD V11' if promote_v11 else 'Evaluado'} · Div={d_div*100:.2f}% (Micro={d_mic*100:.2f}%, Leg={d_leg*100:.2f}%, Pleymo={pleymo_toms})",
        substep="Fase 4 completada!",
        metrics_key="v11_final",
        metrics_val={
            "drums_diverse_total": d_div,
            "drums_diverse_macro": d_mac,
            "drums_diverse_micro": d_mic,
            "drums_legacy_total": d_leg,
            "pleymo_toms": pleymo_toms,
            "per_class_diverse": pcs_div,
            "promote_v11_drums": promote_v11,
        },
        log_msg=f"Fase 4 BLIND: Drums Div={d_div*100:.2f}% (Micro={d_mic*100:.2f}%, Mac={d_mac*100:.2f}%), Leg={d_leg*100:.2f}%, Pleymo={pleymo_toms} | promote={promote_v11}",
        write_md=True,
    )


if __name__ == "__main__":
    main()
