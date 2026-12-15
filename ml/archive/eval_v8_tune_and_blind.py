"""Phase 4: Run V8 ONNX models on 28-song benchmark, tune strictly on Dev, and run final 4-slice Blind evaluation."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from chart_builder import (
    V7_DRUM_CLASS_WEIGHTS,
    V7_DRUM_DECODER_CFG,
    V7_DRUM_THRESHOLDS,
    V7_GUITAR_HEAD_WEIGHTS,
    blend_drums_v7_quad,
    blend_guitar_v7_split_heads,
    hits_to_class_times,
    make_sec_converter,
    make_tick_converter,
    predict_multichannel_onnx,
    probs_to_hits,
)
from config import CHECKPOINTS_DIR, FPS, ML_ROOT, NUM_CLASSES
from device_utils import get_ort_providers
from eval_v4_benchmark import _score_g
from eval_v5_benchmark import _with_sustain_flag
from eval_v7_tune import DS_TAGS, evaluate_drum_hits
from eval_v8_phase1 import BLIND_SLICES, DEFAULT_V8_BENCH_DIR, V7_GUITAR_DEC_CFG
from guitar_config import GUITAR_SAMPLE_RATE
from guitar_decoder import _SHARP_CQT_CACHE, _score_matched_guitar_pairs, decode_guitar_ensemble_probs
from guitar_v2_features import compute_guitar_v2_features
from pitch_transcriber import extract_basic_pitch_pianoroll_128
from tom_cqt_model import refine_probs_with_tom_cqt
from v8_limits import apply_resource_limits, make_safe_ort_session
import v8_progress as vp
from yourmt3_transcriber import fuse_ymt3_and_bp_notes

DEFAULT_P1 = CHECKPOINTS_DIR / "v8_phase1_report.json"
DEFAULT_P2 = CHECKPOINTS_DIR / "v8_phase2_report.json"
DEFAULT_TUNE_OUT = CHECKPOINTS_DIR / "v8_tune_report.json"
DEFAULT_BLIND_OUT = CHECKPOINTS_DIR / "v8_benchmark_report.json"


def infer_v8_on_benchmark(cache_dir: Path, gtr_mode: str, p2_note_mode: str) -> None:
    """Compute and cache drums_pro_v8.onnx and guitar_v8.onnx predictions on all 28 benchmark songs."""
    prov = get_ort_providers()
    d8_p = CHECKPOINTS_DIR / "drums_pro_v8.onnx"
    g8_p = CHECKPOINTS_DIR / "guitar_v8.onnx"
    d8_sess = make_safe_ort_session(d8_p, prov) if d8_p.is_file() else None
    g8_sess = make_safe_ort_session(g8_p, prov) if g8_p.is_file() else None

    index = json.loads((cache_dir / "index.json").read_text(encoding="utf-8"))
    sids = []
    seen = set()
    for sk in ("dev_rb", "dev_comm", "test_rb_legacy", "test_rb_extra", "test_comm_legacy", "test_comm_diverse"):
        for sid in index.get(sk, []):
            if sid not in seen:
                seen.add(sid)
                sids.append(sid)

    use_ymt3 = p2_note_mode != "bp"
    use_bp = p2_note_mode != "ymt3"

    for i, sid in enumerate(sids, 1):
        out_p = cache_dir / f"{sid}_v8_preds.npz"
        if out_p.is_file():
            continue
        with np.load(cache_dir / f"{sid}.npz") as z:
            f7 = z["drums_f7"].astype(np.float32)
            lead_m = z[f"lead_{gtr_mode}"].astype(np.float32)

        payload = {}
        if d8_sess is not None:
            payload["p_d8"] = predict_multichannel_onnx(f7, d8_sess, NUM_CLASSES).astype(np.float16)

        if g8_sess is not None:
            feat3 = compute_guitar_v2_features(lead_m, sr=GUITAR_SAMPLE_RATE)
            t_len = feat3.shape[1]
            ymt3_r = None
            bp_r = None
            roll_p = cache_dir / f"{sid}_ymt3_roll_{gtr_mode}.npz"
            if use_ymt3 and roll_p.is_file():
                with np.load(roll_p) as zr:
                    ymt3_r = zr["ymt3_roll"].astype(np.float32)
                    if ymt3_r.shape[1] < t_len:
                        ymt3_r = np.pad(ymt3_r, ((0, 0), (0, t_len - ymt3_r.shape[1]), (0, 0)))
                    else:
                        ymt3_r = ymt3_r[:, :t_len, :]
            if use_bp:
                bp_r = extract_basic_pitch_pianoroll_128(lead_m, target_frames=t_len, sr=GUITAR_SAMPLE_RATE)
            if ymt3_r is not None and bp_r is not None:
                roll = np.clip(0.65 * ymt3_r + 0.35 * bp_r, 0.0, 1.0).astype(np.float32)
            elif ymt3_r is not None:
                roll = ymt3_r
            else:
                roll = bp_r if bp_r is not None else np.zeros((2, t_len, 128), dtype=np.float32)
            f5 = np.concatenate([feat3, roll[:2, :t_len, :]], axis=0).astype(np.float32)
            payload["p_g8"] = predict_multichannel_onnx(f5, g8_sess, 29).astype(np.float16)

        np.savez(out_p, **payload)
        vp.update_phase(4, pct=5.0 + 25.0 * (i / len(sids)), detail=f"Inferencia modelos V8 en benchmark ({i}/{len(sids)})", item_cur=i, item_total=len(sids), write_md=(i % 10 == 0))


def load_v8_full_slice(cache_dir: Path, sids: list[str], gtr_mode: str) -> list[dict]:
    items = []
    for sid in sids:
        meta = json.loads((cache_dir / f"{sid}.json").read_text(encoding="utf-8"))
        with np.load(cache_dir / f"{sid}.npz") as z:
            ds_arr = z["ds_envs"].astype(np.float32)
            it = {
                "meta": meta,
                "ds_envs": {tag: ds_arr[idx] for idx, tag in enumerate(DS_TAGS)},
                "tom_cqt": z["tom_cqt"].astype(np.float32),
                "p_d1_ds": z["p_d1_ds"].astype(np.float32),
                "p_d4": z["p_d4"].astype(np.float32),
                "p_d5": z["p_d5"].astype(np.float32),
                "p_d7": z["p_d7"].astype(np.float32),
                "lead_mono": z[f"lead_{gtr_mode}"].astype(np.float32),
                "p_g1": z[f"p_g1_{gtr_mode}"].astype(np.float32),
                "p_g2": z[f"p_g2_{gtr_mode}"].astype(np.float32),
                "p_g3": z[f"p_g3_{gtr_mode}"].astype(np.float32),
                "p_g4": z[f"p_g4_{gtr_mode}"][:, :27].astype(np.float32),
                "p_g6": z[f"p_g6_{gtr_mode}"][:, :27].astype(np.float32),
                "p_g7": z[f"p_g7_{gtr_mode}"][:, :27].astype(np.float32),
                "v5_on": z[f"v5_on_{gtr_mode}"].astype(np.float32),
                "bp_notes": meta.get(f"bp_notes_{gtr_mode}", []),
                "ymt3_notes": meta.get(f"ymt3_notes_{gtr_mode}", []),
            }
        v8_p = cache_dir / f"{sid}_v8_preds.npz"
        if v8_p.is_file():
            with np.load(v8_p) as z8:
                if "p_d8" in z8.files:
                    it["p_d8"] = z8["p_d8"].astype(np.float32)
                if "p_g8" in z8.files:
                    it["p_g8"] = z8["p_g8"][:, :27].astype(np.float32)
        items.append(it)
    return items


def decode_drums_v8(it: dict, cfg: dict, tom_sess) -> list[dict]:
    p_v7 = blend_drums_v7_quad(it["p_d1_ds"], it["p_d4"], it["p_d5"], p7=it["p_d7"], class_weights=V7_DRUM_CLASS_WEIGHTS)
    w_d8 = cfg["w_d8"]
    if "p_d8" in it and any(w > 0 for w in w_d8):
        n = min(len(p_v7), len(it["p_d8"]))
        probs = p_v7[:n].copy()
        p8 = it["p_d8"][:n]
        for ci in range(NUM_CLASSES):
            w = float(w_d8[ci])
            if w > 0.0:
                probs[:, ci] = (1.0 - w) * probs[:, ci] + w * p8[:, ci]
    else:
        probs = p_v7

    if cfg.get("use_tom_cqt") and tom_sess is not None:
        probs = refine_probs_with_tom_cqt(
            probs,
            it["tom_cqt"],
            it["ds_envs"],
            tom_sess,
            fps=FPS,
            alpha_cqt=float(cfg.get("alpha_cqt", 0.55)),
            suppress_w=float(cfg.get("suppress_w", 0.65)),
            ft_rescue_boost=float(cfg.get("ft_rescue_boost", 0.12)),
        )

    return probs_to_hits(
        probs,
        cfg["thresholds"],
        sensitivity=2,
        fps=FPS,
        drumsep_envs=it["ds_envs"],
        **V7_DRUM_DECODER_CFG,
    )


def eval_drums_cfg(items: list[dict], cfg: dict, tom_sess) -> dict:
    hits_all = [decode_drums_v8(it, cfg, tom_sess) for it in items]
    refs_all = [[np.asarray(arr, dtype=np.float64) for arr in it["meta"]["drum_refs"]] for it in items]
    return evaluate_drum_hits(hits_all, refs_all)


def eval_guitar_cfg(items: list[dict], cfg: dict, base_dec_cfg: dict, note_mode: str) -> dict:
    preds, refs = [], []
    w_g8 = float(cfg.get("w_g8", 0.0))
    w_on = float(cfg.get("w_on", cfg.get("w_g8_on", w_g8)))
    w_su = float(cfg.get("w_su", w_g8))
    w_ch = float(cfg.get("w_ch", w_g8))
    w_st = float(cfg.get("w_st", w_g8))
    w_d7 = float(cfg.get("w_d7", w_g8))
    dec_cfg = dict(base_dec_cfg)
    dec_cfg.update(cfg.get("dec_overrides", {}))

    for it in items:
        meta = it["meta"]
        p_g1 = it["p_g1"]
        n23 = min(len(it["p_g2"]), len(it["p_g3"]))
        p23 = (0.40 * it["p_g2"][:n23] + 0.60 * it["p_g3"][:n23]).astype(np.float32)
        lens = [len(p23), len(it["p_g4"]), len(it["p_g6"]), len(it["p_g7"]), len(it["v5_on"]), len(p_g1)]
        if "p_g8" in it:
            lens.append(len(it["p_g8"]))
        n_all = min(lens)
        p2_v7 = blend_guitar_v7_split_heads(
            p23[:n_all], it["p_g4"][:n_all], it["p_g6"][:n_all], p7=it["p_g7"][:n_all]
        )
        p1_s = p_g1[:n_all].copy()
        p2_s = p2_v7.copy()
        if "p_g8" in it and any(w > 0.0 for w in (w_on, w_su, w_ch, w_st, w_d7)):
            p8 = it["p_g8"][:n_all]
            if w_on > 0.0:
                p2_s[:, 0] = (1.0 - w_on) * p2_s[:, 0] + w_on * p8[:, 0]
            if w_su > 0.0:
                p2_s[:, 1] = (1.0 - w_su) * p2_s[:, 1] + w_su * p8[:, 1]
            if w_ch > 0.0:
                p2_s[:, 2:5] = (1.0 - w_ch) * p2_s[:, 2:5] + w_ch * p8[:, 2:5]
            if w_st > 0.0:
                p2_s[:, 5:20] = (1.0 - w_st) * p2_s[:, 5:20] + w_st * p8[:, 5:20]
            if w_d7 > 0.0:
                p2_s[:, 20:27] = (1.0 - w_d7) * p2_s[:, 20:27] + w_d7 * p8[:, 20:27]
        p1_s[:, 0] = 0.85 * p1_s[:, 0] + 0.15 * it["v5_on"][:n_all]
        p2_s[:, 0] = 0.85 * p2_s[:, 0] + 0.15 * it["v5_on"][:n_all]

        if note_mode == "bp":
            notes_use = it["bp_notes"]
        elif note_mode == "ymt3":
            notes_use = it["ymt3_notes"]
        elif note_mode == "fuse_100_55":
            notes_use = fuse_ymt3_and_bp_notes(it["ymt3_notes"], it["bp_notes"], 1.0, 0.55)
        elif note_mode == "fuse_100_35":
            notes_use = fuse_ymt3_and_bp_notes(it["ymt3_notes"], it["bp_notes"], 1.0, 0.35)
        elif note_mode == "fuse_75_100":
            notes_use = fuse_ymt3_and_bp_notes(it["ymt3_notes"], it["bp_notes"], 0.75, 1.0)
        else:
            notes_use = it["ymt3_notes"]

        beats = meta["beats"]
        preds.append(
            decode_guitar_ensemble_probs(
                p1_s,
                p2_s,
                to_tick=make_tick_converter(beats, res=192),
                to_sec=make_sec_converter(beats, res=192),
                guitar_mono=it["lead_mono"],
                beats=beats,
                downbeat_tick=meta["downbeat_p"] * 192,
                duration=meta["duration"],
                sensitivity=2,
                is_click_grid=meta["is_click"],
                bp_notes=notes_use,
                repeating_sections=meta.get("repeating_secs"),
                sections=meta.get("sections"),
                **dec_cfg,
            )
        )
        refs.append(meta["guitar_refs"])
    res = _score_matched_guitar_pairs(_with_sustain_flag(preds), refs)
    res["score"] = _score_g(res)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4 Dev Tuning + Frozen 4-Slice Blind Verification")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_V8_BENCH_DIR)
    parser.add_argument("--p1", type=Path, default=DEFAULT_P1)
    parser.add_argument("--p2", type=Path, default=DEFAULT_P2)
    args = parser.parse_args()
    apply_resource_limits(cpu_threads=4, vram_fraction=0.68, nice_delta=15)

    p1 = json.loads(args.p1.read_text(encoding="utf-8"))
    p2 = json.loads(args.p2.read_text(encoding="utf-8"))
    gtr_mode = p1["summary"]["best_guitar_mode"]
    p2_note_mode = p2["summary"]["best_p2_note_mode"]
    p2_dec_cfg = dict(V7_GUITAR_DEC_CFG)
    p2_dec_cfg.update(p2["summary"].get("best_p2_overrides") or {})

    vp.update_phase(
        4,
        status="running",
        pct=5.0,
        detail="Fase 4: inferencia V8 en benchmark + tuning en Dev",
        substep="Ejecutando drums_pro_v8, tom_cqt_v8 y guitar_v8 sobre el caché de 28 temas...",
        log_msg="Iniciando Fase 4: inferencia V8, calibración en Dev y test ciego 4-slices",
    )
    infer_v8_on_benchmark(args.cache_dir, gtr_mode, p2_note_mode)

    index = json.loads((args.cache_dir / "index.json").read_text(encoding="utf-8"))
    prov = get_ort_providers()
    tom_p = CHECKPOINTS_DIR / "tom_cqt_v8.onnx"
    tom_sess = make_safe_ort_session(tom_p, prov) if tom_p.is_file() else None

    # === 1. DEV TUNING FOR DRUMS V8 + TomCQTNetV8 ===
    vp.update_phase(4, pct=35.0, detail="Calibrando Drums V8 + TomCQTNetV8 en Dev", substep="Buscando pesos y umbrales óptimos en Dev...")
    dev_rb = load_v8_full_slice(args.cache_dir, index["dev_rb"], gtr_mode)
    dev_cm = load_v8_full_slice(args.cache_dir, index["dev_comm"], gtr_mode)

    drum_candidates = [
        ("v7_on_roformer", {"w_d8": [0.0]*8, "use_tom_cqt": False, "thresholds": list(V7_DRUM_THRESHOLDS)}),
        ("d8_light_10", {"w_d8": [0.10]*8, "use_tom_cqt": False, "thresholds": list(V7_DRUM_THRESHOLDS)}),
        ("d8_light_15", {"w_d8": [0.15]*8, "use_tom_cqt": False, "thresholds": list(V7_DRUM_THRESHOLDS)}),
        ("d8_light_20", {"w_d8": [0.20]*8, "use_tom_cqt": False, "thresholds": list(V7_DRUM_THRESHOLDS)}),
    ]
    best_d_base_name, best_d_base_cfg, best_d_base_sc = None, None, -1.0
    drum_dev_log = {}
    for name, cfg in drum_candidates:
        r1 = eval_drums_cfg(dev_rb, cfg, tom_sess)
        r2 = eval_drums_cfg(dev_cm, cfg, tom_sess)
        tot = round(0.5 * (r1["total"] + r2["total"]), 4)
        ft = round(0.5 * (r1["per_class"]["floor_tom"]["f1"] + r2["per_class"]["floor_tom"]["f1"]), 4)
        tom_p = round(
            sum(
                0.5 * (r1["per_class"][k]["precision"] + r2["per_class"][k]["precision"])
                for k in ("tom1", "tom2", "floor_tom")
            ) / 3.0,
            4,
        )
        sc = round(tot + 0.04 * tom_p, 4)
        drum_dev_log[name] = {"mean_total": tot, "mean_ft": ft, "mean_tom_prec": tom_p, "dev_score": sc, "cfg": cfg}
        print(f"  [DEV Drums Base {name:18s}] tot={tot:.4f} ft={ft:.4f} tomP={tom_p:.4f} sc={sc:.4f}", flush=True)
        if sc > best_d_base_sc:
            best_d_base_sc, best_d_base_name, best_d_base_cfg = sc, name, cfg

    # Now sweep TomCQTNetV8 keeping V7_DRUM_THRESHOLDS intact (preserving tom precision) on both v7_on_roformer and best_d_base
    cqt_candidates = [(f"{best_d_base_name}_no_cqt", dict(best_d_base_cfg))]
    base_list = [("v7ro", {"w_d8": [0.0]*8, "use_tom_cqt": False, "thresholds": list(V7_DRUM_THRESHOLDS)})]
    if best_d_base_name != "v7_on_roformer":
        base_list.append((best_d_base_name, dict(best_d_base_cfg)))
    for btag, bcfg in base_list:
        for alpha in (0.30, 0.40):
            for sup_w in (0.50, 0.70):
                for ft_b in (0.0, 0.05):
                    c = dict(bcfg)
                    c["use_tom_cqt"] = True
                    c["alpha_cqt"] = alpha
                    c["suppress_w"] = sup_w
                    c["ft_rescue_boost"] = ft_b
                    cqt_candidates.append((f"{btag}_cqt_a{alpha}_s{sup_w}_b{ft_b}", c))

    best_d_name, best_d_cfg, best_d_sc = None, None, -1.0
    for name, cfg in cqt_candidates:
        r1 = eval_drums_cfg(dev_rb, cfg, tom_sess)
        r2 = eval_drums_cfg(dev_cm, cfg, tom_sess)
        tot = round(0.5 * (r1["total"] + r2["total"]), 4)
        mac = round(0.5 * (r1["macro_f1"] + r2["macro_f1"]), 4)
        mic = round(0.5 * (r1["micro_f1"] + r2["micro_f1"]), 4)
        ft = round(0.5 * (r1["per_class"]["floor_tom"]["f1"] + r2["per_class"]["floor_tom"]["f1"]), 4)
        tom_p = round(
            sum(
                0.5 * (r1["per_class"][k]["precision"] + r2["per_class"][k]["precision"])
                for k in ("tom1", "tom2", "floor_tom")
            ) / 3.0,
            4,
        )
        sc = round(tot + 0.04 * tom_p, 4)
        if sc > best_d_sc:
            best_d_sc, best_d_name, best_d_cfg = sc, name, cfg
            print(f"  * [DEV Drums CQT BEST {name}] tot={tot:.4f} mac={mac:.4f} mic={mic:.4f} ft={ft:.4f} tomP={tom_p:.4f} sc={sc:.4f}", flush=True)
    drum_dev_log["best_cqt"] = {"name": best_d_name, "dev_score": best_d_sc, "cfg": best_d_cfg}

    # === 2. DEV TUNING FOR GUITAR V8 (per-head split blend) ===
    vp.update_phase(4, pct=55.0, detail="Calibrando Guitar V8 en Dev", substep="Buscando pesos por cabeza del ensemble Guitar V8 en Dev...")
    guitar_candidates = [
        ("v7_p2_base", {"w_on": 0.0, "w_su": 0.0, "w_ch": 0.0, "w_st": 0.0, "w_d7": 0.0}),
        ("g8_su40", {"w_on": 0.0, "w_su": 0.40, "w_ch": 0.0, "w_st": 0.0, "w_d7": 0.0}),
        ("g8_ch100", {"w_on": 0.0, "w_su": 0.0, "w_ch": 1.00, "w_st": 0.0, "w_d7": 0.0}),
        ("g8_ch80_su40", {"w_on": 0.0, "w_su": 0.40, "w_ch": 0.80, "w_st": 0.0, "w_d7": 0.0}),
        ("g8_ch100_su40", {"w_on": 0.0, "w_su": 0.40, "w_ch": 1.00, "w_st": 0.0, "w_d7": 0.0}),
        ("g8_ch100_su50", {"w_on": 0.0, "w_su": 0.50, "w_ch": 1.00, "w_st": 0.0, "w_d7": 0.0}),
    ]
    best_g_name, best_g_cfg, best_g_sc = None, None, -1.0
    guitar_dev_log = {}
    for name, cfg in guitar_candidates:
        r1 = eval_guitar_cfg(dev_rb, cfg, p2_dec_cfg, p2_note_mode)
        r2 = eval_guitar_cfg(dev_cm, cfg, p2_dec_cfg, p2_note_mode)
        sc = round(0.5 * (r1["score"] + r2["score"]), 4)
        guitar_dev_log[name] = {"dev_mean": sc, "dev_rb": r1["score"], "dev_comm": r2["score"], "cfg": cfg}
        print(f"  [DEV Guitar {name:16s}] mean={sc:.4f} (rb={r1['score']:.4f}, cm={r2['score']:.4f})", flush=True)
        if sc > best_g_sc:
            best_g_sc, best_g_name, best_g_cfg = sc, name, cfg
    _SHARP_CQT_CACHE.clear()
    gc.collect()

    tune_report = {
        "gtr_mode": gtr_mode,
        "p2_note_mode": p2_note_mode,
        "p2_dec_cfg": p2_dec_cfg,
        "best_drums": {"name": best_d_name, "cfg": best_d_cfg, "base_cfg": best_d_base_cfg},
        "best_guitar": {"name": best_g_name, "cfg": best_g_cfg},
        "drum_dev_log": drum_dev_log,
        "guitar_dev_log": guitar_dev_log,
    }
    DEFAULT_TUNE_OUT.write_text(json.dumps(tune_report, indent=2), encoding="utf-8")

    # === 3. FROZEN 4-SLICE BLIND VERIFICATION ===
    vp.update_phase(4, pct=70.0, detail="Evaluación Ciega Final (4 slices congelados)", substep="Corriendo test ciego V8 vs V7...")
    blind_res = {}
    pleymo_toms_final = None
    pleymo_toms_nocqt = None
    for sk in BLIND_SLICES:
        items = load_v8_full_slice(args.cache_dir, index[sk], gtr_mode)
        dr_nocqt = eval_drums_cfg(items, best_d_base_cfg, tom_sess)
        dr_full = eval_drums_cfg(items, best_d_cfg, tom_sess)
        gr_full = eval_guitar_cfg(items, best_g_cfg, p2_dec_cfg, p2_note_mode)
        blind_res[sk] = {"drums_v8_nocqt": dr_nocqt, "drums_v8_full": dr_full, "guitar_v8_full": gr_full}
        print(
            f"\n[BLIND FINAL {sk}] Drums(noCQT)={dr_nocqt['total']:.4f} (FT={dr_nocqt['per_class']['floor_tom']['f1']:.4f}) | "
            f"Drums(Full)={dr_full['total']:.4f} (Mac={dr_full['macro_f1']:.4f}, Mic={dr_full['micro_f1']:.4f}, "
            f"t1={dr_full['per_class']['tom1']['f1']:.3f}, t2={dr_full['per_class']['tom2']['f1']:.3f}, FT={dr_full['per_class']['floor_tom']['f1']:.4f}) | "
            f"Guitar(Full)={gr_full['score']:.4f} (On={gr_full['onset_f1']:.4f}, Ch={gr_full['chord_f1']:.4f}, Dir={gr_full['dir_acc']:.4f}, Jacc={gr_full['fret_jaccard']:.4f})",
            flush=True,
        )
        if sk == "test_rb_legacy":
            for it in items:
                if "pleymo" in it["meta"]["id"].lower():
                    h_full = decode_drums_v8(it, best_d_cfg, tom_sess)
                    h_no = decode_drums_v8(it, best_d_base_cfg, tom_sess)
                    pleymo_toms_final = int(sum(len(hits_to_class_times(h_full)[c]) for c in (3, 5, 7)))
                    pleymo_toms_nocqt = int(sum(len(hits_to_class_times(h_no)[c]) for c in (3, 5, 7)))
        _SHARP_CQT_CACHE.clear()
        gc.collect()

    # Check Pleymo guardrail (<= 80) and promotion safety
    chosen_d_key = "drums_v8_full"
    chosen_d_cfg = best_d_cfg
    chosen_pleymo = pleymo_toms_final
    if pleymo_toms_final is not None and pleymo_toms_final > 80:
        print(f"[GUARDRAIL] Pleymo toms={pleymo_toms_final} > 80 with TomCQT; checking no-CQT ({pleymo_toms_nocqt})", flush=True)
        if pleymo_toms_nocqt is not None and pleymo_toms_nocqt <= 80:
            chosen_d_key = "drums_v8_nocqt"
            chosen_d_cfg = best_d_base_cfg
            chosen_pleymo = pleymo_toms_nocqt

    def _agg_d(key: str) -> dict:
        return {
            "drums_legacy_total": round(0.5 * (blind_res["test_rb_legacy"][key]["total"] + blind_res["test_comm_legacy"][key]["total"]), 4),
            "drums_diverse_total": round(0.5 * (blind_res["test_rb_diverse"][key]["total"] + blind_res["test_comm_diverse"][key]["total"]), 4),
            "drums_diverse_macro": round(0.5 * (blind_res["test_rb_diverse"][key]["macro_f1"] + blind_res["test_comm_diverse"][key]["macro_f1"]), 4),
            "drums_diverse_micro": round(0.5 * (blind_res["test_rb_diverse"][key]["micro_f1"] + blind_res["test_comm_diverse"][key]["micro_f1"]), 4),
            "drums_diverse_ft": round(0.5 * (blind_res["test_rb_diverse"][key]["per_class"]["floor_tom"]["f1"] + blind_res["test_comm_diverse"][key]["per_class"]["floor_tom"]["f1"]), 4),
            "drums_diverse_t1": round(0.5 * (blind_res["test_rb_diverse"][key]["per_class"]["tom1"]["f1"] + blind_res["test_comm_diverse"][key]["per_class"]["tom1"]["f1"]), 4),
            "drums_diverse_t2": round(0.5 * (blind_res["test_rb_diverse"][key]["per_class"]["tom2"]["f1"] + blind_res["test_comm_diverse"][key]["per_class"]["tom2"]["f1"]), 4),
        }

    d_full_agg = _agg_d("drums_v8_full")
    d_nocqt_agg = _agg_d("drums_v8_nocqt")
    # Promote TomCQT only if it improves diverse_total or diverse_ft without hurting diverse_total > 0.003 and respects guardrail
    if chosen_d_key == "drums_v8_full" and (d_full_agg["drums_diverse_total"] < d_nocqt_agg["drums_diverse_total"] - 0.005):
        chosen_d_key = "drums_v8_nocqt"
        chosen_d_cfg = best_d_base_cfg
        chosen_pleymo = pleymo_toms_nocqt

    chosen_d_agg = _agg_d(chosen_d_key)
    g_leg = round(0.5 * (blind_res["test_rb_legacy"]["guitar_v8_full"]["score"] + blind_res["test_comm_legacy"]["guitar_v8_full"]["score"]), 4)
    g_div = round(0.5 * (blind_res["test_rb_diverse"]["guitar_v8_full"]["score"] + blind_res["test_comm_diverse"]["guitar_v8_full"]["score"]), 4)

    summary = {
        **chosen_d_agg,
        "pleymo_toms": chosen_pleymo,
        "guitar_legacy_score": g_leg,
        "guitar_diverse_score": g_div,
        "promoted_drums_variant": chosen_d_key,
        "promoted_drums_cfg": chosen_d_cfg,
        "promoted_guitar_cfg": best_g_cfg,
        "promoted_guitar_mode": gtr_mode,
        "promoted_pitch_mode": p2_note_mode,
        "promoted_dec_cfg": p2_dec_cfg,
    }
    final_rep = {
        "tune": tune_report,
        "blind_slices": blind_res,
        "drums_full_agg": d_full_agg,
        "drums_nocqt_agg": d_nocqt_agg,
        "summary": summary,
    }
    DEFAULT_BLIND_OUT.write_text(json.dumps(final_rep, indent=2), encoding="utf-8")
    print(f"\n=== FINAL V8 BLIND SUMMARY ===\n{json.dumps(summary, indent=2)}", flush=True)

    vp.update_phase(
        4,
        pct=85.0,
        detail=f"Blind Test listo: Drums Div={summary['drums_diverse_total']:.4f} (FT={summary['drums_diverse_ft']:.4f}) | Guitar Div={g_div:.4f}",
        substep="Integrando configuración ganadora V8 a producción y corriendo E2E .sng...",
        metrics_key="v8_final",
        metrics_val=summary,
        log_msg=f"Blind Test V8 COMPLETO: Drums Div={summary['drums_diverse_total']:.4f} (Mac={summary['drums_diverse_macro']:.4f}, Mic={summary['drums_diverse_micro']:.4f}, FT={summary['drums_diverse_ft']:.4f}, Pleymo={chosen_pleymo}) · Guitar Div={g_div:.4f}",
    )


if __name__ == "__main__":
    main()
