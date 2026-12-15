"""Phase 5a (V9): Infer V9 ONNX models on 28-song benchmark, calibrate strictly on Dev, verify 4-slice Blind + Pleymo."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np

from bass_transcriber import transcribe_bass_expert
from bass_v1_model import BASS_NUM_OUTPUTS
from chart_builder import (
    V7_DRUM_CLASS_WEIGHTS,
    V7_DRUM_DECODER_CFG,
    V7_DRUM_THRESHOLDS,
    blend_drums_v7_quad,
    blend_guitar_v7_split_heads,
    hits_to_class_times,
    make_sec_converter,
    make_tick_converter,
    predict_multichannel_onnx,
    probs_to_hits,
)
from config import CHECKPOINTS_DIR, FPS, ML_ROOT, NUM_CLASSES, SAMPLE_RATE
from device_utils import get_ort_providers
from eval_v4_benchmark import _score_g
from eval_v5_benchmark import _with_sustain_flag
from eval_v7_tune import DS_TAGS, evaluate_drum_hits
from eval_v8_phase1 import BLIND_SLICES, DEFAULT_V8_BENCH_DIR, V7_GUITAR_DEC_CFG
from guitar_config import GUITAR_SAMPLE_RATE
from guitar_decoder import _SHARP_CQT_CACHE, _score_matched_guitar_pairs, decode_guitar_ensemble_probs, decode_guitar_v2_probs
from guitar_v2_features import compute_guitar_v2_features
from pitch_transcriber import extract_basic_pitch_pianoroll_128
from tom_cqt_model import refine_probs_with_tom_cqt
from v8_limits import apply_resource_limits, make_safe_ort_session
import v9_progress as vp
from yourmt3_transcriber import fuse_ymt3_and_bp_notes

DEFAULT_BLIND_OUT = CHECKPOINTS_DIR / "v9_benchmark_report.json"


def _score_bass(m: dict) -> float:
    return round(
        0.38 * m["onset_f1"] + 0.24 * m["dir_acc"] + 0.20 * m["fret_jaccard"] + 0.18 * m["sustain_f1"],
        4,
    )


def infer_v9_on_benchmark(cache_dir: Path) -> None:
    """Compute and cache drums_pro_v9, guitar_v9, and bass_v1 ONNX predictions on all 28 benchmark songs."""
    prov = get_ort_providers()
    d9_p = CHECKPOINTS_DIR / "drums_pro_v9.onnx"
    g9_p = CHECKPOINTS_DIR / "guitar_v9.onnx"
    b1_p = CHECKPOINTS_DIR / "bass_v1.onnx"
    d9_sess = make_safe_ort_session(d9_p, prov) if d9_p.is_file() else None
    g9_sess = make_safe_ort_session(g9_p, prov) if g9_p.is_file() else None
    b1_sess = make_safe_ort_session(b1_p, prov) if b1_p.is_file() else None

    index = json.loads((cache_dir / "index.json").read_text(encoding="utf-8"))
    sids = []
    seen = set()
    for sk in ("dev_rb", "dev_comm", "test_rb_legacy", "test_rb_diverse", "test_comm_legacy", "test_comm_diverse"):
        for sid in index.get(sk, []):
            if sid not in seen:
                seen.add(sid)
                sids.append(sid)

    for i, sid in enumerate(sids, 1):
        out_p = cache_dir / f"{sid}_v9_preds.npz"
        if out_p.is_file():
            continue
        with np.load(cache_dir / f"{sid}.npz") as z:
            f7 = z["drums_f7"].astype(np.float32)
            lead_m = z["lead_mel"].astype(np.float32)

        payload = {}
        if d9_sess is not None:
            payload["p_d9"] = predict_multichannel_onnx(f7, d9_sess, NUM_CLASSES).astype(np.float16)

        if g9_sess is not None:
            feat3 = compute_guitar_v2_features(lead_m, sr=GUITAR_SAMPLE_RATE)
            t_len = feat3.shape[1]
            ymt3_r = None
            roll_p = cache_dir / f"{sid}_ymt3_roll_mel.npz"
            if roll_p.is_file():
                with np.load(roll_p) as zr:
                    ymt3_r = zr["ymt3_roll"].astype(np.float32)
                    if ymt3_r.shape[1] < t_len:
                        ymt3_r = np.pad(ymt3_r, ((0, 0), (0, t_len - ymt3_r.shape[1]), (0, 0)))
                    else:
                        ymt3_r = ymt3_r[:, :t_len, :]
            bp_r = extract_basic_pitch_pianoroll_128(lead_m, target_frames=t_len, sr=GUITAR_SAMPLE_RATE)
            roll = np.clip(0.65 * ymt3_r + 0.35 * bp_r, 0.0, 1.0).astype(np.float32) if ymt3_r is not None else bp_r
            f5 = np.concatenate([feat3, roll[:2, :t_len, :]], axis=0).astype(np.float32)
            payload["p_g9"] = predict_multichannel_onnx(f5, g9_sess, 29).astype(np.float16)

        bass_p = cache_dir / f"{sid}_bass.npz"
        if b1_sess is not None and bass_p.is_file():
            with np.load(bass_p) as zb:
                f3_b = zb["feat"].astype(np.float32)
            payload["p_b1"] = predict_multichannel_onnx(f3_b, b1_sess, BASS_NUM_OUTPUTS).astype(np.float16)

        np.savez_compressed(out_p, **payload)
        vp.update_phase(5, pct=5.0 + 25.0 * (i / len(sids)), detail=f"Inferencia V9 en benchmark ({i}/{len(sids)})", item_cur=i, item_total=len(sids), write_md=(i % 10 == 0))


def load_v9_slice(cache_dir: Path, sids: list[str]) -> list[dict]:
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
                "lead_mono": z["lead_mel"].astype(np.float32),
                "p_g1": z["p_g1_mel"].astype(np.float32),
                "p_g2": z["p_g2_mel"].astype(np.float32),
                "p_g3": z["p_g3_mel"].astype(np.float32),
                "p_g4": z["p_g4_mel"][:, :27].astype(np.float32),
                "p_g6": z["p_g6_mel"][:, :27].astype(np.float32),
                "p_g7": z["p_g7_mel"][:, :27].astype(np.float32),
                "v5_on": z["v5_on_mel"].astype(np.float32),
                "bp_notes": meta.get("bp_notes_mel", []),
                "ymt3_notes": meta.get("ymt3_notes_mel", []),
            }
        v8_p = cache_dir / f"{sid}_v8_preds.npz"
        if v8_p.is_file():
            with np.load(v8_p) as z8:
                if "p_d8" in z8.files:
                    it["p_d8"] = z8["p_d8"].astype(np.float32)
        v9_p = cache_dir / f"{sid}_v9_preds.npz"
        if v9_p.is_file():
            with np.load(v9_p) as z9:
                if "p_d9" in z9.files:
                    it["p_d9"] = z9["p_d9"].astype(np.float32)
                if "p_g9" in z9.files:
                    it["p_g9"] = z9["p_g9"][:, :27].astype(np.float32)
                if "p_b1" in z9.files:
                    it["p_b1"] = z9["p_b1"].astype(np.float32)
        bass_p = cache_dir / f"{sid}_bass.npz"
        if bass_p.is_file():
            with np.load(bass_p) as zb:
                it["bass_stereo"] = zb["bass_stereo"].astype(np.float32)
        items.append(it)
    return items


def decode_drums_v9(it: dict, cfg: dict, tom_sess) -> list[dict]:
    probs = blend_drums_v7_quad(it["p_d1_ds"], it["p_d4"], it["p_d5"], p7=it["p_d7"], class_weights=V7_DRUM_CLASS_WEIGHTS)
    w_d8 = float(cfg.get("w_d8", 0.0))
    w_d9 = cfg.get("w_d9", [0.0] * 8)
    if isinstance(w_d9, (int, float)):
        w_d9 = [float(w_d9)] * 8
    lens = [len(probs)]
    if w_d8 > 0 and "p_d8" in it:
        lens.append(len(it["p_d8"]))
    if any(w > 0 for w in w_d9) and "p_d9" in it:
        lens.append(len(it["p_d9"]))
    n = min(lens)
    probs = probs[:n].copy()
    if w_d8 > 0 and "p_d8" in it:
        probs = (1.0 - w_d8) * probs + w_d8 * it["p_d8"][:n]
    if any(w > 0 for w in w_d9) and "p_d9" in it:
        p9 = it["p_d9"][:n]
        for ci in range(NUM_CLASSES):
            w = float(w_d9[ci])
            if w > 0.0:
                probs[:, ci] = (1.0 - w) * probs[:, ci] + w * p9[:, ci]

    if cfg.get("use_tom_cqt") and tom_sess is not None:
        probs = refine_probs_with_tom_cqt(
            probs,
            it["tom_cqt"],
            it["ds_envs"],
            tom_sess,
            fps=FPS,
            alpha_cqt=float(cfg.get("alpha_cqt", 0.30)),
            suppress_w=float(cfg.get("suppress_w", 0.50)),
            ft_rescue_boost=float(cfg.get("ft_rescue_boost", 0.0)),
        )
    return probs_to_hits(
        probs,
        cfg.get("thresholds", list(V7_DRUM_THRESHOLDS)),
        sensitivity=2,
        fps=FPS,
        drumsep_envs=it["ds_envs"],
        **V7_DRUM_DECODER_CFG,
    )


def eval_drums_v9(items: list[dict], cfg: dict, tom_sess) -> dict:
    hits_all = [decode_drums_v9(it, cfg, tom_sess) for it in items]
    refs_all = [[np.asarray(arr, dtype=np.float64) for arr in it["meta"]["drum_refs"]] for it in items]
    return evaluate_drum_hits(hits_all, refs_all)


def eval_guitar_v9(items: list[dict], cfg: dict) -> dict:
    preds, refs = [], []
    w_on = float(cfg.get("w_on", 0.0))
    w_su = float(cfg.get("w_su", 0.0))
    w_ch = float(cfg.get("w_ch", 0.0))
    w_st = float(cfg.get("w_st", 0.0))
    w_d7 = float(cfg.get("w_d7", 0.0))
    dec_cfg = dict(V7_GUITAR_DEC_CFG)
    dec_cfg.update(cfg.get("dec_overrides", {}))

    for it in items:
        meta = it["meta"]
        p_g1 = it["p_g1"]
        n23 = min(len(it["p_g2"]), len(it["p_g3"]))
        p23 = (0.40 * it["p_g2"][:n23] + 0.60 * it["p_g3"][:n23]).astype(np.float32)
        lens = [len(p23), len(it["p_g4"]), len(it["p_g6"]), len(it["p_g7"]), len(it["v5_on"]), len(p_g1)]
        if "p_g9" in it:
            lens.append(len(it["p_g9"]))
        n_all = min(lens)
        p2_s = blend_guitar_v7_split_heads(
            p23[:n_all], it["p_g4"][:n_all], it["p_g6"][:n_all], p7=it["p_g7"][:n_all]
        )
        p1_s = p_g1[:n_all].copy()
        if "p_g9" in it and any(w > 0 for w in (w_on, w_su, w_ch, w_st, w_d7)):
            p9 = it["p_g9"][:n_all]
            if w_on > 0: p2_s[:, 0] = (1.0 - w_on) * p2_s[:, 0] + w_on * p9[:, 0]
            if w_su > 0: p2_s[:, 1] = (1.0 - w_su) * p2_s[:, 1] + w_su * p9[:, 1]
            if w_ch > 0: p2_s[:, 2:5] = (1.0 - w_ch) * p2_s[:, 2:5] + w_ch * p9[:, 2:5]
            if w_st > 0: p2_s[:, 5:20] = (1.0 - w_st) * p2_s[:, 5:20] + w_st * p9[:, 5:20]
            if w_d7 > 0: p2_s[:, 20:27] = (1.0 - w_d7) * p2_s[:, 20:27] + w_d7 * p9[:, 20:27]
        p1_s[:, 0] = 0.85 * p1_s[:, 0] + 0.15 * it["v5_on"][:n_all]
        p2_s[:, 0] = 0.85 * p2_s[:, 0] + 0.15 * it["v5_on"][:n_all]

        notes_use = fuse_ymt3_and_bp_notes(it["ymt3_notes"], it["bp_notes"], 1.0, 0.35)
        beats = meta["beats"]
        preds.append(
            decode_guitar_ensemble_probs(
                p1_s, p2_s,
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


def eval_bass_slice(items: list[dict], mode: str = "v1", onset_th: float = 0.38) -> dict | None:
    preds, refs = [], []
    for it in items:
        meta = it["meta"]
        b_refs = meta.get("bass_refs") or []
        if len(b_refs) < 15 or "bass_stereo" not in it:
            continue
        beats = meta["beats"]
        to_tick = make_tick_converter(beats, res=192)
        to_sec = make_sec_converter(beats, res=192)
        if mode == "dsp":
            notes = transcribe_bass_expert(
                bass_stereo=it["bass_stereo"],
                beats=beats,
                to_tick=to_tick,
                to_sec=to_sec,
                duration=meta["duration"],
                downbeat_tick=meta["downbeat_p"] * 192,
                drum_probs=it["p_d7"],
                repeating_sections=meta.get("repeating_secs") or [],
                sensitivity=2,
                res=192,
                sr=SAMPLE_RATE,
            )
        else:
            if "p_b1" not in it:
                continue
            bass_m = it["bass_stereo"].mean(axis=0).astype(np.float32)
            notes = decode_guitar_v2_probs(
                it["p_b1"],
                to_tick=to_tick,
                to_sec=to_sec,
                guitar_mono=bass_m,
                beats=beats,
                downbeat_tick=meta["downbeat_p"] * 192,
                duration=meta["duration"],
                sensitivity=2,
                res=192,
                onset_th=onset_th,
            )
        preds.append(notes)
        refs.append(b_refs)
    if not preds:
        return None
    res = _score_matched_guitar_pairs(_with_sustain_flag(preds), refs)
    res["score"] = _score_bass(res)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5a (V9): Dev calibration + 4-slice Blind evaluation")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_V8_BENCH_DIR)
    args = parser.parse_args()
    apply_resource_limits(cpu_threads=4, vram_fraction=0.72, nice_delta=15)

    vp.update_phase(
        5, status="running", pct=5.0,
        detail="Fase 5a: inferencia V9 (Drums + Guitar + Bass) en benchmark de 28 temas",
        substep="Ejecutando modelos ONNX V9 sobre los 28 temas...",
        log_msg="Iniciando Fase 5 V9: calibración en Dev y verificación Blind 4-slices (Drums V9 + Guitar V9 + Bass v1)",
    )
    infer_v9_on_benchmark(args.cache_dir)

    index = json.loads((args.cache_dir / "index.json").read_text(encoding="utf-8"))
    prov = get_ort_providers()
    tom_v9_p = CHECKPOINTS_DIR / "tom_cqt_v9.onnx"
    tom_v8_p = CHECKPOINTS_DIR / "tom_cqt_v8.onnx"
    tom_v9_sess = make_safe_ort_session(tom_v9_p, prov) if tom_v9_p.is_file() else None
    tom_v8_sess = make_safe_ort_session(tom_v8_p, prov) if tom_v8_p.is_file() else None

    dev_rb = load_v9_slice(args.cache_dir, index["dev_rb"])
    dev_cm = load_v9_slice(args.cache_dir, index["dev_comm"])

    # === 1. DEV TUNING: DRUMS V9 + TomCQTNetV9 ===
    vp.update_phase(5, pct=35.0, detail="Calibrando Drums V9 + TomCQTNetV9 en Dev", substep="Evaluando pesos Drums V9 y TomCQTNetV9 en Dev...")
    drum_base_cands = [
        ("v8_prod_ref", {"w_d8": 0.15, "w_d9": 0.0, "use_tom_cqt": False}),
        ("d9_w20", {"w_d8": 0.0, "w_d9": 0.20, "use_tom_cqt": False}),
        ("d9_w35", {"w_d8": 0.0, "w_d9": 0.35, "use_tom_cqt": False}),
        ("d9_w50", {"w_d8": 0.0, "w_d9": 0.50, "use_tom_cqt": False}),
        ("d9_w65", {"w_d8": 0.0, "w_d9": 0.65, "use_tom_cqt": False}),
        ("d8_10_d9_30", {"w_d8": 0.10, "w_d9": 0.30, "use_tom_cqt": False}),
    ]
    best_db_name, best_db_cfg, best_db_sc = None, None, -1.0
    drum_dev_log = {}
    for name, cfg in drum_base_cands:
        r1 = eval_drums_v9(dev_rb, cfg, None)
        r2 = eval_drums_v9(dev_cm, cfg, None)
        tot = round(0.5 * (r1["total"] + r2["total"]), 4)
        tom_p = round(sum(0.5 * (r1["per_class"][k]["precision"] + r2["per_class"][k]["precision"]) for k in ("tom1", "tom2", "floor_tom")) / 3.0, 4)
        sc = round(tot + 0.04 * tom_p, 4)
        drum_dev_log[name] = {"tot": tot, "tom_p": tom_p, "sc": sc, "cfg": cfg}
        print(f"  [DEV Drums V9 Base {name:14s}] tot={tot:.4f} tomP={tom_p:.4f} sc={sc:.4f}", flush=True)
        if sc > best_db_sc:
            best_db_sc, best_db_name, best_db_cfg = sc, name, cfg

    cqt_cands = []
    for tag, tsess in [("cqt9", tom_v9_sess), ("cqt8", tom_v8_sess)]:
        if tsess is None:
            continue
        for alpha in (0.25, 0.35, 0.45):
            for sup in (0.45, 0.60):
                c = dict(best_db_cfg)
                c.update({"use_tom_cqt": True, "cqt_tag": tag, "alpha_cqt": alpha, "suppress_w": sup, "ft_rescue_boost": 0.0})
                cqt_cands.append((f"{best_db_name}_{tag}_a{alpha}_s{sup}", c, tsess))

    best_d_name, best_d_cfg, best_d_sess, best_d_sc = f"{best_db_name}_nocqt", dict(best_db_cfg), None, best_db_sc
    for name, cfg, tsess in cqt_cands:
        r1 = eval_drums_v9(dev_rb, cfg, tsess)
        r2 = eval_drums_v9(dev_cm, cfg, tsess)
        tot = round(0.5 * (r1["total"] + r2["total"]), 4)
        tom_p = round(sum(0.5 * (r1["per_class"][k]["precision"] + r2["per_class"][k]["precision"]) for k in ("tom1", "tom2", "floor_tom")) / 3.0, 4)
        sc = round(tot + 0.04 * tom_p, 4)
        if sc > best_d_sc:
            best_d_sc, best_d_name, best_d_cfg, best_d_sess = sc, name, cfg, tsess
            print(f"  * [DEV Drums V9 BEST {name}] tot={tot:.4f} tomP={tom_p:.4f} sc={sc:.4f}", flush=True)

    # === 2. DEV TUNING: GUITAR V9 (full + per-head split blend) ===
    vp.update_phase(5, pct=50.0, detail="Calibrando Guitar V9 en Dev", substep="Evaluando pesos Guitar V9 (acordes + completo) en Dev...")
    guitar_cands = [
        ("v8_prod_ref", {"w_on": 0.0, "w_su": 0.0, "w_ch": 0.0, "w_st": 0.0, "w_d7": 0.0}),
        ("g9_ch50", {"w_on": 0.0, "w_su": 0.0, "w_ch": 0.50, "w_st": 0.0, "w_d7": 0.0}),
        ("g9_ch80_su40", {"w_on": 0.0, "w_su": 0.40, "w_ch": 0.80, "w_st": 0.0, "w_d7": 0.0}),
        ("g9_ch100_su50", {"w_on": 0.0, "w_su": 0.50, "w_ch": 1.00, "w_st": 0.0, "w_d7": 0.0}),
        ("g9_all_25", {"w_on": 0.25, "w_su": 0.35, "w_ch": 0.55, "w_st": 0.25, "w_d7": 0.25}),
        ("g9_all_40", {"w_on": 0.35, "w_su": 0.45, "w_ch": 0.70, "w_st": 0.35, "w_d7": 0.35}),
        ("g9_all_55", {"w_on": 0.50, "w_su": 0.55, "w_ch": 0.85, "w_st": 0.50, "w_d7": 0.50}),
        ("g9_heavy_ch", {"w_on": 0.35, "w_su": 0.50, "w_ch": 1.00, "w_st": 0.30, "w_d7": 0.35}),
        ("g9_only", {"w_on": 0.80, "w_su": 1.00, "w_ch": 1.00, "w_st": 1.00, "w_d7": 1.00}),
    ]
    best_g_name, best_g_cfg, best_g_sc = None, None, -1.0
    guitar_dev_log = {}
    for name, cfg in guitar_cands:
        r1 = eval_guitar_v9(dev_rb, cfg)
        r2 = eval_guitar_v9(dev_cm, cfg)
        sc = round(0.5 * (r1["score"] + r2["score"]), 4)
        ch = round(0.5 * (r1["chord_f1"] + r2["chord_f1"]), 4)
        guitar_dev_log[name] = {"dev_mean": sc, "dev_ch": ch, "dev_rb": r1["score"], "dev_comm": r2["score"], "cfg": cfg}
        print(f"  [DEV Guitar V9 {name:14s}] mean={sc:.4f} Ch={ch:.4f} (rb={r1['score']:.4f}, cm={r2['score']:.4f})", flush=True)
        if sc > best_g_sc:
            best_g_sc, best_g_name, best_g_cfg = sc, name, cfg

    # === 3. DEV TUNING: BASS V1 vs DSP ===
    vp.update_phase(5, pct=62.0, detail="Calibrando Bass v1 vs DSP en Dev", substep="Evaluando umbral óptimo de Bass v1 en Dev...")
    bass_dsp_dev = eval_bass_slice(dev_rb + dev_cm, mode="dsp")
    best_b_th, best_b_sc = 0.38, -1.0
    bass_dev_log = {"dsp": bass_dsp_dev}
    for th in (0.30, 0.35, 0.40, 0.45, 0.50):
        rb_m = eval_bass_slice(dev_rb + dev_cm, mode="v1", onset_th=th)
        if rb_m is not None:
            bass_dev_log[f"v1_th{th}"] = rb_m
            print(f"  [DEV Bass v1 th={th:.2f}] score={rb_m['score']:.4f} On={rb_m['onset_f1']:.4f} Dir={rb_m['dir_acc']:.4f} Jacc={rb_m['fret_jaccard']:.4f}", flush=True)
            if rb_m["score"] > best_b_sc:
                best_b_sc, best_b_th = rb_m["score"], th
    if bass_dsp_dev:
        print(f"  [DEV Bass DSP       ] score={bass_dsp_dev['score']:.4f} On={bass_dsp_dev['onset_f1']:.4f} Dir={bass_dsp_dev['dir_acc']:.4f} Jacc={bass_dsp_dev['fret_jaccard']:.4f}", flush=True)

    _SHARP_CQT_CACHE.clear()
    gc.collect()

    # === 4. FROZEN 4-SLICE BLIND VERIFICATION ===
    vp.update_phase(5, pct=72.0, detail="Evaluación Ciega Final V9 (4 slices congelados)", substep="Corriendo test ciego V9 en Drums, Guitar y Bass...")
    blind_res = {}
    pleymo_toms = None
    for sk in BLIND_SLICES:
        items = load_v9_slice(args.cache_dir, index[sk])
        dr = eval_drums_v9(items, best_d_cfg, best_d_sess)
        gr = eval_guitar_v9(items, best_g_cfg)
        b_v1 = eval_bass_slice(items, mode="v1", onset_th=best_b_th)
        b_dsp = eval_bass_slice(items, mode="dsp")
        blind_res[sk] = {"drums_v9": dr, "guitar_v9": gr, "bass_v1": b_v1, "bass_dsp": b_dsp}
        b_str = f"Bass(v1={b_v1['score']:.4f} vs DSP={b_dsp['score']:.4f})" if (b_v1 and b_dsp) else "Bass=n/a"
        print(
            f"\n[BLIND V9 {sk}] Drums={dr['total']:.4f} (Mac={dr['macro_f1']:.4f}, Mic={dr['micro_f1']:.4f}, "
            f"t1={dr['per_class']['tom1']['f1']:.3f}, t2={dr['per_class']['tom2']['f1']:.3f}, FT={dr['per_class']['floor_tom']['f1']:.3f}) | "
            f"Guitar={gr['score']:.4f} (On={gr['onset_f1']:.4f}, Ch={gr['chord_f1']:.4f}, Dir={gr['dir_acc']:.4f}, Jacc={gr['fret_jaccard']:.4f}) | {b_str}",
            flush=True,
        )
        if sk == "test_rb_legacy":
            for it in items:
                if "pleymo" in it["meta"]["id"].lower():
                    hs = decode_drums_v9(it, best_d_cfg, best_d_sess)
                    pleymo_toms = int(sum(len(hits_to_class_times(hs)[c]) for c in (3, 5, 7)))
        _SHARP_CQT_CACHE.clear()
        gc.collect()

    d_leg = round(0.5 * (blind_res["test_rb_legacy"]["drums_v9"]["total"] + blind_res["test_comm_legacy"]["drums_v9"]["total"]), 4)
    d_div = round(0.5 * (blind_res["test_rb_diverse"]["drums_v9"]["total"] + blind_res["test_comm_diverse"]["drums_v9"]["total"]), 4)
    d_mac = round(0.5 * (blind_res["test_rb_diverse"]["drums_v9"]["macro_f1"] + blind_res["test_comm_diverse"]["drums_v9"]["macro_f1"]), 4)
    d_mic = round(0.5 * (blind_res["test_rb_diverse"]["drums_v9"]["micro_f1"] + blind_res["test_comm_diverse"]["drums_v9"]["micro_f1"]), 4)
    g_leg = round(0.5 * (blind_res["test_rb_legacy"]["guitar_v9"]["score"] + blind_res["test_comm_legacy"]["guitar_v9"]["score"]), 4)
    g_div = round(0.5 * (blind_res["test_rb_diverse"]["guitar_v9"]["score"] + blind_res["test_comm_diverse"]["guitar_v9"]["score"]), 4)
    b_v1_scores = [blind_res[s]["bass_v1"]["score"] for s in BLIND_SLICES if blind_res[s]["bass_v1"]]
    b_dsp_scores = [blind_res[s]["bass_dsp"]["score"] for s in BLIND_SLICES if blind_res[s]["bass_dsp"]]
    b_v1_mean = round(sum(b_v1_scores) / len(b_v1_scores), 4) if b_v1_scores else None
    b_dsp_mean = round(sum(b_dsp_scores) / len(b_dsp_scores), 4) if b_dsp_scores else None

    summary = {
        "drums_legacy_total": d_leg,
        "drums_diverse_total": d_div,
        "drums_diverse_macro": d_mac,
        "drums_diverse_micro": d_mic,
        "pleymo_toms": pleymo_toms,
        "guitar_legacy_score": g_leg,
        "guitar_diverse_score": g_div,
        "bass_v1_score": b_v1_mean,
        "bass_dsp_score": b_dsp_mean,
        "best_drums_name": best_d_name,
        "best_drums_cfg": best_d_cfg,
        "best_guitar_name": best_g_name,
        "best_guitar_cfg": best_g_cfg,
        "best_bass_onset_th": best_b_th,
        "promote_drums_v9": bool(d_div >= 0.7774 and (pleymo_toms is None or pleymo_toms <= 80)),
        "promote_guitar_v9": bool(g_div > 0.7018),
        "promote_bass_v1": bool(b_v1_mean is not None and (b_dsp_mean is None or b_v1_mean > b_dsp_mean)),
    }
    out = {
        "dev": {"drums": drum_dev_log, "guitar": guitar_dev_log, "bass": bass_dev_log},
        "blind_slices": blind_res,
        "summary": summary,
    }
    DEFAULT_BLIND_OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== FINAL V9 BLIND SUMMARY ===\n{json.dumps(summary, indent=2)}", flush=True)

    vp.update_phase(
        5,
        pct=88.0,
        detail=f"Blind V9 listo · Drums Div={d_div*100:.2f}% | Guitar Div={g_div*100:.2f}% | Bass={b_v1_mean*100:.2f}%" if b_v1_mean else f"Blind V9 listo · Drums Div={d_div*100:.2f}% | Guitar Div={g_div*100:.2f}%",
        substep="Test ciego V9 completado · listo para cablear producción y E2E .sng",
        metrics_key="v9_final",
        metrics_val=summary,
        log_msg=f"Blind V9 COMPLETO: Drums Div={d_div*100:.2f}% (Micro={d_mic*100:.2f}%, Pleymo={pleymo_toms}) | Guitar Div={g_div*100:.2f}% (Leg={g_leg*100:.2f}%) | Bass v1={b_v1_mean*100:.2f}% vs DSP={b_dsp_mean*100:.2f}%" if (b_v1_mean and b_dsp_mean) else f"Blind V9 COMPLETO: Drums Div={d_div*100:.2f}% | Guitar Div={g_div*100:.2f}%",
        write_md=True,
    )


if __name__ == "__main__":
    main()
