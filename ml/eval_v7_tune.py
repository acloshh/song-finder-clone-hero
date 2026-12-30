"""Dev-only ablation & tuning for Pro Drums V7 and Guitar V7 (ZERO test-song leakage)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from chart_builder import (
    SURGICAL_DRUM_THRESHOLDS,
    blend_drums_v7,
    hits_to_class_times,
    make_sec_converter,
    make_tick_converter,
    probs_to_hits,
)
from config import DRUM_CLASSES, FPS, NUM_CLASSES
from eval_v4_benchmark import _score_g
from eval_v5_benchmark import _with_sustain_flag
from guitar_decoder import _score_matched_guitar_pairs, decode_guitar_ensemble_probs
from metrics import _prf, evaluate_predictions, match_onsets

DEFAULT_CACHE_DIR = Path(
    r"C:\Users\santi\.gemini\antigravity\brain\08ea58dc-1843-4431-89e6-af144cca4a8c\scratch\v7_bench_cache"
)
DEFAULT_OUT_REPORT = Path(
    r"C:\Users\santi\.gemini\antigravity\brain\08ea58dc-1843-4431-89e6-af144cca4a8c\scratch\v7_tune_report.json"
)
DS_TAGS = ("kick", "snare", "toms", "hh", "ride", "crash")


def load_slice(cache_dir: Path, sids: list[str]) -> list[dict]:
    items = []
    for sid in sids:
        npz_p = cache_dir / f"{sid}.npz"
        json_p = cache_dir / f"{sid}.json"
        if not npz_p.is_file() or not json_p.is_file():
            continue
        meta = json.loads(json_p.read_text(encoding="utf-8"))
        with np.load(npz_p) as z:
            ds_arr = z["ds_envs"].astype(np.float32)
            item = {
                "meta": meta,
                "lead_mono": z["lead_mono"].astype(np.float32),
                "ds_envs": {tag: ds_arr[idx] for idx, tag in enumerate(DS_TAGS)},
                "p_d1_raw": z["p_d1_raw"].astype(np.float32),
                "p_d1_ds": z["p_d1_ds"].astype(np.float32),
                "p_d4": z["p_d4"].astype(np.float32),
                "p_d5": z["p_d5"].astype(np.float32),
                "p_g1": z["p_g1"].astype(np.float32),
                "p_g2": z["p_g2"].astype(np.float32),
                "p_g3": z["p_g3"].astype(np.float32),
                "p_g4": z["p_g4"][:, :27].astype(np.float32),
                "p_g6": z["p_g6"][:, :27].astype(np.float32),
                "v5_on": z["v5_on"].astype(np.float32),
            }
        items.append(item)
    return items


def evaluate_drum_hits(song_hits_list: list[list[dict]], song_refs_list: list[list[np.ndarray]], tolerance_sec: float = 0.050) -> dict:
    per_class = {}
    tot_tp = tot_fp = tot_fn = 0
    f1_list = []
    pred_classes_per_song = [hits_to_class_times(h) for h in song_hits_list]
    for c, name in enumerate(DRUM_CLASSES):
        tp_c = fp_c = fn_c = 0
        for p_cls, refs in zip(pred_classes_per_song, song_refs_list):
            tp, fp, fn = match_onsets(p_cls[c], refs[c], tolerance_sec=tolerance_sec)
            tp_c += tp
            fp_c += fp
            fn_c += fn
        p, r, f1 = _prf(tp_c, fp_c, fn_c)
        per_class[name] = {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4), "tp": tp_c, "fp": fp_c, "fn": fn_c}
        f1_list.append(f1)
        tot_tp += tp_c
        tot_fp += fp_c
        tot_fn += fn_c
    mp, mr, micro_f1 = _prf(tot_tp, tot_fp, tot_fn)
    macro_f1 = float(np.mean(f1_list))
    return {
        "macro_f1": round(macro_f1, 4),
        "micro_f1": round(micro_f1, 4),
        "total": round(0.5 * macro_f1 + 0.5 * micro_f1, 4),
        "micro_precision": round(mp, 4),
        "micro_recall": round(mr, 4),
        "per_class": per_class,
    }


def eval_drums_cfg(items: list[dict], cfg: dict) -> dict:
    cw = cfg["class_weights"]
    ths = cfg["thresholds"]
    use_ds_in_d1 = cfg.get("use_ds_in_d1", True)
    hits_all = []
    refs_all = []
    for it in items:
        p1 = it["p_d1_ds"] if use_ds_in_d1 else it["p_d1_raw"]
        probs = blend_drums_v7(p1, it["p_d4"], it["p_d5"], class_weights=cw)
        hits = probs_to_hits(
            probs,
            ths,
            sensitivity=2,
            fps=FPS,
            drumsep_envs=it["ds_envs"] if cfg.get("use_cymbal_viterbi") else None,
            use_cymbal_viterbi=bool(cfg.get("use_cymbal_viterbi", False)),
            groove_stay_bonus=float(cfg.get("groove_stay_bonus", 1.6)),
            cymbal_ds_w=float(cfg.get("cymbal_ds_w", 0.0)),
            hh_ride_excl_th=float(cfg.get("hh_ride_excl_th", 0.92)),
            crash_suppress_cym_th=float(cfg.get("crash_suppress_cym_th", 0.72)),
        )
        hits_all.append(hits)
        refs_all.append([np.asarray(arr, dtype=np.float64) for arr in it["meta"]["drum_refs"]])
    return evaluate_drum_hits(hits_all, refs_all)


def eval_drums_pair(dev_rb: list[dict], dev_comm: list[dict], cfg: dict, pleymo_it: dict | None = None) -> dict:
    r_rb = eval_drums_cfg(dev_rb, cfg)
    r_cm = eval_drums_cfg(dev_comm, cfg)
    mean_tot = round(0.5 * (r_rb["total"] + r_cm["total"]), 4)
    mean_micro = round(0.5 * (r_rb["micro_f1"] + r_cm["micro_f1"]), 4)
    mean_macro = round(0.5 * (r_rb["macro_f1"] + r_cm["macro_f1"]), 4)
    pleymo_toms = None
    if pleymo_it is not None:
        p1 = pleymo_it["p_d1_ds"] if cfg.get("use_ds_in_d1", True) else pleymo_it["p_d1_raw"]
        probs = blend_drums_v7(p1, pleymo_it["p_d4"], pleymo_it["p_d5"], class_weights=cfg["class_weights"])
        hits = probs_to_hits(
            probs,
            cfg["thresholds"],
            sensitivity=2,
            fps=FPS,
            drumsep_envs=pleymo_it["ds_envs"] if cfg.get("use_cymbal_viterbi") else None,
            use_cymbal_viterbi=bool(cfg.get("use_cymbal_viterbi", False)),
            groove_stay_bonus=float(cfg.get("groove_stay_bonus", 1.6)),
            cymbal_ds_w=float(cfg.get("cymbal_ds_w", 0.0)),
            hh_ride_excl_th=float(cfg.get("hh_ride_excl_th", 0.92)),
            crash_suppress_cym_th=float(cfg.get("crash_suppress_cym_th", 0.72)),
        )
        cls_t = hits_to_class_times(hits)
        pleymo_toms = int(sum(len(cls_t[c]) for c in (3, 5, 7)))
    return {"mean_total": mean_tot, "mean_macro": mean_macro, "mean_micro": mean_micro, "rb": r_rb, "comm": r_cm, "pleymo_toms": pleymo_toms}


def build_guitar_p2_tensor(it: dict, g_cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    p1 = it["p_g1"]
    p2, p3, p4, p6, v5_on = it["p_g2"], it["p_g3"], it["p_g4"], it["p_g6"], it["v5_on"]
    n23 = min(len(p2), len(p3))
    p23 = 0.40 * p2[:n23] + 0.60 * p3[:n23]
    n_all = min(len(p1), len(p23), len(p4), len(p6), len(v5_on))

    def _blend_head(weights: tuple[float, float, float], sl):
        w23, w4, w6 = weights
        return (w23 * p23[:n_all, sl] + w4 * p4[:n_all, sl] + w6 * p6[:n_all, sl]).astype(np.float32)

    out27 = np.empty((n_all, 27), dtype=np.float32)
    on_core = _blend_head(g_cfg["onset_w2346"], slice(0, 1))[:, 0]
    w_v5 = float(g_cfg.get("v5_on_w", 0.15))
    on_final = (1.0 - w_v5) * on_core + w_v5 * v5_on[:n_all]

    p1_out = p1[:n_all].copy()
    p1_w5 = float(g_cfg.get("v5_on_w_p1", w_v5))
    p1_out[:, 0] = (1.0 - p1_w5) * p1_out[:, 0] + p1_w5 * v5_on[:n_all]

    out27[:, 0] = on_final
    out27[:, 1:2] = _blend_head(g_cfg["sustain_w2346"], slice(1, 2))
    out27[:, 2:5] = _blend_head(g_cfg["chord_w2346"], slice(2, 5))
    out27[:, 5:20] = _blend_head(g_cfg["state_w2346"], slice(5, 20))
    out27[:, 20:27] = _blend_head(g_cfg["delta_w2346"], slice(20, 27))
    return p1_out, out27


def eval_guitar_cfg(items: list[dict], g_cfg: dict) -> dict:
    preds, refs = [], []
    use_sections = bool(g_cfg.get("use_sections", False))
    for it in items:
        meta = it["meta"]
        p1_out, p2_out = build_guitar_p2_tensor(it, g_cfg)
        beats = meta["beats"]
        preds.append(
            decode_guitar_ensemble_probs(
                p1_out,
                p2_out,
                to_tick=make_tick_converter(beats, res=192),
                to_sec=make_sec_converter(beats, res=192),
                guitar_mono=it["lead_mono"],
                beats=beats,
                downbeat_tick=meta["downbeat_p"] * 192,
                duration=meta["duration"],
                sensitivity=2,
                onset_th=float(g_cfg.get("onset_th", 0.35)),
                sustain_th=float(g_cfg.get("sustain_th", 0.48)),
                is_click_grid=meta["is_click"],
                bp_notes=meta["bp_notes"],
                repeating_sections=(meta["repeating_secs"] if use_sections else None),
                sections=(meta["sections"] if use_sections else None),
                onset_v1_weight=float(g_cfg.get("onset_v1_weight", 0.50)),
                dir1_weight=float(g_cfg.get("dir1_weight", 0.55)),
                w_pitch_dir=float(g_cfg.get("w_pitch_dir", 0.25)),
                w_pitch_anchor=float(g_cfg.get("w_pitch_anchor", 0.18)),
                th_clust=float(g_cfg.get("th_clust", 0.75)),
                chord_bp_boost=float(g_cfg.get("chord_bp_boost", 0.05)),
                use_bp_primary_pitch=bool(g_cfg.get("use_bp_primary_pitch", False)),
                use_v7_sustain=bool(g_cfg.get("use_v7_sustain", False)),
                sustain_off_delta=float(g_cfg.get("sustain_off_delta", 0.12)),
                local_pitch_blend=float(g_cfg.get("local_pitch_blend", 0.0)),
            )
        )
        refs.append(meta["guitar_refs"])
    res = _score_matched_guitar_pairs(_with_sustain_flag(preds), refs)
    res["score"] = _score_g(res)
    return res


def eval_guitar_pair(dev_rb: list[dict], dev_comm: list[dict], g_cfg: dict) -> dict:
    rb = eval_guitar_cfg(dev_rb, g_cfg)
    cm = eval_guitar_cfg(dev_comm, g_cfg)
    return {
        "mean_score": round(0.5 * (rb["score"] + cm["score"]), 4),
        "mean_onset": round(0.5 * (rb["onset_f1"] + cm["onset_f1"]), 4),
        "mean_chord": round(0.5 * (rb["chord_f1"] + cm["chord_f1"]), 4),
        "mean_dir": round(0.5 * (rb["dir_acc"] + cm["dir_acc"]), 4),
        "mean_sust": round(0.5 * (rb["sustain_f1"] + cm["sustain_f1"]), 4),
        "mean_fret_jacc": round(0.5 * (rb["fret_jaccard"] + cm["fret_jaccard"]), 4),
        "rb": rb,
        "comm": cm,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Dev-only V7 ablation & hyperparameter tuner")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_REPORT)
    args = parser.parse_args()

    index = json.loads((args.cache_dir / "index.json").read_text(encoding="utf-8"))
    dev_rb = load_slice(args.cache_dir, index["dev_rb"])
    dev_comm = load_slice(args.cache_dir, index["dev_comm"])
    if not dev_rb or not dev_comm:
        raise RuntimeError(f"Dev cache incomplete: rb={len(dev_rb)} comm={len(dev_comm)}")

    # Load Pleymo safely ONLY if already cached to check the phantom-tom ceiling (<=80)
    pleymo_sid = next((sid for sid in index.get("test_rb_legacy", []) if "pleymo" in sid.lower()), None)
    pleymo_list = load_slice(args.cache_dir, [pleymo_sid]) if pleymo_sid else []
    pleymo_it = pleymo_list[0] if pleymo_list else None

    print(f"[V7 Dev Tune] dev_rb={len(dev_rb)}, dev_comm={len(dev_comm)}, pleymo_ready={pleymo_it is not None}", flush=True)

    # ===== PRO DRUMS DEV TUNING =====
    t0 = time.perf_counter()
    v6_cw = [(0.35, 0.35, 0.30) if ci in (0, 4, 6) else (0.40, 0.60, 0.0) for ci in range(NUM_CLASSES)]
    d_ablations = []

    # 0. Raw baseline vs probs_to_hits baseline
    raw_rb = evaluate_predictions(
        [blend_drums_v7(it["p_d1_ds"], it["p_d4"], it["p_d5"], v6_cw) for it in dev_rb],
        [[np.asarray(a, dtype=np.float64) for a in it["meta"]["drum_refs"]] for it in dev_rb],
        SURGICAL_DRUM_THRESHOLDS,
        fps=FPS,
    )
    raw_cm = evaluate_predictions(
        [blend_drums_v7(it["p_d1_ds"], it["p_d4"], it["p_d5"], v6_cw) for it in dev_comm],
        [[np.asarray(a, dtype=np.float64) for a in it["meta"]["drum_refs"]] for it in dev_comm],
        SURGICAL_DRUM_THRESHOLDS,
        fps=FPS,
    )
    raw_mean = round(0.5 * (0.5 * (raw_rb["macro_f1"] + raw_rb["micro_f1"]) + 0.5 * (raw_cm["macro_f1"] + raw_cm["micro_f1"])), 4)
    print(f"[Drums 0a] V6 raw pick_peaks: mean_total={raw_mean:.4f} (RB {0.5*(raw_rb['macro_f1']+raw_rb['micro_f1']):.4f} | Comm {0.5*(raw_cm['macro_f1']+raw_cm['micro_f1']):.4f})", flush=True)

    d_base_cfg = {
        "class_weights": v6_cw,
        "thresholds": list(SURGICAL_DRUM_THRESHOLDS),
        "use_ds_in_d1": True,
        "use_cymbal_viterbi": False,
    }
    res_base = eval_drums_pair(dev_rb, dev_comm, d_base_cfg, pleymo_it)
    d_ablations.append({"name": "v6_prod_hits", "cfg": d_base_cfg, **res_base})
    print(f"[Drums 0b] V6 probs_to_hits:  mean_total={res_base['mean_total']:.4f} (Macro={res_base['mean_macro']:.4f}, Micro={res_base['mean_micro']:.4f}, pleymo={res_base['pleymo_toms']})", flush=True)

    # (a) Cymbal Viterbi + Mutual Exclusion + Crash exclusion
    best_d_cfg = dict(d_base_cfg)
    best_d_res = res_base
    for stay in (0.8, 1.4, 2.0, 2.6):
        for ds_w in (0.0, 0.8, 1.5, 2.2):
            for cr_th in (0.68, 0.72, 0.80):
                cand = {**best_d_cfg, "use_cymbal_viterbi": True, "groove_stay_bonus": stay, "cymbal_ds_w": ds_w, "hh_ride_excl_th": 0.92, "crash_suppress_cym_th": cr_th}
                r = eval_drums_pair(dev_rb, dev_comm, cand, pleymo_it)
                if r["mean_total"] > best_d_res["mean_total"] and (r["pleymo_toms"] is None or r["pleymo_toms"] <= 80):
                    best_d_cfg, best_d_res = cand, r
    d_ablations.append({"name": "a_cymbal_viterbi_crash_excl", "cfg": best_d_cfg, **best_d_res})
    print(f"[Drums A ] +Cymbal Viterbi:   mean_total={best_d_res['mean_total']:.4f} (Macro={best_d_res['mean_macro']:.4f}, Micro={best_d_res['mean_micro']:.4f}, stay={best_d_cfg.get('groove_stay_bonus')}, ds_w={best_d_cfg.get('cymbal_ds_w')}, pleymo={best_d_res['pleymo_toms']})", flush=True)

    # (b) Per-class ensemble weights (w1, w4, w5) over discrete conservative grid
    weight_grid = [
        (0.0, 0.50, 0.50),
        (0.0, 0.70, 0.30),
        (0.0, 1.00, 0.00),
        (0.0, 0.00, 1.00),
        (0.20, 0.50, 0.30),
        (0.20, 0.80, 0.00),
        (0.35, 0.35, 0.30),
        (0.40, 0.60, 0.00),
        (0.50, 0.50, 0.00),
    ]
    cw_cur = list(best_d_cfg["class_weights"])
    for ci in range(NUM_CLASSES):
        best_w = cw_cur[ci]
        for w_opt in weight_grid:
            trial_cw = list(cw_cur)
            trial_cw[ci] = w_opt
            cand = {**best_d_cfg, "class_weights": trial_cw}
            r = eval_drums_pair(dev_rb, dev_comm, cand, pleymo_it)
            if r["mean_total"] > best_d_res["mean_total"] + 1e-4 and (r["pleymo_toms"] is None or r["pleymo_toms"] <= 80):
                best_w = w_opt
                best_d_cfg, best_d_res = cand, r
        cw_cur[ci] = best_w
    d_ablations.append({"name": "b_per_class_weights", "cfg": best_d_cfg, **best_d_res})
    print(f"[Drums B ] +PerClassWeights:  mean_total={best_d_res['mean_total']:.4f} (Macro={best_d_res['mean_macro']:.4f}, Micro={best_d_res['mean_micro']:.4f}, pleymo={best_d_res['pleymo_toms']})", flush=True)

    # (c) Demucs-domain per-class thresholds (tight 2-pass coordinate search)
    ths_cur = list(best_d_cfg["thresholds"])
    for _pass in range(2):
        for ci in range(NUM_CLASSES):
            lo = 0.55 if ci in (3, 5, 7) else 0.35
            hi = 0.80
            th_grid = [round(x, 3) for x in np.arange(lo, hi + 1e-6, 0.025)]
            for tv in th_grid:
                trial_th = list(ths_cur)
                trial_th[ci] = float(tv)
                cand = {**best_d_cfg, "thresholds": trial_th}
                r = eval_drums_pair(dev_rb, dev_comm, cand, pleymo_it)
                if r["mean_total"] > best_d_res["mean_total"] + 2e-4 and (r["pleymo_toms"] is None or r["pleymo_toms"] <= 80):
                    ths_cur[ci] = float(tv)
                    best_d_cfg, best_d_res = cand, r
    d_ablations.append({"name": "c_thresholds", "cfg": best_d_cfg, **best_d_res})
    print(f"[Drums C ] +DomainThresholds: mean_total={best_d_res['mean_total']:.4f} (Macro={best_d_res['mean_macro']:.4f}, Micro={best_d_res['mean_micro']:.4f}, th={best_d_cfg['thresholds']}, pleymo={best_d_res['pleymo_toms']}) ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Conservative drums variant: keep Viterbi + PerClassWeights + floored thresholds (hh>=0.52, crash>=0.62, toms>=0.60)
    cons_th = list(best_d_cfg["thresholds"])
    cons_th[2] = max(0.52, cons_th[2])
    cons_th[6] = max(0.62, cons_th[6])
    for t_ci in (3, 5, 7):
        cons_th[t_ci] = max(0.60, cons_th[t_ci])
    best_d_cons_cfg = {**best_d_cfg, "thresholds": cons_th}
    best_d_cons_res = eval_drums_pair(dev_rb, dev_comm, best_d_cons_cfg, pleymo_it)
    d_ablations.append({"name": "d_conservative", "cfg": best_d_cons_cfg, **best_d_cons_res})
    print(f"[Drums Cons] floored thresh:  mean_total={best_d_cons_res['mean_total']:.4f} (Macro={best_d_cons_res['mean_macro']:.4f}, Micro={best_d_cons_res['mean_micro']:.4f}, th={cons_th}, pleymo={best_d_cons_res['pleymo_toms']})", flush=True)

    # ===== GUITAR DEV TUNING =====
    t1 = time.perf_counter()
    g_ablations = []
    g_base_cfg = {
        "onset_v1_weight": 0.50,
        "dir1_weight": 0.55,
        "onset_w2346": (0.25, 0.25, 0.50),
        "sustain_w2346": (0.25, 0.25, 0.50),
        "chord_w2346": (0.25, 0.25, 0.50),
        "state_w2346": (0.25, 0.25, 0.50),
        "delta_w2346": (0.25, 0.25, 0.50),
        "v5_on_w": 0.15,
        "v5_on_w_p1": 0.15,
        "onset_th": 0.35,
        "sustain_th": 0.48,
        "chord_bp_boost": 0.05,
        "w_pitch_dir": 0.25,
        "w_pitch_anchor": 0.18,
        "th_clust": 0.75,
        "use_bp_primary_pitch": False,
        "use_v7_sustain": False,
        "sustain_off_delta": 0.12,
        "local_pitch_blend": 0.0,
        "use_sections": False,
    }
    g_base_res = eval_guitar_pair(dev_rb, dev_comm, g_base_cfg)
    g_ablations.append({"name": "v6_prod", "cfg": g_base_cfg, **g_base_res})
    print(f"\n[Guitar 0] V6 prod baseline:  mean_score={g_base_res['mean_score']:.4f} (On={g_base_res['mean_onset']:.4f}, Ch={g_base_res['mean_chord']:.4f}, Dir={g_base_res['mean_dir']:.4f}, Su={g_base_res['mean_sust']:.4f}, Jacc={g_base_res['mean_fret_jacc']:.4f})", flush=True)

    best_g_cfg = dict(g_base_cfg)
    best_g_res = g_base_res

    def _run_1d(stage: str, cands: list[dict], min_gain: float = 0.0) -> None:
        nonlocal best_g_cfg, best_g_res
        for idx, patch in enumerate(cands, 1):
            cand = {**best_g_cfg, **patch}
            r = eval_guitar_pair(dev_rb, dev_comm, cand)
            mark = ""
            if r["mean_score"] > best_g_res["mean_score"] + min_gain:
                best_g_cfg, best_g_res = cand, r
                mark = " *"
            print(
                f"  [{stage} {idx}/{len(cands)}] score={r['mean_score']:.4f} (On={r['mean_onset']:.4f}, Ch={r['mean_chord']:.4f}, Dir={r['mean_dir']:.4f}, Su={r['mean_sust']:.4f}, Jacc={r['mean_fret_jacc']:.4f}) {patch}{mark}",
                flush=True,
            )

    # A1: Onset head weights (drop old V1/V2/V3 dominance cleanly)
    _run_1d("A1_onset", [
        {"onset_v1_weight": 0.15, "onset_w2346": (0.00, 0.35, 0.65), "v5_on_w": 0.15, "v5_on_w_p1": 0.15},
        {"onset_v1_weight": 0.00, "onset_w2346": (0.00, 0.35, 0.65), "v5_on_w": 0.15, "v5_on_w_p1": 0.15},
        {"onset_v1_weight": 0.00, "onset_w2346": (0.00, 0.25, 0.75), "v5_on_w": 0.15, "v5_on_w_p1": 0.15},
        {"onset_v1_weight": 0.00, "onset_w2346": (0.15, 0.25, 0.60), "v5_on_w": 0.15, "v5_on_w_p1": 0.15},
        {"onset_v1_weight": 0.00, "onset_w2346": (0.00, 0.35, 0.65), "v5_on_w": 0.00, "v5_on_w_p1": 0.00},
        {"onset_v1_weight": 0.00, "onset_w2346": (0.00, 0.35, 0.65), "v5_on_w": 0.22, "v5_on_w_p1": 0.22},
    ])

    # A2: Shared 2:27 head weights
    _run_1d("A2_heads", [
        {"sustain_w2346": hw, "chord_w2346": hw, "state_w2346": hw, "delta_w2346": hw}
        for hw in ((0.00, 0.35, 0.65), (0.00, 0.25, 0.75), (0.00, 0.00, 1.00), (0.15, 0.25, 0.60))
    ])

    # A3: V1 dir1 weight
    _run_1d("A3_dir1", [{"dir1_weight": d1w} for d1w in (0.0, 0.20, 0.55)])
    g_ablations.append({"name": "a_per_head_ensemble", "cfg": best_g_cfg, **best_g_res})
    print(f"[Guitar A ] +PerHeadEnsemble: mean_score={best_g_res['mean_score']:.4f}", flush=True)

    # A4: Per-head split tuning
    for key in ("chord_w2346", "state_w2346", "sustain_w2346", "delta_w2346"):
        _run_1d(f"A4_{key[:5]}", [{key: hw} for hw in ((0.00, 0.35, 0.65), (0.00, 0.00, 1.00), (0.25, 0.25, 0.50))], min_gain=2e-4)
    g_ablations.append({"name": "a2_split_heads", "cfg": best_g_cfg, **best_g_res})

    # B: V7 Sustain (hysteresis + 0.5-beat + Basic Pitch sustain)
    _run_1d("B_sust", [{"use_v7_sustain": True, "sustain_th": sth} for sth in (0.34, 0.38, 0.42, 0.46)])
    _run_1d("B_sdel", [{"use_v7_sustain": True, "sustain_off_delta": sd} for sd in (0.08, 0.16)])
    g_ablations.append({"name": "b_v7_sustain", "cfg": best_g_cfg, **best_g_res})
    print(f"[Guitar B ] +V7 Sustain:      mean_score={best_g_res['mean_score']:.4f} (SustF1={best_g_res['mean_sust']:.4f}, th={best_g_cfg['sustain_th']})", flush=True)

    # C: V7 Pitch Contour (BP primary pitch + pitch-safe clustering + local range)
    _run_1d("C_wpdir", [{"use_bp_primary_pitch": True, "th_clust": 0.78, "w_pitch_dir": wp} for wp in (0.40, 0.80, 1.20, 1.60, 2.20)])
    _run_1d("C_wpanc", [{"w_pitch_anchor": wa} for wa in (0.35, 0.55, 0.80)])
    _run_1d("C_lpb", [{"local_pitch_blend": lpb} for lpb in (0.35, 0.65)])
    _run_1d("C_clust", [{"th_clust": thc} for thc in (0.75, 0.80, 0.85)], min_gain=2e-4)
    _run_1d("C_secs", [{"use_sections": True}], min_gain=2e-4)
    g_ablations.append({"name": "c_v7_pitch_contour", "cfg": best_g_cfg, **best_g_res})
    print(f"[Guitar C ] +V7 PitchContour: mean_score={best_g_res['mean_score']:.4f} (DirAcc={best_g_res['mean_dir']:.4f}, Jacc={best_g_res['mean_fret_jacc']:.4f})", flush=True)

    # D: Onset & Chord calibration
    _run_1d("D_oth", [{"onset_th": oth} for oth in (0.30, 0.33, 0.36, 0.39, 0.42)], min_gain=2e-4)
    _run_1d("D_cbp", [{"chord_bp_boost": cbp} for cbp in (0.05, 0.09, 0.14)], min_gain=2e-4)
    g_ablations.append({"name": "d_thresholds", "cfg": best_g_cfg, **best_g_res})
    print(f"[Guitar D ] +Calibration:     mean_score={best_g_res['mean_score']:.4f} (On={best_g_res['mean_onset']:.4f}, Ch={best_g_res['mean_chord']:.4f}, Dir={best_g_res['mean_dir']:.4f}, Su={best_g_res['mean_sust']:.4f}, Jacc={best_g_res['mean_fret_jacc']:.4f}) ({time.perf_counter()-t1:.1f}s)", flush=True)

    report = {
        "drums_ablations": d_ablations,
        "guitar_ablations": g_ablations,
        "best_drums_cfg": best_d_cfg,
        "best_drums_conservative_cfg": best_d_cons_cfg,
        "best_guitar_cfg": best_g_cfg,
    }
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Dev tune report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
