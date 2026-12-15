"""Dev-only Phase 2 tuning for Pro Drums V7 (d7 + tom centroid disambiguation) and Guitar V7 (g7 + decoder polish)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from chart_builder import blend_drums_v7_quad, hits_to_class_times, make_sec_converter, make_tick_converter, probs_to_hits
from config import FPS, NUM_CLASSES
from eval_v4_benchmark import _score_g
from eval_v5_benchmark import _with_sustain_flag
from eval_v7_tune import DS_TAGS, evaluate_drum_hits
from guitar_decoder import _score_matched_guitar_pairs, decode_guitar_ensemble_probs

DEFAULT_CACHE_DIR = Path(
    r"C:\Users\santi\.gemini\antigravity\brain\08ea58dc-1843-4431-89e6-af144cca4a8c\scratch\v7_bench_cache"
)
DEFAULT_P2_CACHE_DIR = Path(
    r"C:\Users\santi\.gemini\antigravity\brain\08ea58dc-1843-4431-89e6-af144cca4a8c\scratch\v7_bench_cache_p2"
)
DEFAULT_P1_TUNE = Path(
    r"C:\Users\santi\.gemini\antigravity\brain\08ea58dc-1843-4431-89e6-af144cca4a8c\scratch\v7_tune_report.json"
)
DEFAULT_OUT_TUNE = Path(
    r"C:\Users\santi\.gemini\antigravity\brain\08ea58dc-1843-4431-89e6-af144cca4a8c\scratch\v7_phase2_tune.json"
)


def load_p2_slice(cache_dir: Path, p2_cache_dir: Path, sids: list[str]) -> list[dict]:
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
        g7_p = p2_cache_dir / f"{sid}_g7.npz"
        if g7_p.is_file():
            with np.load(g7_p) as zg:
                item["p_g7"] = zg["p_g7"][:, :27].astype(np.float32)
        d7_p = p2_cache_dir / f"{sid}_d7.npz"
        if d7_p.is_file():
            with np.load(d7_p) as zd:
                item["p_d7"] = zd["p_d7"].astype(np.float32)
                item["toms_centroid"] = zd["toms_centroid"].astype(np.float32)
                item["toms_energy"] = zd["toms_energy"].astype(np.float32)
        items.append(item)
    return items


def decode_drum_hits_p2(it: dict, cfg: dict) -> list[dict]:
    p1 = it["p_d1_ds"] if cfg.get("use_ds_in_d1", True) else it["p_d1_raw"]
    probs = blend_drums_v7_quad(
        p1, it["p_d4"], it["p_d5"], p7=it.get("p_d7"), class_weights=cfg["class_weights"]
    )
    return probs_to_hits(
        probs,
        cfg["thresholds"],
        sensitivity=2,
        fps=FPS,
        drumsep_envs=it["ds_envs"] if cfg.get("use_cymbal_viterbi") else None,
        use_cymbal_viterbi=bool(cfg.get("use_cymbal_viterbi", False)),
        groove_stay_bonus=float(cfg.get("groove_stay_bonus", 1.6)),
        cymbal_ds_w=float(cfg.get("cymbal_ds_w", 0.0)),
        hh_ride_excl_th=float(cfg.get("hh_ride_excl_th", 0.92)),
        crash_suppress_cym_th=float(cfg.get("crash_suppress_cym_th", 0.72)),
        toms_centroid=it.get("toms_centroid"),
        use_tom_disambig=bool(cfg.get("use_tom_disambig", False)),
        ft_rescue_ratio=float(cfg.get("ft_rescue_ratio", 0.65)),
        ft_min_prob=float(cfg.get("ft_min_prob", 0.36)),
        ft_centroid_q=float(cfg.get("ft_centroid_q", 0.35)),
    )


def eval_drums_p2_cfg(items: list[dict], cfg: dict) -> dict:
    hits_all = [decode_drum_hits_p2(it, cfg) for it in items]
    refs_all = [[np.asarray(arr, dtype=np.float64) for arr in it["meta"]["drum_refs"]] for it in items]
    return evaluate_drum_hits(hits_all, refs_all)


def eval_drums_p2_pair(dev_rb: list[dict], dev_comm: list[dict], cfg: dict, pleymo_it: dict | None = None) -> dict:
    r_rb = eval_drums_p2_cfg(dev_rb, cfg)
    r_cm = eval_drums_p2_cfg(dev_comm, cfg)
    mean_tot = round(0.5 * (r_rb["total"] + r_cm["total"]), 4)
    mean_micro = round(0.5 * (r_rb["micro_f1"] + r_cm["micro_f1"]), 4)
    mean_macro = round(0.5 * (r_rb["macro_f1"] + r_cm["macro_f1"]), 4)
    mean_ft = round(0.5 * (r_rb["per_class"]["floor_tom"]["f1"] + r_cm["per_class"]["floor_tom"]["f1"]), 4)
    pleymo_toms = None
    if pleymo_it is not None:
        hits = decode_drum_hits_p2(pleymo_it, cfg)
        cls_t = hits_to_class_times(hits)
        pleymo_toms = int(sum(len(cls_t[c]) for c in (3, 5, 7)))
    return {
        "mean_total": mean_tot,
        "mean_macro": mean_macro,
        "mean_micro": mean_micro,
        "mean_floor_tom": mean_ft,
        "rb": r_rb,
        "comm": r_cm,
        "pleymo_toms": pleymo_toms,
    }


def build_guitar_p2_tensor_v7(it: dict, g_cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    p1 = it["p_g1"]
    p2, p3, p4, p6, v5_on = it["p_g2"], it["p_g3"], it["p_g4"], it["p_g6"], it["v5_on"]
    p7 = it.get("p_g7")
    n23 = min(len(p2), len(p3))
    p23 = 0.40 * p2[:n23] + 0.60 * p3[:n23]
    n_all = min(len(p1), len(p23), len(p4), len(p6), len(v5_on))
    if p7 is not None:
        n_all = min(n_all, len(p7))

    def _blend_head(weights, sl):
        w23, w4, w6 = float(weights[0]), float(weights[1]), float(weights[2])
        w7 = float(weights[3]) if (p7 is not None and len(weights) >= 4) else 0.0
        s = w23 + w4 + w6 + w7
        if s <= 1e-6:
            return p6[:n_all, sl].astype(np.float32)
        acc = w23 * p23[:n_all, sl] + w4 * p4[:n_all, sl] + w6 * p6[:n_all, sl]
        if p7 is not None and w7 != 0.0:
            acc = acc + w7 * p7[:n_all, sl]
        return (acc / s).astype(np.float32)

    out27 = np.empty((n_all, 27), dtype=np.float32)
    on_core = _blend_head(g_cfg.get("onset_w23467", g_cfg["onset_w2346"]), slice(0, 1))[:, 0]
    w_v5 = float(g_cfg.get("v5_on_w", 0.15))
    on_final = (1.0 - w_v5) * on_core + w_v5 * v5_on[:n_all]

    p1_out = p1[:n_all].copy()
    p1_w5 = float(g_cfg.get("v5_on_w_p1", w_v5))
    p1_out[:, 0] = (1.0 - p1_w5) * p1_out[:, 0] + p1_w5 * v5_on[:n_all]

    out27[:, 0] = on_final
    out27[:, 1:2] = _blend_head(g_cfg.get("sustain_w23467", g_cfg["sustain_w2346"]), slice(1, 2))
    out27[:, 2:5] = _blend_head(g_cfg.get("chord_w23467", g_cfg["chord_w2346"]), slice(2, 5))
    out27[:, 5:20] = _blend_head(g_cfg.get("state_w23467", g_cfg["state_w2346"]), slice(5, 20))
    out27[:, 20:27] = _blend_head(g_cfg.get("delta_w23467", g_cfg["delta_w2346"]), slice(20, 27))
    return p1_out, out27


def eval_guitar_p2_cfg(items: list[dict], g_cfg: dict) -> dict:
    preds, refs = [], []
    use_sections = bool(g_cfg.get("use_sections", False))
    for it in items:
        meta = it["meta"]
        p1_out, p2_out = build_guitar_p2_tensor_v7(it, g_cfg)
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
                w_pitch_dir=float(g_cfg.get("w_pitch_dir", 0.40)),
                w_pitch_anchor=float(g_cfg.get("w_pitch_anchor", 0.18)),
                th_clust=float(g_cfg.get("th_clust", 0.85)),
                chord_bp_boost=float(g_cfg.get("chord_bp_boost", 0.05)),
                use_bp_primary_pitch=bool(g_cfg.get("use_bp_primary_pitch", True)),
                use_v7_sustain=bool(g_cfg.get("use_v7_sustain", True)),
                sustain_off_delta=float(g_cfg.get("sustain_off_delta", 0.08)),
                local_pitch_blend=float(g_cfg.get("local_pitch_blend", 0.0)),
                use_mag_pitch_dir=bool(g_cfg.get("use_mag_pitch_dir", False)),
            )
        )
        refs.append(meta["guitar_refs"])
    res = _score_matched_guitar_pairs(_with_sustain_flag(preds), refs)
    res["score"] = _score_g(res)
    return res


def eval_guitar_p2_pair(dev_rb: list[dict], dev_comm: list[dict], g_cfg: dict) -> dict:
    rb = eval_guitar_p2_cfg(dev_rb, g_cfg)
    cm = eval_guitar_p2_cfg(dev_comm, g_cfg)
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
    parser = argparse.ArgumentParser(description="Dev-only Phase 2 tuning for Drums V7 & Guitar V7")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--p2-cache-dir", type=Path, default=DEFAULT_P2_CACHE_DIR)
    parser.add_argument("--p1-tune", type=Path, default=DEFAULT_P1_TUNE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_TUNE)
    args = parser.parse_args()

    index = json.loads((args.cache_dir / "index.json").read_text(encoding="utf-8"))
    p1_tune = json.loads(args.p1_tune.read_text(encoding="utf-8"))

    dev_rb = load_p2_slice(args.cache_dir, args.p2_cache_dir, index["dev_rb"])
    dev_comm = load_p2_slice(args.cache_dir, args.p2_cache_dir, index["dev_comm"])
    pleymo_sid = next((sid for sid in index.get("test_rb_legacy", []) if "pleymo" in sid.lower()), None)
    pleymo_list = load_p2_slice(args.cache_dir, args.p2_cache_dir, [pleymo_sid]) if pleymo_sid else []
    pleymo_it = pleymo_list[0] if pleymo_list else None

    print(f"[P2 Dev Tune] dev_rb={len(dev_rb)}, dev_comm={len(dev_comm)}, has_d7={'p_d7' in dev_rb[0]}, has_g7={'p_g7' in dev_rb[0]}", flush=True)

    # ===== DRUMS PHASE 2 DEV TUNING =====
    t0 = time.perf_counter()
    d_p1_cons = dict(p1_tune["best_drums_conservative_cfg"])
    d_p1_cons["class_weights"] = [tuple(list(w) + [0.0]) if len(w) == 3 else tuple(w) for w in d_p1_cons["class_weights"]]
    res_p1 = eval_drums_p2_pair(dev_rb, dev_comm, d_p1_cons, pleymo_it)
    print(f"[Drums P1 Cons] mean={res_p1['mean_total']:.4f} (Mac={res_p1['mean_macro']:.4f}, Mic={res_p1['mean_micro']:.4f}, FT={res_p1['mean_floor_tom']:.4f}, pleymo={res_p1['pleymo_toms']})", flush=True)

    best_d = dict(d_p1_cons)
    best_d_res = res_p1
    quad_cands = [
        (0.0, 0.50, 0.50, 0.0),
        (0.0, 0.40, 0.00, 0.60),
        (0.0, 0.30, 0.30, 0.40),
        (0.25, 0.25, 0.25, 0.25),
        (0.0, 0.00, 0.00, 1.00),
        (0.20, 0.30, 0.00, 0.50),
        (0.0, 0.25, 0.25, 0.50),
        (0.35, 0.35, 0.00, 0.30),
    ]
    cw_cur = list(best_d["class_weights"])
    for ci in range(NUM_CLASSES):
        best_w = cw_cur[ci]
        for w_opt in quad_cands:
            trial_cw = list(cw_cur)
            trial_cw[ci] = w_opt
            cand = {**best_d, "class_weights": trial_cw}
            r = eval_drums_p2_pair(dev_rb, dev_comm, cand, pleymo_it)
            if r["mean_total"] > best_d_res["mean_total"] + 1e-4 and (r["pleymo_toms"] is None or r["pleymo_toms"] <= 80):
                best_w = w_opt
                best_d, best_d_res = cand, r
        cw_cur[ci] = best_w
    print(f"[Drums P2 QuadW] mean={best_d_res['mean_total']:.4f} (Mac={best_d_res['mean_macro']:.4f}, Mic={best_d_res['mean_micro']:.4f}, FT={best_d_res['mean_floor_tom']:.4f}, pleymo={best_d_res['pleymo_toms']})", flush=True)

    # Coordinate threshold tuning with conservative floors
    th_floors = {0: 0.45, 1: 0.50, 2: 0.50, 3: 0.62, 4: 0.52, 5: 0.58, 6: 0.60, 7: 0.42}
    ths_cur = list(best_d["thresholds"])
    for _pass in range(2):
        for ci in range(NUM_CLASSES):
            lo = th_floors[ci]
            for tv in np.arange(lo, 0.825, 0.025):
                trial_th = list(ths_cur)
                trial_th[ci] = round(float(tv), 3)
                cand = {**best_d, "thresholds": trial_th}
                r = eval_drums_p2_pair(dev_rb, dev_comm, cand, pleymo_it)
                if r["mean_total"] > best_d_res["mean_total"] + 2e-4 and (r["pleymo_toms"] is None or r["pleymo_toms"] <= 80):
                    ths_cur[ci] = round(float(tv), 3)
                    best_d, best_d_res = cand, r
    d_p2_no_disambig = dict(best_d)
    res_no_disambig = best_d_res
    print(f"[Drums P2 Thresh] mean={res_no_disambig['mean_total']:.4f} (Mac={res_no_disambig['mean_macro']:.4f}, Mic={res_no_disambig['mean_micro']:.4f}, FT={res_no_disambig['mean_floor_tom']:.4f}, th={d_p2_no_disambig['thresholds']}, pleymo={res_no_disambig['pleymo_toms']})", flush=True)

    best_p1_dis = dict(d_p1_cons)
    best_p1_dis_res = res_p1
    for ratio in (0.45, 0.55, 0.65, 0.75):
        for mprob in (0.26, 0.32, 0.38, 0.44):
            cand = {
                **d_p1_cons,
                "use_tom_disambig": True,
                "ft_rescue_ratio": ratio,
                "ft_min_prob": mprob,
                "ft_centroid_q": 0.35,
            }
            r = eval_drums_p2_pair(dev_rb, dev_comm, cand, pleymo_it)
            if r["mean_total"] > best_p1_dis_res["mean_total"] + 1e-4 and (r["pleymo_toms"] is None or r["pleymo_toms"] <= 80):
                best_p1_dis, best_p1_dis_res = cand, r
    print(f"[Drums P1 +TomDisambig] mean={best_p1_dis_res['mean_total']:.4f} (Mac={best_p1_dis_res['mean_macro']:.4f}, Mic={best_p1_dis_res['mean_micro']:.4f}, FT={best_p1_dis_res['mean_floor_tom']:.4f}, pleymo={best_p1_dis_res['pleymo_toms']})", flush=True)

    best_d_full = dict(d_p2_no_disambig)
    best_d_full_res = res_no_disambig
    for ratio in (0.45, 0.55, 0.65, 0.75):
        for mprob in (0.26, 0.32, 0.38, 0.44):
            cand = {
                **d_p2_no_disambig,
                "use_tom_disambig": True,
                "ft_rescue_ratio": ratio,
                "ft_min_prob": mprob,
                "ft_centroid_q": 0.35,
            }
            r = eval_drums_p2_pair(dev_rb, dev_comm, cand, pleymo_it)
            if r["mean_total"] > best_d_full_res["mean_total"] + 1e-4 and (r["pleymo_toms"] is None or r["pleymo_toms"] <= 80):
                best_d_full, best_d_full_res = cand, r
    print(f"[Drums P2 +TomDisambig] mean={best_d_full_res['mean_total']:.4f} (Mac={best_d_full_res['mean_macro']:.4f}, Mic={best_d_full_res['mean_micro']:.4f}, FT={best_d_full_res['mean_floor_tom']:.4f}, pleymo={best_d_full_res['pleymo_toms']}) ({time.perf_counter()-t0:.1f}s)", flush=True)

    # ===== GUITAR PHASE 2 DEV TUNING =====
    t1 = time.perf_counter()
    g_ab_by_name = {rec["name"]: rec["cfg"] for rec in p1_tune["guitar_ablations"]}
    g_split_base = dict(g_ab_by_name["a2_split_heads"])
    g_p1_split_sm = {
        **g_split_base,
        "use_bp_primary_pitch": True,
        "w_pitch_dir": 0.40,
        "th_clust": 0.85,
        "use_v7_sustain": True,
        "sustain_th": 0.48,
        "sustain_off_delta": 0.08,
        "onset_th": 0.35,
    }
    res_g_p1 = eval_guitar_p2_pair(dev_rb, dev_comm, g_p1_split_sm)
    print(f"\n[Guitar P1 SplitSm] score={res_g_p1['mean_score']:.4f} (On={res_g_p1['mean_onset']:.4f}, Ch={res_g_p1['mean_chord']:.4f}, Dir={res_g_p1['mean_dir']:.4f}, Su={res_g_p1['mean_sust']:.4f}, Jacc={res_g_p1['mean_fret_jacc']:.4f})", flush=True)

    best_g = {
        **g_p1_split_sm,
        "onset_w23467": tuple(list(g_p1_split_sm["onset_w2346"]) + [0.0]),
        "sustain_w23467": tuple(list(g_p1_split_sm["sustain_w2346"]) + [0.0]),
        "chord_w23467": tuple(list(g_p1_split_sm["chord_w2346"]) + [0.0]),
        "state_w23467": tuple(list(g_p1_split_sm["state_w2346"]) + [0.0]),
        "delta_w23467": tuple(list(g_p1_split_sm["delta_w2346"]) + [0.0]),
    }
    best_g_res = res_g_p1

    def _run_g(stage: str, patches: list[dict], min_gain: float = 1e-4) -> None:
        nonlocal best_g, best_g_res
        for idx, patch in enumerate(patches, 1):
            cand = {**best_g, **patch}
            r = eval_guitar_p2_pair(dev_rb, dev_comm, cand)
            mark = ""
            if r["mean_score"] > best_g_res["mean_score"] + min_gain:
                best_g, best_g_res = cand, r
                mark = " *"
            print(
                f"  [{stage} {idx}/{len(patches)}] score={r['mean_score']:.4f} (On={r['mean_onset']:.4f}, Ch={r['mean_chord']:.4f}, Dir={r['mean_dir']:.4f}, Su={r['mean_sust']:.4f}, Jacc={r['mean_fret_jacc']:.4f}) {patch}{mark}",
                flush=True,
            )

    _run_g("G_state", [{"state_w23467": w} for w in ((0.0, 0.0, 0.50, 0.50), (0.0, 0.0, 0.35, 0.65), (0.0, 0.0, 0.0, 1.0), (0.0, 0.15, 0.35, 0.50))])
    _run_g("G_delta", [{"delta_w23467": w} for w in ((0.0, 0.0, 0.50, 0.50), (0.0, 0.0, 0.35, 0.65), (0.0, 0.0, 0.0, 1.0), (0.0, 0.15, 0.35, 0.50))])
    _run_g("G_chord", [{"chord_w23467": w} for w in ((0.20, 0.20, 0.30, 0.30), (0.15, 0.15, 0.35, 0.35), (0.0, 0.25, 0.35, 0.40), (0.0, 0.0, 0.40, 0.60))])
    _run_g("G_onset", [{"onset_w23467": w} for w in ((0.20, 0.20, 0.30, 0.30), (0.15, 0.20, 0.30, 0.35), (0.0, 0.25, 0.35, 0.40))])
    _run_g("G_sust", [{"sustain_w23467": w} for w in ((0.0, 0.25, 0.35, 0.40), (0.0, 0.20, 0.30, 0.50), (0.0, 0.0, 0.40, 0.60))])

    g_p2_ens_only = dict(best_g)
    res_g_p2_ens_only = best_g_res

    _run_g("G_wpdir", [{"w_pitch_dir": wp} for wp in (0.55, 0.70, 0.85)])
    _run_g("G_wpanc", [{"w_pitch_anchor": wa} for wa in (0.26, 0.34)])
    _run_g("G_lpb", [{"local_pitch_blend": lpb} for lpb in (0.25, 0.40)])
    _run_g("G_mag", [{"use_mag_pitch_dir": True}])
    _run_g("G_cbp", [{"chord_bp_boost": cbp} for cbp in (0.08, 0.12)])
    _run_g("G_oth", [{"onset_th": oth} for oth in (0.30, 0.32)])
    _run_g("G_sth", [{"sustain_th": sth} for sth in (0.44, 0.46)])
    print(f"[Guitar P2 Final] score={best_g_res['mean_score']:.4f} ({time.perf_counter()-t1:.1f}s)", flush=True)

    report = {
        "drums_p1_cons": d_p1_cons,
        "drums_p1_cons_res": res_p1,
        "drums_p1_disambig": best_p1_dis,
        "drums_p1_disambig_res": best_p1_dis_res,
        "drums_p2_no_disambig": d_p2_no_disambig,
        "drums_p2_no_disambig_res": res_no_disambig,
        "drums_p2_full": best_d_full,
        "drums_p2_full_res": best_d_full_res,
        "guitar_p1_split_sm": g_p1_split_sm,
        "guitar_p1_split_sm_res": res_g_p1,
        "guitar_p2_ens_only": g_p2_ens_only,
        "guitar_p2_ens_only_res": res_g_p2_ens_only,
        "guitar_p2_full": best_g,
        "guitar_p2_full_res": best_g_res,
    }
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved Phase 2 Dev tune to {args.out}", flush=True)


if __name__ == "__main__":
    main()
