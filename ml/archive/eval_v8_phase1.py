"""Phase 1 Evaluation: Select winning guitar separator on Dev and report 4-slice Blind V7 vs V8-Phase1."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np

from chart_builder import (
    V7_DRUM_CLASS_WEIGHTS,
    V7_DRUM_DECODER_CFG,
    V7_DRUM_THRESHOLDS,
    V7_GUITAR_DECODER_CFG,
    V7_GUITAR_HEAD_WEIGHTS,
    blend_drums_v7_quad,
    blend_guitar_v7_split_heads,
    hits_to_class_times,
    make_sec_converter,
    make_tick_converter,
    probs_to_hits,
)
from config import CHECKPOINTS_DIR, FPS, ML_ROOT, NUM_CLASSES
from eval_v4_benchmark import _score_g
from eval_v5_benchmark import _with_sustain_flag
from eval_v7_tune import DS_TAGS, evaluate_drum_hits
from guitar_decoder import _SHARP_CQT_CACHE, _score_matched_guitar_pairs, decode_guitar_ensemble_probs
from v8_limits import apply_resource_limits
import v8_progress as vp

DEFAULT_V8_BENCH_DIR = ML_ROOT / "data_v8_ext4" / "v8_bench_cache"
DEFAULT_OUT = CHECKPOINTS_DIR / "v8_phase1_report.json"
BLIND_SLICES = ("test_rb_legacy", "test_rb_diverse", "test_comm_legacy", "test_comm_diverse")

V7_GUITAR_DEC_CFG = dict(V7_GUITAR_DECODER_CFG)


def load_v8_bench_slice(cache_dir: Path, sids: list[str], gtr_mode: str = "ro") -> list[dict]:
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
                "ds_envs": {tag: ds_arr[idx] for idx, tag in enumerate(DS_TAGS)},
                "p_d1_raw": z["p_d1_raw"].astype(np.float32),
                "p_d1_ds": z["p_d1_ds"].astype(np.float32),
                "p_d4": z["p_d4"].astype(np.float32),
                "p_d5": z["p_d5"].astype(np.float32),
                "p_d7": z["p_d7"].astype(np.float32),
                "toms_centroid": z["toms_centroid"].astype(np.float32),
                "toms_energy": z["toms_energy"].astype(np.float32),
                "lead_mono": z[f"lead_{gtr_mode}"].astype(np.float32),
                "p_g1": z[f"p_g1_{gtr_mode}"].astype(np.float32),
                "p_g2": z[f"p_g2_{gtr_mode}"].astype(np.float32),
                "p_g3": z[f"p_g3_{gtr_mode}"].astype(np.float32),
                "p_g4": z[f"p_g4_{gtr_mode}"][:, :27].astype(np.float32),
                "p_g6": z[f"p_g6_{gtr_mode}"][:, :27].astype(np.float32),
                "p_g7": z[f"p_g7_{gtr_mode}"][:, :27].astype(np.float32),
                "v5_on": z[f"v5_on_{gtr_mode}"].astype(np.float32),
                "bp_notes": meta.get(f"bp_notes_{gtr_mode}", []),
            }
        items.append(item)
    return items


def eval_drums_v7_prod(items: list[dict]) -> dict:
    hits_all = []
    refs_all = []
    for it in items:
        probs = blend_drums_v7_quad(
            it["p_d1_ds"], it["p_d4"], it["p_d5"], p7=it["p_d7"], class_weights=V7_DRUM_CLASS_WEIGHTS
        )
        hits = probs_to_hits(
            probs,
            V7_DRUM_THRESHOLDS,
            sensitivity=2,
            fps=FPS,
            drumsep_envs=it["ds_envs"],
            **V7_DRUM_DECODER_CFG,
        )
        hits_all.append(hits)
        refs_all.append([np.asarray(arr, dtype=np.float64) for arr in it["meta"]["drum_refs"]])
    return evaluate_drum_hits(hits_all, refs_all)


def eval_guitar_v7_prod(items: list[dict]) -> dict:
    preds, refs = [], []
    for it in items:
        meta = it["meta"]
        p_g1 = it["p_g1"]
        n23 = min(len(it["p_g2"]), len(it["p_g3"]))
        p23 = (0.40 * it["p_g2"][:n23] + 0.60 * it["p_g3"][:n23]).astype(np.float32)
        n_all = min(len(p23), len(it["p_g4"]), len(it["p_g6"]), len(it["p_g7"]), len(it["v5_on"]), len(p_g1))
        p2_ens = blend_guitar_v7_split_heads(
            p23[:n_all],
            it["p_g4"][:n_all],
            it["p_g6"][:n_all],
            p7=it["p_g7"][:n_all],
        )
        p1_s = p_g1[:n_all].copy()
        p2_s = p2_ens.copy()
        p1_s[:, 0] = 0.85 * p1_s[:, 0] + 0.15 * it["v5_on"][:n_all]
        p2_s[:, 0] = 0.85 * p2_s[:, 0] + 0.15 * it["v5_on"][:n_all]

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
                bp_notes=it["bp_notes"],
                repeating_sections=meta.get("repeating_secs"),
                sections=meta.get("sections"),
                **V7_GUITAR_DEC_CFG,
            )
        )
        refs.append(meta["guitar_refs"])
    res = _score_matched_guitar_pairs(_with_sustain_flag(preds), refs)
    res["score"] = _score_g(res)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Phase 1 separators on Dev and Frozen 4-slice Blind")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_V8_BENCH_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    apply_resource_limits(cpu_threads=4, vram_fraction=0.68, nice_delta=15)

    index = json.loads((args.cache_dir / "index.json").read_text(encoding="utf-8"))
    vp.update_phase(1, pct=94.0, detail="Evaluando separadores en Dev + Blind 4-slices", substep="Eligiendo ganador de guitarra en Dev...")

    # 1. Select best guitar separator strictly on DEV slices
    dev_results = {}
    for gmode in ("ro", "mel", "blend"):
        dev_rb = load_v8_bench_slice(args.cache_dir, index["dev_rb"], gtr_mode=gmode)
        dev_cm = load_v8_bench_slice(args.cache_dir, index["dev_comm"], gtr_mode=gmode)
        r_rb = eval_guitar_v7_prod(dev_rb)
        r_cm = eval_guitar_v7_prod(dev_cm)
        mean_sc = round(0.5 * (r_rb["score"] + r_cm["score"]), 4)
        dev_results[gmode] = {"dev_rb": r_rb, "dev_comm": r_cm, "dev_mean": mean_sc}
        print(f"  [DEV Guitar {gmode:5s}] mean={mean_sc:.4f} (rb={r_rb['score']:.4f}, comm={r_cm['score']:.4f} | on={0.5*(r_rb['onset_f1']+r_cm['onset_f1']):.4f} ch={0.5*(r_rb['chord_f1']+r_cm['chord_f1']):.4f} dir={0.5*(r_rb['dir_acc']+r_cm['dir_acc']):.4f})", flush=True)
        _SHARP_CQT_CACHE.clear()
        gc.collect()

    best_gtr_mode = max(dev_results.keys(), key=lambda k: dev_results[k]["dev_mean"])
    print(f"\n>>> DEV WINNER for Guitar Separator: {best_gtr_mode} (dev_mean={dev_results[best_gtr_mode]['dev_mean']:.4f})", flush=True)

    # 2. Evaluate Frozen 4-Slice Blind Test (Drums BS-Roformer-SW + all 3 Guitar modes for transparency, highlighting Dev winner)
    blind_slices: dict = {}
    pleymo_toms = None
    for sk in BLIND_SLICES:
        items_win = load_v8_bench_slice(args.cache_dir, index[sk], gtr_mode=best_gtr_mode)
        dr = eval_drums_v7_prod(items_win)
        gr_win = eval_guitar_v7_prod(items_win)
        print(
            f"\n[BLIND {sk}] Drums Total={dr['total']:.4f} (Mac={dr['macro_f1']:.4f}, Mic={dr['micro_f1']:.4f}, FT={dr['per_class']['floor_tom']['f1']:.4f}) | "
            f"Guitar({best_gtr_mode})={gr_win['score']:.4f} (On={gr_win['onset_f1']:.4f}, Ch={gr_win['chord_f1']:.4f}, Dir={gr_win['dir_acc']:.4f}, Jacc={gr_win['fret_jaccard']:.4f})",
            flush=True,
        )
        if sk == "test_rb_legacy":
            for it in items_win:
                if "pleymo" in it["meta"]["id"].lower():
                    probs = blend_drums_v7_quad(
                        it["p_d1_ds"], it["p_d4"], it["p_d5"], p7=it["p_d7"], class_weights=V7_DRUM_CLASS_WEIGHTS
                    )
                    hits = probs_to_hits(
                        probs, V7_DRUM_THRESHOLDS, sensitivity=2, fps=FPS, drumsep_envs=it["ds_envs"], **V7_DRUM_DECODER_CFG
                    )
                    cls_t = hits_to_class_times(hits)
                    pleymo_toms = int(sum(len(cls_t[c]) for c in (3, 5, 7)))
        blind_slices[sk] = {"drums": dr, "guitar": gr_win}
        _SHARP_CQT_CACHE.clear()
        gc.collect()

    d_leg = round(0.5 * (blind_slices["test_rb_legacy"]["drums"]["total"] + blind_slices["test_comm_legacy"]["drums"]["total"]), 4)
    d_div = round(0.5 * (blind_slices["test_rb_diverse"]["drums"]["total"] + blind_slices["test_comm_diverse"]["drums"]["total"]), 4)
    d_mac = round(0.5 * (blind_slices["test_rb_diverse"]["drums"]["macro_f1"] + blind_slices["test_comm_diverse"]["drums"]["macro_f1"]), 4)
    d_mic = round(0.5 * (blind_slices["test_rb_diverse"]["drums"]["micro_f1"] + blind_slices["test_comm_diverse"]["drums"]["micro_f1"]), 4)
    d_ft = round(
        0.5 * (
            blind_slices["test_rb_diverse"]["drums"]["per_class"]["floor_tom"]["f1"]
            + blind_slices["test_comm_diverse"]["drums"]["per_class"]["floor_tom"]["f1"]
        ),
        4,
    )
    g_leg = round(0.5 * (blind_slices["test_rb_legacy"]["guitar"]["score"] + blind_slices["test_comm_legacy"]["guitar"]["score"]), 4)
    g_div = round(0.5 * (blind_slices["test_rb_diverse"]["guitar"]["score"] + blind_slices["test_comm_diverse"]["guitar"]["score"]), 4)

    summary = {
        "best_guitar_mode": best_gtr_mode,
        "drums_legacy_total": d_leg,
        "drums_diverse_total": d_div,
        "drums_diverse_macro": d_mac,
        "drums_diverse_micro": d_mic,
        "drums_diverse_ft": d_ft,
        "pleymo_toms": pleymo_toms,
        "guitar_legacy_score": g_leg,
        "guitar_diverse_score": g_div,
    }
    report = {"dev_guitar": dev_results, "blind_slices": blind_slices, "summary": summary}
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== PHASE 1 BLIND SUMMARY ===\n{json.dumps(summary, indent=2)}", flush=True)

    vp.update_phase(
        1,
        status="done",
        pct=100.0,
        detail=f"Completa · Guitar ganador={best_gtr_mode} | Drums Div={d_div:.4f} | Guitar Div={g_div:.4f}",
        substep="Fase 1 finalizada · pasando a Fase 2 (YourMT3+)",
        metrics_key="v8_phase1",
        metrics_val=summary,
        log_msg=f"Fase 1 COMPLETA: ganador guitarra={best_gtr_mode} · Drums Diverse={d_div:.4f} (Micro={d_mic:.4f}, FT={d_ft:.4f}, Pleymo={pleymo_toms}) · Guitar Diverse={g_div:.4f}",
    )


if __name__ == "__main__":
    main()
