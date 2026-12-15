"""Phase 1b (V10): Dev calibration + Frozen 4-Slice Blind verification of V10 Hybrid Guitar (V8 + Fretformer 2)."""
from __future__ import annotations

import gc
import json
from pathlib import Path
import time

import numpy as np

from chart_builder import blend_guitar_v7_split_heads, make_sec_converter, make_tick_converter
from config import CHECKPOINTS_DIR, ML_ROOT
from eval_v4_benchmark import _score_g
from eval_v5_benchmark import _with_sustain_flag
from eval_v8_phase1 import BLIND_SLICES, DEFAULT_V8_BENCH_DIR, V7_GUITAR_DEC_CFG
from eval_v9_tune_and_blind import load_v9_slice
from fretformer_v2 import (
    FretformerV2,
    decode_fretformer_structure,
    decode_fretformer_tokens,
    events_to_ch_notes,
)
from guitar_decoder import _SHARP_CQT_CACHE, _score_matched_guitar_pairs, decode_guitar_ensemble_probs
from guitar_v10_hybrid import (
    blend_v8_with_fretformer_probs,
    fretformer_notes_to_probs27,
    transfer_fretformer_human_annotations,
)
from v8_limits import apply_resource_limits
import v10_progress as vp
from yourmt3_transcriber import fuse_ymt3_and_bp_notes

V10_CACHE_DIR = ML_ROOT / "data_v8_ext4" / "v10_bench_cache"
REPORT_OUT = CHECKPOINTS_DIR / "v10_guitar_hybrid_report.json"


def ensure_ff2_notes_cached(sids: list[str], metas: dict[str, dict]) -> dict[str, dict]:
    """Decode & cache Fretformer 2 Expert notes/solos/sections (T=0.95, top_p=0.98) once per song."""
    ff = None
    out: dict[str, dict] = {}
    todo = [sid for sid in sids if not (V10_CACHE_DIR / f"{sid}_ff2_notes.json").is_file()]
    if todo:
        ff = FretformerV2()
        for i, sid in enumerate(todo, 1):
            mp = V10_CACHE_DIR / f"{sid}_ff2_ht.npz"
            with np.load(mp) as z:
                bmel = z["beat_mel"].astype(np.float32)
                nb = int(z["n_beats"])
            enc = ff.encode(bmel, np.ones((1, nb), dtype=bool))
            toks = ff.generate_tokens(enc, n_beats=nb, difficulty="expert", temperature=0.95, top_p=0.98, seed=20260609)
            evs = decode_fretformer_tokens(toks)
            solos, secs = decode_fretformer_structure(toks)
            bt = np.asarray(metas[sid]["beats"], dtype=np.float64)
            notes = events_to_ch_notes(evs, bt[: nb + 1])
            payload = {"notes": notes, "solos": solos, "sections": secs}
            (V10_CACHE_DIR / f"{sid}_ff2_notes.json").write_text(json.dumps(payload), encoding="utf-8")
            print(f"  [FF2 cache {i}/{len(todo)}] {sid}: {len(notes)} notes, {len(solos)} solos, {len(secs)} secs", flush=True)
    for sid in sids:
        out[sid] = json.loads((V10_CACHE_DIR / f"{sid}_ff2_notes.json").read_text(encoding="utf-8"))
    return out


def eval_hybrid_slice(items: list[dict], ff_map: dict[str, dict], cfg: dict) -> dict:
    preds, refs = [], []
    dec_cfg = dict(V7_GUITAR_DEC_CFG)
    dec_cfg.update(cfg.get("dec_overrides", {}))
    w_on = float(cfg.get("w_on", 0.0))
    w_su = float(cfg.get("w_su", 0.0))
    w_ch = float(cfg.get("w_ch", 0.0))
    w_st = float(cfg.get("w_st", 0.0))
    w_d7 = float(cfg.get("w_d7", 0.0))
    attr_r = int(cfg.get("attr_radius", 5))
    post_ch_adopt = bool(cfg.get("post_chord_adopt", False))

    for it in items:
        meta = it["meta"]
        sid = meta["id"]
        p_g1 = it["p_g1"]
        n23 = min(len(it["p_g2"]), len(it["p_g3"]))
        p23 = (0.40 * it["p_g2"][:n23] + 0.60 * it["p_g3"][:n23]).astype(np.float32)
        n_all = min(len(p23), len(it["p_g4"]), len(it["p_g6"]), len(it["p_g7"]), len(it["v5_on"]), len(p_g1))
        p2_s = blend_guitar_v7_split_heads(
            p23[:n_all], it["p_g4"][:n_all], it["p_g6"][:n_all], p7=it["p_g7"][:n_all]
        )
        p1_s = p_g1[:n_all].copy()
        p1_s[:, 0] = 0.85 * p1_s[:, 0] + 0.15 * it["v5_on"][:n_all]
        p2_s[:, 0] = 0.85 * p2_s[:, 0] + 0.15 * it["v5_on"][:n_all]

        ff_notes = ff_map[sid]["notes"]
        if any(w > 0 for w in (w_on, w_su, w_ch, w_st, w_d7)):
            ff_p, ff_m = fretformer_notes_to_probs27(ff_notes, target_frames=n_all, attr_radius=attr_r)
            p1_s, p2_s = blend_v8_with_fretformer_probs(
                p1_s, p2_s, ff_p, ff_m, w_on=w_on, w_su=w_su, w_ch=w_ch, w_st=w_st, w_d7=w_d7
            )

        notes_use = fuse_ymt3_and_bp_notes(it["ymt3_notes"], it["bp_notes"], 1.0, 0.35)
        beats = meta["beats"]
        dec_notes = decode_guitar_ensemble_probs(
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
        dec_notes = transfer_fretformer_human_annotations(dec_notes, ff_notes)

        # Optional post-decode chord/fret adoption when FF2 has an exact matched note within 45ms
        if post_ch_adopt and ff_notes:
            ff_t = np.asarray([float(x["t"]) for x in ff_notes], dtype=np.float64)
            for n in dec_notes:
                t = float(n["t"])
                ix = int(np.searchsorted(ff_t, t))
                best_j, best_dt = None, 0.046
                for j in (ix - 1, ix, ix + 1):
                    if 0 <= j < len(ff_t) and abs(ff_t[j] - t) < best_dt:
                        best_dt = abs(ff_t[j] - t)
                        best_j = j
                if best_j is not None:
                    ff_lanes = [int(f) for f in ff_notes[best_j].get("lanes", []) if 0 <= int(f) <= 4]
                    if len(ff_lanes) >= 2 and len(n["lanes"]) == 1:
                        # Adopt Fretformer 2's chord shape (keeps root close to musical voicing)
                        n["lanes"] = sorted(set(ff_lanes))

        preds.append(dec_notes)
        refs.append(meta["guitar_refs"])

    res = _score_matched_guitar_pairs(_with_sustain_flag(preds), refs)
    res["score"] = _score_g(res)
    return res


def main() -> None:
    apply_resource_limits(cpu_threads=4, vram_fraction=0.40, nice_delta=15)
    index = json.loads((DEFAULT_V8_BENCH_DIR / "index.json").read_text(encoding="utf-8"))
    dev_sids = list(index["dev_rb"]) + list(index["dev_comm"])
    blind_sids = [sid for sk in BLIND_SLICES for sid in index[sk]]
    all_sids = list(dict.fromkeys(dev_sids + blind_sids))
    metas = {sid: json.loads((DEFAULT_V8_BENCH_DIR / f"{sid}.json").read_text(encoding="utf-8")) for sid in all_sids}

    print("[Guitar V10 Hybrid] Ensuring Fretformer 2 decoded notes cached on Dev...", flush=True)
    ff_dev = ensure_ff2_notes_cached(dev_sids, metas)
    dev_rb = load_v9_slice(DEFAULT_V8_BENCH_DIR, index["dev_rb"])
    dev_cm = load_v9_slice(DEFAULT_V8_BENCH_DIR, index["dev_comm"])

    cands = [
        ("v8_prod_ref",       {"w_on": 0.0,  "w_su": 0.0,  "w_ch": 0.0,  "w_st": 0.0,  "w_d7": 0.0}),
        ("hyb_ch45",          {"w_on": 0.0,  "w_su": 0.0,  "w_ch": 0.45, "w_st": 0.0,  "w_d7": 0.0}),
        ("hyb_ch70",          {"w_on": 0.0,  "w_su": 0.0,  "w_ch": 0.70, "w_st": 0.0,  "w_d7": 0.0}),
        ("hyb_ch60_st25_d25", {"w_on": 0.0,  "w_su": 0.0,  "w_ch": 0.60, "w_st": 0.25, "w_d7": 0.25}),
        ("hyb_full_med",      {"w_on": 0.15, "w_su": 0.15, "w_ch": 0.65, "w_st": 0.30, "w_d7": 0.30}),
        ("hyb_full_strong",   {"w_on": 0.20, "w_su": 0.20, "w_ch": 0.80, "w_st": 0.40, "w_d7": 0.40}),
        ("hyb_post_ch_adopt", {"w_on": 0.10, "w_su": 0.10, "w_ch": 0.60, "w_st": 0.25, "w_d7": 0.25, "post_chord_adopt": True}),
    ]
    dev_log = {}
    best_name, best_cfg, best_sc = None, None, -1.0
    for name, cfg in cands:
        r1 = eval_hybrid_slice(dev_rb, ff_dev, cfg)
        r2 = eval_hybrid_slice(dev_cm, ff_dev, cfg)
        sc = round(0.5 * (r1["score"] + r2["score"]), 4)
        ch = round(0.5 * (r1["chord_f1"] + r2["chord_f1"]), 4)
        on = round(0.5 * (r1["onset_f1"] + r2["onset_f1"]), 4)
        dr = round(0.5 * (r1["dir_acc"] + r2["dir_acc"]), 4)
        jc = round(0.5 * (r1["fret_jaccard"] + r2["fret_jaccard"]), 4)
        dev_log[name] = {"mean": sc, "rb": r1["score"], "cm": r2["score"], "on": on, "ch": ch, "dir": dr, "jacc": jc, "cfg": cfg}
        print(f"  [DEV GtrHyb {name:18s}] mean={sc:.4f} (rb={r1['score']:.4f}, cm={r2['score']:.4f}) | On={on:.4f} Ch={ch:.4f} Dir={dr:.4f} Jacc={jc:.4f}", flush=True)
        if sc > best_sc:
            best_sc, best_name, best_cfg = sc, name, cfg

    _SHARP_CQT_CACHE.clear()
    gc.collect()

    print(f"\n>>> DEV GUITAR HYBRID WINNER: {best_name} (mean={best_sc:.4f}) <<<", flush=True)
    ff_all = ensure_ff2_notes_cached(all_sids, metas)

    blind_res = {}
    for sk in BLIND_SLICES:
        items = load_v9_slice(DEFAULT_V8_BENCH_DIR, index[sk])
        gr = eval_hybrid_slice(items, ff_all, best_cfg)
        blind_res[sk] = gr
        print(
            f"[BLIND GtrHyb {sk:18s}] score={gr['score']:.4f} | On={gr['onset_f1']:.4f} Ch={gr['chord_f1']:.4f} "
            f"Su={gr['sustain_f1']:.4f} Dir={gr['dir_acc']:.4f} Jacc={gr['fret_jaccard']:.4f}",
            flush=True,
        )
        _SHARP_CQT_CACHE.clear()
        gc.collect()

    g_leg = round(0.5 * (blind_res["test_rb_legacy"]["score"] + blind_res["test_comm_legacy"]["score"]), 4)
    g_div = round(0.5 * (blind_res["test_rb_diverse"]["score"] + blind_res["test_comm_diverse"]["score"]), 4)
    g_ch = round(0.5 * (blind_res["test_rb_diverse"]["chord_f1"] + blind_res["test_comm_diverse"]["chord_f1"]), 4)
    g_on = round(0.5 * (blind_res["test_rb_diverse"]["onset_f1"] + blind_res["test_comm_diverse"]["onset_f1"]), 4)
    g_dir = round(0.5 * (blind_res["test_rb_diverse"]["dir_acc"] + blind_res["test_comm_diverse"]["dir_acc"]), 4)
    g_jacc = round(0.5 * (blind_res["test_rb_diverse"]["fret_jaccard"] + blind_res["test_comm_diverse"]["fret_jaccard"]), 4)

    summary = {
        "best_dev_name": best_name,
        "best_dev_score": best_sc,
        "best_cfg": best_cfg,
        "guitar_legacy_score": g_leg,
        "guitar_diverse_score": g_div,
        "guitar_diverse_onset_f1": g_on,
        "guitar_diverse_chord_f1": g_ch,
        "guitar_diverse_dir_acc": g_dir,
        "guitar_diverse_fret_jaccard": g_jacc,
        "v8_prod_diverse": 0.7018,
        "v8_prod_legacy": 0.6812,
        "v7_prod_diverse": 0.7165,
        "promote_hybrid_guitar": bool(g_div > 0.7018 and g_leg >= 0.6800),
    }
    REPORT_OUT.write_text(json.dumps({"dev": dev_log, "blind_slices": blind_res, "summary": summary}, indent=2), encoding="utf-8")
    print(f"\n=== V10 HYBRID GUITAR SUMMARY ===\n{json.dumps(summary, indent=2)}", flush=True)

    # Update live dashboard metrics with verified Guitar Hybrid if it beat V8!
    st = vp.load_status()
    v10m = dict(st.get("metrics", {}).get("v10_final") or {})
    if summary["promote_hybrid_guitar"]:
        v10m["guitar_diverse_score"] = g_div
        v10m["guitar_legacy_score"] = g_leg
    vp.update_phase(
        1,
        status="done",
        pct=100.0,
        detail=f"COMPLETA · Híbrido V8+Fretformer 2: Blind Div={g_div*100:.2f}% (vs V8 70.18%, V7 71.65%) | Leg={g_leg*100:.2f}% (Ch={g_ch*100:.1f}%)",
        metrics_key="v10_final",
        metrics_val=v10m,
        log_msg=f"Híbrido Guitarra V10 ({best_name}): Blind Div={g_div*100:.2f}% (vs V8 70.18%), Leg={g_leg*100:.2f}% (vs 68.12%) | On={g_on*100:.1f}% Ch={g_ch*100:.1f}% Dir={g_dir*100:.1f}%",
        write_md=True,
    )


if __name__ == "__main__":
    main()
