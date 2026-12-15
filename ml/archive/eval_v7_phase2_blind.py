"""Frozen 4-slice Blind Test Verification for Phase 2 Drums V7 & Guitar V7."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

from chart_builder import SURGICAL_DRUM_THRESHOLDS
from config import CHECKPOINTS_DIR, NUM_CLASSES
from eval_v7_phase2_tune import (
    DEFAULT_CACHE_DIR,
    DEFAULT_P1_TUNE,
    DEFAULT_P2_CACHE_DIR,
    decode_drum_hits_p2,
    eval_drums_p2_cfg,
    eval_guitar_p2_cfg,
    load_p2_slice,
)
from guitar_decoder import _SHARP_CQT_CACHE
from chart_builder import hits_to_class_times

DEFAULT_P2_TUNE = Path(
    r"C:\Users\santi\.gemini\antigravity\brain\08ea58dc-1843-4431-89e6-af144cca4a8c\scratch\v7_phase2_tune.json"
)
DEFAULT_OUT_REPORT = CHECKPOINTS_DIR / "v7_phase2_report.json"
BLIND_SLICES = ("test_rb_legacy", "test_rb_diverse", "test_comm_legacy", "test_comm_diverse")


def main() -> None:
    parser = argparse.ArgumentParser(description="Frozen 4-slice Blind Verification for Phase 2 V7")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--p2-cache-dir", type=Path, default=DEFAULT_P2_CACHE_DIR)
    parser.add_argument("--p1-tune", type=Path, default=DEFAULT_P1_TUNE)
    parser.add_argument("--p2-tune", type=Path, default=DEFAULT_P2_TUNE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_REPORT)
    args = parser.parse_args()

    index = json.loads((args.cache_dir / "index.json").read_text(encoding="utf-8"))
    p1_tune = json.loads(args.p1_tune.read_text(encoding="utf-8"))
    p2_tune = json.loads(args.p2_tune.read_text(encoding="utf-8"))

    v6_cw = [(0.35, 0.35, 0.30, 0.0) if ci in (0, 4, 6) else (0.40, 0.60, 0.0, 0.0) for ci in range(NUM_CLASSES)]
    d_stages = [
        ("drums_v6_prod_hits", {"class_weights": v6_cw, "thresholds": list(SURGICAL_DRUM_THRESHOLDS), "use_ds_in_d1": True, "use_cymbal_viterbi": False}),
        ("drums_v7_p1_cons", p2_tune["drums_p1_cons"]),
        ("drums_v7_p1_disambig", p2_tune["drums_p1_disambig"]),
        ("drums_v7_p2_no_disambig", p2_tune["drums_p2_no_disambig"]),
        ("drums_v7_p2_full", p2_tune["drums_p2_full"]),
    ]

    g_ab_by_name = {rec["name"]: rec["cfg"] for rec in p1_tune["guitar_ablations"]}
    g_v6_base = dict(g_ab_by_name["v6_prod"])
    g_stages = [
        ("guitar_v6_prod", g_v6_base),
        ("guitar_v7_p1_split_sm", p2_tune["guitar_p1_split_sm"]),
        ("guitar_v7_p2_ens_only", p2_tune["guitar_p2_ens_only"]),
        ("guitar_v7_p2_full", p2_tune["guitar_p2_full"]),
    ]

    report: dict = {"slices": {}, "summary": {}}
    pleymo_sid = next((sid for sid in index["test_rb_legacy"] if "pleymo" in sid.lower()), None)
    pleymo_it = load_p2_slice(args.cache_dir, args.p2_cache_dir, [pleymo_sid])[0] if pleymo_sid else None

    for sk in BLIND_SLICES:
        items = load_p2_slice(args.cache_dir, args.p2_cache_dir, index[sk])
        print(f"\n=== BLIND SLICE: {sk} ({len(items)} songs) ===", flush=True)
        s_rep = {}
        for d_name, d_cfg in d_stages:
            dr = eval_drums_p2_cfg(items, d_cfg)
            s_rep[d_name] = dr
            ft = dr["per_class"]["floor_tom"]["f1"]
            print(
                f"  {d_name:24s} | Total={dr['total']:.4f} | Mac={dr['macro_f1']:.4f} | Mic={dr['micro_f1']:.4f} | FT={ft:.4f}",
                flush=True,
            )
        pc = " | ".join(
            f"{cn}:{s_rep['drums_v6_prod_hits']['per_class'][cn]['f1']:.3f}->{s_rep['drums_v7_p2_full']['per_class'][cn]['f1']:.3f}"
            for cn in s_rep["drums_v6_prod_hits"]["per_class"]
        )
        print(f"  Drums V6->P2_full: {pc}", flush=True)

        for g_name, g_cfg in g_stages:
            gr = eval_guitar_p2_cfg(items, g_cfg)
            s_rep[g_name] = gr
            print(
                f"  {g_name:24s} | Score={gr['score']:.4f} | On={gr['onset_f1']:.4f} | Ch={gr['chord_f1']:.4f} | "
                f"Dir={gr['dir_acc']:.4f} | Su={gr['sustain_f1']:.4f} | Jacc={gr['fret_jaccard']:.4f}",
                flush=True,
            )
        report["slices"][sk] = s_rep
        del items
        _SHARP_CQT_CACHE.clear()
        gc.collect()

    if pleymo_it is not None:
        pleymo_res = {}
        for d_name, d_cfg in d_stages:
            hits = decode_drum_hits_p2(pleymo_it, d_cfg)
            cls_t = hits_to_class_times(hits)
            pleymo_res[d_name] = int(sum(len(cls_t[c]) for c in (3, 5, 7)))
        report["pleymo_toms"] = pleymo_res
        print(f"\n[Pleymo Toms <= 80] {pleymo_res}", flush=True)

    # Aggregate Diverse & Legacy Means for crisp comparison
    sl = report["slices"]
    d_sum = {}
    for d_name, _ in d_stages:
        leg = 0.5 * (sl["test_rb_legacy"][d_name]["total"] + sl["test_comm_legacy"][d_name]["total"])
        div = 0.5 * (sl["test_rb_diverse"][d_name]["total"] + sl["test_comm_diverse"][d_name]["total"])
        div_mac = 0.5 * (sl["test_rb_diverse"][d_name]["macro_f1"] + sl["test_comm_diverse"][d_name]["macro_f1"])
        div_mic = 0.5 * (sl["test_rb_diverse"][d_name]["micro_f1"] + sl["test_comm_diverse"][d_name]["micro_f1"])
        div_ft = 0.5 * (sl["test_rb_diverse"][d_name]["per_class"]["floor_tom"]["f1"] + sl["test_comm_diverse"][d_name]["per_class"]["floor_tom"]["f1"])
        d_sum[d_name] = {
            "legacy_mean": round(leg, 4),
            "diverse_mean": round(div, 4),
            "diverse_macro": round(div_mac, 4),
            "diverse_micro": round(div_mic, 4),
            "diverse_ft": round(div_ft, 4),
            "pleymo_toms": report.get("pleymo_toms", {}).get(d_name),
        }

    g_sum = {}
    for g_name, _ in g_stages:
        leg = 0.5 * (sl["test_rb_legacy"][g_name]["score"] + sl["test_comm_legacy"][g_name]["score"])
        div = 0.5 * (sl["test_rb_diverse"][g_name]["score"] + sl["test_comm_diverse"][g_name]["score"])
        g_sum[g_name] = {"legacy_mean": round(leg, 4), "diverse_mean": round(div, 4)}

    report["summary"] = {"drums": d_sum, "guitar": g_sum}
    print("\n=== AGGREGATE BLIND SUMMARY ===")
    for k, v in d_sum.items():
        print(f"  {k:24s} -> {v}")
    for k, v in g_sum.items():
        print(f"  {k:24s} -> {v}")

    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 2 blind report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
