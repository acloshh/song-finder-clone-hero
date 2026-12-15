"""Phase 2: Run YourMT3+ on V8 benchmark cache, tune guitar integration on Dev, and evaluate Frozen 4-slice Blind."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time

import numpy as np

from chart_builder import (
    V7_GUITAR_HEAD_WEIGHTS,
    blend_guitar_v7_split_heads,
    make_sec_converter,
    make_tick_converter,
)
from config import CHECKPOINTS_DIR, FPS, ML_ROOT, SAMPLE_RATE
from device_utils import get_torch_device_str
from eval_v4_benchmark import _score_g
from eval_v5_benchmark import _with_sustain_flag
from eval_v8_phase1 import BLIND_SLICES, DEFAULT_V8_BENCH_DIR, V7_GUITAR_DEC_CFG
from guitar_decoder import _SHARP_CQT_CACHE, _score_matched_guitar_pairs, decode_guitar_ensemble_probs
from v8_limits import apply_resource_limits, gpu_cooldown
import v8_progress as vp
from yourmt3_transcriber import (
    fuse_ymt3_and_bp_notes,
    notes_to_pianoroll_128,
    preload_yourmt3,
    transcribe_guitar_yourmt3,
    unload_yourmt3,
)

DEFAULT_P1_REPORT = CHECKPOINTS_DIR / "v8_phase1_report.json"
DEFAULT_OUT = CHECKPOINTS_DIR / "v8_phase2_report.json"


def load_guitar_items_p2(cache_dir: Path, sids: list[str], gtr_mode: str) -> list[dict]:
    items = []
    for sid in sids:
        npz_p = cache_dir / f"{sid}.npz"
        json_p = cache_dir / f"{sid}.json"
        if not npz_p.is_file() or not json_p.is_file():
            continue
        meta = json.loads(json_p.read_text(encoding="utf-8"))
        with np.load(npz_p) as z:
            item = {
                "meta": meta,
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
        items.append(item)
    return items


def eval_guitar_cfg_p2(items: list[dict], note_mode: str, dec_overrides: dict | None = None) -> dict:
    dec_cfg = dict(V7_GUITAR_DEC_CFG)
    if dec_overrides:
        dec_cfg.update(dec_overrides)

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

        if note_mode == "bp":
            notes_use = it["bp_notes"]
        elif note_mode == "ymt3":
            notes_use = it["ymt3_notes"]
        elif note_mode == "fuse_100_55":
            notes_use = fuse_ymt3_and_bp_notes(it["ymt3_notes"], it["bp_notes"], ymt3_weight=1.0, bp_weight=0.55)
        elif note_mode == "fuse_100_35":
            notes_use = fuse_ymt3_and_bp_notes(it["ymt3_notes"], it["bp_notes"], ymt3_weight=1.0, bp_weight=0.35)
        elif note_mode == "fuse_75_100":
            notes_use = fuse_ymt3_and_bp_notes(it["ymt3_notes"], it["bp_notes"], ymt3_weight=0.75, bp_weight=1.0)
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
    parser = argparse.ArgumentParser(description="Phase 2 YourMT3+ Benchmark & Evaluation")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_V8_BENCH_DIR)
    parser.add_argument("--p1-report", type=Path, default=DEFAULT_P1_REPORT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    apply_resource_limits(cpu_threads=4, vram_fraction=0.68, nice_delta=15)

    p1 = json.loads(args.p1_report.read_text(encoding="utf-8"))
    gtr_mode = p1["summary"]["best_guitar_mode"]
    index = json.loads((args.cache_dir / "index.json").read_text(encoding="utf-8"))

    unique_ids: list[str] = []
    seen: set[str] = set()
    for sk in ("dev_rb", "dev_comm", "test_rb_legacy", "test_rb_extra", "test_comm_legacy", "test_comm_diverse"):
        for sid in index.get(sk, []):
            if sid not in seen:
                seen.add(sid)
                unique_ids.append(sid)

    vp.update_phase(
        2,
        status="running",
        pct=5.0,
        detail=f"Cargando YourMT3+ (YPTF.MoE+Multi) para stem '{gtr_mode}'",
        substep="Transcribiendo guitarra de 28 temas con YourMT3+ en RX 6600 ROCm...",
        item_cur=0,
        item_total=len(unique_ids),
        log_msg=f"Iniciando Fase 2: transcripción YourMT3+ sobre stem '{gtr_mode}' en {len(unique_ids)} temas",
    )

    dev = get_torch_device_str()
    if not preload_yourmt3(device=dev):
        raise RuntimeError("Failed to preload YourMT3+")

    ymt3_key = f"ymt3_notes_{gtr_mode}"
    times: list[float] = []
    for i, sid in enumerate(unique_ids, 1):
        json_p = args.cache_dir / f"{sid}.json"
        npz_p = args.cache_dir / f"{sid}.npz"
        meta = json.loads(json_p.read_text(encoding="utf-8"))
        roll_p = args.cache_dir / f"{sid}_ymt3_roll_{gtr_mode}.npz"
        if ymt3_key not in meta or not roll_p.is_file():
            t0 = time.perf_counter()
            with np.load(npz_p) as z:
                lead_mono = z[f"lead_{gtr_mode}"].astype(np.float32)
                t_frames = int(z[f"p_g6_{gtr_mode}"].shape[0])
            notes = transcribe_guitar_yourmt3(lead_mono, sr=SAMPLE_RATE, device=dev, isolated_guitar_stem=True)
            roll = notes_to_pianoroll_128(notes, target_frames=t_frames, fps=FPS).astype(np.float16)
            np.savez(roll_p, ymt3_roll=roll)
            meta[ymt3_key] = notes
            json_p.write_text(json.dumps(meta), encoding="utf-8")
            dt = time.perf_counter() - t0
            times.append(dt)
            print(f"  [YourMT3+ {i}/{len(unique_ids)}] {meta['artist']} - {meta['name']}: {len(notes)} notes in {dt:.1f}s", flush=True)
            del lead_mono, roll
            gpu_cooldown(1.2)
        else:
            print(f"  [YourMT3+ {i}/{len(unique_ids)}] {sid}: resumed ({len(meta[ymt3_key])} notes)", flush=True)

        avg = sum(times) / len(times) if times else 6.0
        vp.update_phase(
            2,
            pct=5.0 + 70.0 * (i / len(unique_ids)),
            detail=f"YourMT3+ transcripción ({i}/{len(unique_ids)})",
            substep=f"YourMT3+: {meta['artist']} - {meta['name']}",
            item_cur=i,
            item_total=len(unique_ids),
            eta_sec=avg * (len(unique_ids) - i),
            write_md=(i % 7 == 0 or i == len(unique_ids)),
        )

    unload_yourmt3()

    # 2. Tune YourMT3+ integration strictly on DEV slices
    vp.update_phase(2, pct=78.0, detail="Ajustando fusión YourMT3+ en Dev", substep="Evaluando variantes YourMT3+ vs Basic Pitch en Dev...")
    dev_rb = load_guitar_items_p2(args.cache_dir, index["dev_rb"], gtr_mode)
    dev_cm = load_guitar_items_p2(args.cache_dir, index["dev_comm"], gtr_mode)

    candidates = [
        ("bp_only", "bp", {}),
        ("ymt3_only", "ymt3", {}),
        ("ymt3_strong_dir", "ymt3", {"w_pitch_dir": 0.40, "w_pitch_anchor": 0.24, "chord_bp_boost": 0.08}),
        ("fuse_100_55", "fuse_100_55", {}),
        ("fuse_100_55_strong", "fuse_100_55", {"w_pitch_dir": 0.40, "w_pitch_anchor": 0.22, "chord_bp_boost": 0.07}),
        ("fuse_100_35", "fuse_100_35", {}),
        ("fuse_75_100", "fuse_75_100", {}),
    ]
    dev_table = {}
    for cname, nmode, ov in candidates:
        r_rb = eval_guitar_cfg_p2(dev_rb, nmode, ov)
        r_cm = eval_guitar_cfg_p2(dev_cm, nmode, ov)
        mean_sc = round(0.5 * (r_rb["score"] + r_cm["score"]), 4)
        dev_table[cname] = {
            "note_mode": nmode,
            "overrides": ov,
            "dev_rb": r_rb,
            "dev_comm": r_cm,
            "dev_mean": mean_sc,
        }
        print(
            f"  [DEV P2 {cname:20s}] mean={mean_sc:.4f} (rb={r_rb['score']:.4f}, cm={r_cm['score']:.4f} | "
            f"ch={0.5*(r_rb['chord_f1']+r_cm['chord_f1']):.4f} dir={0.5*(r_rb['dir_acc']+r_cm['dir_acc']):.4f} "
            f"jacc={0.5*(r_rb['fret_jaccard']+r_cm['fret_jaccard']):.4f} exact={0.5*(r_rb['fret_exact']+r_cm['fret_exact']):.4f})",
            flush=True,
        )
    _SHARP_CQT_CACHE.clear()
    gc.collect()

    best_name = max(dev_table.keys(), key=lambda k: dev_table[k]["dev_mean"])
    best_cfg = dev_table[best_name]
    print(f"\n>>> DEV WINNER Phase 2: {best_name} (dev_mean={best_cfg['dev_mean']:.4f})", flush=True)

    # 3. Evaluate winner on Frozen 4-slice Blind Test
    blind_guitar = {}
    for sk in BLIND_SLICES:
        items = load_guitar_items_p2(args.cache_dir, index[sk], gtr_mode)
        gr = eval_guitar_cfg_p2(items, best_cfg["note_mode"], best_cfg["overrides"])
        blind_guitar[sk] = gr
        print(
            f"  [BLIND P2 {sk:18s}] Score={gr['score']:.4f} | On={gr['onset_f1']:.4f} | Ch={gr['chord_f1']:.4f} | "
            f"Dir={gr['dir_acc']:.4f} | Su={gr['sustain_f1']:.4f} | Jacc={gr['fret_jaccard']:.4f} | Exact={gr['fret_exact']:.4f}",
            flush=True,
        )
        _SHARP_CQT_CACHE.clear()
        gc.collect()

    g_leg = round(0.5 * (blind_guitar["test_rb_legacy"]["score"] + blind_guitar["test_comm_legacy"]["score"]), 4)
    g_div = round(0.5 * (blind_guitar["test_rb_diverse"]["score"] + blind_guitar["test_comm_diverse"]["score"]), 4)

    summary = dict(p1["summary"])
    summary.update({
        "best_p2_variant": best_name,
        "best_p2_note_mode": best_cfg["note_mode"],
        "best_p2_overrides": best_cfg["overrides"],
        "guitar_legacy_score": g_leg,
        "guitar_diverse_score": g_div,
        "ymt3_mean_sec_per_song": round(float(np.mean(times)), 2) if times else None,
    })
    report = {"dev_candidates": dev_table, "blind_guitar": blind_guitar, "summary": summary}
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== PHASE 2 BLIND SUMMARY ===\n{json.dumps(summary, indent=2)}", flush=True)

    vp.update_phase(
        2,
        status="done",
        pct=100.0,
        detail=f"Completa · {best_name} | Guitar Div={g_div:.4f} (Leg={g_leg:.4f})",
        substep="Fase 2 finalizada · pasando a Fase 3 (caché real + CQT Toms + entrenamiento V8)",
        metrics_key="v8_phase2",
        metrics_val=summary,
        log_msg=f"Fase 2 COMPLETA: ganador={best_name} · Guitar Diverse={g_div:.4f}, Legacy={g_leg:.4f}",
    )


if __name__ == "__main__":
    main()
