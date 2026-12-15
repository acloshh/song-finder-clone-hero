"""Phase 2 (V10): Cross-Architecture Pro Drums Benchmark — YourMT3+ Drums + STRUM (V14 + Phase3 + Two-Pass Ensemble) + V8."""
from __future__ import annotations

import gc
import json
from pathlib import Path
import time

import numpy as np
from scipy.signal import find_peaks
import torch

from chart_builder import (
    V7_DRUM_CLASS_WEIGHTS,
    V7_DRUM_DECODER_CFG,
    V7_DRUM_THRESHOLDS,
    blend_drums_v7_quad,
    hits_to_class_times,
    normalize_loudness_stereo,
    probs_to_hits,
)
from config import CHECKPOINTS_DIR, FPS, ML_ROOT, NUM_CLASSES, SAMPLE_RATE
from device_utils import get_ort_providers, get_torch_device_str
from eval_v7_tune import evaluate_drum_hits
from eval_v8_phase1 import BLIND_SLICES, DEFAULT_V8_BENCH_DIR
from eval_v9_tune_and_blind import load_v9_slice
from pro_separator import separate_roformer_6s, unload_separator_models
from strum_drums import (
    STRUM_DIR,
    _build_two_stage_model,
    classify_onsets_strum_two_pass,
    infer_strum_v14_and_phase3_probs,
    load_strum_onset_classifiers,
)
from tom_cqt_model import refine_probs_with_tom_cqt
from v8_limits import apply_resource_limits, gpu_cooldown, make_safe_ort_session
from v8_utils import load_song_mix_linux
import v10_progress as vp
from yourmt3_transcriber import (
    preload_yourmt3,
    transcribe_drums_yourmt3,
    unload_yourmt3,
    ymt3_drum_hits_to_probs,
)

V10_CACHE_DIR = ML_ROOT / "data_v8_ext4" / "v10_bench_cache"
REPORT_OUT = CHECKPOINTS_DIR / "v10_phase2_drums_sota_report.json"
CLS = ("kick", "snare", "hihat", "tom1", "ride", "tom2", "crash", "floor_tom")


def _onset_probs_to_frame_curve(
    onset_times_sec: np.ndarray,
    onset_probs_n8: np.ndarray,
    target_frames: int,
    fps: float = FPS,
    sigma_frames: float = 1.25,
) -> np.ndarray:
    out = np.zeros((target_frames, 8), dtype=np.float32)
    rad = int(np.ceil(3.0 * sigma_frames))
    for t_s, pr in zip(onset_times_sec, onset_probs_n8):
        f0 = int(round(float(t_s) * fps))
        for df in range(-rad, rad + 1):
            fi = f0 + df
            if 0 <= fi < target_frames:
                g = float(np.exp(-0.5 * (df / sigma_frames) ** 2))
                out[fi] = np.maximum(out[fi], pr * g)
    return out


def extract_and_cache_sota_drums(all_sids: list[str], by_id: dict[str, dict]) -> None:
    """Cache BS-Roformer drums stem + YourMT3+ Drums + STRUM V14/Phase3/OnsetEnsemble for all 28 songs."""
    V10_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dev = get_torch_device_str()

    # Step A: Ensure BS-Roformer mono drums wavs are cached (tiny float16 npz, ~4 MB/song)
    todo_ro = [sid for sid in all_sids if not (V10_CACHE_DIR / f"{sid}_ro_drums.npz").is_file()]
    if todo_ro:
        vp.update_phase(
            2,
            status="running",
            pct=2.0,
            detail=f"Separando stems BS-Roformer Drums ({len(all_sids)-len(todo_ro)}/{len(all_sids)})",
            substep="Extrayendo stems BS-Roformer-SW Drums para YourMT3+ y STRUM...",
            item_cur=len(all_sids) - len(todo_ro),
            item_total=len(all_sids),
        )
        t0 = time.perf_counter()
        for i, sid in enumerate(todo_ro, 1):
            stereo = normalize_loudness_stereo(load_song_mix_linux(by_id[sid], target_sr=SAMPLE_RATE), sr=SAMPLE_RATE)
            ro = separate_roformer_6s(stereo, sr=SAMPLE_RATE)
            dm = ro["drums"].mean(axis=0).astype(np.float32)
            np.savez_compressed(V10_CACHE_DIR / f"{sid}_ro_drums.npz", drums_mono=dm.astype(np.float16))
            del stereo, ro, dm
            done = len(all_sids) - len(todo_ro) + i
            el = time.perf_counter() - t0
            vp.update_phase(
                2,
                pct=2.0 + 35.0 * (done / len(all_sids)),
                detail=f"BS-Roformer Drums ({done}/{len(all_sids)})",
                substep=f"BS-Roformer Drums: {by_id[sid]['artist']} - {by_id[sid]['name']}",
                item_cur=done,
                item_total=len(all_sids),
                eta_sec=(el / i) * (len(todo_ro) - i),
                write_md=(i % 5 == 0 or i == len(todo_ro)),
            )
            gpu_cooldown(0.4)
        unload_separator_models()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Step B: Run YourMT3+ Drums on all 28 songs (Transformer MoE architecture)
    todo_ym = [sid for sid in all_sids if not (V10_CACHE_DIR / f"{sid}_ymt3_drums.npz").is_file()]
    if todo_ym:
        vp.update_phase(
            2,
            pct=38.0,
            detail=f"Corriendo YourMT3+ Drums (Transformer MoE) ({len(all_sids)-len(todo_ym)}/{len(all_sids)})",
            substep="Transcribiendo batería con YourMT3+ MoE Transformer...",
            item_cur=len(all_sids) - len(todo_ym),
            item_total=len(all_sids),
        )
        preload_yourmt3(device=dev)
        for i, sid in enumerate(todo_ym, 1):
            with np.load(V10_CACHE_DIR / f"{sid}_ro_drums.npz") as z:
                dm = z["drums_mono"].astype(np.float32)
            with np.load(DEFAULT_V8_BENCH_DIR / f"{sid}.npz") as zb:
                t_len = int(zb["p_d7"].shape[0])
            hits = transcribe_drums_yourmt3(dm, sr=SAMPLE_RATE, device=dev)
            p_ym = ymt3_drum_hits_to_probs(hits, target_frames=t_len, fps=FPS)
            np.savez_compressed(V10_CACHE_DIR / f"{sid}_ymt3_drums.npz", p_ymt3=p_ym.astype(np.float16), n_hits=np.int32(len(hits)))
            done = len(all_sids) - len(todo_ym) + i
            vp.update_phase(2, pct=38.0 + 18.0 * (done / len(all_sids)), detail=f"YourMT3+ Drums ({done}/{len(all_sids)})", item_cur=done, item_total=len(all_sids), write_md=(i % 7 == 0))
            gpu_cooldown(0.2)
        unload_yourmt3()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Step C: Run STRUM V14 + Phase3 + Two-Pass Onset Ensemble on all 28 songs (one model at a time -> tiny VRAM!)
    todo_st = [sid for sid in all_sids if not (V10_CACHE_DIR / f"{sid}_strum_drums.npz").is_file()]
    if todo_st:
        vp.update_phase(
            2,
            pct=58.0,
            detail=f"Corriendo STRUM MIT Drums (V14 + Phase3 + 2-Pass Ensemble) ({len(all_sids)-len(todo_st)}/{len(all_sids)})",
            substep="Cargando STRUM V14 BiLSTM+Attention...",
            item_cur=0,
            item_total=len(todo_st),
        )
        # Load V14 -> run all songs -> unload
        v14_out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        ck_v14 = torch.load(STRUM_DIR / "drums" / "drums_v14" / "best.pt", map_location="cpu", weights_only=False)
        v14_m = _build_two_stage_model(ck_v14, add_mc_head=False).to(dev)
        del ck_v14
        p3_m = None
        for i, sid in enumerate(todo_st, 1):
            with np.load(V10_CACHE_DIR / f"{sid}_ro_drums.npz") as z:
                dm = z["drums_mono"].astype(np.float32)
            with np.load(DEFAULT_V8_BENCH_DIR / f"{sid}.npz") as zb:
                t_len = int(zb["p_d7"].shape[0])
            # Run V14 only first
            from strum_drums import V14_HOP, V14_SR, _compute_strum_log_mel, _resample_frames_to_fps, _run_two_stage_overlap
            mel = _compute_strum_log_mel(dm)
            on86, cl86 = _run_two_stage_overlap(v14_m, mel, dev, want_mc=False)
            sfps = V14_SR / float(V14_HOP)
            v14_out[sid] = (
                _resample_frames_to_fps(on86, sfps, t_len, FPS),
                _resample_frames_to_fps(cl86 * on86[:, None], sfps, t_len, FPS),
                _resample_frames_to_fps(cl86, sfps, t_len, FPS),
            )
        v14_m.to("cpu")
        del v14_m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Load Phase3 -> run all songs -> unload
        vp.update_phase(2, pct=66.0, detail="STRUM Phase3 (8-class multi-class BiLSTM+Attn)", substep="Corriendo STRUM Phase3 sobre 28 temas...")
        p3_out: dict[str, np.ndarray] = {}
        ck_p3 = torch.load(STRUM_DIR / "drums" / "drums_phase3" / "best.pt", map_location="cpu", weights_only=False)
        p3_m = _build_two_stage_model(ck_p3, add_mc_head=True).to(dev)
        del ck_p3
        for sid in todo_st:
            with np.load(V10_CACHE_DIR / f"{sid}_ro_drums.npz") as z:
                dm = z["drums_mono"].astype(np.float32)
            with np.load(DEFAULT_V8_BENCH_DIR / f"{sid}.npz") as zb:
                t_len = int(zb["p_d7"].shape[0])
            from strum_drums import V14_HOP, V14_SR, _compute_strum_log_mel, _resample_frames_to_fps, _run_two_stage_overlap
            mel = _compute_strum_log_mel(dm)
            mc86, _ = _run_two_stage_overlap(p3_m, mel, dev, want_mc=True)
            p3_out[sid] = _resample_frames_to_fps(mc86, V14_SR / float(V14_HOP), t_len, FPS)
        p3_m.to("cpu")
        del p3_m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Load 3 Two-Pass Onset Classifiers (v12_clean + v12c_comm + v17) -> classify V14 + V8 candidate onsets!
        vp.update_phase(2, pct=74.0, detail="STRUM Two-Pass Onset Classifier Ensemble (HPSS + CQT + Context)", substep="Clasificando golpes con 2-Pass Context Ensemble...")
        classifiers = load_strum_onset_classifiers(dev)
        for i, sid in enumerate(todo_st, 1):
            with np.load(V10_CACHE_DIR / f"{sid}_ro_drums.npz") as z:
                dm = z["drums_mono"].astype(np.float32)
            on100, v14_cls, v14_raw = v14_out[sid]
            p3_mc = p3_out[sid]
            t_len = len(on100)
            # Detect candidate onsets from union of V14 onset prob & max(p3_mc)
            comb_on = np.maximum(on100, p3_mc.max(axis=1))
            peaks, _ = find_peaks(comb_on, height=0.28, distance=3)
            on_sec = peaks.astype(np.float64) / float(FPS)
            if len(on_sec) > 0 and classifiers:
                oc_p = classify_onsets_strum_two_pass(dm, on_sec, classifiers, device=dev)
                p_oc = _onset_probs_to_frame_curve(on_sec, oc_p, target_frames=t_len, fps=FPS)
            else:
                p_oc = np.zeros((t_len, 8), dtype=np.float32)
            np.savez_compressed(
                V10_CACHE_DIR / f"{sid}_strum_drums.npz",
                p_v14_onset=on100.astype(np.float16),
                p_v14_cls=v14_cls.astype(np.float16),
                p_p3_mc=p3_mc.astype(np.float16),
                p_oc_2pass=p_oc.astype(np.float16),
            )
            vp.update_phase(2, pct=74.0 + 12.0 * (i / len(todo_st)), detail=f"STRUM 2-Pass Ensemble ({i}/{len(todo_st)})", item_cur=i, item_total=len(todo_st), write_md=(i % 7 == 0))
            gpu_cooldown(0.2)
        for e in classifiers:
            e["model"].to("cpu")
        classifiers.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def load_phase2_slice(sids: list[str]) -> list[dict]:
    items = load_v9_slice(DEFAULT_V8_BENCH_DIR, sids)
    for it in items:
        sid = it["meta"]["id"]
        with np.load(V10_CACHE_DIR / f"{sid}_ymt3_drums.npz") as zy:
            it["p_ymt3"] = zy["p_ymt3"].astype(np.float32)
        with np.load(V10_CACHE_DIR / f"{sid}_strum_drums.npz") as zs:
            it["p_v14_cls"] = zs["p_v14_cls"].astype(np.float32)
            it["p_p3_mc"] = zs["p_p3_mc"].astype(np.float32)
            it["p_oc_2pass"] = zs["p_oc_2pass"].astype(np.float32)
    return items


def decode_phase2(it: dict, cfg: dict, tom_sess) -> list[dict]:
    p_base = blend_drums_v7_quad(it["p_d1_ds"], it["p_d4"], it["p_d5"], p7=it["p_d7"], class_weights=V7_DRUM_CLASS_WEIGHTS)
    n = min(len(p_base), len(it["p_d8"]), len(it["p_ymt3"]), len(it["p_p3_mc"]), len(it["p_oc_2pass"]), len(it["p_v14_cls"]))
    p_v8 = (0.85 * p_base[:n] + 0.15 * it["p_d8"][:n]).astype(np.float32)

    w_v8 = cfg.get("w_v8", 1.0)
    w_p3 = cfg.get("w_p3", 0.0)
    w_v14 = cfg.get("w_v14", 0.0)
    w_oc = cfg.get("w_oc", 0.0)
    w_ym = cfg.get("w_ym", 0.0)

    probs = np.zeros((n, NUM_CLASSES), dtype=np.float32)
    for c in range(NUM_CLASSES):
        a = w_v8[c] if isinstance(w_v8, (list, tuple)) else float(w_v8)
        b = w_p3[c] if isinstance(w_p3, (list, tuple)) else float(w_p3)
        d = w_v14[c] if isinstance(w_v14, (list, tuple)) else float(w_v14)
        e = w_oc[c] if isinstance(w_oc, (list, tuple)) else float(w_oc)
        f = w_ym[c] if isinstance(w_ym, (list, tuple)) else float(w_ym)
        tot = max(1e-6, a + b + d + e + f)
        probs[:, c] = (
            a * p_v8[:, c]
            + b * it["p_p3_mc"][:n, c]
            + d * it["p_v14_cls"][:n, c]
            + e * it["p_oc_2pass"][:n, c]
            + f * it["p_ymt3"][:n, c]
        ) / tot

    if cfg.get("use_tom_cqt", True) and tom_sess is not None:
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


def eval_phase2(items: list[dict], cfg: dict, tom_sess) -> dict:
    hs = [decode_phase2(it, cfg, tom_sess) for it in items]
    refs = [[np.asarray(arr, dtype=np.float64) for arr in it["meta"]["drum_refs"]] for it in items]
    return evaluate_drum_hits(hs, refs)


def main() -> None:
    apply_resource_limits(cpu_threads=4, vram_fraction=0.80, nice_delta=15)
    index = json.loads((DEFAULT_V8_BENCH_DIR / "index.json").read_text(encoding="utf-8"))
    manifest = json.loads((ML_ROOT / "data" / "manifest_v5.json").read_text(encoding="utf-8"))
    by_id = {s["id"]: s for s in manifest["songs"]}

    all_sids = []
    seen = set()
    for sk in ("dev_rb", "dev_comm", *BLIND_SLICES):
        for sid in index.get(sk, []):
            if sid not in seen:
                seen.add(sid)
                all_sids.append(sid)

    extract_and_cache_sota_drums(all_sids, by_id)

    prov = get_ort_providers()
    cqt8 = make_safe_ort_session(CHECKPOINTS_DIR / "tom_cqt_v8.onnx", prov)
    dev_rb = load_phase2_slice(index["dev_rb"])
    dev_cm = load_phase2_slice(index["dev_comm"])

    vp.update_phase(2, pct=88.0, detail="Calibrando fusión V8 + STRUM + YourMT3+ en Dev", substep="Evaluando arquitecturas individuales y fusiones en Dev...")

    # 1. Standalone benchmarks on Dev (for transparency) + Fusion candidates
    cands = [
        ("v8_prod_ref",      {"w_v8": 1.0,  "w_p3": 0.0,  "w_v14": 0.0,  "w_oc": 0.0,  "w_ym": 0.0,  "use_tom_cqt": True}),
        ("strum_p3_only",    {"w_v8": 0.0,  "w_p3": 1.0,  "w_v14": 0.0,  "w_oc": 0.0,  "w_ym": 0.0,  "use_tom_cqt": False, "thresholds": [0.45]*8}),
        ("strum_oc_only",    {"w_v8": 0.0,  "w_p3": 0.0,  "w_v14": 0.0,  "w_oc": 1.0,  "w_ym": 0.0,  "use_tom_cqt": False, "thresholds": [0.45]*8}),
        ("ymt3_only",        {"w_v8": 0.0,  "w_p3": 0.0,  "w_v14": 0.0,  "w_oc": 0.0,  "w_ym": 1.0,  "use_tom_cqt": False, "thresholds": [0.45]*8}),
        ("v8_plus_ym15",     {"w_v8": 0.85, "w_p3": 0.0,  "w_v14": 0.0,  "w_oc": 0.0,  "w_ym": 0.15, "use_tom_cqt": True}),
        ("v8_plus_p3_20",    {"w_v8": 0.80, "w_p3": 0.20, "w_v14": 0.0,  "w_oc": 0.0,  "w_ym": 0.0,  "use_tom_cqt": True}),
        ("v8_plus_p3_35",    {"w_v8": 0.65, "w_p3": 0.35, "w_v14": 0.0,  "w_oc": 0.0,  "w_ym": 0.0,  "use_tom_cqt": True}),
        ("v8_plus_oc_20",    {"w_v8": 0.80, "w_p3": 0.0,  "w_v14": 0.0,  "w_oc": 0.20, "w_ym": 0.0,  "use_tom_cqt": True}),
        ("v8_plus_oc_35",    {"w_v8": 0.65, "w_p3": 0.0,  "w_v14": 0.0,  "w_oc": 0.35, "w_ym": 0.0,  "use_tom_cqt": True}),
        ("v8_p3_20_oc_20",   {"w_v8": 0.60, "w_p3": 0.20, "w_v14": 0.0,  "w_oc": 0.20, "w_ym": 0.0,  "use_tom_cqt": True}),
        ("v8_p3_25_oc_25",   {"w_v8": 0.50, "w_p3": 0.25, "w_v14": 0.0,  "w_oc": 0.25, "w_ym": 0.0,  "use_tom_cqt": True}),
        ("v8_p3_oc_v14_ym",  {"w_v8": 0.50, "w_p3": 0.20, "w_v14": 0.10, "w_oc": 0.15, "w_ym": 0.05, "use_tom_cqt": True}),
        ("v8_p3_oc_ym_lth",  {"w_v8": 0.55, "w_p3": 0.20, "w_v14": 0.0,  "w_oc": 0.20, "w_ym": 0.05, "use_tom_cqt": True, "thresholds": [0.50, 0.54, 0.46, 0.62, 0.54, 0.58, 0.56, 0.54]}),
    ]
    dev_log = {}
    best_name, best_cfg, best_sc = None, None, -1.0
    for name, cfg in cands:
        r1 = eval_phase2(dev_rb, cfg, cqt8)
        r2 = eval_phase2(dev_cm, cfg, cqt8)
        tot = round(0.5 * (r1["total"] + r2["total"]), 4)
        mac = round(0.5 * (r1["macro_f1"] + r2["macro_f1"]), 4)
        mic = round(0.5 * (r1["micro_f1"] + r2["micro_f1"]), 4)
        tp = round(sum(0.5 * (r1["per_class"][k]["precision"] + r2["per_class"][k]["precision"]) for k in ("tom1", "tom2", "floor_tom")) / 3.0, 4)
        sc = round(tot + 0.03 * tp, 4)
        pcs = {c: round(0.5 * (r1["per_class"][c]["f1"] + r2["per_class"][c]["f1"]), 3) for c in CLS}
        dev_log[name] = {"tot": tot, "mac": mac, "mic": mic, "tomP": tp, "sc": sc, "per_class": pcs, "cfg": cfg}
        print(f"  [DEV P2 {name:18s}] tot={tot:.4f} mac={mac:.4f} mic={mic:.4f} tomP={tp:.4f} | {pcs}", flush=True)
        if sc > best_sc:
            best_sc, best_name, best_cfg = sc, name, cfg

    # Per-class threshold polish strictly on Dev for best fusion candidate
    if best_name != "v8_prod_ref":
        base_th = list(best_cfg.get("thresholds", V7_DRUM_THRESHOLDS))
        tuned_th = list(base_th)
        for ci in range(NUM_CLASSES):
            best_c_th = tuned_th[ci]
            best_c_sc = best_sc
            for delta in (-0.08, -0.04, 0.04, 0.08):
                cand_th = list(tuned_th)
                cand_th[ci] = round(float(np.clip(base_th[ci] + delta, 0.30, 0.85)), 3)
                cc = dict(best_cfg)
                cc["thresholds"] = cand_th
                r1 = eval_phase2(dev_rb, cc, cqt8)
                r2 = eval_phase2(dev_cm, cc, cqt8)
                tot = 0.5 * (r1["total"] + r2["total"])
                tp = sum(0.5 * (r1["per_class"][k]["precision"] + r2["per_class"][k]["precision"]) for k in ("tom1", "tom2", "floor_tom")) / 3.0
                sc = round(tot + 0.03 * tp, 4)
                if sc > best_c_sc + 1e-4:
                    best_c_sc = sc
                    best_c_th = cand_th[ci]
            tuned_th[ci] = best_c_th
            best_sc = best_c_sc
        best_cfg = dict(best_cfg)
        best_cfg["thresholds"] = tuned_th
        best_name = f"{best_name}_thTuned"
        print(f"  * [DEV P2 TUNED {best_name}] sc={best_sc:.4f} ths={tuned_th}", flush=True)

    # SINGLE Frozen 4-Slice Blind Evaluation on Dev Winner!
    vp.update_phase(2, pct=94.0, detail=f"Test Ciego 4-Slices ({best_name})", substep="Evaluando ganador Dev en Test Ciego congelado...")
    blind_res = {}
    pleymo_toms = None
    for sk in BLIND_SLICES:
        items = load_phase2_slice(index[sk])
        dr = eval_phase2(items, best_cfg, cqt8)
        blind_res[sk] = dr
        print(
            f"\n[BLIND P2 {sk:18s}] Total={dr['total']:.4f} (Mac={dr['macro_f1']:.4f}, Mic={dr['micro_f1']:.4f}) | "
            f"{ {c: round(dr['per_class'][c]['f1'], 3) for c in CLS} }",
            flush=True,
        )
        if sk == "test_rb_legacy":
            for it in items:
                if "pleymo" in it["meta"]["id"].lower():
                    hs = decode_phase2(it, best_cfg, cqt8)
                    pleymo_toms = int(sum(len(hits_to_class_times(hs)[c]) for c in (3, 5, 7)))

    d_leg = round(0.5 * (blind_res["test_rb_legacy"]["total"] + blind_res["test_comm_legacy"]["total"]), 4)
    d_div = round(0.5 * (blind_res["test_rb_diverse"]["total"] + blind_res["test_comm_diverse"]["total"]), 4)
    d_mac = round(0.5 * (blind_res["test_rb_diverse"]["macro_f1"] + blind_res["test_comm_diverse"]["macro_f1"]), 4)
    d_mic = round(0.5 * (blind_res["test_rb_diverse"]["micro_f1"] + blind_res["test_comm_diverse"]["micro_f1"]), 4)

    summary = {
        "best_dev_name": best_name,
        "best_dev_cfg": best_cfg,
        "drums_legacy_total": d_leg,
        "drums_diverse_total": d_div,
        "drums_diverse_macro": d_mac,
        "drums_diverse_micro": d_mic,
        "pleymo_toms": pleymo_toms,
        "v8_prod_diverse": 0.7774,
        "v8_prod_micro": 0.8654,
        "v8_prod_legacy": 0.7679,
        "beats_v8": bool(d_div > 0.7774 and (pleymo_toms is None or pleymo_toms <= 80)),
    }
    REPORT_OUT.write_text(json.dumps({"dev": dev_log, "blind_slices": blind_res, "summary": summary}, indent=2), encoding="utf-8")
    print(f"\n=== PHASE 2 DRUMS SOTA SUMMARY ===\n{json.dumps(summary, indent=2)}", flush=True)

    vp.update_phase(
        2,
        status="done",
        pct=100.0,
        detail=f"Completa · {best_name}: Blind Div={d_div*100:.2f}% (Micro={d_mic*100:.2f}%, Pleymo={pleymo_toms})",
        substep="Fase 2 completa · pasando a Fase 3 (DrumOnsetRefinerV10)",
        log_msg=f"Fase 2 COMPLETA ({best_name}): Blind Div={d_div*100:.2f}% (vs V8 77.74%), Micro={d_mic*100:.2f}% (vs 86.54%), Leg={d_leg*100:.2f}%, Pleymo={pleymo_toms}",
        write_md=True,
    )


if __name__ == "__main__":
    main()
