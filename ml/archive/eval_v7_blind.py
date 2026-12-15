"""Frozen Blind Benchmark (4 test slices) + BS-Roformer-SW vs HTDemucs 6s evaluation for V7."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import onnxruntime as ort

from beat_grid_utils import STYLE_TO_ID, beats_list_to_16th_grid, pool_features_to_16th
from chart_builder import (
    SURGICAL_DRUM_THRESHOLDS,
    blend_drums_v7,
    build_smart_lead_stem,
    make_sec_converter,
    make_tick_converter,
    normalize_loudness_stereo,
    predict_drums_onnx,
    predict_guitar_onnx,
    predict_guitar_v2_onnx,
    predict_multichannel_onnx,
)
from config import CHECKPOINTS_DIR, FPS, NUM_CLASSES, SAMPLE_RATE
from drums_v4_model import compute_drums_v4_features
from eval_v4_benchmark import _load_comm_mix, _load_rb_mix, _score_g
from eval_v5_benchmark import _with_sustain_flag
from eval_v7_tune import DS_TAGS, eval_drums_cfg, eval_guitar_cfg, load_slice
from guitar_config import GUITAR_SAMPLE_RATE, MANIFEST_V5_PATH
from guitar_decoder import _score_matched_guitar_pairs, decode_guitar_ensemble_probs
from guitar_v4_features import compute_guitar_v4_features
from guitar_v5_decoder import project_v5_onsets_to_100fps, rollout_guitar_v5_tokens_onnx
from metrics import evaluate_predictions
from prepare_drums_v5_cache import _load_folder_mix
from pro_separator import (
    AUDIO_SEP_MODEL_DIR,
    ROFORMER_MODEL_FILE,
    _load_audio_separator_model,
    compute_drumsep_envelopes,
    fuse_drumsep_with_probs,
    separate_drum_parts_drumsep,
    separate_roformer_6s,
    separate_vocals_mdx_gpu,
)

DEFAULT_CACHE_DIR = Path(
    r"C:\Users\santi\.gemini\antigravity\brain\08ea58dc-1843-4431-89e6-af144cca4a8c\scratch\v7_bench_cache"
)
DEFAULT_TUNE_REPORT = Path(
    r"C:\Users\santi\.gemini\antigravity\brain\08ea58dc-1843-4431-89e6-af144cca4a8c\scratch\v7_tune_report.json"
)
DEFAULT_OUT_REPORT = CHECKPOINTS_DIR / "v7_benchmark_report.json"
BLIND_SLICES = ("test_rb_legacy", "test_rb_diverse", "test_comm_legacy", "test_comm_diverse")


def _eval_drums_raw_v6(items: list[dict]) -> dict:
    cw = [(0.35, 0.35, 0.30) if ci in (0, 4, 6) else (0.40, 0.60, 0.0) for ci in range(NUM_CLASSES)]
    probs = [blend_drums_v7(it["p_d1_ds"], it["p_d4"], it["p_d5"], cw) for it in items]
    refs = [[np.asarray(a, dtype=np.float64) for a in it["meta"]["drum_refs"]] for it in items]
    res = evaluate_predictions(probs, refs, SURGICAL_DRUM_THRESHOLDS, fps=FPS)
    res["total"] = round(0.5 * res["macro_f1"] + 0.5 * res["micro_f1"], 4)
    return res


def _run_roformer_6song_benchmark(
    cache_dir: Path,
    index: dict,
    d_cfg: dict,
    g_cfg: dict,
    manifest_songs: list[dict],
) -> dict:
    if not (AUDIO_SEP_MODEL_DIR / ROFORMER_MODEL_FILE).is_file():
        return {"available": False, "reason": "BS-Roformer-SW.ckpt not found"}

    by_id = {s["id"]: s for s in manifest_songs}
    target_names = [
        ("dani california", "rb"),
        ("new wave", "rb"),
        ("my iron lung", "rb"),
        ("paradise city", "comm"),
        ("sleep now in the fire", "comm"),
        ("help is on the way", "comm"),
    ]
    all_blind_ids = []
    for sk in BLIND_SLICES:
        for sid in index.get(sk, []):
            if sid not in all_blind_ids:
                all_blind_ids.append(sid)

    picked: list[dict] = []
    for needle, kind in target_names:
        for sid in all_blind_ids:
            ms = by_id.get(sid)
            if ms and needle in ms["name"].lower():
                if (kind == "rb" and not ms.get("is_community")) or (kind == "comm" and ms.get("is_community")):
                    picked.append(ms)
                    break

    if not picked:
        return {"available": False, "reason": "No target songs matched"}

    # Probe DirectML (in isolated subprocess so C++ DML ComplexFloat abort cannot kill parent) vs CPU on 15s clip
    s0 = picked[0]
    mix0 = _load_comm_mix(s0) if s0.get("is_community") else _load_rb_mix(s0)
    clip = mix0[:, : min(mix0.shape[1], 15 * SAMPLE_RATE)]
    probe: dict[str, dict] = {}
    import soundfile as sf
    import subprocess
    import sys
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        clip_wav = Path(tf.name)
    sf.write(str(clip_wav), clip.T, SAMPLE_RATE, subtype="FLOAT")

    for mode, use_dml in (("dml", True), ("cpu", False)):
        t_p = time.perf_counter()
        code = (
            "from pathlib import Path; import sys; "
            f"sys.path.insert(0, {repr(str(Path(__file__).resolve().parent))}); "
            "from pro_separator import _load_audio_separator_model, ROFORMER_MODEL_FILE; "
            f"sep = _load_audio_separator_model(ROFORMER_MODEL_FILE, use_dml={use_dml}, overlap=1, segment_size=256); "
            f"outs = sep.separate({repr(str(clip_wav))}); "
            "[Path(p).unlink(missing_ok=True) if Path(p).is_file() else (Path(sep.output_dir)/Path(p).name).unlink(missing_ok=True) for p in outs]; "
            "print('OK')"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        elapsed_p = round(time.perf_counter() - t_p, 2)
        if proc.returncode == 0 and "OK" in proc.stdout:
            probe[mode] = {"ok": True, "sec_15s": elapsed_p}
        else:
            err_msg = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip().splitlines()[-1:]
            probe[mode] = {"ok": False, "sec_15s": elapsed_p, "error": (err_msg[0] if err_msg else f"exit {proc.returncode}")[:220]}

    clip_wav.unlink(missing_ok=True)
    print(f"\n[Roformer Probe 15s] {probe}", flush=True)

    # Prefer DML if it succeeded cleanly AND isn't slower than CPU
    use_roformer_dml = bool(probe.get("dml", {}).get("ok")) and (
        not probe.get("cpu", {}).get("ok") or probe["dml"]["sec_15s"] <= probe["cpu"]["sec_15s"] * 1.15
    )

    prov = [p for p in ("DmlExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
    d1_sess = ort.InferenceSession(str(CHECKPOINTS_DIR / "drums_pro_v1.onnx"), providers=prov)
    d4_sess = ort.InferenceSession(str(CHECKPOINTS_DIR / "drums_pro_v4.onnx"), providers=prov)
    d5_sess = ort.InferenceSession(str(CHECKPOINTS_DIR / "drums_pro_v5.onnx"), providers=prov)
    g1_sess = ort.InferenceSession(str(CHECKPOINTS_DIR / "guitar_v1.onnx"), providers=prov)
    g2_sess = ort.InferenceSession(str(CHECKPOINTS_DIR / "guitar_v2.onnx"), providers=prov)
    g3_sess = ort.InferenceSession(str(CHECKPOINTS_DIR / "guitar_v3.onnx"), providers=prov)
    g4_sess = ort.InferenceSession(str(CHECKPOINTS_DIR / "guitar_v4.onnx"), providers=prov)
    g6_sess = ort.InferenceSession(str(CHECKPOINTS_DIR / "guitar_v6.onnx"), providers=prov)
    g5_enc = ort.InferenceSession(str(CHECKPOINTS_DIR / "guitar_v5_enc.onnx"), providers=prov)
    g5_dec = ort.InferenceSession(str(CHECKPOINTS_DIR / "guitar_v5_dec.onnx"), providers=prov)

    from pitch_transcriber import transcribe_lead_midi_onnx

    roformer_items = []
    cached_items = load_slice(cache_dir, [s["id"] for s in picked])
    ro_times = []
    for idx, (s, c_it) in enumerate(zip(picked, cached_items), 1):
        t0 = time.perf_counter()
        is_sng = bool(s.get("is_community") or s.get("chart_format") == "sng")
        mix = _load_comm_mix(s) if is_sng else (
            _load_rb_mix(s) if (s.get("drum_stems") or s.get("accomp_stems"))
            else normalize_loudness_stereo(_load_folder_mix(Path(s["song_dir"]), target_sr=SAMPLE_RATE), sr=SAMPLE_RATE)
        )
        # Note: BS-Roformer-SW separates vocals directly alongside drums/guitar/bass/piano/other!
        if use_roformer_dml:
            sep = _load_audio_separator_model(ROFORMER_MODEL_FILE, use_dml=True, overlap=1, segment_size=256)
            import soundfile as sf
            import tempfile
            from pro_separator import _align_stereo

            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                tmp_wav = Path(tf.name)
            sf.write(str(tmp_wav), mix.T, SAMPLE_RATE, subtype="FLOAT")
            out_files = sep.separate(str(tmp_wav))
            tmp_wav.unlink(missing_ok=True)
            stems = {}
            for fn in out_files:
                fp = Path(fn)
                if not fp.is_file():
                    fp = Path(sep.output_dir) / fp.name
                if fp.is_file():
                    low = fp.name.lower()
                    audio, _ = sf.read(str(fp), dtype="float32", always_2d=True)
                    st = _align_stereo(audio.T, mix.shape[1])
                    for tag in ("drums", "bass", "guitar", "piano", "vocals", "other"):
                        if f"({tag})" in low:
                            stems[tag] = st
                            break
                    fp.unlink(missing_ok=True)
        else:
            stems = separate_roformer_6s(mix, sr=SAMPLE_RATE, overlap=1)

        if not stems or "drums" not in stems:
            print(f"  [Roformer {idx}/{len(picked)}] FAILED on {s['name']}", flush=True)
            continue

        drums_st = stems["drums"]
        lead_st, _ = build_smart_lead_stem(stems, sr=SAMPLE_RATE)
        lead_m = lead_st.mean(axis=0).astype(np.float32)
        pk = float(np.max(np.abs(lead_m)))
        if pk > 1e-6:
            lead_m *= 0.95 / pk

        ds_parts = separate_drum_parts_drumsep(drums_st, sr=SAMPLE_RATE, overlap=2)
        p_d1_raw = predict_drums_onnx(drums_st.mean(axis=0), d1_sess)
        p_d1_ds = fuse_drumsep_with_probs(p_d1_raw, ds_parts, sr=SAMPLE_RATE)
        ds_envs_d = compute_drumsep_envelopes(ds_parts, len(p_d1_raw), sr=SAMPLE_RATE)
        f7 = compute_drums_v4_features(drums_st, ds_parts, sr=SAMPLE_RATE)
        p_d4 = predict_multichannel_onnx(f7, d4_sess, NUM_CLASSES)
        p_d5 = predict_multichannel_onnx(f7, d5_sess, NUM_CLASSES)

        p_g1 = predict_guitar_onnx(lead_m, g1_sess)
        p_g2 = predict_guitar_v2_onnx(lead_m, g2_sess)
        p_g3 = predict_guitar_v2_onnx(lead_m, g3_sess)
        f5 = compute_guitar_v4_features(lead_m, sr=GUITAR_SAMPLE_RATE)
        p_g4 = predict_multichannel_onnx(f5, g4_sess, 29)[:, :27]
        p_g6 = predict_multichannel_onnx(f5, g6_sess, 29)[:, :27]
        meta = dict(c_it["meta"])
        meta["bp_notes"] = transcribe_lead_midi_onnx(lead_m, sr=SAMPLE_RATE)

        grid_t, bpms_g, pib_g, bar_idx_g = beats_list_to_16th_grid(
            meta["beats"], time_sig=meta["time_sig"], downbeat_p=meta["downbeat_p"]
        )
        feat_16, keep = pool_features_to_16th(f5, grid_t, t_start_sec=0.0, fps=FPS)
        v5_on = np.zeros(min(len(p_g1), len(p_g6)), dtype=np.float32)
        if len(keep) > 0:
            sub_t = grid_t[keep]
            bpm_n = ((bpms_g[keep] - 120.0) / 40.0).astype(np.float32)
            _, p17_5, _, _ = rollout_guitar_v5_tokens_onnx(
                feat_16, pib_g[keep], (bar_idx_g[keep] % 4), bpm_n,
                g5_enc, g5_dec, style_id=STYLE_TO_ID["rb"], win_len=256, overlap=64,
            )
            v5_on = project_v5_onsets_to_100fps(p17_5, sub_t, len(v5_on), fps=FPS)

        dt = time.perf_counter() - t0
        ro_times.append(round(dt, 1))
        print(f"  [Roformer {idx}/{len(picked)}] {s['artist']} - {s['name']} done in {dt:.1f}s", flush=True)
        roformer_items.append({
            "meta": meta,
            "lead_mono": lead_m,
            "ds_envs": ds_envs_d,
            "p_d1_raw": p_d1_raw,
            "p_d1_ds": p_d1_ds,
            "p_d4": p_d4,
            "p_d5": p_d5,
            "p_g1": p_g1,
            "p_g2": p_g2,
            "p_g3": p_g3,
            "p_g4": p_g4,
            "p_g6": p_g6,
            "v5_on": v5_on,
        })

    if len(roformer_items) < len(cached_items):
        return {"available": True, "probe": probe, "partial": True, "roformer_count": len(roformer_items)}

    return {
        "available": True,
        "probe": probe,
        "used_dml": use_roformer_dml,
        "songs": [f"{it['meta']['artist']} - {it['meta']['name']}" for it in roformer_items],
        "roformer_sec_per_song": ro_times,
        "htdemucs_v7": {
            "drums": eval_drums_cfg(cached_items, d_cfg),
            "guitar": eval_guitar_cfg(cached_items, g_cfg),
        },
        "roformer_v7": {
            "drums": eval_drums_cfg(roformer_items, d_cfg),
            "guitar": eval_guitar_cfg(roformer_items, g_cfg),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Frozen Blind Test Evaluation for V7 + BS-Roformer-SW")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--tune-report", type=Path, default=DEFAULT_TUNE_REPORT)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_V5_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_REPORT)
    parser.add_argument("--skip-roformer", action="store_true")
    parser.add_argument("--roformer-only", action="store_true")
    args = parser.parse_args()

    index = json.loads((args.cache_dir / "index.json").read_text(encoding="utf-8"))
    tune = json.loads(args.tune_report.read_text(encoding="utf-8"))

    v6_cw = [(0.35, 0.35, 0.30) if ci in (0, 4, 6) else (0.40, 0.60, 0.0) for ci in range(NUM_CLASSES)]
    d_v6_hits_cfg = {"class_weights": v6_cw, "thresholds": list(SURGICAL_DRUM_THRESHOLDS), "use_ds_in_d1": True, "use_cymbal_viterbi": False}
    d_v7_cons_cfg = tune["best_drums_conservative_cfg"]
    d_v7_full_cfg = tune["best_drums_cfg"]

    g_ab_by_name = {rec["name"]: rec["cfg"] for rec in tune["guitar_ablations"]}
    g_v6_base = dict(g_ab_by_name["v6_prod"])
    g_split_base = dict(g_ab_by_name["a2_split_heads"])
    g_pitch_kw = {"use_bp_primary_pitch": True, "w_pitch_dir": 0.40, "th_clust": 0.85, "use_v7_sustain": False, "onset_th": 0.35}
    g_stages = [
        ("guitar_v6_prod", g_v6_base),
        ("guitar_v7_pitch_v12346", {**g_v6_base, **g_pitch_kw}),
        ("guitar_v7_pitch_split", {**g_split_base, **g_pitch_kw}),
        ("guitar_v7_pitch_split_sm", {**g_split_base, **g_pitch_kw, "use_v7_sustain": True, "sustain_th": 0.48, "sustain_off_delta": 0.08}),
    ]

    if args.roformer_only and args.out.is_file():
        report = json.loads(args.out.read_text(encoding="utf-8"))
    else:
        import gc
        from guitar_decoder import _SHARP_CQT_CACHE

        report = {"slices": {}}
        pleymo_sid = next((sid for sid in index["test_rb_legacy"] if "pleymo" in sid.lower()), None)
        pleymo_it = load_slice(args.cache_dir, [pleymo_sid])[0] if pleymo_sid else None

        for sk in BLIND_SLICES:
            items = load_slice(args.cache_dir, index[sk])
            print(f"\n=== BLIND SLICE: {sk} ({len(items)} songs) ===", flush=True)
            d_raw = _eval_drums_raw_v6(items)
            d_hits = eval_drums_cfg(items, d_v6_hits_cfg)
            d_cons = eval_drums_cfg(items, d_v7_cons_cfg)
            d_full = eval_drums_cfg(items, d_v7_full_cfg)
            print(
                f"  Drums | V6_raw={d_raw['total']:.4f} | V6_hits={d_hits['total']:.4f} | "
                f"V7_cons={d_cons['total']:.4f} (Mac={d_cons['macro_f1']:.4f}, Mic={d_cons['micro_f1']:.4f}) | "
                f"V7_full={d_full['total']:.4f} (Mac={d_full['macro_f1']:.4f}, Mic={d_full['micro_f1']:.4f})",
                flush=True,
            )
            if sk in ("test_rb_diverse", "test_comm_diverse"):
                pc_line = " | ".join(
                    f"{cn}:{d_hits['per_class'][cn]['f1']:.3f}->{d_full['per_class'][cn]['f1']:.3f}"
                    for cn in d_hits["per_class"]
                )
                print(f"  Drums per-class ({sk}): {pc_line}", flush=True)
            s_rep = {
                "drums_v6_raw": d_raw,
                "drums_v6_prod_hits": d_hits,
                "drums_v7_conservative": d_cons,
                "drums_v7_full": d_full,
            }
            for g_name, g_cfg in g_stages:
                gr = eval_guitar_cfg(items, g_cfg)
                s_rep[g_name] = gr
                print(
                    f"  {g_name:18s} | Score={gr['score']:.4f} | On={gr['onset_f1']:.4f} | Ch={gr['chord_f1']:.4f} | "
                    f"Dir={gr['dir_acc']:.4f} | Su={gr['sustain_f1']:.4f} | Exact={gr['fret_exact']:.4f} | Jacc={gr['fret_jaccard']:.4f}",
                    flush=True,
                )
            report["slices"][sk] = s_rep
            del items
            _SHARP_CQT_CACHE.clear()
            gc.collect()

        if pleymo_it is not None:
            from chart_builder import hits_to_class_times, probs_to_hits

            pleymo_res = {}
            for tag, cfg in (("v6_prod_hits", d_v6_hits_cfg), ("v7_conservative", d_v7_cons_cfg), ("v7_full", d_v7_full_cfg)):
                probs = blend_drums_v7(pleymo_it["p_d1_ds"], pleymo_it["p_d4"], pleymo_it["p_d5"], cfg["class_weights"])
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
                pleymo_res[tag] = int(sum(len(cls_t[c]) for c in (3, 5, 7)))
            report["pleymo_toms"] = pleymo_res
            print(f"\n[Pleymo Toms <= 80] {pleymo_res}", flush=True)

    if not args.skip_roformer:
        # Pick winning drums & guitar variant based on blind diverse mean before testing Roformer
        div_rb = report["slices"]["test_rb_diverse"]
        div_cm = report["slices"]["test_comm_diverse"]
        d_best_key = "drums_v7_full" if (
            0.5 * (div_rb["drums_v7_full"]["total"] + div_cm["drums_v7_full"]["total"])
            >= 0.5 * (div_rb["drums_v7_conservative"]["total"] + div_cm["drums_v7_conservative"]["total"])
        ) else "drums_v7_conservative"
        d_cfg_ro = d_v7_full_cfg if d_best_key == "drums_v7_full" else d_v7_cons_cfg

        best_g_key = max(
            [name for name, _ in g_stages],
            key=lambda k: 0.5 * (div_rb[k]["score"] + div_cm[k]["score"]),
        )
        g_cfg_ro = dict(g_stages)[best_g_key]
        print(f"\n=== ROFORMER BENCHMARK using {d_best_key} & {best_g_key} ===", flush=True)
        manifest_songs = json.loads(args.manifest.read_text(encoding="utf-8"))["songs"]
        report["roformer_benchmark"] = _run_roformer_6song_benchmark(
            args.cache_dir, index, d_cfg_ro, g_cfg_ro, manifest_songs
        )

    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full V7 benchmark report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
