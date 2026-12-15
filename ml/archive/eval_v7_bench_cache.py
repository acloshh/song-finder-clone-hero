"""Build reusable stratified Dev/Blind benchmark cache & verify exact V6 baseline parity."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
import onnxruntime as ort
from demucs.apply import apply_model
from demucs.pretrained import get_model
import torch

from beat_grid_utils import STYLE_TO_ID, beats_list_to_16th_grid, pool_features_to_16th
from beat_tracker import track_beats_neural
from chart_builder import (
    SURGICAL_DRUM_THRESHOLDS,
    _align_downbeat,
    _beat_grid_alignment_err,
    blend_drums_v1_v4_v5_surgical,
    build_smart_lead_stem,
    estimate_smart_beat_grid,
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
from guitar_config import GUITAR_SAMPLE_RATE, MANIFEST_V5_PATH
from guitar_decoder import _score_matched_guitar_pairs, decode_guitar_ensemble_probs
from guitar_midi_parser import parse_chart_guitar, parse_guitar_from_sng_bytes, parse_rock_band_guitar
from guitar_v4_features import compute_guitar_v4_features
from guitar_v5_decoder import project_v5_onsets_to_100fps, rollout_guitar_v5_tokens_onnx
from metrics import evaluate_predictions, pick_peaks
from midi_parser import parse_chart_drums, parse_drums_from_sng_bytes, parse_rock_band_drums
from pitch_transcriber import transcribe_lead_midi_onnx
from prepare_drums_v5_cache import _load_folder_mix
from pro_separator import (
    compute_drumsep_envelopes,
    fuse_drumsep_with_probs,
    separate_drum_parts_drumsep,
    separate_vocals_mdx_gpu,
)
from sng_format import read_sng
from structure_analyzer import analyze_song_structure

DEFAULT_CACHE_DIR = Path(
    r"C:\Users\santi\.gemini\antigravity\brain\08ea58dc-1843-4431-89e6-af144cca4a8c\scratch\v7_bench_cache"
)
DS_TAGS = ("kick", "snare", "toms", "hh", "ride", "crash")


def select_stratified_slices(songs: list[dict], seed: int = 707) -> dict[str, list[dict]]:
    rng = random.Random(seed)

    rb_test_pool = [
        s
        for s in songs
        if s["split"] == "test" and s.get("drum_format") == "rb_pro" and s.get("has_valid_guitar") and s.get("accomp_stems")
    ]
    rb_test_pool.sort(key=lambda s: (0 if "dani california" in s["name"].lower() else 1, s["id"]))
    test_rb_legacy = rb_test_pool[:5]

    legacy_artists = {s["artist"].strip().lower() for s in test_rb_legacy}
    extra_candidates = [s for s in rb_test_pool[5:] if s["artist"].strip().lower() not in legacy_artists]
    rng.shuffle(extra_candidates)
    test_rb_extra: list[dict] = []
    seen_rb_artists = set(legacy_artists)
    for s in extra_candidates:
        a = s["artist"].strip().lower()
        if a not in seen_rb_artists:
            seen_rb_artists.add(a)
            test_rb_extra.append(s)
            if len(test_rb_extra) == 5:
                break

    # Diverse RB 8 = Dani California + Pleymo + Radiohead + 5 distinct extra artists
    diverse_anchors = [s for s in test_rb_legacy if s["artist"].strip().lower() != "red hot chili peppers"]
    rhcp_one = [s for s in test_rb_legacy if s["artist"].strip().lower() == "red hot chili peppers"][:1]
    test_rb_diverse = rhcp_one + diverse_anchors + test_rb_extra

    rb_val_pool = [
        s
        for s in songs
        if s["split"] == "val" and s.get("drum_format") == "rb_pro" and s.get("has_valid_guitar") and s.get("accomp_stems")
    ]
    rng.shuffle(rb_val_pool)
    dev_rb: list[dict] = []
    seen_dev_rb = set()
    for s in rb_val_pool:
        a = s["artist"].strip().lower()
        if a not in seen_dev_rb:
            seen_dev_rb.add(a)
            dev_rb.append(s)
            if len(dev_rb) == 5:
                break

    comm_d = [
        s for s in songs if s["split"] == "val" and s.get("drum_format") in ("community_pro", "csc_pro") and s.get("has_valid_guitar")
    ]
    comm_g = [s for s in songs if s["split"] == "val" and s.get("style") in ("csc", "comm") and s.get("has_valid_guitar")]
    test_comm_legacy = (comm_d + [s for s in comm_g if s not in comm_d])[:6]

    def _pick_comm_by_artist(artists: list[str]) -> list[dict]:
        picked: list[dict] = []
        for target_a in artists:
            cands = [s for s in comm_d if s["artist"].strip().lower() == target_a]
            cands.sort(key=lambda s: (1 if "live" in s["name"].lower() else 0, s["id"]))
            if cands:
                picked.append(cands[0])
        return picked

    dev_comm = _pick_comm_by_artist(["iron maiden", "lamb of god", "soda stereo"])
    test_comm_diverse = _pick_comm_by_artist(
        ["rage against the machine", "rise against", "radiohead", "red hot chili peppers"]
    )

    return {
        "dev_rb": dev_rb,
        "dev_comm": dev_comm,
        "test_rb_legacy": test_rb_legacy,
        "test_rb_extra": test_rb_extra,
        "test_rb_diverse": test_rb_diverse,
        "test_comm_legacy": test_comm_legacy,
        "test_comm_diverse": test_comm_diverse,
    }


def _json_safe_sections(secs: list[dict] | None) -> list[dict]:
    if not secs:
        return []
    out = []
    for sec in secs:
        d = {}
        for k, v in sec.items():
            if isinstance(v, (np.integer,)):
                d[k] = int(v)
            elif isinstance(v, (np.floating,)):
                d[k] = float(v)
            else:
                d[k] = v
        out.append(d)
    return out


def _song_cached(cache_dir: Path, sid: str) -> bool:
    return (cache_dir / f"{sid}.npz").is_file() and (cache_dir / f"{sid}.json").is_file()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build V7 benchmark cache and verify baseline parity")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_V5_PATH)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--seed", type=int, default=707)
    args = parser.parse_args()

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    slices = select_stratified_slices(manifest["songs"], seed=args.seed)

    unique_songs: list[dict] = []
    seen_ids: set[str] = set()
    for sname in ("dev_rb", "dev_comm", "test_rb_legacy", "test_rb_extra", "test_comm_legacy", "test_comm_diverse"):
        for s in slices[sname]:
            if s["id"] not in seen_ids:
                seen_ids.add(s["id"])
                unique_songs.append(s)

    index = {k: [s["id"] for s in v] for k, v in slices.items()}
    (args.cache_dir / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(f"[V7 Cache] Unique songs={len(unique_songs)} | Slices={{k: len(v) for k, v in index.items()}}", flush=True)
    for k, lst in slices.items():
        print(f"  {k}: {[(s['artist'], s['name']) for s in lst]}", flush=True)

    todo = [s for s in unique_songs if not _song_cached(args.cache_dir, s["id"])]
    if todo:
        prov = [p for p in ("DmlExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
        demucs_6s = get_model("htdemucs_6s")
        demucs_6s.eval()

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

        t_all = time.perf_counter()
        for idx, s in enumerate(todo, 1):
            t0 = time.perf_counter()
            sid = s["id"]
            is_sng = bool(s.get("is_community") or s.get("chart_format") == "sng")
            if is_sng:
                mix = _load_comm_mix(s)
            elif s.get("drum_stems") or s.get("accomp_stems"):
                mix = _load_rb_mix(s)
            else:
                mix = normalize_loudness_stereo(_load_folder_mix(Path(s["song_dir"]), target_sr=SAMPLE_RATE), sr=SAMPLE_RATE)
            dur = mix.shape[1] / float(SAMPLE_RATE)
            mix_mono = mix.mean(axis=0).astype(np.float32)

            vox = separate_vocals_mdx_gpu(mix, sr=SAMPLE_RATE)
            sep_in = vox["instrumental"] if vox is not None else mix
            wav_t = torch.from_numpy(np.ascontiguousarray(sep_in, dtype=np.float32)).unsqueeze(0)
            with torch.no_grad():
                src = apply_model(demucs_6s, wav_t, device="cpu", shifts=1, split=True, overlap=0.20, progress=False)
            stems = {sn: src[0, si].cpu().numpy().astype(np.float32) for si, sn in enumerate(demucs_6s.sources)}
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
            ds_envs_arr = np.stack([ds_envs_d[tag] for tag in DS_TAGS], axis=0).astype(np.float16)
            f7 = compute_drums_v4_features(drums_st, ds_parts, sr=SAMPLE_RATE)
            p_d4 = predict_multichannel_onnx(f7, d4_sess, NUM_CLASSES)
            p_d5 = predict_multichannel_onnx(f7, d5_sess, NUM_CLASSES)

            n_d14 = min(len(p_d1_ds), len(p_d4))
            p_d14 = 0.40 * p_d1_ds[:n_d14] + 0.60 * p_d4[:n_d14]

            beats_h, bpm_h, click_h = estimate_smart_beat_grid(
                p_d14, drums_st.mean(axis=0), lead_m, dur, full_mix_mono=mix_mono
            )
            neural_res = track_beats_neural(mix_mono, dur, sr=SAMPLE_RATE, device="cpu")
            time_sig = 4
            if click_h and neural_res is not None and not neural_res[3] and (0.85 <= neural_res[1] / max(1e-3, bpm_h) <= 1.18):
                if _beat_grid_alignment_err(neural_res[0], p_d14) <= _beat_grid_alignment_err(beats_h, p_d14) + 0.002:
                    beats, _, downbeat_p, is_click, time_sig = neural_res
                else:
                    beats, downbeat_p, is_click, time_sig = beats_h, int(neural_res[2]) % int(neural_res[4]), True, int(neural_res[4])
            elif not click_h and neural_res is not None and (0.85 <= neural_res[1] / max(1e-3, bpm_h) <= 1.18):
                beats, _, downbeat_p, is_click, time_sig = neural_res
            else:
                beats, is_click = beats_h, click_h
                downbeat_p = _align_downbeat(beats, p_d14)

            sections_ev, repeating_secs, _ = analyze_song_structure(
                mix_mono, lead_m, beats, downbeat_p=downbeat_p, res=192, sr=SAMPLE_RATE, stems=stems
            )
            bp_notes = transcribe_lead_midi_onnx(lead_m, sr=SAMPLE_RATE)
            p_g1 = predict_guitar_onnx(lead_m, g1_sess)
            p_g2 = predict_guitar_v2_onnx(lead_m, g2_sess)
            p_g3 = predict_guitar_v2_onnx(lead_m, g3_sess)
            f5 = compute_guitar_v4_features(lead_m, sr=GUITAR_SAMPLE_RATE)
            p_g4 = predict_multichannel_onnx(f5, g4_sess, 29)
            p_g6 = predict_multichannel_onnx(f5, g6_sess, 29)

            grid_t, bpms_g, pib_g, bar_idx_g = beats_list_to_16th_grid(beats, time_sig=time_sig, downbeat_p=downbeat_p)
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

            if is_sng:
                sng = read_sng(Path(s["sng_path"]).read_bytes())
                pd = parse_drums_from_sng_bytes(sng, delay_sec=float(s.get("delay_sec", 0.0)))
                pg = parse_guitar_from_sng_bytes(sng, delay_sec=float(s.get("delay_sec", 0.0)))
            elif s.get("chart_format") == "chart":
                pd = parse_chart_drums(Path(s["chart_path"]), delay_sec=float(s.get("delay_sec", 0.0)))
                pg = parse_chart_guitar(Path(s["chart_path"]), delay_sec=float(s.get("delay_sec", 0.0)))
            else:
                pd = parse_rock_band_drums(Path(s["midi_path"]), delay_sec=float(s.get("delay_sec", 0.0)))
                pg = parse_rock_band_guitar(Path(s["midi_path"]), delay_sec=float(s.get("delay_sec", 0.0)))

            drum_refs = [[round(float(t), 5) for t, c in pd["events"] if c == ci] for ci in range(NUM_CLASSES)]
            guitar_refs = [
                {
                    "t": round(float(ev["t"]), 5),
                    "dur": round(float(ev.get("dur", 0.0)), 5),
                    "frets": [int(f) for f in ev["frets"]],
                    "is_chord": bool(ev.get("is_chord")),
                    "is_sustain": bool(ev.get("is_sustain")),
                }
                for ev in pg["events"]
            ]

            npz_tmp = args.cache_dir / f"{sid}.tmp.npz"
            np.savez(
                npz_tmp,
                lead_mono=lead_m.astype(np.float16),
                ds_envs=ds_envs_arr,
                p_d1_raw=p_d1_raw.astype(np.float16),
                p_d1_ds=p_d1_ds.astype(np.float16),
                p_d4=p_d4.astype(np.float16),
                p_d5=p_d5.astype(np.float16),
                p_g1=p_g1.astype(np.float16),
                p_g2=p_g2.astype(np.float16),
                p_g3=p_g3.astype(np.float16),
                p_g4=p_g4.astype(np.float16),
                p_g6=p_g6.astype(np.float16),
                v5_on=v5_on.astype(np.float16),
            )
            npz_tmp.replace(args.cache_dir / f"{sid}.npz")

            meta_obj = {
                "id": sid,
                "name": s["name"],
                "artist": s["artist"],
                "pack": s.get("pack", ""),
                "duration": float(dur),
                "beats": [float(b) for b in beats],
                "downbeat_p": int(downbeat_p),
                "time_sig": int(time_sig),
                "is_click": bool(is_click),
                "bp_notes": bp_notes or [],
                "sections": _json_safe_sections(sections_ev),
                "repeating_secs": [[int(a), int(b), int(c)] for a, b, c in (repeating_secs or [])],
                "drum_refs": drum_refs,
                "guitar_refs": guitar_refs,
            }
            (args.cache_dir / f"{sid}.json").write_text(json.dumps(meta_obj), encoding="utf-8")
            print(f"  [{idx}/{len(todo)}] cached {s['artist']} - {s['name']} in {time.perf_counter()-t0:.1f}s (total {time.perf_counter()-t_all:.1f}s)", flush=True)

    # Verify V6 baseline replay parity on test_rb_legacy and test_comm_legacy
    print("\n=== V6 BASELINE REPLAY PARITY CHECK ===", flush=True)
    for slice_key in ("test_rb_legacy", "test_comm_legacy"):
        d_probs, d_refs, g_preds, g_refs = [], [], [], []
        for sid in index[slice_key]:
            meta = json.loads((args.cache_dir / f"{sid}.json").read_text(encoding="utf-8"))
            with np.load(args.cache_dir / f"{sid}.npz") as z:
                p_d1 = z["p_d1_ds"].astype(np.float32)
                p_d4 = z["p_d4"].astype(np.float32)
                p_d5 = z["p_d5"].astype(np.float32)
                p_g1 = z["p_g1"].astype(np.float32)
                p_g2 = z["p_g2"].astype(np.float32)
                p_g3 = z["p_g3"].astype(np.float32)
                p_g4 = z["p_g4"][:, :27].astype(np.float32)
                p_g6 = z["p_g6"][:, :27].astype(np.float32)
                v5_on = z["v5_on"].astype(np.float32)
                lead_m = z["lead_mono"].astype(np.float32)

            d_probs.append(blend_drums_v1_v4_v5_surgical(p_d1, p_d4, p_d5))
            d_refs.append([np.asarray(arr, dtype=np.float64) for arr in meta["drum_refs"]])

            n_23 = min(len(p_g2), len(p_g3))
            p23 = (0.40 * p_g2[:n_23] + 0.60 * p_g3[:n_23]).astype(np.float32)
            n_all = min(len(p23), len(p_g4), len(p_g6), len(v5_on), len(p_g1))
            p12346 = (0.25 * p23[:n_all] + 0.25 * p_g4[:n_all] + 0.50 * p_g6[:n_all]).astype(np.float32)
            p1_s = p_g1[:n_all].copy()
            p2_s = p12346.copy()
            p1_s[:, 0] = 0.85 * p1_s[:, 0] + 0.15 * v5_on[:n_all]
            p2_s[:, 0] = 0.85 * p2_s[:, 0] + 0.15 * v5_on[:n_all]

            beats = meta["beats"]
            to_tick = make_tick_converter(beats, res=192)
            to_sec = make_sec_converter(beats, res=192)
            g_preds.append(
                decode_guitar_ensemble_probs(
                    p1_s,
                    p2_s,
                    to_tick=to_tick,
                    to_sec=to_sec,
                    guitar_mono=lead_m,
                    beats=beats,
                    downbeat_tick=meta["downbeat_p"] * 192,
                    duration=meta["duration"],
                    sensitivity=2,
                    is_click_grid=meta["is_click"],
                    bp_notes=meta["bp_notes"],
                )
            )
            g_refs.append(meta["guitar_refs"])

        d_res = evaluate_predictions(d_probs, d_refs, SURGICAL_DRUM_THRESHOLDS, fps=FPS)
        g_res = _score_matched_guitar_pairs(_with_sustain_flag(g_preds), g_refs)
        g_res["score"] = _score_g(g_res)
        d_tot = round(0.5 * d_res["macro_f1"] + 0.5 * d_res["micro_f1"], 4)
        print(
            f"  [{slice_key}] Drums Total={d_tot:.4f} (Macro={d_res['macro_f1']:.4f}, Micro={d_res['micro_f1']:.4f}) | "
            f"Guitar Score={g_res['score']:.4f} (OnsetF1={g_res['onset_f1']:.4f}, ChordF1={g_res['chord_f1']:.4f}, "
            f"SustF1={g_res['sustain_f1']:.4f}, DirAcc={g_res['dir_acc']:.4f}, FretJacc={g_res['fret_jaccard']:.4f})",
            flush=True,
        )


if __name__ == "__main__":
    main()
