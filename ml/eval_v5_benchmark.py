"""Head-to-head unseen full-mix benchmark for V5: Drums (v1+v4 vs v5 / ensembles) & Guitar (v1234 vs v5 AR / v5 Hybrid)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import onnxruntime as ort
from demucs.apply import apply_model
from demucs.pretrained import get_model
import torch

from beat_grid_utils import STYLE_TO_ID, beats_list_to_16th_grid, pool_features_to_16th
from beat_tracker import track_beats_neural
from chart_builder import (
    _align_downbeat,
    _beat_grid_alignment_err,
    build_smart_lead_stem,
    decode_audio_bytes_ffmpeg,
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
from eval_uvr import load_stereo_mix
from eval_v4_benchmark import _load_comm_mix, _load_rb_mix, _score_g
from guitar_config import GUITAR_SAMPLE_RATE, MANIFEST_V5_PATH
from guitar_decoder import _score_matched_guitar_pairs, decode_guitar_ensemble_probs
from guitar_midi_parser import parse_guitar_from_sng_bytes, parse_rock_band_guitar
from guitar_v4_features import compute_guitar_v4_features
from guitar_v5_decoder import decode_guitar_v5_hybrid, rollout_guitar_v5_tokens_onnx, tokens_to_guitar_notes
from metrics import evaluate_predictions, pick_peaks
from midi_parser import parse_chart_drums, parse_drums_from_sng_bytes, parse_rock_band_drums
from guitar_midi_parser import parse_chart_guitar, parse_guitar_from_sng_bytes, parse_rock_band_guitar
from prepare_drums_v5_cache import _load_folder_mix
from pro_separator import fuse_drumsep_with_probs, separate_drum_parts_drumsep, separate_vocals_mdx_gpu
from sng_format import read_sng


_CAL_TH_V145 = [0.55, 0.60, 0.55, 0.68, 0.62, 0.62, 0.71, 0.68]


def _avg_ths(*th_lists: list[float]) -> list[float]:
    return [float(sum(vals) / len(vals)) for vals in zip(*th_lists)]


def _blend_drums_v1_v4_v5_cal(p1: np.ndarray, p4: np.ndarray, p5: np.ndarray) -> np.ndarray:
    out = np.empty_like(p1, dtype=np.float32)
    for ci in (0, 1, 2, 4, 6):
        out[:, ci] = 0.35 * p1[:, ci] + 0.35 * p4[:, ci] + 0.30 * p5[:, ci]
    for ci in (3, 5, 7):
        out[:, ci] = 0.42 * p1[:, ci] + 0.43 * p4[:, ci] + 0.15 * p5[:, ci]
    return out


def _with_sustain_flag(songs_notes: list[list[dict]]) -> list[list[dict]]:
    return [
        [{**n, "is_sustain": bool(n.get("is_sustain") or n.get("len", 0) > 0)} for n in song]
        for song in songs_notes
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Unseen full-mix benchmark for Pro Drums v5 and Guitar v5")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_V5_PATH)
    parser.add_argument("--n-rb", type=int, default=5)
    parser.add_argument("--n-comm", type=int, default=6)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    songs = manifest["songs"]

    rb_pool = [
        s for s in songs
        if s["split"] == "test" and s.get("drum_format") == "rb_pro" and s.get("has_valid_guitar") and s.get("accomp_stems")
    ]
    rb_pool.sort(key=lambda s: (0 if "dani california" in s["name"].lower() else 1, s["id"]))
    rb_bench = rb_pool[: args.n_rb]

    pleymo = next((s for s in songs if "pleymo" in f"{s['artist']} {s['name']}".lower() and s.get("has_valid_drums")), None)

    comm_d = [s for s in songs if s["split"] == "val" and s.get("drum_format") in ("community_pro", "csc_pro") and s.get("has_valid_guitar")]
    comm_g = [s for s in songs if s["split"] == "val" and s.get("style") in ("csc", "comm") and s.get("has_valid_guitar")]
    comm_bench = (comm_d + [s for s in comm_g if s not in comm_d])[: args.n_comm]

    prov = [p for p in ("DmlExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
    demucs_6s = get_model("htdemucs_6s")
    demucs_6s.eval()

    d1_sess = ort.InferenceSession(str(CHECKPOINTS_DIR / "drums_pro_v1.onnx"), providers=prov)
    d1_meta = json.loads((CHECKPOINTS_DIR / "drums_pro_v1_meta.json").read_text(encoding="utf-8"))
    d4_sess = ort.InferenceSession(str(CHECKPOINTS_DIR / "drums_pro_v4.onnx"), providers=prov)
    d4_meta = json.loads((CHECKPOINTS_DIR / "drums_pro_v4_meta.json").read_text(encoding="utf-8"))
    d5_path = CHECKPOINTS_DIR / "drums_pro_v5.onnx"
    d5_sess = ort.InferenceSession(str(d5_path), providers=prov) if d5_path.is_file() else None
    d5_meta = json.loads((CHECKPOINTS_DIR / "drums_pro_v5_meta.json").read_text(encoding="utf-8")) if d5_path.is_file() else None

    g1_sess = ort.InferenceSession(str(CHECKPOINTS_DIR / "guitar_v1.onnx"), providers=prov)
    g2_sess = ort.InferenceSession(str(CHECKPOINTS_DIR / "guitar_v2.onnx"), providers=prov)
    g3_sess = ort.InferenceSession(str(CHECKPOINTS_DIR / "guitar_v3.onnx"), providers=prov)
    g4_sess = ort.InferenceSession(str(CHECKPOINTS_DIR / "guitar_v4.onnx"), providers=prov)
    g5_enc_p = CHECKPOINTS_DIR / "guitar_v5_enc.onnx"
    g5_dec_p = CHECKPOINTS_DIR / "guitar_v5_dec.onnx"
    g5_enc = ort.InferenceSession(str(g5_enc_p), providers=prov) if g5_enc_p.is_file() else None
    # Decoder runs tiny 256-step causal sequence fast on DML (bucketed 256 shape) or CPU
    g5_dec = ort.InferenceSession(str(g5_dec_p), providers=prov) if g5_dec_p.is_file() else None

    def _run_suite(bench_songs: list[dict], suite_name: str, is_comm: bool) -> dict:
        d14_all, d5_all, d15_all, d145_all, d145c_all, d_refs_all = [], [], [], [], [], []
        g1234_notes, g5_ar_notes, g5_hyb_notes, g_refs_all = [], [], [], []
        for idx, s in enumerate(bench_songs, 1):
            t0 = time.perf_counter()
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

            # Always compute Drums probabilities (needed for Phase 1 beat alignment too)
            ds_parts = separate_drum_parts_drumsep(drums_st, sr=SAMPLE_RATE, overlap=2)
            p_d1 = fuse_drumsep_with_probs(predict_drums_onnx(drums_st.mean(axis=0), d1_sess), ds_parts, sr=SAMPLE_RATE)
            f7 = compute_drums_v4_features(drums_st, ds_parts, sr=SAMPLE_RATE)
            p_d4 = predict_multichannel_onnx(f7, d4_sess, NUM_CLASSES)
            n_d14 = min(len(p_d1), len(p_d4))
            p_d14 = 0.40 * p_d1[:n_d14] + 0.60 * p_d4[:n_d14]

            if s.get("has_valid_drums"):
                if is_sng:
                    sng = read_sng(Path(s["sng_path"]).read_bytes())
                    pd = parse_drums_from_sng_bytes(sng, delay_sec=float(s.get("delay_sec", 0.0)))
                elif s.get("chart_format") == "chart":
                    pd = parse_chart_drums(Path(s["chart_path"]), delay_sec=float(s.get("delay_sec", 0.0)))
                else:
                    pd = parse_rock_band_drums(Path(s["midi_path"]), delay_sec=float(s.get("delay_sec", 0.0)))
                d_refs_all.append([np.asarray([t for t, c in pd["events"] if c == ci], dtype=np.float64) for ci in range(NUM_CLASSES)])
                d14_all.append(p_d14)
                if d5_sess is not None:
                    p_d5 = predict_multichannel_onnx(f7, d5_sess, NUM_CLASSES)
                    n_d = min(len(p_d1), len(p_d4), len(p_d5))
                    d5_all.append(p_d5[:n_d])
                    d15_all.append(0.40 * p_d1[:n_d] + 0.60 * p_d5[:n_d])
                    d145_all.append(0.30 * p_d1[:n_d] + 0.30 * p_d4[:n_d] + 0.40 * p_d5[:n_d])
                    d145c_all.append(_blend_drums_v1_v4_v5_cal(p_d1[:n_d], p_d4[:n_d], p_d5[:n_d]))

            if s.get("has_valid_guitar"):
                if is_sng:
                    sng = read_sng(Path(s["sng_path"]).read_bytes())
                    pg = parse_guitar_from_sng_bytes(sng, delay_sec=float(s.get("delay_sec", 0.0)))
                elif s.get("chart_format") == "chart":
                    pg = parse_chart_guitar(Path(s["chart_path"]), delay_sec=float(s.get("delay_sec", 0.0)))
                else:
                    pg = parse_rock_band_guitar(Path(s["midi_path"]), delay_sec=float(s.get("delay_sec", 0.0)))
                g_refs_all.append(pg["events"])

                # Phase 1 Dynamic Beat Grid
                beats_h, bpm_h, click_h = estimate_smart_beat_grid(p_d14, drums_st.mean(axis=0), lead_m, dur, full_mix_mono=mix_mono)
                neural_res = track_beats_neural(mix_mono, dur, sr=SAMPLE_RATE, device="cpu")
                time_sig = 4
                if click_h and neural_res is not None and not neural_res[3] and (0.85 <= neural_res[1] / max(1e-3, bpm_h) <= 1.18):
                    if _beat_grid_alignment_err(neural_res[0], p_d14) <= _beat_grid_alignment_err(beats_h, p_d14) + 0.002:
                        beats, _, downbeat_p, is_click, time_sig = neural_res
                    else:
                        beats, downbeat_p, is_click, time_sig = beats_h, neural_res[2] % neural_res[4], True, neural_res[4]
                elif not click_h and neural_res is not None and (0.85 <= neural_res[1] / max(1e-3, bpm_h) <= 1.18):
                    beats, _, downbeat_p, is_click, time_sig = neural_res
                else:
                    beats, is_click = beats_h, click_h
                    downbeat_p = _align_downbeat(beats, p_d14)
                to_tick = make_tick_converter(beats, res=192)
                to_sec = make_sec_converter(beats, res=192)

                p1 = predict_guitar_onnx(lead_m, g1_sess)
                p2 = predict_guitar_v2_onnx(lead_m, g2_sess)
                p3 = predict_guitar_v2_onnx(lead_m, g3_sess)
                f5 = compute_guitar_v4_features(lead_m, sr=GUITAR_SAMPLE_RATE)
                p4 = predict_multichannel_onnx(f5, g4_sess, 29)[:, :27]
                n_23 = min(len(p2), len(p3))
                p23 = 0.40 * p2[:n_23] + 0.60 * p3[:n_23]
                n_234 = min(len(p23), len(p4))
                p1234 = (0.45 * p23[:n_234] + 0.55 * p4[:n_234]).astype(np.float32)

                g1234_notes.append(
                    decode_guitar_ensemble_probs(
                        p1, p1234, to_tick=to_tick, to_sec=to_sec, guitar_mono=lead_m,
                        beats=beats, downbeat_tick=downbeat_p * 192, duration=dur, sensitivity=2, is_click_grid=is_click,
                    )
                )

                if g5_enc is not None and g5_dec is not None:
                    grid_t, bpms_g, pib_g, bar_idx_g = beats_list_to_16th_grid(beats, time_sig=time_sig, downbeat_p=downbeat_p)
                    feat_16, keep = pool_features_to_16th(f5, grid_t, t_start_sec=0.0, fps=FPS)
                    sub_t = grid_t[keep]
                    bpm_n = ((bpms_g[keep] - 120.0) / 40.0).astype(np.float32)
                    tok5, p17_5, h5, t5 = rollout_guitar_v5_tokens_onnx(
                        feat_16, pib_g[keep], (bar_idx_g[keep] % 4), bpm_n,
                        g5_enc, g5_dec, style_id=STYLE_TO_ID["rb"], win_len=256, overlap=64,
                    )
                    g5_ar_notes.append(tokens_to_guitar_notes(tok5, p17_5, h5, t5, sub_t, to_tick=to_tick, duration=dur, res=192))
                    g5_hyb_notes.append(
                        decode_guitar_v5_hybrid(
                            p17_5, h5, t5, sub_t, p1234, p1,
                            to_tick=to_tick, to_sec=to_sec, guitar_mono=lead_m,
                            beats=beats, downbeat_tick=downbeat_p * 192, duration=dur, sensitivity=2, is_click_grid=is_click,
                        )
                    )

            print(f"[{suite_name} {idx}/{len(bench_songs)}] {s['artist']} - {s['name']} ({time.perf_counter()-t0:.1f}s)", flush=True)

        rep = {}
        if d_refs_all:
            th14 = _avg_ths(d1_meta["thresholds"], d4_meta["thresholds"])
            rep["drums_v1_v4_ens"] = evaluate_predictions(d14_all, d_refs_all, th14, fps=FPS)
            if d5_all and d5_meta is not None:
                rep["drums_v5"] = evaluate_predictions(d5_all, d_refs_all, d5_meta["thresholds"], fps=FPS)
                rep["drums_v1_v5_ens"] = evaluate_predictions(d15_all, d_refs_all, _avg_ths(d1_meta["thresholds"], d5_meta["thresholds"]), fps=FPS)
                rep["drums_v1_v4_v5_ens"] = evaluate_predictions(d145_all, d_refs_all, _avg_ths(d1_meta["thresholds"], d4_meta["thresholds"], d5_meta["thresholds"]), fps=FPS)
                rep["drums_v1_v4_v5_cal"] = evaluate_predictions(d145c_all, d_refs_all, _CAL_TH_V145, fps=FPS)
        if g_refs_all:
            r1234 = _score_matched_guitar_pairs(_with_sustain_flag(g1234_notes), g_refs_all)
            r1234["score"] = _score_g(r1234)
            rep["guitar_v1234"] = r1234
            if g5_ar_notes:
                r5a = _score_matched_guitar_pairs(_with_sustain_flag(g5_ar_notes), g_refs_all)
                r5a["score"] = _score_g(r5a)
                r5h = _score_matched_guitar_pairs(_with_sustain_flag(g5_hyb_notes), g_refs_all)
                r5h["score"] = _score_g(r5h)
                rep["guitar_v5_ar"] = r5a
                rep["guitar_v5_hybrid"] = r5h
        return rep

    out = {
        "rb_test": _run_suite(rb_bench, "RB_Test", is_comm=False),
        "comm_val": _run_suite(comm_bench, "Comm_Val", is_comm=True) if comm_bench else {},
    }

    if pleymo is not None:
        pmix = _load_comm_mix(pleymo) if pleymo.get("is_community") else _load_rb_mix(pleymo)
        vox = separate_vocals_mdx_gpu(pmix, sr=SAMPLE_RATE)
        sep_in = vox["instrumental"] if vox is not None else pmix
        wav_t = torch.from_numpy(np.ascontiguousarray(sep_in, dtype=np.float32)).unsqueeze(0)
        with torch.no_grad():
            src = apply_model(demucs_6s, wav_t, device="cpu", shifts=1, split=True, overlap=0.20, progress=False)
        stems = {sn: src[0, si].cpu().numpy().astype(np.float32) for si, sn in enumerate(demucs_6s.sources)}
        ds_p = separate_drum_parts_drumsep(stems["drums"], sr=SAMPLE_RATE, overlap=2)
        p1 = fuse_drumsep_with_probs(predict_drums_onnx(stems["drums"].mean(axis=0), d1_sess), ds_p, sr=SAMPLE_RATE)
        f7p = compute_drums_v4_features(stems["drums"], ds_p, sr=SAMPLE_RATE)
        p4 = predict_multichannel_onnx(f7p, d4_sess, NUM_CLASSES)
        n_dp = min(len(p1), len(p4))
        p14 = 0.40 * p1[:n_dp] + 0.60 * p4[:n_dp]
        th14 = _avg_ths(d1_meta["thresholds"], d4_meta["thresholds"])
        pleymo_rep = {
            "v1_v4_ens_toms": int(sum(len(pick_peaks(p14[:, ci], float(th14[ci]), 5, fps=FPS)) for ci in (3, 5, 7)))
        }
        if d5_sess is not None and d5_meta is not None:
            p5 = predict_multichannel_onnx(f7p, d5_sess, NUM_CLASSES)
            n_all = min(len(p1), len(p4), len(p5))
            th15 = _avg_ths(d1_meta["thresholds"], d5_meta["thresholds"])
            th145 = _avg_ths(d1_meta["thresholds"], d4_meta["thresholds"], d5_meta["thresholds"])
            p15 = 0.40 * p1[:n_all] + 0.60 * p5[:n_all]
            p145 = 0.30 * p1[:n_all] + 0.30 * p4[:n_all] + 0.40 * p5[:n_all]
            p145c = _blend_drums_v1_v4_v5_cal(p1[:n_all], p4[:n_all], p5[:n_all])
            pleymo_rep["v5_toms"] = int(sum(len(pick_peaks(p5[:, ci], float(d5_meta["thresholds"][ci]), 5, fps=FPS)) for ci in (3, 5, 7)))
            pleymo_rep["v1_v5_ens_toms"] = int(sum(len(pick_peaks(p15[:, ci], float(th15[ci]), 5, fps=FPS)) for ci in (3, 5, 7)))
            pleymo_rep["v1_v4_v5_ens_toms"] = int(sum(len(pick_peaks(p145[:, ci], float(th145[ci]), 5, fps=FPS)) for ci in (3, 5, 7)))
            pleymo_rep["v1_v4_v5_cal_toms"] = int(sum(len(pick_peaks(p145c[:, ci], float(_CAL_TH_V145[ci]), 5, fps=FPS)) for ci in (3, 5, 7)))
        out["pleymo_toms"] = pleymo_rep

    rep_path = CHECKPOINTS_DIR / "v5_benchmark_report.json"
    rep_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n=== V5 BENCHMARK REPORT ===", flush=True)
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
