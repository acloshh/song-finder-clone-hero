"""Head-to-head unseen full-mix benchmark comparing Drums v1+DrumSep vs v4 (7ch) and Guitar v123 vs v4 / v1234."""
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

from chart_builder import (
    build_smart_lead_stem,
    decode_audio_bytes_ffmpeg,
    normalize_loudness_stereo,
    predict_drums_onnx,
    predict_guitar_onnx,
    predict_guitar_v2_onnx,
)
from config import CHECKPOINTS_DIR, DRUM_CLASSES, FPS, NUM_CLASSES, SAMPLE_RATE
from drums_v4_model import compute_drums_v4_features
from eval_uvr import load_stereo_mix
from guitar_config import GUITAR_FPS, GUITAR_SAMPLE_RATE, MANIFEST_V4_PATH
from guitar_decoder import _score_matched_guitar_pairs, decode_guitar_ensemble_probs, decode_guitar_v2_probs
from guitar_midi_parser import parse_guitar_from_sng_bytes, parse_rock_band_guitar
from guitar_v4_features import compute_guitar_v4_features
from metrics import evaluate_predictions, pick_peaks
from midi_parser import parse_drums_from_sng_bytes, parse_rock_band_drums
from pro_separator import fuse_drumsep_with_probs, separate_drum_parts_drumsep, separate_vocals_mdx_gpu
from sng_format import read_sng


def predict_multichannel_onnx(feat: np.ndarray, sess: ort.InferenceSession, out_ch: int, chunk_frames: int = 1600, overlap: int = 128) -> np.ndarray:
    total_t = feat.shape[1]
    if total_t == 0:
        return np.zeros((0, out_ch), dtype=np.float32)
    out = np.zeros((total_t, out_ch), dtype=np.float32)
    stride = max(1, chunk_frames - 2 * overlap)
    start = 0
    while start < total_t:
        end = min(total_t, start + chunk_frames)
        win = feat[:, start:end, :]
        pad_t = 0
        if win.shape[1] < 64:
            pad_t = 64 - win.shape[1]
            win = np.pad(win, ((0, 0), (0, pad_t), (0, 0)), mode="edge")
        probs = sess.run(["probs"], {"mel": win[None, :, :, :].astype(np.float32, copy=False)})[0][0]
        if pad_t:
            probs = probs[:-pad_t]
        k0 = 0 if start == 0 else overlap
        k1 = probs.shape[0] if end == total_t else probs.shape[0] - overlap
        out[start + k0 : start + k1] = probs[k0:k1]
        if end == total_t:
            break
        start += stride
    return out


def _score_g(res: dict) -> float:
    return round(
        0.30 * res["onset_f1"] + 0.25 * res["chord_f1"] + 0.20 * res["dir_acc"] + 0.15 * res["fret_jaccard"] + 0.10 * res["sustain_f1"],
        4,
    )


def _load_rb_mix(s: dict) -> np.ndarray:
    mix_paths = [Path(p) for p in s["drum_stems"]] + [
        Path(p) for p in s["accomp_stems"] if Path(p).name.lower() != "song.ogg"
    ]
    return normalize_loudness_stereo(load_stereo_mix(mix_paths, target_sr=SAMPLE_RATE), sr=SAMPLE_RATE)


def _load_comm_mix(s: dict) -> np.ndarray:
    import re

    sng = read_sng(Path(s["sng_path"]).read_bytes())
    by_low = {f["name"].lower(): f for f in sng.get("files", []) if re.search(r"\.(ogg|opus|mp3|wav)$", f["name"], re.I)}
    all_f = [v for k, v in by_low.items() if not re.match(r"^(preview|crowd)\.", k)]
    stems = [decode_audio_bytes_ffmpeg(f["data"], ext=Path(f["name"]).suffix or ".ogg", target_sr=SAMPLE_RATE) for f in all_f]
    n_max = max((x.shape[1] for x in stems), default=0)
    mix = np.zeros((2, n_max), dtype=np.float32)
    for x in stems:
        mix[:, : x.shape[1]] += x
    return normalize_loudness_stereo(mix, sr=SAMPLE_RATE)


def main() -> None:
    parser = argparse.ArgumentParser(description="Unseen full-mix benchmark for Drums v4 and Guitar v4")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_V4_PATH)
    parser.add_argument("--n-rb", type=int, default=5)
    parser.add_argument("--n-comm", type=int, default=6)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    songs = manifest["songs"]

    # Pick exact unseen RB test songs (prefer Dani California + 4 more RB1-4 test songs with stems)
    rb_test_pool = [
        s for s in songs
        if s["split"] == "test" and s.get("drum_format") == "rb_pro" and s.get("has_valid_guitar") and s.get("accomp_stems")
    ]
    rb_test_pool.sort(key=lambda s: (0 if "dani california" in s["name"].lower() else 1, s["id"]))
    rb_bench = rb_test_pool[: args.n_rb]

    # Pick Pleymo false-tom song if in repo/pack for zero-tom regression test
    pleymo = next((s for s in songs if "pleymo" in f"{s['artist']} {s['name']}".lower() and s.get("has_valid_drums")), None)

    comm_val_d = [s for s in songs if s["split"] == "val" and s.get("drum_format") == "community_pro" and s.get("has_valid_guitar")]
    comm_val_g = [s for s in songs if s["split"] == "val" and s.get("is_community") and s.get("has_valid_guitar")]
    comm_bench = (comm_val_d + [s for s in comm_val_g if s not in comm_val_d])[: args.n_comm]

    prov = [p for p in ("DmlExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
    demucs_6s = get_model("htdemucs_6s")
    demucs_6s.eval()

    d1_sess = ort.InferenceSession(str(CHECKPOINTS_DIR / "drums_pro_v1.onnx"), providers=prov)
    d1_meta = json.loads((CHECKPOINTS_DIR / "drums_pro_v1_meta.json").read_text(encoding="utf-8"))
    d4_path = CHECKPOINTS_DIR / "drums_pro_v4.onnx"
    d4_sess = ort.InferenceSession(str(d4_path), providers=prov) if d4_path.is_file() else None
    d4_meta = json.loads((CHECKPOINTS_DIR / "drums_pro_v4_meta.json").read_text(encoding="utf-8")) if d4_path.is_file() else None

    g1_sess = ort.InferenceSession(str(CHECKPOINTS_DIR / "guitar_v1.onnx"), providers=prov)
    g2_sess = ort.InferenceSession(str(CHECKPOINTS_DIR / "guitar_v2.onnx"), providers=prov)
    g3_sess = ort.InferenceSession(str(CHECKPOINTS_DIR / "guitar_v3.onnx"), providers=prov)
    g4_path = CHECKPOINTS_DIR / "guitar_v4.onnx"
    g4_sess = ort.InferenceSession(str(g4_path), providers=prov) if g4_path.is_file() else None

    def _run_suite(bench_songs: list[dict], suite_name: str, is_comm: bool) -> dict:
        d1_probs_all, d4_probs_all, dens_probs_all, d_refs_all = [], [], [], []
        g123_notes, g4_notes, g1234_notes, g_refs_all = [], [], [], []
        for idx, s in enumerate(bench_songs, 1):
            t0 = time.perf_counter()
            mix = _load_comm_mix(s) if is_comm else _load_rb_mix(s)
            dur = mix.shape[1] / float(SAMPLE_RATE)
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

            if s.get("has_valid_drums"):
                if is_comm:
                    sng = read_sng(Path(s["sng_path"]).read_bytes())
                    pd = parse_drums_from_sng_bytes(sng, delay_sec=float(s.get("delay_sec", 0.0)))
                else:
                    pd = parse_rock_band_drums(Path(s["midi_path"]), delay_sec=float(s.get("delay_sec", 0.0)))
                refs_d = [np.asarray([t for t, c in pd["events"] if c == ci], dtype=np.float64) for ci in range(NUM_CLASSES)]
                d_refs_all.append(refs_d)

                ds_parts = separate_drum_parts_drumsep(drums_st, sr=SAMPLE_RATE, overlap=2)
                p_d1 = fuse_drumsep_with_probs(predict_drums_onnx(drums_st.mean(axis=0), d1_sess), ds_parts, sr=SAMPLE_RATE)
                d1_probs_all.append(p_d1)
                if d4_sess is not None:
                    f7 = compute_drums_v4_features(drums_st, ds_parts, sr=SAMPLE_RATE)
                    p_d4 = predict_multichannel_onnx(f7, d4_sess, NUM_CLASSES)
                    n_d = min(len(p_d1), len(p_d4))
                    d4_probs_all.append(p_d4)
                    dens_probs_all.append(0.40 * p_d1[:n_d] + 0.60 * p_d4[:n_d])

            if s.get("has_valid_guitar"):
                if is_comm:
                    sng = read_sng(Path(s["sng_path"]).read_bytes())
                    pg = parse_guitar_from_sng_bytes(sng, delay_sec=float(s.get("delay_sec", 0.0)))
                else:
                    pg = parse_rock_band_guitar(Path(s["midi_path"]), delay_sec=float(s.get("delay_sec", 0.0)))
                g_refs_all.append(pg["events"])

                p1 = predict_guitar_onnx(lead_m, g1_sess)
                p2 = predict_guitar_v2_onnx(lead_m, g2_sess)
                p3 = predict_guitar_v2_onnx(lead_m, g3_sess)
                mn = min(len(p2), len(p3))
                p_23 = 0.40 * p2[:mn] + 0.60 * p3[:mn]
                g123_notes.append(
                    decode_guitar_ensemble_probs(p1, p_23, to_tick=None, duration=dur, sensitivity=2, guitar_mono=lead_m, onset_th=0.35)
                )
                if g4_sess is not None:
                    f5 = compute_guitar_v4_features(lead_m, sr=GUITAR_SAMPLE_RATE)
                    p4 = predict_multichannel_onnx(f5, g4_sess, 29)[:, :27]
                    mn4 = min(len(p_23), len(p4))
                    g4_notes.append(
                        decode_guitar_ensemble_probs(p1, p4, to_tick=None, duration=dur, sensitivity=2, guitar_mono=lead_m, onset_th=0.35)
                    )
                    g1234_notes.append(
                        decode_guitar_ensemble_probs(
                            p1, 0.45 * p_23[:mn4] + 0.55 * p4[:mn4], to_tick=None, duration=dur, sensitivity=2, guitar_mono=lead_m, onset_th=0.35
                        )
                    )
            print(f"[{suite_name} {idx}/{len(bench_songs)}] {s['artist']} - {s['name']} ({time.perf_counter()-t0:.1f}s)", flush=True)

        rep = {}
        if d_refs_all:
            rep["drums_v1_drumsep"] = evaluate_predictions(d1_probs_all, d_refs_all, d1_meta["thresholds"], fps=FPS)
            if d4_probs_all and d4_meta is not None:
                rep["drums_v4_7ch"] = evaluate_predictions(d4_probs_all, d_refs_all, d4_meta["thresholds"], fps=FPS)
                ens_th = [0.5 * (float(a) + float(b)) for a, b in zip(d1_meta["thresholds"], d4_meta["thresholds"])]
                rep["drums_v1_v4_ens"] = evaluate_predictions(dens_probs_all, d_refs_all, ens_th, fps=FPS)
        if g_refs_all:
            r123 = _score_g_dict = _score_matched_guitar_pairs(g123_notes, g_refs_all)
            r123["score"] = _score_g(r123)
            rep["guitar_v123"] = r123
            if g4_notes:
                r4 = _score_matched_guitar_pairs(g4_notes, g_refs_all)
                r4["score"] = _score_g(r4)
                r1234 = _score_matched_guitar_pairs(g1234_notes, g_refs_all)
                r1234["score"] = _score_g(r1234)
                rep["guitar_v4"] = r4
                rep["guitar_v1234"] = r1234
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
        toms_v1 = sum(len(pick_peaks(p1[:, ci], float(d1_meta["thresholds"][ci]), 5, fps=FPS)) for ci in (3, 5, 7))
        pleymo_rep = {"v1_drumsep_toms": int(toms_v1)}
        if d4_sess is not None and d4_meta is not None:
            p4 = predict_multichannel_onnx(compute_drums_v4_features(stems["drums"], ds_p, sr=SAMPLE_RATE), d4_sess, NUM_CLASSES)
            toms_v4 = sum(len(pick_peaks(p4[:, ci], float(d4_meta["thresholds"][ci]), 5, fps=FPS)) for ci in (3, 5, 7))
            pleymo_rep["v4_7ch_toms"] = int(toms_v4)
            n_dp = min(len(p1), len(p4))
            p_ens = 0.40 * p1[:n_dp] + 0.60 * p4[:n_dp]
            ens_th = [0.5 * (float(a) + float(b)) for a, b in zip(d1_meta["thresholds"], d4_meta["thresholds"])]
            toms_ens = sum(len(pick_peaks(p_ens[:, ci], float(ens_th[ci]), 5, fps=FPS)) for ci in (3, 5, 7))
            pleymo_rep["v1_v4_ens_toms"] = int(toms_ens)
        out["pleymo_toms"] = pleymo_rep

    rep_path = CHECKPOINTS_DIR / "v4_benchmark_report.json"
    rep_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n=== BENCHMARK REPORT ===", flush=True)
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
