"""Phase 1 V8 Benchmark Cache Builder (Wave-batched ROCm GPU: BS-Roformer-SW + Mel-Band RoFormer Guitar + DrumSep)."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch

from beat_grid_utils import STYLE_TO_ID, beats_list_to_16th_grid, pool_features_to_16th
from beat_tracker import track_beats_neural
from chart_builder import (
    _align_downbeat,
    _beat_grid_alignment_err,
    build_smart_lead_stem,
    compute_toms_spectral_centroid,
    estimate_smart_beat_grid,
    predict_drums_onnx,
    predict_guitar_onnx,
    predict_guitar_v2_onnx,
    predict_multichannel_onnx,
)
from config import CHECKPOINTS_DIR, FPS, ML_ROOT, NUM_CLASSES, SAMPLE_RATE
from device_utils import get_ort_providers, get_torch_device_str
from drums_v4_model import compute_drums_v4_features
from eval_v7_bench_cache import DS_TAGS, _json_safe_sections
from guitar_config import GUITAR_SAMPLE_RATE, MANIFEST_V5_PATH
from guitar_v4_features import compute_guitar_v4_features
from guitar_v5_decoder import project_v5_onsets_to_100fps, rollout_guitar_v5_tokens_onnx
from pitch_transcriber import transcribe_lead_midi_onnx
from pro_separator import (
    compute_drumsep_envelopes,
    fuse_drumsep_with_probs,
    separate_drum_parts_drumsep,
    separate_guitar_mel_roformer,
    separate_roformer_6s,
    unload_separator_models,
)
from structure_analyzer import analyze_song_structure
from v8_limits import apply_resource_limits, gpu_cooldown, make_safe_ort_session
import v8_progress as vp
from v8_utils import (
    blend_guitar_stems,
    compute_tom_cqt_3ch,
    load_song_mix_linux,
    normalize_mono_peak,
    parse_song_refs_linux,
)

DEFAULT_V8_BENCH_DIR = ML_ROOT / "data_v8_ext4" / "v8_bench_cache"


def _song_cached(cache_dir: Path, sid: str) -> bool:
    return (cache_dir / f"{sid}.npz").is_file() and (cache_dir / f"{sid}.json").is_file()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build V8 28-song Benchmark Cache on ROCm GPU")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_V5_PATH)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_V8_BENCH_DIR)
    parser.add_argument("--roformer-overlap", type=int, default=1)
    parser.add_argument("--mel-guitar-overlap", type=int, default=2)
    parser.add_argument("--drumsep-overlap", type=int, default=2)
    args = parser.parse_args()
    apply_resource_limits(cpu_threads=4, vram_fraction=0.68, nice_delta=15)

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = args.cache_dir / "_tmp_stems"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    index_path = args.cache_dir / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    by_id = {s["id"]: s for s in manifest["songs"]}

    unique_ids: list[str] = []
    seen: set[str] = set()
    for sk in ("dev_rb", "dev_comm", "test_rb_legacy", "test_rb_extra", "test_comm_legacy", "test_comm_diverse"):
        for sid in index.get(sk, []):
            if sid not in seen and sid in by_id:
                seen.add(sid)
                unique_ids.append(sid)

    todo_ids = [sid for sid in unique_ids if not _song_cached(args.cache_dir, sid)]
    n_tot = len(unique_ids)
    print(f"[V8 Bench Cache] Unique={n_tot} | Todo={len(todo_ids)}", flush=True)
    if not todo_ids:
        vp.update_phase(1, pct=85.0, detail="Caché 28 temas ya completo", substep="Listo para evaluar Fase 1")
        return

    t_start = time.perf_counter()
    # Save normalized mixes once to tmp for wave processing (deleted at end)
    mix_cache: dict[str, Path] = {}

    # === WAVE 1: BS-Roformer-SW (6-stem separation on ROCm GPU) ===
    vp.update_phase(
        1,
        status="running",
        pct=5.0,
        detail="Oleada 1/4: BS-Roformer-SW (6 pistas en GPU ROCm)",
        substep="Separando 28 temas del benchmark con BS-Roformer-SW en RX 6600...",
        item_cur=0,
        item_total=len(todo_ids),
        log_msg=f"Fase 1 Oleada 1/4: separando {len(todo_ids)} temas con BS-Roformer-SW en GPU ROCm",
    )
    t_w1 = time.perf_counter()
    ro_times: list[float] = []
    for i, sid in enumerate(todo_ids, 1):
        s = by_id[sid]
        mix_p = tmp_dir / f"{sid}_mix.wav"
        ro_drums_p = tmp_dir / f"{sid}_ro_drums.wav"
        ro_lead_p = tmp_dir / f"{sid}_ro_lead.wav"
        ro_bass_p = tmp_dir / f"{sid}_ro_bass.wav"
        if not mix_p.is_file():
            mix = load_song_mix_linux(s, target_sr=SAMPLE_RATE)
            sf.write(str(mix_p), mix.T, SAMPLE_RATE, subtype="FLOAT")
        else:
            mix, _ = sf.read(str(mix_p), dtype="float32", always_2d=True)
            mix = mix.T
        mix_cache[sid] = mix_p

        if not (ro_drums_p.is_file() and ro_lead_p.is_file()):
            t0 = time.perf_counter()
            stems = separate_roformer_6s(mix, sr=SAMPLE_RATE, overlap=args.roformer_overlap)
            if stems is None:
                raise RuntimeError(f"BS-Roformer-SW failed on {sid}")
            lead_ro_st, _ = build_smart_lead_stem(stems, sr=SAMPLE_RATE)
            sf.write(str(ro_drums_p), stems["drums"].T, SAMPLE_RATE, subtype="FLOAT")
            sf.write(str(ro_lead_p), lead_ro_st.T, SAMPLE_RATE, subtype="FLOAT")
            if "bass" in stems:
                sf.write(str(ro_bass_p), stems["bass"].T, SAMPLE_RATE, subtype="FLOAT")
            dt = time.perf_counter() - t0
            ro_times.append(dt)
            print(f"  [W1 BS-Roformer {i}/{len(todo_ids)}] {s['artist']} - {s['name']}: {dt:.1f}s", flush=True)
            del stems, lead_ro_st
            gpu_cooldown(1.5)
        else:
            print(f"  [W1 BS-Roformer {i}/{len(todo_ids)}] {sid}: resumed", flush=True)
        del mix

        avg = sum(ro_times) / len(ro_times) if ro_times else 20.0
        eta = avg * (len(todo_ids) - i)
        vp.update_phase(
            1,
            pct=5.0 + 35.0 * (i / len(todo_ids)),
            detail=f"Oleada 1/4 BS-Roformer-SW ({i}/{len(todo_ids)})",
            substep=f"BS-Roformer-SW: {s['artist']} - {s['name']}",
            item_cur=i,
            item_total=len(todo_ids),
            eta_sec=eta,
            write_md=(i % 4 == 0 or i == len(todo_ids)),
        )
    unload_separator_models()
    print(f"[W1 done in {time.perf_counter()-t_w1:.1f}s | mean={np.mean(ro_times) if ro_times else 0:.1f}s/song]", flush=True)

    # === WAVE 2: Mel-Band RoFormer Guitar (becruily_guitar.ckpt on ROCm GPU) ===
    vp.update_phase(
        1,
        pct=40.0,
        detail="Oleada 2/4: Mel-Band RoFormer Guitar (GPU ROCm)",
        substep="Aislando guitarra con Mel-Band RoFormer Guitar en RX 6600...",
        item_cur=0,
        item_total=len(todo_ids),
        log_msg=f"Fase 1 Oleada 1 completa ({np.mean(ro_times) if ro_times else 0:.1f}s/tema) · Iniciando Oleada 2/4 (Mel-Band RoFormer Guitar)",
    )
    t_w2 = time.perf_counter()
    mg_times: list[float] = []
    for i, sid in enumerate(todo_ids, 1):
        s = by_id[sid]
        mel_gtr_p = tmp_dir / f"{sid}_mel_gtr.wav"
        if not mel_gtr_p.is_file():
            mix, _ = sf.read(str(mix_cache[sid]), dtype="float32", always_2d=True)
            t0 = time.perf_counter()
            res = separate_guitar_mel_roformer(mix.T, sr=SAMPLE_RATE, overlap=args.mel_guitar_overlap)
            if res is None:
                raise RuntimeError(f"Mel-Band RoFormer Guitar failed on {sid}")
            sf.write(str(mel_gtr_p), res["guitar"].T, SAMPLE_RATE, subtype="FLOAT")
            dt = time.perf_counter() - t0
            mg_times.append(dt)
            print(f"  [W2 MelGuitar {i}/{len(todo_ids)}] {s['artist']} - {s['name']}: {dt:.1f}s", flush=True)
            del mix, res
            gpu_cooldown(1.5)
        else:
            print(f"  [W2 MelGuitar {i}/{len(todo_ids)}] {sid}: resumed", flush=True)

        avg = sum(mg_times) / len(mg_times) if mg_times else 6.0
        vp.update_phase(
            1,
            pct=40.0 + 18.0 * (i / len(todo_ids)),
            detail=f"Oleada 2/4 Mel-Band Guitar ({i}/{len(todo_ids)})",
            substep=f"Mel-Band RoFormer Guitar: {s['artist']} - {s['name']}",
            item_cur=i,
            item_total=len(todo_ids),
            eta_sec=avg * (len(todo_ids) - i),
            write_md=(i % 7 == 0 or i == len(todo_ids)),
        )
    unload_separator_models()
    print(f"[W2 done in {time.perf_counter()-t_w2:.1f}s | mean={np.mean(mg_times) if mg_times else 0:.1f}s/song]", flush=True)

    # === WAVE 3: MDX23C-DrumSep on BS-Roformer-SW drums (GPU ROCm) ===
    vp.update_phase(
        1,
        pct=58.0,
        detail="Oleada 3/4: MDX23C-DrumSep sobre drums de BS-Roformer-SW",
        substep="Separando 6 piezas de batería + CQT toms en GPU ROCm...",
        item_cur=0,
        item_total=len(todo_ids),
        log_msg=f"Fase 1 Oleada 2 completa ({np.mean(mg_times) if mg_times else 0:.1f}s/tema) · Iniciando Oleada 3/4 (MDX23C-DrumSep)",
    )
    t_w3 = time.perf_counter()
    ds_times: list[float] = []
    d1_sess_w3 = make_safe_ort_session(CHECKPOINTS_DIR / "drums_pro_v1.onnx", get_ort_providers(), cpu_threads=4)
    for i, sid in enumerate(todo_ids, 1):
        s = by_id[sid]
        ds_npz_p = tmp_dir / f"{sid}_ds_feat.npz"
        if not ds_npz_p.is_file():
            drums_st, _ = sf.read(str(tmp_dir / f"{sid}_ro_drums.wav"), dtype="float32", always_2d=True)
            drums_st = drums_st.T
            t0 = time.perf_counter()
            ds_parts = separate_drum_parts_drumsep(drums_st, sr=SAMPLE_RATE, overlap=args.drumsep_overlap)
            if ds_parts is None:
                raise RuntimeError(f"DrumSep failed on {sid}")
            f7 = compute_drums_v4_features(drums_st, ds_parts, sr=SAMPLE_RATE)
            t_len = f7.shape[1]
            ds_envs_d = compute_drumsep_envelopes(ds_parts, t_len, sr=SAMPLE_RATE)
            ds_envs_arr = np.stack([ds_envs_d[tag] for tag in DS_TAGS], axis=0).astype(np.float16)
            toms_cent, toms_en = compute_toms_spectral_centroid(f7)
            tom_cqt = compute_tom_cqt_3ch(ds_parts, t_len, sr=SAMPLE_RATE).astype(np.float16)
            # Save minimal drumsep part waveforms only if needed? No, f7 + ds_envs + tom_cqt has everything!
            # Also precompute drumsep-fused ratio for p_d1_ds later by saving ds_envs (Wait: fuse_drumsep_with_probs needs ds_parts; compute p_d1 right here or save rms!)
            # Actually compute p_d1_raw & p_d1_ds cleanly in wave 4? Wait: fuse_drumsep_with_probs takes ds_parts -> let's run d1_sess right here!
            np.savez(
                ds_npz_p,
                f7=f7.astype(np.float16),
                ds_envs=ds_envs_arr,
                toms_centroid=toms_cent.astype(np.float16),
                toms_energy=toms_en.astype(np.float16),
                tom_cqt=tom_cqt,
            )
            # Also store tiny p_d1_ds right away using CPU ONNX d1_sess (zero VRAM)
            p_d1_raw = predict_drums_onnx(drums_st.mean(axis=0), d1_sess_w3)
            p_d1_ds = fuse_drumsep_with_probs(p_d1_raw, ds_parts, sr=SAMPLE_RATE)
            np.savez(
                tmp_dir / f"{sid}_d1.npz",
                p_d1_raw=p_d1_raw.astype(np.float16),
                p_d1_ds=p_d1_ds.astype(np.float16),
            )
            dt = time.perf_counter() - t0
            ds_times.append(dt)
            print(f"  [W3 DrumSep+CQT {i}/{len(todo_ids)}] {s['artist']} - {s['name']}: {dt:.1f}s", flush=True)
            del drums_st, ds_parts, f7, ds_envs_d, ds_envs_arr, toms_cent, toms_en, tom_cqt, p_d1_raw, p_d1_ds
            gpu_cooldown(1.5)
        else:
            print(f"  [W3 DrumSep+CQT {i}/{len(todo_ids)}] {sid}: resumed", flush=True)

        avg = sum(ds_times) / len(ds_times) if ds_times else 6.0
        vp.update_phase(
            1,
            pct=58.0 + 17.0 * (i / len(todo_ids)),
            detail=f"Oleada 3/4 DrumSep+CQT ({i}/{len(todo_ids)})",
            substep=f"MDX23C-DrumSep + CQT: {s['artist']} - {s['name']}",
            item_cur=i,
            item_total=len(todo_ids),
            eta_sec=avg * (len(todo_ids) - i),
            write_md=(i % 7 == 0 or i == len(todo_ids)),
        )
    unload_separator_models()
    print(f"[W3 done in {time.perf_counter()-t_w3:.1f}s | mean={np.mean(ds_times) if ds_times else 0:.1f}s/song]", flush=True)

    # === WAVE 4: Beat This! (GPU) + Basic Pitch + V7 ONNX Models on all 3 guitar stems ===
    vp.update_phase(
        1,
        pct=75.0,
        detail="Oleada 4/4: Beat This! + Basic Pitch + ONNX V7 (ro/mel/blend)",
        substep="Extrayendo beats, Basic Pitch y probabilidades base V7...",
        item_cur=0,
        item_total=len(todo_ids),
        log_msg="Fase 1 Oleada 3 completa · Iniciando Oleada 4/4 (inferencia V7 en stems RoFormer)",
    )
    prov = get_ort_providers()
    torch_dev = get_torch_device_str()
    d4_sess = make_safe_ort_session(CHECKPOINTS_DIR / "drums_pro_v4.onnx", prov)
    d5_sess = make_safe_ort_session(CHECKPOINTS_DIR / "drums_pro_v5.onnx", prov)
    d7_sess = make_safe_ort_session(CHECKPOINTS_DIR / "drums_pro_v7.onnx", prov)

    g1_sess = make_safe_ort_session(CHECKPOINTS_DIR / "guitar_v1.onnx", prov)
    g2_sess = make_safe_ort_session(CHECKPOINTS_DIR / "guitar_v2.onnx", prov)
    g3_sess = make_safe_ort_session(CHECKPOINTS_DIR / "guitar_v3.onnx", prov)
    g4_sess = make_safe_ort_session(CHECKPOINTS_DIR / "guitar_v4.onnx", prov)
    g6_sess = make_safe_ort_session(CHECKPOINTS_DIR / "guitar_v6.onnx", prov)
    g7_sess = make_safe_ort_session(CHECKPOINTS_DIR / "guitar_v7.onnx", prov)
    g5_enc = make_safe_ort_session(CHECKPOINTS_DIR / "guitar_v5_enc.onnx", prov)
    g5_dec = make_safe_ort_session(CHECKPOINTS_DIR / "guitar_v5_dec.onnx", prov)

    w4_times: list[float] = []
    for i, sid in enumerate(todo_ids, 1):
        s = by_id[sid]
        t0 = time.perf_counter()
        mix, _ = sf.read(str(mix_cache[sid]), dtype="float32", always_2d=True)
        mix = mix.T
        dur = mix.shape[1] / float(SAMPLE_RATE)
        mix_mono = mix.mean(axis=0).astype(np.float32)

        drums_st, _ = sf.read(str(tmp_dir / f"{sid}_ro_drums.wav"), dtype="float32", always_2d=True)
        drums_mono = drums_st.T.mean(axis=0).astype(np.float32)

        ro_lead_st, _ = sf.read(str(tmp_dir / f"{sid}_ro_lead.wav"), dtype="float32", always_2d=True)
        lead_ro = normalize_mono_peak(ro_lead_st.T.mean(axis=0))

        mel_gtr_st, _ = sf.read(str(tmp_dir / f"{sid}_mel_gtr.wav"), dtype="float32", always_2d=True)
        lead_mel = normalize_mono_peak(mel_gtr_st.T.mean(axis=0))

        lead_blend = blend_guitar_stems(lead_ro, lead_mel, mel_weight=0.55)

        with np.load(tmp_dir / f"{sid}_ds_feat.npz") as zds:
            f7 = zds["f7"].astype(np.float32)
            ds_envs_arr = zds["ds_envs"]
            toms_cent = zds["toms_centroid"]
            toms_en = zds["toms_energy"]
            tom_cqt = zds["tom_cqt"]
        with np.load(tmp_dir / f"{sid}_d1.npz") as zd1:
            p_d1_raw = zd1["p_d1_raw"].astype(np.float32)
            p_d1_ds = zd1["p_d1_ds"].astype(np.float32)

        p_d4 = predict_multichannel_onnx(f7, d4_sess, NUM_CLASSES)
        p_d5 = predict_multichannel_onnx(f7, d5_sess, NUM_CLASSES)
        p_d7 = predict_multichannel_onnx(f7, d7_sess, NUM_CLASSES)

        n_d14 = min(len(p_d1_ds), len(p_d4))
        p_d14 = 0.40 * p_d1_ds[:n_d14] + 0.60 * p_d4[:n_d14]
        beats_h, bpm_h, click_h = estimate_smart_beat_grid(
            p_d14, drums_mono, lead_ro, dur, full_mix_mono=mix_mono
        )
        neural_res = track_beats_neural(mix_mono, dur, sr=SAMPLE_RATE, device=torch_dev)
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

        stems_for_struct = {"drums": drums_st.T, "guitar": ro_lead_st.T}
        if (tmp_dir / f"{sid}_ro_bass.wav").is_file():
            bs_st, _ = sf.read(str(tmp_dir / f"{sid}_ro_bass.wav"), dtype="float32", always_2d=True)
            stems_for_struct["bass"] = bs_st.T
        sections_ev, repeating_secs, _ = analyze_song_structure(
            mix_mono, lead_ro, beats, downbeat_p=downbeat_p, res=192, sr=SAMPLE_RATE, stems=stems_for_struct
        )

        grid_t, bpms_g, pib_g, bar_idx_g = beats_list_to_16th_grid(beats, time_sig=time_sig, downbeat_p=downbeat_p)

        npz_payload: dict[str, np.ndarray] = {
            "drums_f7": f7.astype(np.float16),
            "tom_cqt": tom_cqt,
            "ds_envs": ds_envs_arr,
            "toms_centroid": toms_cent,
            "toms_energy": toms_en,
            "p_d1_raw": p_d1_raw.astype(np.float16),
            "p_d1_ds": p_d1_ds.astype(np.float16),
            "p_d4": p_d4.astype(np.float16),
            "p_d5": p_d5.astype(np.float16),
            "p_d7": p_d7.astype(np.float16),
            "lead_ro": lead_ro.astype(np.float16),
            "lead_mel": lead_mel.astype(np.float16),
            "lead_blend": lead_blend.astype(np.float16),
        }
        bp_by_mode: dict[str, list[dict]] = {}
        for tag, l_mono in (("ro", lead_ro), ("mel", lead_mel), ("blend", lead_blend)):
            bp_notes = transcribe_lead_midi_onnx(l_mono, sr=SAMPLE_RATE)
            bp_by_mode[tag] = bp_notes or []
            p_g1 = predict_guitar_onnx(l_mono, g1_sess)
            p_g2 = predict_guitar_v2_onnx(l_mono, g2_sess)
            p_g3 = predict_guitar_v2_onnx(l_mono, g3_sess)
            f5 = compute_guitar_v4_features(l_mono, sr=GUITAR_SAMPLE_RATE)
            p_g4 = predict_multichannel_onnx(f5, g4_sess, 29)
            p_g6 = predict_multichannel_onnx(f5, g6_sess, 29)
            p_g7 = predict_multichannel_onnx(f5, g7_sess, 29)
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

            npz_payload[f"p_g1_{tag}"] = p_g1.astype(np.float16)
            npz_payload[f"p_g2_{tag}"] = p_g2.astype(np.float16)
            npz_payload[f"p_g3_{tag}"] = p_g3.astype(np.float16)
            npz_payload[f"p_g4_{tag}"] = p_g4.astype(np.float16)
            npz_payload[f"p_g6_{tag}"] = p_g6.astype(np.float16)
            npz_payload[f"p_g7_{tag}"] = p_g7.astype(np.float16)
            npz_payload[f"v5_on_{tag}"] = v5_on.astype(np.float16)

        drum_refs, guitar_refs, _, _ = parse_song_refs_linux(s)
        npz_tmp = args.cache_dir / f"{sid}.tmp.npz"
        np.savez(npz_tmp, **npz_payload)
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
            "bp_notes_ro": bp_by_mode["ro"],
            "bp_notes_mel": bp_by_mode["mel"],
            "bp_notes_blend": bp_by_mode["blend"],
            "sections": _json_safe_sections(sections_ev),
            "repeating_secs": [[int(a), int(b), int(c)] for a, b, c in (repeating_secs or [])],
            "drum_refs": drum_refs or [[] for _ in range(NUM_CLASSES)],
            "guitar_refs": guitar_refs or [],
        }
        (args.cache_dir / f"{sid}.json").write_text(json.dumps(meta_obj), encoding="utf-8")

        # Clean up this song's temp files immediately
        for suf in ("_mix.wav", "_ro_drums.wav", "_ro_lead.wav", "_ro_bass.wav", "_mel_gtr.wav", "_ds_feat.npz", "_d1.npz"):
            (tmp_dir / f"{sid}{suf}").unlink(missing_ok=True)

        dt = time.perf_counter() - t0
        w4_times.append(dt)
        print(f"  [W4 Infer {i}/{len(todo_ids)}] {s['artist']} - {s['name']}: {dt:.1f}s", flush=True)
        del mix, drums_st, ro_lead_st, mel_gtr_st, npz_payload, f7, tom_cqt
        gpu_cooldown(0.5)
        vp.update_phase(
            1,
            pct=75.0 + 18.0 * (i / len(todo_ids)),
            detail=f"Oleada 4/4 Inferencia V7 ({i}/{len(todo_ids)})",
            substep=f"Cacheando features y probs V7: {s['artist']} - {s['name']}",
            item_cur=i,
            item_total=len(todo_ids),
            eta_sec=(sum(w4_times) / len(w4_times)) * (len(todo_ids) - i),
            write_md=(i % 7 == 0 or i == len(todo_ids)),
        )

    try:
        tmp_dir.rmdir()
    except OSError:
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[V8 Bench Cache COMPLETE] Total elapsed: {time.perf_counter()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
