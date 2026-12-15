"""Phase 3a: Build 100% Real Separated-Mix Training Cache (BS-Roformer-SW + MelGuitar + DrumSep + YourMT3+) in wave batches."""
from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import json
from pathlib import Path
import random
import time

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch

from chart_builder import (
    V7_DRUM_CLASS_WEIGHTS,
    blend_drums_v7_quad,
    build_smart_lead_stem,
    predict_drums_onnx,
    predict_multichannel_onnx,
)
from config import CHECKPOINTS_DIR, FPS, ML_ROOT, NUM_CLASSES, SAMPLE_RATE
from device_utils import get_ort_providers, get_torch_device_str
from drums_v4_model import compute_drums_v4_features
from eval_v7_bench_cache import DS_TAGS
from guitar_config import GUITAR_FPS, GUITAR_SAMPLE_RATE, MANIFEST_V5_PATH
from guitar_v4_features import compute_guitar_v4_features
from pitch_transcriber import extract_basic_pitch_pianoroll_128
from prepare_guitar_v4_cache import encode_guitar_v4_events
from pro_separator import (
    compute_drumsep_envelopes,
    fuse_drumsep_with_probs,
    separate_drum_parts_drumsep,
    separate_guitar_mel_roformer,
    separate_roformer_6s,
    unload_separator_models,
)
from v8_limits import apply_resource_limits, gpu_cooldown, make_safe_ort_session
import v8_progress as vp
from v8_utils import (
    blend_guitar_stems,
    compute_tom_cqt_3ch,
    load_song_mix_linux,
    normalize_mono_peak,
    parse_song_refs_linux,
)
from yourmt3_transcriber import (
    notes_to_pianoroll_128,
    preload_yourmt3,
    transcribe_guitar_yourmt3,
    unload_yourmt3,
)

DEFAULT_REAL_CACHE_DIR = ML_ROOT / "data_v8_ext4" / "real_train_cache"
DEFAULT_BENCH_INDEX = ML_ROOT / "data_v8_ext4" / "v8_bench_cache" / "index.json"
DEFAULT_P1_REPORT = CHECKPOINTS_DIR / "v8_phase1_report.json"
DEFAULT_P2_REPORT = CHECKPOINTS_DIR / "v8_phase2_report.json"


def select_stratified_real_songs(
    manifest_songs: list[dict],
    excluded_ids: set[str],
    n_train: int = 120,
    n_val: int = 24,
    seed: int = 808,
) -> list[dict]:
    """Select tom-rich, genre-diverse train/val songs strictly outside all 28 benchmark IDs."""
    rng = random.Random(seed)
    d4_cache = ML_ROOT / "data" / "drums_v4_cache"

    # Quick scan of existing drums_v4_cache to prioritize songs rich in floor_tom / tom1 / tom2
    tom_counts: dict[str, tuple[int, int, int]] = {}
    if d4_cache.is_dir():
        for p in d4_cache.glob("*.npz"):
            if p.stem.endswith("_demucs"):
                continue
            try:
                with np.load(p) as z:
                    c = z["event_classes"]
                tom_counts[p.stem] = (int((c == 3).sum()), int((c == 5).sum()), int((c == 7).sum()))
            except Exception:
                continue

    def _pick_split(split_name: str, target_n: int, max_per_artist: int) -> list[dict]:
        pool = []
        for s in manifest_songs:
            sid = s["id"]
            if sid in excluded_ids or s.get("split") != split_name:
                continue
            if s.get("drum_format") not in ("rb_pro", "community_pro", "csc_pro"):
                continue
            if not s.get("has_valid_guitar"):
                continue
            t1, t2, ft = tom_counts.get(sid, (0, 0, 0))
            is_comm = s.get("drum_format") in ("community_pro", "csc_pro")
            # Score strongly favors floor_tom presence + tom1/tom2 richness + community diversity
            score = (3.5 if ft >= 6 else (2.0 if ft >= 2 else 0.0)) + min(2.0, (t1 + t2) / 30.0) + (1.2 if is_comm else 0.0)
            pool.append((score, rng.random(), s))

        pool.sort(key=lambda x: (-x[0], x[1]))
        chosen: list[dict] = []
        artist_cnt: dict[str, int] = defaultdict(int)
        # First pass: cap per artist for high genre/timbre diversity
        for _, _, s in pool:
            a = s.get("artist", "").strip().lower()
            if artist_cnt[a] >= max_per_artist:
                continue
            artist_cnt[a] += 1
            chosen.append(s)
            if len(chosen) >= target_n:
                break
        if len(chosen) < target_n:
            chosen_ids = {x["id"] for x in chosen}
            for _, _, s in pool:
                if s["id"] not in chosen_ids:
                    chosen.append(s)
                    chosen_ids.add(s["id"])
                    if len(chosen) >= target_n:
                        break
        return chosen

    tr = _pick_split("train", n_train, max_per_artist=2)
    va = _pick_split("val", n_val, max_per_artist=2)
    return tr + va


def _compute_norm_stats(dir_path: Path, train_ids: set[str], out_path: Path, n_ch: int, n_bins: int = 128) -> None:
    s_sum = np.zeros((n_ch, n_bins), dtype=np.float64)
    s_sq = np.zeros((n_ch, n_bins), dtype=np.float64)
    n_tot = 0
    for p in sorted(dir_path.glob("*.npz")):
        if p.stem not in train_ids:
            continue
        with np.load(p) as z:
            feat = z["feat"].astype(np.float64)  # (C, T, F)
        s_sum += feat.sum(axis=1)
        s_sq += (feat * feat).sum(axis=1)
        n_tot += feat.shape[1]
    if n_tot <= 0:
        raise RuntimeError(f"No train frames found in {dir_path}")
    mean = (s_sum / n_tot).astype(np.float32)
    var = np.maximum(1e-6, s_sq / n_tot - mean.astype(np.float64) ** 2)
    std = np.sqrt(var).astype(np.float32)
    np.savez(out_path, mean=mean, std=std, n_frames=np.int64(n_tot))
    print(f"Saved norm stats to {out_path} (n_frames={n_tot:,})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 100% real BS-Roformer separated V8 training cache")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_V5_PATH)
    parser.add_argument("--bench-index", type=Path, default=DEFAULT_BENCH_INDEX)
    parser.add_argument("--p1-report", type=Path, default=DEFAULT_P1_REPORT)
    parser.add_argument("--p2-report", type=Path, default=DEFAULT_P2_REPORT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_REAL_CACHE_DIR)
    parser.add_argument("--n-train", type=int, default=64)
    parser.add_argument("--n-val", type=int, default=16)
    parser.add_argument("--wave-size", type=int, default=8)
    args = parser.parse_args()
    apply_resource_limits(cpu_threads=4, vram_fraction=0.68, nice_delta=15)

    drums_dir = args.out_dir / "drums_v8"
    guitar_dir = args.out_dir / "guitar_v8"
    tmp_dir = args.out_dir / "_tmp_wave"
    for d in (drums_dir, guitar_dir, tmp_dir):
        d.mkdir(parents=True, exist_ok=True)

    bench_idx = json.loads(args.bench_index.read_text(encoding="utf-8"))
    excluded_ids: set[str] = set()
    for v in bench_idx.values():
        excluded_ids.update(v)

    p1 = json.loads(args.p1_report.read_text(encoding="utf-8"))
    p2 = json.loads(args.p2_report.read_text(encoding="utf-8"))
    gtr_mode = p1["summary"]["best_guitar_mode"]  # "ro", "mel", or "blend"
    p2_note_mode = p2["summary"]["best_p2_note_mode"]  # "bp", "ymt3", or "fuse_*"
    use_mel_gtr = gtr_mode in ("mel", "blend")
    use_ymt3_roll = p2_note_mode != "bp"
    use_bp_roll = p2_note_mode != "ymt3"

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    sel_file = args.out_dir / "selected_songs.json"
    if sel_file.is_file():
        sel_ids = json.loads(sel_file.read_text(encoding="utf-8"))
        by_id = {s["id"]: s for s in manifest["songs"]}
        selected = [by_id[sid] for sid in sel_ids if sid in by_id]
    else:
        selected = select_stratified_real_songs(
            manifest["songs"], excluded_ids=excluded_ids, n_train=args.n_train, n_val=args.n_val
        )
        sel_file.write_text(json.dumps([s["id"] for s in selected], indent=2), encoding="utf-8")

    n_tot = len(selected)
    train_ids = {s["id"] for s in selected if s.get("split") == "train"}
    val_ids = {s["id"] for s in selected if s.get("split") == "val"}
    todo = [
        s for s in selected
        if not ((drums_dir / f"{s['id']}.npz").is_file() and (guitar_dir / f"{s['id']}.npz").is_file())
    ]
    print(
        f"[Phase 3a Real Cache] Selected={n_tot} (train={len(train_ids)}, val={len(val_ids)}) | "
        f"Todo={len(todo)} | gtr_mode={gtr_mode} | p2_note_mode={p2_note_mode}",
        flush=True,
    )

    vp.update_phase(
        3,
        status="running",
        pct=1.0,
        detail=f"Fase 3a: caché 100% mezclas reales ({n_tot - len(todo)}/{n_tot})",
        substep=f"Separando {len(todo)} temas reales en GPU ROCm (BS-Roformer + DrumSep + YourMT3+)...",
        item_cur=n_tot - len(todo),
        item_total=n_tot,
        log_msg=f"Iniciando Fase 3a: caché real-mix de {n_tot} temas (train={len(train_ids)}, val={len(val_ids)}, gtr={gtr_mode}, pitch={p2_note_mode})",
    )

    if todo:
        prov = get_ort_providers()
        dev = get_torch_device_str()
        d1_sess = make_safe_ort_session(CHECKPOINTS_DIR / "drums_pro_v1.onnx", prov)
        d4_sess = make_safe_ort_session(CHECKPOINTS_DIR / "drums_pro_v4.onnx", prov)
        d5_sess = make_safe_ort_session(CHECKPOINTS_DIR / "drums_pro_v5.onnx", prov)
        d7_sess = make_safe_ort_session(CHECKPOINTS_DIR / "drums_pro_v7.onnx", prov)

        t_all = time.perf_counter()
        done_count = n_tot - len(todo)
        done_in_run = 0

        for w_start in range(0, len(todo), args.wave_size):
            wave = todo[w_start : w_start + args.wave_size]
            w_idx = w_start // args.wave_size + 1
            n_waves = (len(todo) + args.wave_size - 1) // args.wave_size
            print(f"\n=== Wave {w_idx}/{n_waves} ({len(wave)} songs) ===", flush=True)

            # Stage A: Load full mixes & run BS-Roformer-SW on GPU
            valid_wave: list[dict] = []
            for j, s in enumerate(wave, 1):
                sid = s["id"]
                mix_p = tmp_dir / f"{sid}_mix.wav"
                ro_d_p = tmp_dir / f"{sid}_ro_drums.wav"
                ro_l_p = tmp_dir / f"{sid}_ro_lead.wav"
                try:
                    if not (ro_d_p.is_file() and ro_l_p.is_file()):
                        mix = load_song_mix_linux(s, target_sr=SAMPLE_RATE)
                        if mix.shape[1] < SAMPLE_RATE * 10:
                            continue
                        if use_mel_gtr:
                            sf.write(str(mix_p), mix.T, SAMPLE_RATE, subtype="FLOAT")
                        stems = separate_roformer_6s(mix, sr=SAMPLE_RATE, overlap=1)
                        if stems is None:
                            continue
                        lead_ro_st, _ = build_smart_lead_stem(stems, sr=SAMPLE_RATE)
                        sf.write(str(ro_d_p), stems["drums"].T, SAMPLE_RATE, subtype="FLOAT")
                        sf.write(str(ro_l_p), lead_ro_st.T, SAMPLE_RATE, subtype="FLOAT")
                        del mix, stems, lead_ro_st
                        gpu_cooldown(1.5)
                    valid_wave.append(s)
                except Exception as exc:
                    print(f"  [WARN W{w_idx} BS-Roformer] {sid}: {exc}", flush=True)
                frac = (done_count + 0.55 * j) / max(1, n_tot)
                vp.update_phase(
                    3,
                    pct=1.0 + 54.0 * frac,
                    detail=f"Fase 3a Wave {w_idx}/{n_waves} · BS-Roformer ({done_count + j}/{n_tot})",
                    substep=f"BS-Roformer-SW: {s['artist']} - {s['name']}",
                    item_cur=done_count + j,
                    item_total=n_tot,
                    eta_sec=((time.perf_counter() - t_all) / max(0.5, done_in_run + 0.55 * j)) * max(0.0, len(todo) - (done_in_run + 0.55 * j)),
                    write_md=(j % 5 == 0),
                )
            unload_separator_models()

            # Stage B: Mel-Band RoFormer Guitar (only if mel or blend won in Phase 1)
            if use_mel_gtr and valid_wave:
                for j, s in enumerate(valid_wave, 1):
                    sid = s["id"]
                    mel_p = tmp_dir / f"{sid}_mel_gtr.wav"
                    mix_p = tmp_dir / f"{sid}_mix.wav"
                    if not mel_p.is_file() and mix_p.is_file():
                        try:
                            mix, _ = sf.read(str(mix_p), dtype="float32", always_2d=True)
                            res = separate_guitar_mel_roformer(mix.T, sr=SAMPLE_RATE, overlap=2)
                            if res is not None:
                                sf.write(str(mel_p), res["guitar"].T, SAMPLE_RATE, subtype="FLOAT")
                            del mix, res
                            gpu_cooldown(1.2)
                        except Exception as exc:
                            print(f"  [WARN W{w_idx} MelGuitar] {sid}: {exc}", flush=True)
                    mix_p.unlink(missing_ok=True)
                unload_separator_models()

            # Stage C: MDX23C-DrumSep + Drums V8 features + CQT Toms + Base V7 Probs
            for j, s in enumerate(valid_wave, 1):
                sid = s["id"]
                out_d = drums_dir / f"{sid}.npz"
                if out_d.is_file():
                    continue
                try:
                    drums_st, _ = sf.read(str(tmp_dir / f"{sid}_ro_drums.wav"), dtype="float32", always_2d=True)
                    drums_st = drums_st.T
                    ds_parts = separate_drum_parts_drumsep(drums_st, sr=SAMPLE_RATE, overlap=2)
                    if ds_parts is None:
                        continue
                    f7 = compute_drums_v4_features(drums_st, ds_parts, sr=SAMPLE_RATE)
                    t_len = f7.shape[1]
                    ds_envs_d = compute_drumsep_envelopes(ds_parts, t_len, sr=SAMPLE_RATE)
                    ds_envs_arr = np.stack([ds_envs_d[tag] for tag in DS_TAGS], axis=0).astype(np.float16)
                    tom_cqt = compute_tom_cqt_3ch(ds_parts, t_len, sr=SAMPLE_RATE).astype(np.float16)

                    # Compute V7 ensemble base probs so TomCQTNetV8 trains on real production hard negatives!
                    p_d1_raw = predict_drums_onnx(drums_st.mean(axis=0), d1_sess)
                    p_d1_ds = fuse_drumsep_with_probs(p_d1_raw, ds_parts, sr=SAMPLE_RATE)
                    p_d4 = predict_multichannel_onnx(f7, d4_sess, NUM_CLASSES)
                    p_d5 = predict_multichannel_onnx(f7, d5_sess, NUM_CLASSES)
                    p_d7 = predict_multichannel_onnx(f7, d7_sess, NUM_CLASSES)
                    p_base = blend_drums_v7_quad(p_d1_ds, p_d4, p_d5, p7=p_d7, class_weights=V7_DRUM_CLASS_WEIGHTS)

                    _, _, pd, _ = parse_song_refs_linux(s)
                    if pd is None or not pd.get("events"):
                        continue
                    ev_f = np.asarray([int(round(t * FPS)) for t, _ in pd["events"]], dtype=np.int32)
                    ev_c = np.asarray([int(c) for _, c in pd["events"]], dtype=np.uint8)
                    keep = (ev_f >= 0) & (ev_f < t_len)
                    ev_f, ev_c = ev_f[keep], ev_c[keep]

                    tmp_npz = drums_dir / f"{sid}.tmp.npz"
                    np.savez(
                        tmp_npz,
                        feat=f7.astype(np.float16),
                        tom_cqt=tom_cqt,
                        ds_envs=ds_envs_arr,
                        p_base=p_base.astype(np.float16),
                        event_frames=ev_f,
                        event_classes=ev_c,
                        split=np.array(s["split"]),
                    )
                    tmp_npz.replace(out_d)
                    del drums_st, ds_parts, f7, tom_cqt, p_base
                    gpu_cooldown(1.2)
                except Exception as exc:
                    print(f"  [WARN W{w_idx} DrumSep] {sid}: {exc}", flush=True)
            unload_separator_models()

            # Stage D: YourMT3+ (and/or Basic Pitch) + Guitar V8 5-ch features
            if use_ymt3_roll:
                preload_yourmt3(device=dev)
            for j, s in enumerate(valid_wave, 1):
                sid = s["id"]
                out_g = guitar_dir / f"{sid}.npz"
                if out_g.is_file():
                    continue
                try:
                    ro_l_st, _ = sf.read(str(tmp_dir / f"{sid}_ro_lead.wav"), dtype="float32", always_2d=True)
                    lead_ro = normalize_mono_peak(ro_l_st.T.mean(axis=0))
                    mel_p = tmp_dir / f"{sid}_mel_gtr.wav"
                    if gtr_mode == "mel" and mel_p.is_file():
                        mg_st, _ = sf.read(str(mel_p), dtype="float32", always_2d=True)
                        lead_m = normalize_mono_peak(mg_st.T.mean(axis=0))
                    elif gtr_mode == "blend" and mel_p.is_file():
                        mg_st, _ = sf.read(str(mel_p), dtype="float32", always_2d=True)
                        lead_m = blend_guitar_stems(lead_ro, normalize_mono_peak(mg_st.T.mean(axis=0)), mel_weight=0.55)
                    else:
                        lead_m = lead_ro

                    _, _, _, pg = parse_song_refs_linux(s)
                    if pg is None or not pg.get("events"):
                        continue

                    from guitar_v2_features import compute_guitar_v2_features
                    feat3 = compute_guitar_v2_features(lead_m, sr=GUITAR_SAMPLE_RATE)
                    t_len = feat3.shape[1]
                    if t_len < 100:
                        continue

                    ymt3_r = None
                    bp_r = None
                    if use_ymt3_roll:
                        notes_y = transcribe_guitar_yourmt3(lead_m, sr=GUITAR_SAMPLE_RATE, device=dev, isolated_guitar_stem=True)
                        ymt3_r = notes_to_pianoroll_128(notes_y, target_frames=t_len, fps=GUITAR_FPS)
                    if use_bp_roll:
                        bp_r = extract_basic_pitch_pianoroll_128(lead_m, target_frames=t_len, sr=GUITAR_SAMPLE_RATE)

                    if ymt3_r is not None and bp_r is not None:
                        roll_use = np.clip(0.65 * ymt3_r + 0.35 * bp_r, 0.0, 1.0).astype(np.float32)
                    elif ymt3_r is not None:
                        roll_use = ymt3_r
                    else:
                        roll_use = bp_r if bp_r is not None else np.zeros((2, t_len, 128), dtype=np.float32)

                    f5 = np.concatenate([feat3, roll_use[:2, :t_len, :]], axis=0).astype(np.float16)
                    ev_f, ev_d, ev_s15, ev_ct, ev_d7, ev_hp, ev_tp = encode_guitar_v4_events(
                        pg["events"], fps=GUITAR_FPS, t_start_sec=0.0, num_frames=t_len
                    )
                    tmp_npz = guitar_dir / f"{sid}.tmp.npz"
                    np.savez(
                        tmp_npz,
                        feat=f5,
                        ev_frames=ev_f,
                        ev_dur_frames=ev_d,
                        ev_state15=ev_s15,
                        ev_chord_type=ev_ct,
                        ev_dir7=ev_d7,
                        ev_hopo=ev_hp,
                        ev_tap=ev_tp,
                        fps=np.float32(GUITAR_FPS),
                        split=np.array(s["split"]),
                    )
                    tmp_npz.replace(out_g)
                    del ro_l_st, lead_ro, lead_m, f5
                    gpu_cooldown(1.0)
                except Exception as exc:
                    print(f"  [WARN W{w_idx} Guitar] {sid}: {exc}", flush=True)
            if use_ymt3_roll:
                unload_yourmt3()

            # Clean all temp files for this wave
            for s in wave:
                sid = s["id"]
                for suf in ("_mix.wav", "_ro_drums.wav", "_ro_lead.wav", "_mel_gtr.wav"):
                    (tmp_dir / f"{sid}{suf}").unlink(missing_ok=True)

            done_count += len(wave)
            done_in_run += len(wave)
            avg_s = (time.perf_counter() - t_all) / max(1, done_in_run)
            eta = avg_s * max(0, len(todo) - done_in_run)
            print(f"  [Wave {w_idx}/{n_waves} DONE] {done_count}/{n_tot} | avg={avg_s:.1f}s/song | ETA={eta/60:.1f}m", flush=True)
            vp.update_phase(
                3,
                pct=1.0 + 54.0 * (done_count / max(1, n_tot)),
                detail=f"Fase 3a: caché mezclas reales ({done_count}/{n_tot})",
                substep=f"Wave {w_idx}/{n_waves} completa ({avg_s:.1f} s/tema)",
                item_cur=done_count,
                item_total=n_tot,
                eta_sec=eta,
                log_msg=f"Fase 3a Wave {w_idx}/{n_waves} lista: {done_count}/{n_tot} temas reales cacheados ({avg_s:.1f} s/tema)",
            )
            gc.collect()

    try:
        tmp_dir.rmdir()
    except OSError:
        pass

    _compute_norm_stats(drums_dir, train_ids, args.out_dir / "drums_v8_norm_stats.npz", n_ch=7)
    _compute_norm_stats(guitar_dir, train_ids, args.out_dir / "guitar_v8_norm_stats.npz", n_ch=5)
    vp.update_phase(
        3,
        pct=56.0,
        detail="Fase 3a completa · Iniciando Fase 3b (TomCQTNetV8)",
        substep="Caché 100% mezclas reales listo y normalizado",
        log_msg=f"Fase 3a COMPLETA: {len(list(drums_dir.glob('*.npz')))} drums + {len(list(guitar_dir.glob('*.npz')))} guitar reales cacheados",
    )


if __name__ == "__main__":
    main()
