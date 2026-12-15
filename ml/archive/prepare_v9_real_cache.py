"""Phase 1 (V9 Option A): Build 450-song compressed real-mix cache (Drums + TRUE Mel-Band Guitar + YourMT3+ + Bass)."""
from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import json
from pathlib import Path
import random
import time

import numpy as np
import soundfile as sf

from bass_midi_parser import parse_song_bass_linux
from bass_v1_model import BASS_IN_CH, BASS_N_MELS, compute_bass_v1_features
from chart_builder import (
    V7_DRUM_CLASS_WEIGHTS,
    blend_drums_v7_quad,
    predict_drums_onnx,
    predict_multichannel_onnx,
)
from config import CHECKPOINTS_DIR, FPS, ML_ROOT, NUM_CLASSES, SAMPLE_RATE
from device_utils import get_ort_providers, get_torch_device_str
from drums_v4_model import compute_drums_v4_features
from eval_v7_bench_cache import DS_TAGS
from guitar_config import GUITAR_FPS, GUITAR_SAMPLE_RATE, MANIFEST_V5_PATH
from guitar_v2_features import compute_guitar_v2_features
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
import v9_progress as vp
from v8_utils import (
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

DEFAULT_V9_CACHE_DIR = ML_ROOT / "data" / "v9_real_cache"
DEFAULT_V8_DRUMS_DIR = ML_ROOT / "data_v8_ext4" / "real_train_cache" / "drums_v8"
DEFAULT_BENCH_DIR = ML_ROOT / "data_v8_ext4" / "v8_bench_cache"


def select_v9_stratified_songs(
    manifest_songs: list[dict],
    excluded_ids: set[str],
    n_train: int = 380,
    n_val: int = 70,
    seed: int = 909,
) -> list[dict]:
    """Select 450 diverse songs: prioritize ALL eligible Community + tom-rich / genre-diverse Rock Band songs."""
    rng = random.Random(seed)
    d4_cache = ML_ROOT / "data" / "drums_v4_cache"
    v8_existing = {p.stem for p in DEFAULT_V8_DRUMS_DIR.glob("*.npz")} if DEFAULT_V8_DRUMS_DIR.is_dir() else set()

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
            is_comm = bool(s.get("is_community")) or s.get("drum_format") in ("community_pro", "csc_pro")
            # Prioritize: already-cached drums_v8 (+5) + ALL community (+4) + floor_tom/toms (+3.5)
            score = (
                (5.0 if sid in v8_existing else 0.0)
                + (4.0 if is_comm else 0.0)
                + (3.0 if ft >= 6 else (1.8 if ft >= 2 else 0.0))
                + min(2.0, (t1 + t2) / 30.0)
            )
            pool.append((score, rng.random(), s))

        pool.sort(key=lambda x: (-x[0], x[1]))
        chosen: list[dict] = []
        artist_cnt: dict[str, int] = defaultdict(int)
        for _, _, s in pool:
            a = s.get("artist", "").strip().lower()
            is_comm = bool(s.get("is_community")) or s.get("drum_format") in ("community_pro", "csc_pro")
            cap = max_per_artist + (3 if is_comm else 0)
            if artist_cnt[a] >= cap:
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

    tr = _pick_split("train", n_train, max_per_artist=3)
    va = _pick_split("val", n_val, max_per_artist=3)
    return tr + va


def _compute_norm_stats(dir_path: Path, train_ids: set[str], out_path: Path, n_ch: int, n_bins: int) -> None:
    s_sum = np.zeros((n_ch, n_bins), dtype=np.float64)
    s_sq = np.zeros((n_ch, n_bins), dtype=np.float64)
    n_tot = 0
    for p in sorted(dir_path.glob("*.npz")):
        if p.stem not in train_ids:
            continue
        try:
            with np.load(p) as z:
                feat = z["feat"].astype(np.float64)
            s_sum += feat.sum(axis=1)
            s_sq += (feat * feat).sum(axis=1)
            n_tot += feat.shape[1]
        except Exception:
            continue
    if n_tot <= 0:
        raise RuntimeError(f"No train frames found in {dir_path}")
    mean = (s_sum / n_tot).astype(np.float32)
    var = np.maximum(1e-6, s_sq / n_tot - mean.astype(np.float64) ** 2)
    std = np.sqrt(var).astype(np.float32)
    np.savez(out_path, mean=mean, std=std, n_frames=np.int64(n_tot))
    print(f"Saved norm stats -> {out_path.name} (n_frames={n_tot:,})", flush=True)


def ensure_benchmark_bass_cache(manifest_by_id: dict[str, dict], bench_dir: Path) -> None:
    """Populate {sid}_bass.npz (BS-Roformer bass stem + features + PART BASS refs) for the 28 benchmark songs."""
    idx = json.loads((bench_dir / "index.json").read_text(encoding="utf-8"))
    sids = []
    seen = set()
    for sk in ("dev_rb", "dev_comm", "test_rb_legacy", "test_rb_diverse", "test_comm_legacy", "test_comm_diverse"):
        for sid in idx.get(sk, []):
            if sid not in seen:
                seen.add(sid)
                sids.append(sid)

    todo = [sid for sid in sids if not (bench_dir / f"{sid}_bass.npz").is_file() and sid in manifest_by_id]
    if not todo:
        print(f"[Bench Bass] All {len(sids)} benchmark bass files already cached.", flush=True)
        return

    print(f"[Bench Bass] Separating BS-Roformer bass stem for {len(todo)}/{len(sids)} benchmark songs...", flush=True)
    for i, sid in enumerate(todo, 1):
        s = manifest_by_id[sid]
        try:
            mix = load_song_mix_linux(s, target_sr=SAMPLE_RATE)
            stems = separate_roformer_6s(mix, sr=SAMPLE_RATE, overlap=1)
            if stems is None or "bass" not in stems:
                continue
            bass_st = stems["bass"].astype(np.float32)
            bass_m = normalize_mono_peak(bass_st.mean(axis=0))
            feat3 = compute_bass_v1_features(bass_m, sr=SAMPLE_RATE).astype(np.float16)
            pb = parse_song_bass_linux(s)
            bass_refs = pb["events"] if (pb and pb.get("events")) else []
            np.savez_compressed(
                bench_dir / f"{sid}_bass.npz",
                feat=feat3,
                bass_stereo=bass_st.astype(np.float16),
            )
            meta_p = bench_dir / f"{sid}.json"
            if meta_p.is_file():
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                meta["bass_refs"] = bass_refs
                meta_p.write_text(json.dumps(meta), encoding="utf-8")
            del mix, stems, bass_st, bass_m, feat3
            gpu_cooldown(1.2)
            vp.update_phase(
                1,
                pct=min(4.5, 4.5 * (i / len(todo))),
                detail=f"Caché Bass Benchmark ({i}/{len(todo)})",
                substep=f"BS-Roformer Bass (Benchmark): {s['artist']} - {s['name']}",
                item_cur=i,
                item_total=len(todo),
                write_md=(i % 7 == 0),
            )
        except Exception as exc:
            print(f"  [WARN Bench Bass] {sid}: {exc}", flush=True)
    unload_separator_models()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build V9 450-song compressed real-mix cache (Drums + MelGuitar + Bass)")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_V5_PATH)
    parser.add_argument("--bench-dir", type=Path, default=DEFAULT_BENCH_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_V9_CACHE_DIR)
    parser.add_argument("--n-train", type=int, default=380)
    parser.add_argument("--n-val", type=int, default=70)
    parser.add_argument("--wave-size", type=int, default=4)
    parser.add_argument("--max-waves", type=int, default=0, help="If >0, exit after N waves so OS reclaims 100% RAM/VRAM")
    parser.add_argument("--max-duration-sec", type=float, default=390.0, help="Crop songs longer than this (e.g. 20m Rush 2112) to bound RAM/VRAM")
    args = parser.parse_args()

    # CRITICAL: vram_fraction=0.84 so Mel-Band RoFormer Guitar FP16 (6.34 GB peak) NEVER OOMs!
    apply_resource_limits(cpu_threads=4, vram_fraction=0.84, nice_delta=15)

    drums_dir = args.out_dir / "drums_v9"
    guitar_dir = args.out_dir / "guitar_v9"
    bass_dir = args.out_dir / "bass_v9"
    tmp_dir = ML_ROOT / "data_v8_ext4" / "_tmp_v9_wave"
    for d in (drums_dir, guitar_dir, bass_dir, tmp_dir):
        d.mkdir(parents=True, exist_ok=True)

    bench_idx = json.loads((args.bench_dir / "index.json").read_text(encoding="utf-8"))
    excluded_ids: set[str] = set()
    for v in bench_idx.values():
        excluded_ids.update(v)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    by_id = {s["id"]: s for s in manifest["songs"]}

    # Step 0: Ensure benchmark bass stems/refs exist for 4-slice Blind Bass evaluation
    vp.update_phase(
        1,
        status="running",
        pct=0.5,
        detail="Preparando caché Bass del benchmark ciego (28 temas)...",
        substep="Verificando stems Bass en benchmark de 28 temas...",
        log_msg="Iniciando Fase 1 V9: caché comprimido de 450 temas reales (Drums + Mel-Band FP16 + YourMT3+ + Bass)",
    )
    ensure_benchmark_bass_cache(by_id, args.bench_dir)

    sel_file = args.out_dir / "selected_songs_v9.json"
    if sel_file.is_file():
        sel_ids = json.loads(sel_file.read_text(encoding="utf-8"))
        selected = [by_id[sid] for sid in sel_ids if sid in by_id]
    else:
        selected = select_v9_stratified_songs(
            manifest["songs"], excluded_ids=excluded_ids, n_train=args.n_train, n_val=args.n_val
        )
        sel_file.write_text(json.dumps([s["id"] for s in selected], indent=2), encoding="utf-8")

    # Fast reuse: re-compress existing drums_v8 files into drums_v9 so DrumSep doesn't re-run on those 70 songs
    reused_d = 0
    if DEFAULT_V8_DRUMS_DIR.is_dir():
        for s in selected:
            sid = s["id"]
            src_d = DEFAULT_V8_DRUMS_DIR / f"{sid}.npz"
            dst_d = drums_dir / f"{sid}.npz"
            if src_d.is_file() and not dst_d.is_file():
                try:
                    with np.load(src_d) as z:
                        data = {k: z[k] for k in z.files}
                    tmp_p = drums_dir / f"{sid}.tmp.npz"
                    np.savez_compressed(tmp_p, **data)
                    tmp_p.replace(dst_d)
                    reused_d += 1
                except Exception:
                    pass
    if reused_d:
        print(f"[V9 Cache] Reused & compressed {reused_d} existing drums_v8 songs into drums_v9.", flush=True)

    n_tot = len(selected)
    train_ids = {s["id"] for s in selected if s.get("split") == "train"}
    val_ids = {s["id"] for s in selected if s.get("split") == "val"}
    n_comm = sum(1 for s in selected if s.get("is_community") or s.get("drum_format") in ("community_pro", "csc_pro"))

    def _song_done(sid: str) -> bool:
        return (drums_dir / f"{sid}.npz").is_file() and (guitar_dir / f"{sid}.npz").is_file()

    todo = [s for s in selected if not _song_done(s["id"])]
    print(
        f"[V9 Phase 1 Cache] Selected={n_tot} (train={len(train_ids)}, val={len(val_ids)}, comm={n_comm}) | "
        f"Done={n_tot - len(todo)} | Todo={len(todo)} | out={args.out_dir}",
        flush=True,
    )
    vp.update_phase(
        1,
        pct=5.0 + 93.0 * ((n_tot - len(todo)) / max(1, n_tot)),
        detail=f"Fase 1: caché real comprimido ({n_tot - len(todo)}/{n_tot}, {n_comm} comm)",
        substep=f"Separando {len(todo)} temas reales (BS-Roformer + Mel-Band FP16 + DrumSep + YourMT3+ + Bass)...",
        item_cur=n_tot - len(todo),
        item_total=n_tot,
        log_msg=f"Selección V9 lista: {n_tot} temas ({len(train_ids)} train / {len(val_ids)} val, {n_comm} community) · Reutilizados {reused_d} drums_v8 · Pendientes {len(todo)}",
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
        mel_ok_cnt = 0
        bass_ok_cnt = 0

        waves_run = 0
        max_samples = int(args.max_duration_sec * SAMPLE_RATE) if args.max_duration_sec > 0 else 0

        for w_start in range(0, len(todo), args.wave_size):
            if args.max_waves > 0 and waves_run >= args.max_waves:
                print(f"[V9 Phase 1] Reached --max-waves={args.max_waves}; exiting cleanly so OS reclaims 100% RAM/VRAM.", flush=True)
                return
            waves_run += 1
            wave = todo[w_start : w_start + args.wave_size]
            w_idx = w_start // args.wave_size + 1
            n_waves = (len(todo) + args.wave_size - 1) // args.wave_size
            print(f"\n=== V9 Wave {w_idx}/{n_waves} ({len(wave)} songs) ===", flush=True)

            # Stage A: Load full mixes & run BS-Roformer-SW (drums + bass stems)
            valid_wave: list[dict] = []
            for j, s in enumerate(wave, 1):
                sid = s["id"]
                need_d = not (drums_dir / f"{sid}.npz").is_file()
                need_b = not (bass_dir / f"{sid}.npz").is_file()
                mix_p = tmp_dir / f"{sid}_mix.wav"
                ro_d_p = tmp_dir / f"{sid}_ro_drums.wav"
                ro_b_p = tmp_dir / f"{sid}_ro_bass.wav"
                try:
                    mix = load_song_mix_linux(s, target_sr=SAMPLE_RATE)
                    if mix.shape[1] < SAMPLE_RATE * 10:
                        continue
                    if max_samples > 0 and mix.shape[1] > max_samples:
                        print(f"  [Crop] {s['artist']} - {s['name']}: {mix.shape[1]/SAMPLE_RATE:.0f}s -> {args.max_duration_sec:.0f}s", flush=True)
                        mix = mix[:, :max_samples].copy()
                    sf.write(str(mix_p), mix.T, SAMPLE_RATE, subtype="FLOAT")
                    if need_d or need_b:
                        stems = separate_roformer_6s(mix, sr=SAMPLE_RATE, overlap=1)
                        if stems is None:
                            mix_p.unlink(missing_ok=True)
                            continue
                        if need_d:
                            sf.write(str(ro_d_p), stems["drums"].T, SAMPLE_RATE, subtype="FLOAT")
                        if need_b and "bass" in stems:
                            sf.write(str(ro_b_p), stems["bass"].T, SAMPLE_RATE, subtype="FLOAT")
                        del stems
                        gpu_cooldown(1.2)
                    del mix
                    valid_wave.append(s)
                except Exception as exc:
                    print(f"  [WARN W{w_idx} BS-Roformer] {sid}: {exc}", flush=True)
                    mix_p.unlink(missing_ok=True)
                frac = (done_count + 0.45 * j) / max(1, n_tot)
                rate = (time.perf_counter() - t_all) / max(0.5, done_in_run + 0.45 * j)
                vp.update_phase(
                    1,
                    pct=5.0 + 93.0 * frac,
                    detail=f"Wave {w_idx}/{n_waves} · BS-Roformer ({done_count + j}/{n_tot})",
                    substep=f"BS-Roformer-SW: {s['artist']} - {s['name']}",
                    item_cur=done_count + j,
                    item_total=n_tot,
                    eta_sec=rate * max(0.0, len(todo) - (done_in_run + 0.45 * j)),
                    write_md=(j == len(wave)),
                )
            unload_separator_models()

            # Stage B: TRUE Mel-Band RoFormer Guitar FP16 (63.65 dB SNR, 2x faster, verified!)
            for j, s in enumerate(valid_wave, 1):
                sid = s["id"]
                mel_p = tmp_dir / f"{sid}_mel_gtr.wav"
                mix_p = tmp_dir / f"{sid}_mix.wav"
                if not mel_p.is_file() and mix_p.is_file():
                    try:
                        mix, _ = sf.read(str(mix_p), dtype="float32", always_2d=True)
                        res = separate_guitar_mel_roformer(mix.T, sr=SAMPLE_RATE, overlap=1)
                        if res is not None and "guitar" in res:
                            sf.write(str(mel_p), res["guitar"].T, SAMPLE_RATE, subtype="FLOAT")
                            mel_ok_cnt += 1
                        else:
                            print(f"  [WARN W{w_idx} MelGuitar] returned None for {sid}", flush=True)
                        del mix, res
                        gpu_cooldown(1.0)
                    except Exception as exc:
                        print(f"  [WARN W{w_idx} MelGuitar] {sid}: {exc}", flush=True)
                mix_p.unlink(missing_ok=True)
            unload_separator_models()

            # Stage C: MDX23C-DrumSep + Drums V9 compressed cache (only for songs not reused from drums_v8)
            need_ds = [s for s in valid_wave if not (drums_dir / f"{s['id']}.npz").is_file() and (tmp_dir / f"{s['id']}_ro_drums.wav").is_file()]
            for s in need_ds:
                sid = s["id"]
                out_d = drums_dir / f"{sid}.npz"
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
                    np.savez_compressed(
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
                    gpu_cooldown(0.8)
                except Exception as exc:
                    print(f"  [WARN W{w_idx} DrumSep] {sid}: {exc}", flush=True)
            if need_ds:
                unload_separator_models()

            # Stage D: Bass v1 CPU feature extraction from BS-Roformer bass stem (ZERO extra GPU cost!)
            for s in valid_wave:
                sid = s["id"]
                out_b = bass_dir / f"{sid}.npz"
                ro_b_p = tmp_dir / f"{sid}_ro_bass.wav"
                if out_b.is_file() or not ro_b_p.is_file():
                    continue
                try:
                    pb = parse_song_bass_linux(s)
                    if pb is None or len(pb.get("events", [])) < 20:
                        continue
                    bass_st, _ = sf.read(str(ro_b_p), dtype="float32", always_2d=True)
                    bass_m = normalize_mono_peak(bass_st.T.mean(axis=0))
                    f3_b = compute_bass_v1_features(bass_m, sr=SAMPLE_RATE).astype(np.float16)
                    t_len = f3_b.shape[1]
                    ev_f, ev_d, ev_s15, ev_ct, ev_d7, _, _ = encode_guitar_v4_events(
                        pb["events"], fps=FPS, t_start_sec=0.0, num_frames=t_len
                    )
                    tmp_npz = bass_dir / f"{sid}.tmp.npz"
                    np.savez_compressed(
                        tmp_npz,
                        feat=f3_b,
                        ev_frames=ev_f,
                        ev_dur_frames=ev_d,
                        ev_state15=ev_s15,
                        ev_chord_type=ev_ct,
                        ev_dir7=ev_d7,
                        fps=np.float32(FPS),
                        split=np.array(s["split"]),
                    )
                    tmp_npz.replace(out_b)
                    bass_ok_cnt += 1
                    del bass_st, bass_m, f3_b
                except Exception as exc:
                    print(f"  [WARN W{w_idx} Bass] {sid}: {exc}", flush=True)

            # Stage E: YourMT3+ + Basic Pitch on TRUE Mel-Band RoFormer Guitar stem -> Guitar V9 compressed cache
            preload_yourmt3(device=dev)
            for s in valid_wave:
                sid = s["id"]
                out_g = guitar_dir / f"{sid}.npz"
                mel_p = tmp_dir / f"{sid}_mel_gtr.wav"
                if out_g.is_file() or not mel_p.is_file():
                    continue
                try:
                    mg_st, _ = sf.read(str(mel_p), dtype="float32", always_2d=True)
                    lead_m = normalize_mono_peak(mg_st.T.mean(axis=0))
                    _, _, _, pg = parse_song_refs_linux(s)
                    if pg is None or not pg.get("events"):
                        continue

                    feat3 = compute_guitar_v2_features(lead_m, sr=GUITAR_SAMPLE_RATE)
                    t_len = feat3.shape[1]
                    if t_len < 100:
                        continue

                    notes_y = transcribe_guitar_yourmt3(lead_m, sr=GUITAR_SAMPLE_RATE, device=dev, isolated_guitar_stem=True)
                    ymt3_r = notes_to_pianoroll_128(notes_y, target_frames=t_len, fps=GUITAR_FPS)
                    bp_r = extract_basic_pitch_pianoroll_128(lead_m, target_frames=t_len, sr=GUITAR_SAMPLE_RATE)
                    roll_use = np.clip(0.65 * ymt3_r + 0.35 * bp_r, 0.0, 1.0).astype(np.float32)

                    f5 = np.concatenate([feat3, roll_use[:2, :t_len, :]], axis=0).astype(np.float16)
                    ev_f, ev_d, ev_s15, ev_ct, ev_d7, ev_hp, ev_tp = encode_guitar_v4_events(
                        pg["events"], fps=GUITAR_FPS, t_start_sec=0.0, num_frames=t_len
                    )
                    tmp_npz = guitar_dir / f"{sid}.tmp.npz"
                    np.savez_compressed(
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
                        stem_type=np.array("mel_band_roformer_fp16"),
                    )
                    tmp_npz.replace(out_g)
                    del mg_st, lead_m, feat3, ymt3_r, bp_r, roll_use, f5
                    gpu_cooldown(0.8)
                except Exception as exc:
                    print(f"  [WARN W{w_idx} Guitar] {sid}: {exc}", flush=True)
            unload_yourmt3()

            # Clean all temp wav files for this wave immediately
            for s in wave:
                sid = s["id"]
                for suf in ("_mix.wav", "_ro_drums.wav", "_ro_bass.wav", "_mel_gtr.wav"):
                    (tmp_dir / f"{sid}{suf}").unlink(missing_ok=True)
            gc.collect()

            done_count += len(wave)
            done_in_run += len(wave)
            avg_s = (time.perf_counter() - t_all) / max(1, done_in_run)
            rem_s = avg_s * max(0, len(todo) - done_in_run)
            n_d = len(list(drums_dir.glob("*.npz")))
            n_g = len(list(guitar_dir.glob("*.npz")))
            n_b = len(list(bass_dir.glob("*.npz")))
            print(
                f"  [V9 Wave {w_idx}/{n_waves} DONE] {done_count}/{n_tot} | D={n_d} G={n_g} B={n_b} | "
                f"avg={avg_s:.1f}s/song | ETA={rem_s/3600:.2f}h",
                flush=True,
            )
            vp.update_phase(
                1,
                pct=5.0 + 93.0 * (done_count / max(1, n_tot)),
                detail=f"Wave {w_idx}/{n_waves} lista · D={n_d} G={n_g} B={n_b} ({avg_s:.0f} s/tema)",
                substep=f"Wave {w_idx}/{n_waves} completa ({done_count}/{n_tot}, {avg_s:.1f} s/tema)",
                item_cur=done_count,
                item_total=n_tot,
                eta_sec=rem_s,
                log_msg=f"Wave {w_idx}/{n_waves} lista: {done_count}/{n_tot} temas (Drums={n_d}, Mel-Guitar={n_g}, Bass={n_b} · {avg_s:.1f} s/tema)",
                write_md=True,
            )

    # Compute exact normalization stats across real train files
    _compute_norm_stats(drums_dir, train_ids, args.out_dir / "drums_v9_norm_stats.npz", n_ch=7, n_bins=128)
    _compute_norm_stats(guitar_dir, train_ids, args.out_dir / "guitar_v9_norm_stats.npz", n_ch=5, n_bins=128)
    _compute_norm_stats(bass_dir, train_ids, args.out_dir / "bass_v9_norm_stats.npz", n_ch=BASS_IN_CH, n_bins=BASS_N_MELS)

    n_d = len(list(drums_dir.glob("*.npz")))
    n_g = len(list(guitar_dir.glob("*.npz")))
    n_b = len(list(bass_dir.glob("*.npz")))
    vp.update_phase(
        1,
        status="done",
        pct=100.0,
        detail=f"Completa · {n_d} Drums + {n_g} Mel-Guitar + {n_b} Bass reales cacheados",
        substep="Fase 1 completa · pasando a Fase 2 (TomCQTNetV9 + Drums V9 mixto)",
        item_cur=n_tot,
        item_total=n_tot,
        eta_sec=0.0,
        log_msg=f"Fase 1 V9 COMPLETA: {n_d} Drums, {n_g} TRUE Mel-Guitar y {n_b} Bass comprimidos y normalizados",
    )


if __name__ == "__main__":
    main()
