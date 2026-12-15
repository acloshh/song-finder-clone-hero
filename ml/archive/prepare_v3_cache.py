"""Incremental v3 cache builder: GH5 masked drums, 3-ch multitrack guitar, and +140 Real-HTDemucs 6s slices."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
import re
import time
import numpy as np
import torch
from demucs.apply import apply_model
from demucs.pretrained import get_model
from tqdm import tqdm

from chart_builder import build_smart_lead_stem, decode_audio_ffmpeg
from config import CACHE_DIR, FPS, SAMPLE_RATE
from eval_uvr import load_stereo_mix
from features import compute_log_mel, load_and_mix_drums
from guitar_config import (
    DEMUCS_ADAPT_DRUMS_DIR,
    DEMUCS_ADAPT_GUITAR_DIR,
    GUITAR_FPS,
    GUITAR_SAMPLE_RATE,
    GUITAR_V2_BLEED_DIR,
    GUITAR_V2_CACHE_DIR,
    MANIFEST_V3_PATH,
)
from guitar_midi_parser import parse_guitar_chart_any
from guitar_v2_features import compute_guitar_v2_features
from midi_parser import parse_gh5_drums, parse_rock_band_drums
from prepare_v2_cache import (
    NON_GUITAR_BLEED_RE,
    _pick_best_window,
    encode_guitar_v2_events,
    process_one_guitar_v2_bleed,
)
from train import DEFAULT_STATUS_PATH, write_status

GUITAR_STEM_ANY_RE = re.compile(r"^guitar\.(ogg|opus|mp3|wav)$", re.IGNORECASE)
RB_PRO_MASK = np.ones(8, dtype=np.float32)
GH5_MASK = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)


def _load_stereo_any(paths: list[Path], target_sr: int = SAMPLE_RATE) -> np.ndarray:
    try:
        return load_stereo_mix(paths, target_sr=target_sr)
    except Exception:
        stems = [decode_audio_ffmpeg(p, target_sr=target_sr) for p in paths]
        n_max = max((s.shape[1] for s in stems), default=0)
        mix = np.zeros((2, n_max), dtype=np.float32)
        for s in stems:
            mix[:, : s.shape[1]] += s
        return mix


def _load_mono_any(paths: list[Path], target_sr: int = GUITAR_SAMPLE_RATE, peak_norm: float = 0.95) -> np.ndarray:
    try:
        return load_and_mix_drums(paths, target_sr=target_sr, peak_norm=peak_norm)
    except Exception:
        mix = _load_stereo_any(paths, target_sr=target_sr).mean(axis=0).astype(np.float32)
        pk = float(np.max(np.abs(mix))) if len(mix) else 0.0
        if pk > 1e-6:
            mix *= peak_norm / pk
        return mix


def process_one_gh5_drum_song(song: dict, cache_dir: Path, overwrite: bool = False) -> dict:
    out_path = cache_dir / f"{song['id']}.npz"
    if out_path.is_file() and not overwrite:
        return {"id": song["id"], "status": "skipped", "bytes": out_path.stat().st_size}

    drum_paths = [Path(p) for p in song["drum_stems"]]
    waveform = load_and_mix_drums(drum_paths, target_sr=SAMPLE_RATE)
    if len(waveform) == 0:
        return {"id": song["id"], "status": "empty_audio", "bytes": 0}

    mel = compute_log_mel(waveform, sr=SAMPLE_RATE).astype(np.float16)
    parsed = parse_gh5_drums(Path(song["midi_path"]), delay_sec=song["delay_sec"])
    num_frames = mel.shape[0]
    ev_frames, ev_classes = [], []
    for t, cls in parsed["events"]:
        f = int(round(t * FPS))
        if 0 <= f < num_frames:
            ev_frames.append(f)
            ev_classes.append(cls)

    if not ev_frames:
        return {"id": song["id"], "status": "empty_midi", "bytes": 0}

    tmp_path = out_path.with_name(out_path.stem + ".tmp.npz")
    np.savez(
        tmp_path,
        mel=mel,
        event_frames=np.asarray(ev_frames, dtype=np.int32),
        event_classes=np.asarray(ev_classes, dtype=np.uint8),
        class_mask=GH5_MASK,
        duration_sec=np.float32(len(waveform) / SAMPLE_RATE),
        fps=np.float32(FPS),
    )
    os.replace(tmp_path, out_path)
    return {"id": song["id"], "status": "ok", "bytes": out_path.stat().st_size}


def process_one_guitar_v3_song(song: dict, cache_dir: Path, overwrite: bool = False) -> dict:
    out_path = cache_dir / f"{song['id']}.npz"
    if out_path.is_file() and not overwrite:
        return {"id": song["id"], "status": "skipped", "bytes": out_path.stat().st_size}

    sdir = Path(song["song_dir"])
    gtr_matches = [Path(p) for p in song.get("accomp_stems", []) if GUITAR_STEM_ANY_RE.match(Path(p).name)]
    gtr_path = gtr_matches[0] if gtr_matches else (sdir / "guitar.ogg")
    if not gtr_path.is_file():
        return {"id": song["id"], "status": "no_audio", "bytes": 0}

    parsed = parse_guitar_chart_any(song)
    if not parsed["has_guitar_track"] or not parsed["events"]:
        return {"id": song["id"], "status": "empty_midi", "bytes": 0}

    wav = _load_mono_any([gtr_path], target_sr=GUITAR_SAMPLE_RATE, peak_norm=0.95)
    if len(wav) == 0:
        return {"id": song["id"], "status": "empty_audio", "bytes": 0}

    feat = compute_guitar_v2_features(wav, sr=GUITAR_SAMPLE_RATE).astype(np.float16)
    num_frames = feat.shape[1]
    ev_frames, ev_dur, ev_s15, ev_ct, ev_d7 = encode_guitar_v2_events(
        parsed["events"], fps=GUITAR_FPS, t_start_sec=0.0, num_frames=num_frames
    )
    if len(ev_frames) == 0:
        return {"id": song["id"], "status": "empty_midi", "bytes": 0}

    tmp = out_path.with_name(out_path.stem + ".tmp.npz")
    np.savez(
        tmp,
        feat=feat,
        ev_frames=ev_frames,
        ev_dur_frames=ev_dur,
        ev_state15=ev_s15,
        ev_chord_type=ev_ct,
        ev_delta7=ev_d7,
        duration_sec=np.float32(len(wav) / GUITAR_SAMPLE_RATE),
        fps=np.float32(GUITAR_FPS),
    )
    os.replace(tmp, out_path)
    return {"id": song["id"], "status": "ok", "bytes": out_path.stat().st_size}


def select_v3_demucs_batch(
    songs: list[dict],
    n_rb: int = 60,
    n_gh: int = 40,
    n_mix: int = 40,
    seed: int = 123,
) -> list[dict]:
    """Pick +140 NEW train songs not yet in demucs_adapt_cache across RB, GH/BandHero, and Full-Mix."""
    rng = random.Random(seed)
    existing_d = {p.stem for p in DEMUCS_ADAPT_DRUMS_DIR.glob("*.npz")} if DEMUCS_ADAPT_DRUMS_DIR.is_dir() else set()
    existing_g = {p.stem for p in DEMUCS_ADAPT_GUITAR_DIR.glob("*.npz")} if DEMUCS_ADAPT_GUITAR_DIR.is_dir() else set()

    rb_pool = [
        s for s in songs
        if s["split"] == "train"
        and s.get("drum_format") == "rb_pro"
        and s.get("has_valid_guitar")
        and s["id"] not in existing_d
        and [p for p in s.get("accomp_stems", []) if Path(p).name.lower() != "song.ogg"]
    ]
    gh_pool = [
        s for s in songs
        if s["split"] == "train"
        and s.get("drum_format") == "gh5"
        and s.get("has_guitar_stem")
        and s["id"] not in existing_g
    ]
    mix_pool = [
        s for s in songs
        if s["split"] == "train"
        and s.get("needs_demucs_guitar")
        and s.get("full_mix_audio")
        and s["id"] not in existing_g
    ]

    rng.shuffle(rb_pool)
    rng.shuffle(gh_pool)
    rng.shuffle(mix_pool)
    # Prioritize Band Hero & GH5 inside gh_pool for pop/keyboard diversity
    gh_pool.sort(key=lambda s: 0 if s["pack"] in ("BandHero", "GH5", "GH5DLC") else 1)

    picked = rb_pool[:n_rb] + gh_pool[:n_gh] + mix_pool[:n_mix]
    return picked


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare incremental v3 caches + expanded HTDemucs 6s bank")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_V3_PATH)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--add-rb", type=int, default=60)
    parser.add_argument("--add-gh", type=int, default=40)
    parser.add_argument("--add-mix", type=int, default=40)
    parser.add_argument("--adapt-sec", type=float, default=45.0)
    parser.add_argument("--status-file", type=Path, default=DEFAULT_STATUS_PATH)
    args = parser.parse_args()

    torch.set_num_threads(4)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    songs = manifest["songs"]
    t_run = time.perf_counter()

    # Part 1/3: Incremental GH5 masked drums cache
    gh_drums = [s for s in songs if s.get("has_valid_drums") and s.get("drum_format") == "gh5"]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    d_stats = {"ok": 0, "skipped": 0, "empty_audio": 0, "empty_midi": 0, "error": 0}
    write_status(args.status_file, {
        "mode": "v3_cache", "run_name": "v3_cache_prep", "device": "CPU + HTDemucs 6s",
        "phase": "caching_gh_drums", "phase_badge": f"GH5 Drums (0/{len(gh_drums)})",
        "overall_pct": 1.0, "overall_label": f"Paso 1/3 · Cacheando {len(gh_drums)} baterías GH5/Band Hero...",
        "phase_pct": 0.0, "phase_label": "Procesando baterías GH5 (kick, snare, floor_tom)...", "history": [],
    })
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {pool.submit(process_one_gh5_drum_song, s, CACHE_DIR): s for s in gh_drums}
        for idx, fut in enumerate(tqdm(as_completed(futs), total=len(futs), desc="Part 1/3: GH5 drums"), 1):
            try:
                st = fut.result()["status"]
                d_stats[st] = d_stats.get(st, 0) + 1
            except Exception as exc:
                d_stats["error"] += 1
                print(f"\n[GH5 DRUM ERR] {futs[fut]['id']}: {exc}")
            if idx % 20 == 0 or idx == len(gh_drums):
                pct = 100.0 * idx / max(1, len(gh_drums))
                write_status(args.status_file, {
                    "mode": "v3_cache", "run_name": "v3_cache_prep", "device": "CPU + HTDemucs 6s",
                    "phase": "caching_gh_drums", "phase_badge": f"GH5 Drums ({idx}/{len(gh_drums)})",
                    "overall_pct": 0.08 * pct, "overall_label": f"Paso 1/3 · Baterías GH5 ({idx}/{len(gh_drums)})",
                    "phase_pct": pct, "phase_label": f"GH5 ok={d_stats['ok']} saltadas={d_stats['skipped']}",
                    "elapsed_sec": time.perf_counter() - t_run, "history": [],
                })
    print(f"[Part 1/3] GH5 drums cache: {d_stats}", flush=True)

    # Part 2/3: Incremental Guitar 3-ch cache (Band Hero, GH5, GHWT, GH1/2/80s/OnTour, etc.) + extra bleed
    gtr_stem_songs = [s for s in songs if s.get("has_valid_guitar") and s.get("has_guitar_stem")]
    GUITAR_V2_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    GUITAR_V2_BLEED_DIR.mkdir(parents=True, exist_ok=True)

    gh_bleed_cands = [s for s in gtr_stem_songs if s["split"] == "train" and s["pack"] in ("BandHero", "GH5", "GH5DLC", "GHWT")]
    random.Random(42).shuffle(gh_bleed_cands)
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [pool.submit(process_one_guitar_v2_bleed, s, GUITAR_V2_BLEED_DIR) for s in gh_bleed_cands[:25]]
        for fut in futs:
            try:
                fut.result()
            except Exception:
                pass

    g_existing = sum(1 for s in gtr_stem_songs if (GUITAR_V2_CACHE_DIR / f"{s['id']}.npz").is_file())
    g_todo = max(1, len(gtr_stem_songs) - g_existing)
    g_stats = {"ok": 0, "skipped": 0, "empty_midi": 0, "no_audio": 0, "empty_audio": 0, "error": 0}
    t_g0 = time.perf_counter()
    last_st = 0.0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {pool.submit(process_one_guitar_v3_song, s, GUITAR_V2_CACHE_DIR): s for s in gtr_stem_songs}
        for idx, fut in enumerate(tqdm(as_completed(futs), total=len(futs), desc="Part 2/3: Guitar v3 3ch"), 1):
            try:
                st = fut.result()["status"]
                g_stats[st] = g_stats.get(st, 0) + 1
            except Exception as exc:
                g_stats["error"] += 1
                print(f"\n[GTR3 ERR] {futs[fut]['id']}: {exc}")
            now = time.perf_counter()
            if now - last_st >= 2.0 or idx == len(gtr_stem_songs):
                last_st = now
                new_done = max(0, g_stats["ok"] + g_stats["error"])
                rate = new_done / max(0.5, now - t_g0) if new_done >= 2 else 0.0
                eta = max(0.0, g_todo - new_done) / rate if rate > 0 else None
                pct = 100.0 * idx / max(1, len(gtr_stem_songs))
                write_status(args.status_file, {
                    "mode": "v3_cache", "run_name": "v3_cache_prep", "device": "CPU + HTDemucs 6s",
                    "phase": "caching_guitar_v3", "phase_badge": f"Guitar 3ch ({idx}/{len(gtr_stem_songs)})",
                    "overall_pct": 8.0 + 0.22 * pct,
                    "overall_label": f"Paso 2/3 · Extrayendo Guitarra 3ch ({idx}/{len(gtr_stem_songs)})",
                    "phase_pct": pct,
                    "phase_label": f"Guitarra nuevas={g_stats['ok']} saltadas={g_stats['skipped']}",
                    "elapsed_sec": now - t_run, "eta_sec": eta, "steps_per_sec": rate, "history": [],
                })
    print(f"[Part 2/3] Guitar 3ch cache: {g_stats}", flush=True)

    # Part 3/3: +140 NEW Real-HTDemucs 6s 45s slices (RB + BandHero/GH5/GHWT + Full-Mix CHARTS2/Redonditos)
    DEMUCS_ADAPT_DRUMS_DIR.mkdir(parents=True, exist_ok=True)
    DEMUCS_ADAPT_GUITAR_DIR.mkdir(parents=True, exist_ok=True)
    adapt_songs = select_v3_demucs_batch(songs, n_rb=args.add_rb, n_gh=args.add_gh, n_mix=args.add_mix)
    demucs_6s = get_model("htdemucs_6s")
    demucs_6s.eval()
    d_idx_src = demucs_6s.sources.index("drums")

    a_ok = a_err = 0
    t_a0 = time.perf_counter()
    for i, s in enumerate(adapt_songs, 1):
        try:
            is_mix_only = bool(s.get("needs_demucs_guitar"))
            d_fmt = s.get("drum_format")
            parsed_d = None
            if not is_mix_only and s.get("has_valid_drums"):
                parsed_d = (
                    parse_rock_band_drums(Path(s["midi_path"]), delay_sec=s["delay_sec"])
                    if d_fmt == "rb_pro"
                    else parse_gh5_drums(Path(s["midi_path"]), delay_sec=s["delay_sec"])
                )
            parsed_g = parse_guitar_chart_any(s)
            if not parsed_g["events"]:
                continue

            if is_mix_only:
                mix_paths = [Path(s["full_mix_audio"])]
            else:
                mix_paths = [Path(p) for p in s["drum_stems"]] + [
                    Path(p) for p in s["accomp_stems"] if Path(p).name.lower() != "song.ogg"
                ]
            mix = _load_stereo_any(mix_paths, target_sr=SAMPLE_RATE)
            dur = mix.shape[1] / SAMPLE_RATE
            s0 = _pick_best_window(parsed_d["events"] if parsed_d else [], parsed_g["events"], dur, args.adapt_sec)
            i0 = int(round(s0 * SAMPLE_RATE))
            i1 = min(mix.shape[1], i0 + int(round(args.adapt_sec * SAMPLE_RATE)))
            seg = mix[:, i0:i1]
            if seg.shape[1] < int(8.0 * SAMPLE_RATE):
                continue

            wav_t = torch.from_numpy(np.ascontiguousarray(seg, dtype=np.float32)).unsqueeze(0)
            with torch.no_grad():
                sources = apply_model(demucs_6s, wav_t, device="cpu", shifts=0, split=True, overlap=0.15, progress=False)

            stems_dict = {src: sources[0, si].cpu().numpy() for si, src in enumerate(demucs_6s.sources)}

            # Save drums adaptation slice when song has drum labels
            d_out = DEMUCS_ADAPT_DRUMS_DIR / f"{s['id']}.npz"
            if parsed_d and parsed_d["events"] and not d_out.is_file():
                d_mono = stems_dict["drums"].mean(axis=0).astype(np.float32)
                pk_d = float(np.max(np.abs(d_mono)))
                if pk_d > 1e-6:
                    d_mono *= 0.95 / pk_d
                d_mel = compute_log_mel(d_mono, sr=SAMPLE_RATE).astype(np.float16)
                d_nf = d_mel.shape[0]
                df_ev, dc_ev = [], []
                for t, cls in parsed_d["events"]:
                    tr = t - s0
                    if 0.0 <= tr:
                        f = int(round(tr * FPS))
                        if f < d_nf:
                            df_ev.append(f)
                            dc_ev.append(cls)
                if df_ev:
                    c_mask = RB_PRO_MASK if d_fmt == "rb_pro" else GH5_MASK
                    tmp = d_out.with_name(d_out.stem + ".tmp.npz")
                    np.savez(
                        tmp,
                        mel=d_mel,
                        event_frames=np.asarray(df_ev, dtype=np.int32),
                        event_classes=np.asarray(dc_ev, dtype=np.uint8),
                        class_mask=c_mask,
                        duration_sec=np.float32(len(d_mono) / SAMPLE_RATE),
                        fps=np.float32(FPS),
                    )
                    os.replace(tmp, d_out)

            # Save smart lead (guitar + piano + synth crossfade) adaptation slice
            g_out = DEMUCS_ADAPT_GUITAR_DIR / f"{s['id']}.npz"
            if not g_out.is_file():
                lead_st, _ = build_smart_lead_stem(stems_dict, sr=SAMPLE_RATE)
                g_mono = lead_st.mean(axis=0).astype(np.float32)
                pk_g = float(np.max(np.abs(g_mono)))
                if pk_g > 1e-6:
                    g_mono *= 0.95 / pk_g
                g_feat = compute_guitar_v2_features(g_mono, sr=GUITAR_SAMPLE_RATE).astype(np.float16)
                g_nf = g_feat.shape[1]
                gf, gdur, gs15, gct, gd7 = encode_guitar_v2_events(
                    parsed_g["events"], fps=GUITAR_FPS, t_start_sec=s0, num_frames=g_nf
                )
                if len(gf):
                    tmp = g_out.with_name(g_out.stem + ".tmp.npz")
                    np.savez(
                        tmp,
                        feat=g_feat,
                        ev_frames=gf,
                        ev_dur_frames=gdur,
                        ev_state15=gs15,
                        ev_chord_type=gct,
                        ev_delta7=gd7,
                        duration_sec=np.float32(len(g_mono) / GUITAR_SAMPLE_RATE),
                        fps=np.float32(GUITAR_FPS),
                    )
                    os.replace(tmp, g_out)

            a_ok += 1
        except Exception as exc:
            a_err += 1
            print(f"\n[ADAPT ERR] {s['id']}: {exc}", flush=True)

        now = time.perf_counter()
        done_new = a_ok + a_err
        rate = done_new / max(0.5, now - t_a0) if done_new >= 1 else 0.0
        eta = max(0.0, len(adapt_songs) - i) / rate if rate > 0 else None
        pct = 100.0 * i / max(1, len(adapt_songs))
        print(f"  [AdaptV3 {i}/{len(adapt_songs)}] ok={a_ok} err={a_err} | {s['pack']} · {s['artist'][:16]} - {s['name'][:22]}", flush=True)
        write_status(args.status_file, {
            "mode": "v3_cache", "run_name": "v3_cache_prep", "device": "CPU (htdemucs_6s)",
            "phase": "demucs_adapt", "phase_badge": f"HTDemucs 6s ({i}/{len(adapt_songs)})",
            "overall_pct": 30.0 + 0.70 * pct,
            "overall_label": f"Paso 3/3 · Banco Real HTDemucs 6s ({i}/{len(adapt_songs)})",
            "phase_pct": pct,
            "phase_label": f"Separando [{s['pack']}]: {s['artist']} - {s['name']}",
            "elapsed_sec": now - t_run, "eta_sec": eta, "steps_per_sec": rate, "history": [],
        })

    print(
        f"\nAll v3 caches finished in {time.perf_counter()-t_run:.1f}s | adapt ok={a_ok} err={a_err} "
        f"| total_adapt_drums={len(list(DEMUCS_ADAPT_DRUMS_DIR.glob('*.npz')))} "
        f"| total_adapt_guitar={len(list(DEMUCS_ADAPT_GUITAR_DIR.glob('*.npz')))}",
        flush=True,
    )


if __name__ == "__main__":
    main()
