"""Unified v2 cache preparation: extra Harmonix drums, 3-ch guitar_v2 cache, and Real-Demucs adaptation bank."""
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

from config import CACHE_DIR, FPS, SAMPLE_RATE
from eval_uvr import load_stereo_mix
from features import load_and_mix_drums
from guitar_config import (
    DEMUCS_ADAPT_DRUMS_DIR,
    DEMUCS_ADAPT_GUITAR_DIR,
    GUITAR_FPS,
    GUITAR_SAMPLE_RATE,
    GUITAR_V2_BLEED_DIR,
    GUITAR_V2_CACHE_DIR,
    MANIFEST_V2_PATH,
)
from guitar_decoder import GUITAR_STATES, _STATE_CENTROIDS
from guitar_midi_parser import parse_rock_band_guitar
from guitar_v2_features import compute_guitar_v2_features
from midi_parser import parse_rock_band_drums
from prepare_cache import process_one_song as process_one_drum_song
from train import DEFAULT_STATUS_PATH, write_status

NON_GUITAR_BLEED_RE = re.compile(r"^(drums(?:_[1-4])?|rhythm|bass|vocals|keys)\.ogg$", re.IGNORECASE)
_STATE_TO_IDX = {st: idx for idx, st in enumerate(GUITAR_STATES)}


def frets_to_state15(frets: tuple[int, ...]) -> int:
    """Map any Rock Band fret tuple (0..4) to the canonical 15 Guitar Hero state index."""
    if frets in _STATE_TO_IDX:
        return _STATE_TO_IDX[frets]
    fset = set(frets)
    cent = sum(frets) / max(1, len(frets))
    cands = [i for i, st in enumerate(GUITAR_STATES) if len(st) >= 3] if len(frets) >= 3 else [i for i, st in enumerate(GUITAR_STATES) if len(st) == 2]
    if not cands:
        cands = list(range(len(GUITAR_STATES)))
    best_i, best_score = cands[0], -1e9
    for i in cands:
        sset = set(GUITAR_STATES[i])
        jacc = len(fset & sset) / max(1, len(fset | sset))
        sc = jacc - 0.15 * abs(cent - float(_STATE_CENTROIDS[i])) + (0.02 if GUITAR_STATES[i] in ((0, 2), (1, 3), (2, 4)) else 0.0)
        if sc > best_score:
            best_score = sc
            best_i = i
    return best_i


def encode_guitar_v2_events(events: list[dict], fps: float, t_start_sec: float = 0.0, num_frames: int = 100000) -> tuple[np.ndarray, ...]:
    """Encode guitar events in [t_start_sec, t_start_sec + num_frames/fps) into v2 target arrays."""
    ev_frames = []
    ev_dur_frames = []
    ev_state15 = []
    ev_chord_type = []
    ev_delta7 = []
    prev_cent = None

    for ev in events:
        t_rel = float(ev["t"]) - t_start_sec
        if t_rel < 0.0:
            continue
        f = int(round(t_rel * fps))
        if f >= num_frames:
            continue

        frets = tuple(ev["frets"])
        s_idx = frets_to_state15(frets)
        cent = float(_STATE_CENTROIDS[s_idx])
        c_type = 0 if len(frets) <= 1 else (1 if len(frets) == 2 else 2)
        if prev_cent is None:
            d7 = 3
        else:
            d7 = int(round(max(-3.0, min(3.0, cent - prev_cent)))) + 3
        prev_cent = cent

        dur_f = int(round(ev["dur"] * fps)) if ev.get("is_sustain") else 0
        ev_frames.append(f)
        ev_dur_frames.append(dur_f)
        ev_state15.append(s_idx)
        ev_chord_type.append(c_type)
        ev_delta7.append(d7)

    return (
        np.asarray(ev_frames, dtype=np.int32),
        np.asarray(ev_dur_frames, dtype=np.int32),
        np.asarray(ev_state15, dtype=np.uint8),
        np.asarray(ev_chord_type, dtype=np.uint8),
        np.asarray(ev_delta7, dtype=np.uint8),
    )


def process_one_guitar_v2_bleed(song: dict, out_dir: Path, overwrite: bool = False) -> dict:
    out_path = out_dir / f"{song['id']}.npz"
    if out_path.is_file() and not overwrite:
        return {"id": song["id"], "status": "skipped", "bytes": out_path.stat().st_size}

    sdir = Path(song["song_dir"])
    bleed_files = sorted([f for f in sdir.iterdir() if f.is_file() and NON_GUITAR_BLEED_RE.match(f.name)])
    if not bleed_files:
        return {"id": song["id"], "status": "empty", "bytes": 0}

    wav = load_and_mix_drums(bleed_files, target_sr=GUITAR_SAMPLE_RATE, peak_norm=0.95)
    if len(wav) == 0:
        return {"id": song["id"], "status": "empty", "bytes": 0}

    feat = compute_guitar_v2_features(wav, sr=GUITAR_SAMPLE_RATE).astype(np.float16)
    tmp = out_path.with_name(out_path.stem + ".tmp.npz")
    np.savez(tmp, feat=feat)
    os.replace(tmp, out_path)
    return {"id": song["id"], "status": "ok", "bytes": out_path.stat().st_size}


def process_one_guitar_v2_song(song: dict, cache_dir: Path, overwrite: bool = False) -> dict:
    out_path = cache_dir / f"{song['id']}.npz"
    if out_path.is_file() and not overwrite:
        return {"id": song["id"], "status": "skipped", "bytes": out_path.stat().st_size}

    gtr_path = Path(song["song_dir"]) / "guitar.ogg"
    if not gtr_path.is_file():
        return {"id": song["id"], "status": "no_audio", "bytes": 0}

    parsed = parse_rock_band_guitar(Path(song["midi_path"]), delay_sec=song["delay_sec"])
    if not parsed["has_guitar_track"] or not parsed["events"]:
        return {"id": song["id"], "status": "empty_midi", "bytes": 0}

    wav = load_and_mix_drums([gtr_path], target_sr=GUITAR_SAMPLE_RATE, peak_norm=0.95)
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


def _pick_best_window(drum_events: list[tuple[float, int]], guitar_events: list[dict], duration: float, win_sec: float) -> float:
    if duration <= win_sec + 2.0:
        return 0.0
    best_s0, best_sc = 0.0, -1.0
    s0 = 0.0
    while s0 + win_sec <= duration:
        s1 = s0 + win_sec
        sc = 0.0
        for t, c in drum_events:
            if s0 <= t < s1:
                if c in (3, 5, 7):
                    sc += 3.0
                elif c in (4, 6):
                    sc += 1.5
                else:
                    sc += 0.3
        for ev in guitar_events:
            t = ev["t"]
            if s0 <= t < s1:
                sc += 2.0 if ev["is_chord"] else 1.0
        if sc > best_sc:
            best_sc = sc
            best_s0 = s0
        s0 += 5.0
    return best_s0


def select_demucs_adapt_songs(songs: list[dict], count: int) -> list[dict]:
    eligible = [
        s for s in songs
        if s["split"] == "train"
        and s.get("has_valid_drums")
        and s.get("has_valid_guitar")
        and [p for p in s.get("accomp_stems", []) if Path(p).name.lower() != "song.ogg"]
    ]
    scored = []
    for s in eligible:
        cnt = s.get("counts", {})
        toms = cnt.get("tom1", 0) + cnt.get("tom2", 0) + cnt.get("floor_tom", 0)
        cym = min(150, cnt.get("ride", 0) + cnt.get("crash", 0))
        extra = 80 if s["pack"] in ("GDRB", "LRB", "TBRB") else 0
        sc = 2.5 * toms + 0.8 * cym + 0.25 * s.get("num_events", 0) + extra
        scored.append((sc, s))
    scored.sort(key=lambda x: -x[0])

    # Reserve up to ~25% slots for new Harmonix packs + top diverse RB1-4 songs
    picked = []
    used_ids = set()
    new_pack_cap = max(1, count // 4)
    for _, s in scored:
        if s["pack"] in ("GDRB", "LRB", "TBRB") and len(picked) < new_pack_cap:
            picked.append(s)
            used_ids.add(s["id"])
    for _, s in scored:
        if len(picked) >= count:
            break
        if s["id"] not in used_ids:
            picked.append(s)
            used_ids.add(s["id"])
    return picked[:count]


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare all v2 caches (drums, 3ch guitar, Real-Demucs bank)")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_V2_PATH)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--bleed-count", type=int, default=50)
    parser.add_argument("--adapt-count", type=int, default=100)
    parser.add_argument("--adapt-sec", type=float, default=50.0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--status-file", type=Path, default=DEFAULT_STATUS_PATH)
    args = parser.parse_args()

    torch.set_num_threads(4)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    songs = manifest["songs"]
    t_run = time.perf_counter()

    # 1. Extra Drums Log-Mel Cache (only uncached songs are processed)
    drum_songs = [s for s in songs if s.get("has_valid_drums")]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    d_ok = d_skip = d_err = 0
    write_status(args.status_file, {
        "mode": "v2_cache", "run_name": "v2_cache_prep", "device": "CPU (torchaudio + HTDemucs 6s)",
        "phase": "caching_drums", "phase_badge": "Caché Batería v2",
        "overall_pct": 2.0, "overall_label": "Paso 1/3 · Cacheando baterías extra (GDRB/LRB/TBRB)...",
        "phase_pct": 0.0, "phase_label": "Escaneando caché existente...", "history": [],
    })
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {pool.submit(process_one_drum_song, s, CACHE_DIR, args.overwrite): s for s in drum_songs}
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Part 1/3: Drums cache"):
            try:
                st = fut.result()["status"]
                if st == "ok": d_ok += 1
                elif st == "skipped": d_skip += 1
            except Exception as exc:
                d_err += 1
                print(f"\n[DRUM ERR] {futs[fut]['id']}: {exc}")
    print(f"[Part 1/3] Drums cache: ok={d_ok} skipped={d_skip} err={d_err}", flush=True)

    # 2. Guitar v2 Bleed Bank + 3-Channel Features Cache
    guitar_songs = [s for s in songs if s.get("has_valid_guitar")]
    GUITAR_V2_BLEED_DIR.mkdir(parents=True, exist_ok=True)
    GUITAR_V2_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    train_cands = [s for s in guitar_songs if s["split"] == "train"]
    rng = random.Random(42)
    rng.shuffle(train_cands)
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {pool.submit(process_one_guitar_v2_bleed, s, GUITAR_V2_BLEED_DIR, args.overwrite): s for s in train_cands[:args.bleed_count]}
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Guitar v2 bleed bank"):
            try:
                fut.result()
            except Exception as exc:
                print(f"\n[BLEED ERR] {futs[fut]['id']}: {exc}")

    g_existing = sum(1 for s in guitar_songs if (GUITAR_V2_CACHE_DIR / f"{s['id']}.npz").is_file())
    g_todo = max(1, len(guitar_songs) - g_existing)
    g_stats = {"ok": 0, "skipped": 0, "empty_midi": 0, "no_audio": 0, "empty_audio": 0, "error": 0}
    t_g0 = time.perf_counter()
    last_st = 0.0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {pool.submit(process_one_guitar_v2_song, s, GUITAR_V2_CACHE_DIR, args.overwrite): s for s in guitar_songs}
        for idx, fut in enumerate(tqdm(as_completed(futs), total=len(futs), desc="Part 2/3: Guitar v2 3ch cache"), 1):
            try:
                st = fut.result()["status"]
                g_stats[st] = g_stats.get(st, 0) + 1
            except Exception as exc:
                g_stats["error"] += 1
                print(f"\n[GTR2 ERR] {futs[fut]['id']}: {exc}")
            now = time.perf_counter()
            if now - last_st >= 2.0 or idx == len(guitar_songs):
                last_st = now
                new_done = max(0, idx - g_stats["skipped"])
                rate = new_done / max(0.5, now - t_g0) if new_done >= 3 else 0.0
                eta = max(0.0, g_todo - new_done) / rate if rate > 0 else None
                pct = 100.0 * idx / max(1, len(guitar_songs))
                write_status(args.status_file, {
                    "mode": "v2_cache", "run_name": "v2_cache_prep", "device": "CPU (torchaudio + HTDemucs 6s)",
                    "phase": "caching_guitar_v2", "phase_badge": f"Guitar v2 ({idx}/{len(guitar_songs)})",
                    "overall_pct": 5.0 + 0.45 * pct,
                    "overall_label": f"Paso 2/3 · Extrayendo 3 canales Guitar v2 ({idx}/{len(guitar_songs)})",
                    "phase_pct": pct,
                    "phase_label": f"Guitarras v2: {idx}/{len(guitar_songs)} (nuevas={g_stats['ok']}, saltadas={g_stats['skipped']})",
                    "elapsed_sec": now - t_run, "eta_sec": eta, "steps_per_sec": rate, "history": [],
                })
    print(f"[Part 2/3] Guitar v2 cache: {g_stats}", flush=True)

    # 3. Real-Demucs Domain Adaptation Bank (drums + 3ch guitar from full mixes via htdemucs_6s)
    DEMUCS_ADAPT_DRUMS_DIR.mkdir(parents=True, exist_ok=True)
    DEMUCS_ADAPT_GUITAR_DIR.mkdir(parents=True, exist_ok=True)
    adapt_songs = select_demucs_adapt_songs(songs, count=args.adapt_count)
    demucs_6s = get_model("htdemucs_6s")
    demucs_6s.eval()
    d_idx_src = demucs_6s.sources.index("drums")
    g_idx_src = demucs_6s.sources.index("guitar")

    from features import compute_log_mel
    a_ok = a_skip = a_err = 0
    t_a0 = time.perf_counter()
    for i, s in enumerate(adapt_songs, 1):
        d_out = DEMUCS_ADAPT_DRUMS_DIR / f"{s['id']}.npz"
        g_out = DEMUCS_ADAPT_GUITAR_DIR / f"{s['id']}.npz"
        if d_out.is_file() and g_out.is_file() and not args.overwrite:
            a_skip += 1
            continue
        try:
            parsed_d = parse_rock_band_drums(Path(s["midi_path"]), delay_sec=s["delay_sec"])
            parsed_g = parse_rock_band_guitar(Path(s["midi_path"]), delay_sec=s["delay_sec"])
            if not parsed_d["events"] or not parsed_g["events"]:
                continue
            mix_paths = [Path(p) for p in s["drum_stems"]] + [
                Path(p) for p in s["accomp_stems"] if Path(p).name.lower() != "song.ogg"
            ]
            mix = load_stereo_mix(mix_paths, target_sr=SAMPLE_RATE)
            dur = mix.shape[1] / SAMPLE_RATE
            s0 = _pick_best_window(parsed_d["events"], parsed_g["events"], dur, args.adapt_sec)
            i0 = int(round(s0 * SAMPLE_RATE))
            i1 = min(mix.shape[1], i0 + int(round(args.adapt_sec * SAMPLE_RATE)))
            seg = mix[:, i0:i1]
            if seg.shape[1] < int(8.0 * SAMPLE_RATE):
                continue

            wav_t = torch.from_numpy(np.ascontiguousarray(seg, dtype=np.float32)).unsqueeze(0)
            with torch.no_grad():
                sources = apply_model(demucs_6s, wav_t, device="cpu", shifts=0, split=True, overlap=0.15, progress=False)

            d_mono = sources[0, d_idx_src].cpu().numpy().mean(axis=0).astype(np.float32)
            pk_d = float(np.max(np.abs(d_mono)))
            if pk_d > 1e-6:
                d_mono *= 0.95 / pk_d
            d_mel = compute_log_mel(d_mono, sr=SAMPLE_RATE).astype(np.float16)
            d_nf = d_mel.shape[0]
            df_ev, dc_ev = [], []
            for t, cls in parsed_d["events"]:
                tr = t - s0
                if tr < 0.0:
                    continue
                f = int(round(tr * FPS))
                if f < d_nf:
                    df_ev.append(f)
                    dc_ev.append(cls)
            if df_ev:
                tmp = d_out.with_name(d_out.stem + ".tmp.npz")
                np.savez(
                    tmp,
                    mel=d_mel,
                    event_frames=np.asarray(df_ev, dtype=np.int32),
                    event_classes=np.asarray(dc_ev, dtype=np.uint8),
                    duration_sec=np.float32(len(d_mono) / SAMPLE_RATE),
                    fps=np.float32(FPS),
                )
                os.replace(tmp, d_out)

            g_mono = sources[0, g_idx_src].cpu().numpy().mean(axis=0).astype(np.float32)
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
        rem = len(adapt_songs) - i
        eta = rem / rate if rate > 0 else None
        pct = 100.0 * i / max(1, len(adapt_songs))
        print(f"  [Adapt {i}/{len(adapt_songs)}] ok={a_ok} skip={a_skip} err={a_err} | {s['artist'][:18]} - {s['name'][:22]}", flush=True)
        write_status(args.status_file, {
            "mode": "v2_cache", "run_name": "v2_cache_prep", "device": "CPU (htdemucs_6s)",
            "phase": "demucs_adapt", "phase_badge": f"Adaptación Demucs ({i}/{len(adapt_songs)})",
            "overall_pct": 50.0 + 0.50 * pct,
            "overall_label": f"Paso 3/3 · Separación Real HTDemucs 6s ({i}/{len(adapt_songs)})",
            "phase_pct": pct,
            "phase_label": f"Stems Demucs reales: {i}/{len(adapt_songs)} · {s['artist']} - {s['name']}",
            "elapsed_sec": now - t_run, "eta_sec": eta, "steps_per_sec": rate, "history": [],
        })

    print(f"\nAll v2 caches finished in {time.perf_counter()-t_run:.1f}s | adapt ok={a_ok} skip={a_skip} err={a_err}", flush=True)


if __name__ == "__main__":
    main()
