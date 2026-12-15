"""Prepare multimodal 5-ch Guitar v4 cache (Audio 3-ch + Basic Pitch Piano-Roll 2-ch + HOPO/Tap)."""
from __future__ import annotations

import argparse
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

from chart_builder import build_smart_lead_stem, decode_audio_bytes_ffmpeg, normalize_loudness_stereo
from config import SAMPLE_RATE
from eval_uvr import load_stereo_mix
from guitar_config import (
    DATA_DIR,
    GUITAR_FPS,
    GUITAR_SAMPLE_RATE,
    GUITAR_V4_CACHE_DIR,
    MANIFEST_V4_PATH,
)
SHARED_SEP_LEADS_DIR = DATA_DIR / "shared_sep_leads"
from guitar_decoder import _STATE_CENTROIDS
from guitar_midi_parser import parse_guitar_chart_any, parse_guitar_from_sng_bytes
from guitar_v4_features import compute_guitar_v4_features
from prepare_v2_cache import _pick_best_window, frets_to_state15
from prepare_v3_cache import GUITAR_STEM_ANY_RE, _load_mono_any, _load_stereo_any
from pro_separator import preload_vocal_cleaner, separate_vocals_mdx_gpu
from sng_format import read_sng
from train import DEFAULT_STATUS_PATH, write_status


def encode_guitar_v4_events(
    events: list[dict],
    fps: float,
    t_start_sec: float = 0.0,
    num_frames: int = 100000,
) -> tuple[np.ndarray, ...]:
    """Encode guitar events including HOPO and Tap flags into v4 target arrays."""
    ev_frames, ev_dur, ev_s15, ev_ct, ev_d7, ev_hopo, ev_tap = [], [], [], [], [], [], []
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
        d7 = 3 if prev_cent is None else (int(round(max(-3.0, min(3.0, cent - prev_cent)))) + 3)
        prev_cent = cent

        ev_frames.append(f)
        ev_dur.append(int(round(ev["dur"] * fps)) if ev.get("is_sustain") else 0)
        ev_s15.append(s_idx)
        ev_ct.append(c_type)
        ev_d7.append(d7)
        ev_hopo.append(1 if ev.get("is_hopo") else 0)
        ev_tap.append(1 if ev.get("is_tap") else 0)

    return (
        np.asarray(ev_frames, dtype=np.int32),
        np.asarray(ev_dur, dtype=np.int32),
        np.asarray(ev_s15, dtype=np.uint8),
        np.asarray(ev_ct, dtype=np.uint8),
        np.asarray(ev_d7, dtype=np.uint8),
        np.asarray(ev_hopo, dtype=np.uint8),
        np.asarray(ev_tap, dtype=np.uint8),
    )


def _load_sng_mix_or_guitar(sng: dict, prefer_guitar: bool, target_sr: int = GUITAR_SAMPLE_RATE) -> np.ndarray:
    by_low = {f["name"].lower(): f for f in sng.get("files", []) if re.search(r"\.(ogg|opus|mp3|wav)$", f["name"], re.I)}
    if prefer_guitar and "guitar.ogg" in by_low:
        return decode_audio_bytes_ffmpeg(by_low["guitar.ogg"]["data"], ext=".ogg", target_sr=target_sr)
    g_f = next((v for k, v in by_low.items() if re.match(r"^guitar\.", k)), None)
    if prefer_guitar and g_f is not None:
        return decode_audio_bytes_ffmpeg(g_f["data"], ext=Path(g_f["name"]).suffix or ".ogg", target_sr=target_sr)
    song_f = next((v for k, v in by_low.items() if re.match(r"^song\.", k)), None)
    if song_f is not None and not by_low.get("drums.ogg"):
        return decode_audio_bytes_ffmpeg(song_f["data"], ext=Path(song_f["name"]).suffix or ".ogg", target_sr=target_sr)
    all_f = [v for k, v in by_low.items() if not re.match(r"^(preview|crowd)\.", k)]
    stems = [decode_audio_bytes_ffmpeg(f["data"], ext=Path(f["name"]).suffix or ".ogg", target_sr=target_sr) for f in all_f]
    n_max = max((s.shape[1] for s in stems), default=0)
    mix = np.zeros((2, n_max), dtype=np.float32)
    for s in stems:
        mix[:, : s.shape[1]] += s
    return mix


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 5-ch Guitar v4 cache (Audio + Basic Pitch + HOPO/Tap)")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_V4_PATH)
    parser.add_argument("--studio-train", type=int, default=480)
    parser.add_argument("--sep-train", type=int, default=70)
    parser.add_argument("--val-cap", type=int, default=120)
    parser.add_argument("--adapt-sec", type=float, default=55.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--status-file", type=Path, default=DEFAULT_STATUS_PATH)
    args = parser.parse_args()

    torch.set_num_threads(min(10, os.cpu_count() or 8))
    preload_vocal_cleaner()
    GUITAR_V4_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    songs = manifest["songs"]
    rng = random.Random(args.seed)

    # 1. Select diverse studio + real-separated RB/GH/BH songs AND ALL community multi-genre songs
    studio_pool = [
        s for s in songs
        if s["split"] == "train" and not s.get("is_community") and s.get("has_valid_guitar") and s.get("has_guitar_stem")
    ]
    mix_pool = [
        s for s in songs
        if s["split"] == "train" and not s.get("is_community") and s.get("has_valid_guitar") and s.get("needs_demucs_guitar") and s.get("full_mix_audio")
    ]
    comm_all = [
        s for s in songs
        if s["split"] in ("train", "val") and s.get("is_community") and s.get("has_valid_guitar") and s.get("sng_path")
    ]
    val_all = [
        s for s in songs
        if s["split"] == "val" and not s.get("is_community") and s.get("has_valid_guitar") and s.get("has_guitar_stem")
    ]

    rng.shuffle(studio_pool)
    rng.shuffle(mix_pool)
    rng.shuffle(val_all)

    # Ensure balanced GH/BandHero representation alongside RB in studio & val
    rb_st = [s for s in studio_pool if s["pack"] in ("RB1", "RB2", "RB3", "RB4", "GDRB", "LRB", "TBRB")]
    gh_st = [s for s in studio_pool if s["pack"] not in ("RB1", "RB2", "RB3", "RB4", "GDRB", "LRB", "TBRB")]
    studio_sel = rb_st[: args.studio_train // 2] + gh_st[: args.studio_train - args.studio_train // 2]
    sep_rb_sel = rb_st[args.studio_train // 2 : args.studio_train // 2 + args.sep_train // 2]
    sep_mix_sel = mix_pool[: args.sep_train - args.sep_train // 2]

    rb_v = [s for s in val_all if s["pack"] in ("RB1", "RB2", "RB3", "RB4", "GDRB", "LRB", "TBRB")]
    gh_v = [s for s in val_all if s["pack"] not in ("RB1", "RB2", "RB3", "RB4", "GDRB", "LRB", "TBRB")]
    val_sel = rb_v[: args.val_cap // 2] + gh_v[: args.val_cap - args.val_cap // 2]

    jobs: list[tuple[dict, bool, bool]] = []  # (song, need_sep, full_song)
    for s in comm_all:
        need_sep = not bool(s.get("has_guitar_stem"))
        jobs.append((s, need_sep, not need_sep))
    for s in val_sel:
        jobs.append((s, False, True))
    for s in sep_rb_sel + sep_mix_sel:
        jobs.append((s, True, False))
    for s in studio_sel:
        jobs.append((s, False, True))

    todo = sum(1 for s, need_sep, _ in jobs if not (GUITAR_V4_CACHE_DIR / f"{s['id']}{'_demucs' if need_sep and not s.get('is_community') else ''}.npz").is_file())
    print(
        f"[Guitar v4 Cache] Jobs={len(jobs)} (todo={todo}) | Community={len(comm_all)} | "
        f"Studio={len(studio_sel)} | SepSlice={len(sep_rb_sel)+len(sep_mix_sel)} | Val={len(val_sel)}",
        flush=True,
    )

    demucs_6s = None
    t0 = time.perf_counter()
    ok = skip = err = 0

    for idx, (s, need_sep, full_song) in enumerate(jobs, 1):
        is_comm = bool(s.get("is_community"))
        suffix = "_demucs" if (need_sep and not is_comm) else ""
        out_path = GUITAR_V4_CACHE_DIR / f"{s['id']}{suffix}.npz"
        if out_path.is_file():
            skip += 1
            continue
        try:
            if is_comm:
                sng = read_sng(Path(s["sng_path"]).read_bytes())
                parsed = parse_guitar_from_sng_bytes(sng, delay_sec=float(s.get("delay_sec", 0.0)))
                audio_st = _load_sng_mix_or_guitar(sng, prefer_guitar=(not need_sep), target_sr=GUITAR_SAMPLE_RATE)
            else:
                parsed = parse_guitar_chart_any(s)
                if need_sep:
                    if s.get("needs_demucs_guitar") and s.get("full_mix_audio"):
                        mix_paths = [Path(s["full_mix_audio"])]
                    else:
                        mix_paths = [Path(p) for p in s["drum_stems"]] + [
                            Path(p) for p in s["accomp_stems"] if Path(p).name.lower() != "song.ogg"
                        ]
                    audio_st = _load_stereo_any(mix_paths, target_sr=GUITAR_SAMPLE_RATE)
                else:
                    sdir = Path(s["song_dir"])
                    g_matches = [Path(p) for p in s.get("accomp_stems", []) if GUITAR_STEM_ANY_RE.match(Path(p).name)]
                    gp = g_matches[0] if g_matches else (sdir / "guitar.ogg")
                    if not gp.is_file():
                        continue
                    wav_mono = _load_mono_any([gp], target_sr=GUITAR_SAMPLE_RATE, peak_norm=0.95)
                    audio_st = np.stack([wav_mono, wav_mono], axis=0)

            events = parsed["events"]
            if not events or audio_st.shape[1] < 8 * GUITAR_SAMPLE_RATE:
                continue

            dur = audio_st.shape[1] / float(GUITAR_SAMPLE_RATE)
            if full_song and dur <= 360.0:
                s0 = 0.0
                seg = audio_st
            else:
                win_sec = min(args.adapt_sec, dur)
                s0 = _pick_best_window([], events, dur, win_sec)
                i0 = int(round(s0 * GUITAR_SAMPLE_RATE))
                i1 = min(audio_st.shape[1], i0 + int(round(win_sec * GUITAR_SAMPLE_RATE)))
                seg = audio_st[:, i0:i1]

            if seg.shape[1] < 8 * GUITAR_SAMPLE_RATE:
                continue

            shared_lead = SHARED_SEP_LEADS_DIR / f"{s['id']}.npz" if (need_sep and is_comm) else None
            if shared_lead is not None and shared_lead.is_file():
                with np.load(shared_lead) as sd:
                    gtr_mono = sd["lead_mono"].astype(np.float32)
                    s0 = float(sd["s0"])
            elif need_sep:
                if demucs_6s is None:
                    demucs_6s = get_model("htdemucs_6s")
                    demucs_6s.eval()
                seg_n = normalize_loudness_stereo(seg, sr=GUITAR_SAMPLE_RATE)
                vox = separate_vocals_mdx_gpu(seg_n, sr=GUITAR_SAMPLE_RATE)
                sep_in = vox["instrumental"] if vox is not None else seg_n
                wav_t = torch.from_numpy(np.ascontiguousarray(sep_in, dtype=np.float32)).unsqueeze(0)
                with torch.no_grad():
                    src = apply_model(demucs_6s, wav_t, device="cpu", shifts=0, split=True, overlap=0.15, progress=False)
                stems_d = {sn: src[0, si].cpu().numpy() for si, sn in enumerate(demucs_6s.sources)}
                lead_st, _ = build_smart_lead_stem(stems_d, sr=GUITAR_SAMPLE_RATE)
                gtr_mono = lead_st.mean(axis=0).astype(np.float32)
            else:
                gtr_mono = seg.mean(axis=0).astype(np.float32)

            pk = float(np.max(np.abs(gtr_mono)))
            if pk > 1e-6:
                gtr_mono *= 0.95 / pk

            feat = compute_guitar_v4_features(gtr_mono, sr=GUITAR_SAMPLE_RATE).astype(np.float16)
            nf = feat.shape[1]
            ev_f, ev_d, ev_s15, ev_ct, ev_d7, ev_hopo, ev_tap = encode_guitar_v4_events(
                events, fps=GUITAR_FPS, t_start_sec=s0, num_frames=nf
            )
            if len(ev_f) < 10:
                continue

            tmp = out_path.with_name(out_path.stem + ".tmp.npz")
            np.savez(
                tmp,
                feat=feat,
                ev_frames=ev_f,
                ev_dur_frames=ev_d,
                ev_state15=ev_s15,
                ev_chord_type=ev_ct,
                ev_delta7=ev_d7,
                ev_hopo=ev_hopo,
                ev_tap=ev_tap,
                is_demucs=np.bool_(need_sep),
                is_community=np.bool_(is_comm),
                split=np.str_(s["split"]),
                duration_sec=np.float32(len(gtr_mono) / GUITAR_SAMPLE_RATE),
                fps=np.float32(GUITAR_FPS),
            )
            os.replace(tmp, out_path)
            ok += 1
        except Exception as exc:
            err += 1
            print(f"[GuitarV4Cache WARN] {s['id']}: {exc}", flush=True)

        if (ok + err) % 10 == 0 or idx == len(jobs):
            now = time.perf_counter()
            pct = 100.0 * idx / max(1, len(jobs))
            rate = max(0, ok + err) / max(0.5, now - t0)
            rem = max(0, todo - (ok + err))
            eta = rem / rate if rate > 0 else None
            write_status(args.status_file, {
                "mode": "guitar_v4_cache",
                "run_name": "guitar_v4_cache",
                "device": "RX 6600 DirectML (Basic Pitch + MDX) + CPU",
                "phase": "caching_guitar_v4",
                "phase_badge": f"Guitar v4 Cache ({idx}/{len(jobs)})",
                "overall_pct": pct,
                "overall_label": f"Extrayendo 5ch Multimodal Guitar ({idx}/{len(jobs)} · ok={ok} skip={skip})",
                "phase_pct": pct,
                "phase_label": f"Comunidad + RB/GH: nuevas={ok} | saltadas={skip} | err={err}",
                "elapsed_sec": now - t0,
                "eta_sec": eta,
                "steps_per_sec": rate,
                "history": [],
            })
            if idx % 50 == 0 or idx == len(jobs):
                print(f"  [{idx}/{len(jobs)}] ok={ok} skip={skip} err={err} ({now-t0:.1f}s)", flush=True)

    print(f"[Guitar v4 Cache] Complete: ok={ok}, skip={skip}, err={err}", flush=True)


if __name__ == "__main__":
    main()
