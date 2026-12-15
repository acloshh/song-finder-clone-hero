"""Expand 5-ch Guitar cache with RB3 DLC, RB Blitz, GH3, CSC & convert ALL cached songs into 1/16 Beat-Synced Guitar v5 tokens."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import re
import time
from typing import Optional

import numpy as np
import torch
from demucs.apply import apply_model
from demucs.pretrained import get_model

from beat_grid_utils import (
    STYLE_TO_ID,
    encode_guitar_16th_tokens,
    extract_chart_beat_grid,
    pool_features_to_16th,
)
from chart_builder import build_smart_lead_stem, normalize_loudness_stereo
from eval_uvr import load_stereo_mix
from guitar_config import (
    GUITAR_FPS,
    GUITAR_SAMPLE_RATE,
    GUITAR_V4_CACHE_DIR,
    GUITAR_V5_BEAT_CACHE_DIR,
    MANIFEST_V5_PATH,
)
from guitar_midi_parser import parse_guitar_chart_any, parse_guitar_from_sng_bytes
from guitar_v4_features import compute_guitar_v4_features
from prepare_drums_v4_cache import SHARED_SEP_LEADS_DIR
from prepare_guitar_v4_cache import _load_sng_mix_or_guitar, encode_guitar_v4_events
from prepare_v2_cache import _pick_best_window
from prepare_v3_cache import GUITAR_STEM_ANY_RE, _load_stereo_any
from pro_separator import preload_vocal_cleaner, separate_vocals_mdx_gpu
from sng_format import read_sng
from train import DEFAULT_STATUS_PATH, write_status

AUDIO_ANY_RE = re.compile(r"\.(ogg|opus|mp3|wav)$", re.IGNORECASE)
IGNORED_RE = re.compile(r"^(preview|crowd)\.", re.IGNORECASE)


def _recover_slice_s0(ev_frames: np.ndarray, events: list[dict], fps: float = GUITAR_FPS) -> Optional[float]:
    """Recover s0 window offset for legacy _demucs slices by matching relative onset intervals."""
    if len(ev_frames) < 4 or len(events) < 4:
        return None
    n_m = min(8, len(ev_frames))
    rel = ev_frames[:n_m].astype(np.float64) / float(fps)
    d_rel = np.diff(rel)
    ev_t = np.asarray([float(e["t"]) for e in events], dtype=np.float64)
    best_i, best_err = -1, 1e9
    for i in range(len(ev_t) - n_m + 1):
        err = float(np.median(np.abs(np.diff(ev_t[i : i + n_m]) - d_rel)))
        if err < best_err:
            best_err = err
            best_i = i
    if best_i >= 0 and best_err <= 0.025:
        return max(0.0, float(ev_t[best_i] - rel[0]))
    return None


def _load_song_audio_for_guitar_v5(s: dict, need_sep: bool, target_sr: int = GUITAR_SAMPLE_RATE) -> np.ndarray:
    if bool(s.get("is_community") or s.get("chart_format") == "sng"):
        sng = read_sng(Path(s["sng_path"]).read_bytes())
        return _load_sng_mix_or_guitar(sng, prefer_guitar=(not need_sep), target_sr=target_sr)
    if not need_sep:
        sdir = Path(s["song_dir"])
        g_matches = [Path(p) for p in s.get("accomp_stems", []) if GUITAR_STEM_ANY_RE.match(Path(p).name)]
        if g_matches:
            return _load_stereo_any([g_matches[0]], target_sr=target_sr)
        cand = sdir / "guitar.ogg"
        if cand.is_file():
            return _load_stereo_any([cand], target_sr=target_sr)
    if s.get("needs_demucs_guitar") and s.get("full_mix_audio") and Path(s["full_mix_audio"]).is_file():
        return _load_stereo_any([Path(s["full_mix_audio"])], target_sr=target_sr)
    mix_paths = [Path(p) for p in s.get("drum_stems", [])] + [
        Path(p) for p in s.get("accomp_stems", []) if Path(p).name.lower() != "song.ogg"
    ]
    if mix_paths:
        return _load_stereo_any(mix_paths, target_sr=target_sr)
    sdir = Path(s["song_dir"])
    files = sorted([f for f in sdir.iterdir() if f.is_file() and AUDIO_ANY_RE.search(f.name) and not IGNORED_RE.match(f.name)])
    return load_stereo_mix(files, target_sr=target_sr)


def expand_5ch_guitar_cache(args, manifest: dict) -> None:
    songs = manifest["songs"]
    rng = random.Random(args.seed)
    existing_ids = {p.stem.replace("_demucs", "") for p in GUITAR_V4_CACHE_DIR.glob("*.npz")}

    # Gather ALL uncached RB3_DLC/RBBlitz/GH3/CSC + diverse remaining RB/GH songs up to quota
    new_csc_comm = [
        s for s in songs
        if s["split"] in ("train", "val")
        and s.get("style") in ("csc", "comm")
        and s.get("has_valid_guitar")
        and s["id"] not in existing_ids
    ]
    new_v5_official = [
        s for s in songs
        if s["split"] in ("train", "val")
        and s.get("pack") in ("RB3_DLC", "RBBlitz", "GH3")
        and s.get("has_valid_guitar")
        and s["id"] not in existing_ids
    ]
    other_pool = [
        s for s in songs
        if s["split"] == "train"
        and s.get("has_valid_guitar")
        and s.get("has_guitar_stem")
        and s["id"] not in existing_ids
        and s.get("pack") not in ("RB3_DLC", "RBBlitz", "GH3")
        and s.get("style") in ("rb", "gh")
    ]
    rng.shuffle(new_v5_official)
    rng.shuffle(other_pool)

    n_off = min(args.extra_official, len(new_v5_official))
    off_sel = new_v5_official[:n_off]
    rem_stu = max(0, args.extra_studio - n_off)
    stu_sel = other_pool[:rem_stu]

    # Build jobs: ALL CSC/Comm + Val official + selected new train official + optional extra studio
    jobs: list[tuple[dict, bool, bool]] = []  # (song, need_sep, full_song)
    for s in new_csc_comm:
        need_sep = not bool(s.get("has_guitar_stem"))
        jobs.append((s, need_sep, not need_sep))
    for s in off_sel + stu_sel:
        need_sep = not bool(s.get("has_guitar_stem"))
        jobs.append((s, need_sep, not need_sep))

    # Also add ~60 Demucs-separated official train slices if available
    sep_cand = [s for s in (new_v5_official[n_off:] + other_pool[rem_stu:]) if s["split"] == "train" and s.get("has_valid_guitar")]
    rng.shuffle(sep_cand)
    for s in sep_cand[: args.extra_sep]:
        jobs.append((s, True, False))

    print(
        f"[Guitar v5 Step A] Existing 5ch={len(existing_ids)} | Expanding +{len(jobs)} "
        f"(CSC/Comm={len(new_csc_comm)}, Off+Stu={len(off_sel)+len(stu_sel)}, ExtraSep={min(args.extra_sep, len(sep_cand))})",
        flush=True,
    )
    if not jobs:
        return

    preload_vocal_cleaner()
    demucs_6s = None
    t0 = time.perf_counter()
    ok = skip = err = 0

    for idx, (s, need_sep, full_song) in enumerate(jobs, 1):
        is_sng = bool(s.get("is_community") or s.get("chart_format") == "sng")
        suffix = "_demucs" if (need_sep and not is_sng) else ""
        out_path = GUITAR_V4_CACHE_DIR / f"{s['id']}{suffix}.npz"
        if out_path.is_file():
            skip += 1
            continue
        try:
            if is_sng:
                sng = read_sng(Path(s["sng_path"]).read_bytes())
                parsed = parse_guitar_from_sng_bytes(sng, delay_sec=float(s.get("delay_sec", 0.0)))
            else:
                parsed = parse_guitar_chart_any(s)
            events = parsed.get("events", [])
            if len(events) < 20 or float(events[-1]["t"]) > 900.0:
                continue

            shared_lead = SHARED_SEP_LEADS_DIR / f"{s['id']}.npz"
            if need_sep and shared_lead.is_file():
                with np.load(shared_lead) as sd:
                    gtr_mono = sd["lead_mono"].astype(np.float32)
                    s0 = float(sd["s0"])
            else:
                audio_st = _load_song_audio_for_guitar_v5(s, need_sep=need_sep, target_sr=GUITAR_SAMPLE_RATE)
                dur = audio_st.shape[1] / float(GUITAR_SAMPLE_RATE)
                if dur < 10.0:
                    continue
                if full_song:
                    s0, seg = 0.0, audio_st[:, : min(audio_st.shape[1], int(round(360.0 * GUITAR_SAMPLE_RATE)))]
                else:
                    win_sec = min(args.adapt_sec, dur)
                    s0 = _pick_best_window([], events, dur, win_sec)
                    i0 = int(round(s0 * GUITAR_SAMPLE_RATE))
                    seg = audio_st[:, i0 : min(audio_st.shape[1], i0 + int(round(win_sec * GUITAR_SAMPLE_RATE)))]
                if seg.shape[1] < 8 * GUITAR_SAMPLE_RATE:
                    continue

                if need_sep:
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
                is_community=np.bool_(s.get("style") in ("csc", "comm")),
                split=np.str_(s["split"]),
                s0=np.float32(s0),
                duration_sec=np.float32(len(gtr_mono) / GUITAR_SAMPLE_RATE),
                fps=np.float32(GUITAR_FPS),
            )
            os.replace(tmp, out_path)
            ok += 1
        except Exception as exc:
            err += 1
            print(f"[GuitarV5Exp WARN] {s['id']}: {exc}", flush=True)

        if (ok + err) % 10 == 0 or idx == len(jobs):
            now = time.perf_counter()
            pct = 100.0 * idx / max(1, len(jobs))
            rate = (ok + err) / max(0.5, now - t0)
            eta = max(0, len(jobs) - idx) / rate if rate > 0 else None
            write_status(args.status_file, {
                "mode": "guitar_v5_cache",
                "run_name": "guitar_v5_cache_5ch",
                "device": "RX 6600 DirectML (Basic Pitch + MDX)",
                "phase": "caching_guitar_v5_5ch",
                "phase_badge": f"Guitar 5ch Expand ({idx}/{len(jobs)})",
                "overall_pct": 0.5 * pct,
                "overall_label": f"Paso A/2 · Extrayendo 5ch Multimodal ({idx}/{len(jobs)} · ok={ok} skip={skip})",
                "phase_pct": pct,
                "phase_label": f"RB3 DLC / Blitz / GH3 / CSC: nuevas={ok} | skip={skip} | err={err}",
                "elapsed_sec": now - t0,
                "eta_sec": eta,
                "steps_per_sec": rate,
                "history": [],
            })
            if ok % 50 == 0 and ok > 0:
                print(f"  [Step A {idx}/{len(jobs)}] ok={ok} skip={skip} err={err} ({now-t0:.1f}s)", flush=True)


def build_beat_synced_cache(args, manifest: dict) -> None:
    GUITAR_V5_BEAT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    by_id = {s["id"]: s for s in manifest["songs"]}
    npz_files = sorted(GUITAR_V4_CACHE_DIR.glob("*.npz"))
    todo = sum(1 for p in npz_files if not (GUITAR_V5_BEAT_CACHE_DIR / p.name).is_file())
    print(f"[Guitar v5 Step B] Converting {len(npz_files)} 5-ch caches -> 1/16 Beat-Synced tokens (todo={todo})...", flush=True)

    t0 = time.perf_counter()
    ok = skip = err = 0
    for idx, src_p in enumerate(npz_files, 1):
        dst_p = GUITAR_V5_BEAT_CACHE_DIR / src_p.name
        if dst_p.is_file():
            skip += 1
            continue
        sid = src_p.stem.replace("_demucs", "")
        s = by_id.get(sid)
        if not s or s.get("split") == "test":
            continue
        try:
            with np.load(src_p) as d:
                feat5 = d["feat"].astype(np.float16)
                ev_frames = d["ev_frames"].astype(np.int32)
                has_s0 = "s0" in d
                s0 = float(d["s0"]) if has_s0 else (0.0 if not src_p.stem.endswith("_demucs") else None)
                is_dem = bool(d["is_demucs"])
                fps = float(d["fps"]) if "fps" in d else GUITAR_FPS

            if bool(s.get("is_community") or s.get("chart_format") == "sng"):
                sng = read_sng(Path(s["sng_path"]).read_bytes())
                parsed = parse_guitar_from_sng_bytes(sng, delay_sec=float(s.get("delay_sec", 0.0)))
            else:
                parsed = parse_guitar_chart_any(s)
            events = parsed.get("events", [])
            if len(events) < 10:
                continue

            if s0 is None:
                s0 = _recover_slice_s0(ev_frames, events, fps=fps)
                if s0 is None:
                    continue

            dur_est = s0 + feat5.shape[1] / fps + 1.0
            grid_t, bpms, pos_bar, bar_idx, _ = extract_chart_beat_grid(s, duration_sec=dur_est)
            feat_16, keep = pool_features_to_16th(feat5, grid_t, t_start_sec=s0, fps=fps)
            if feat_16.shape[1] < 32:
                continue

            sub_t = grid_t[keep]
            toks, hopo_f, tap_f = encode_guitar_16th_tokens(events, sub_t)
            if int(np.sum((toks >= 1) & (toks <= 15))) < 8:
                continue

            sub_bpm = ((bpms[keep] - 120.0) / 40.0).astype(np.float16)
            sub_pib = pos_bar[keep].astype(np.uint8)
            sub_bm4 = (bar_idx[keep] % 4).astype(np.uint8)
            style_id = int(STYLE_TO_ID.get(s.get("style", "rb"), 0))

            tmp = dst_p.with_name(dst_p.stem + ".tmp.npz")
            np.savez(
                tmp,
                feat_16th=feat_16,
                tokens=toks,
                hopo=hopo_f,
                tap=tap_f,
                pos_in_bar=sub_pib,
                bar_mod4=sub_bm4,
                bpm_norm=sub_bpm,
                style_id=np.uint8(style_id),
                split=np.str_(s["split"]),
                is_demucs=np.bool_(is_dem),
            )
            os.replace(tmp, dst_p)
            ok += 1
        except Exception as exc:
            err += 1
            print(f"[GuitarV5Beat WARN] {src_p.name}: {exc}", flush=True)

        if idx % 25 == 0 or idx == len(npz_files):
            now = time.perf_counter()
            pct = 100.0 * idx / max(1, len(npz_files))
            write_status(args.status_file, {
                "mode": "guitar_v5_cache",
                "run_name": "guitar_v5_beat_cache",
                "device": "CPU Fast Beat-Pooling",
                "phase": "caching_guitar_v5_beat",
                "phase_badge": f"Beat-Sync 1/16 ({idx}/{len(npz_files)})",
                "overall_pct": 50.0 + 0.5 * pct,
                "overall_label": f"Paso B/2 · Alineando tokens 1/16 ({idx}/{len(npz_files)} · ok={ok} skip={skip})",
                "phase_pct": pct,
                "phase_label": f"Secuencias 32-compases listas={ok+skip} | err={err}",
                "elapsed_sec": now - t0,
                "history": [],
            })

    print(f"[Guitar v5 Step B] Complete: ok={ok}, skip={skip}, err={err}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 1/16 Beat-Synced Guitar v5 cache")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_V5_PATH)
    parser.add_argument("--extra-official", type=int, default=420)
    parser.add_argument("--extra-studio", type=int, default=500)
    parser.add_argument("--extra-sep", type=int, default=60)
    parser.add_argument("--adapt-sec", type=float, default=55.0)
    parser.add_argument("--seed", type=int, default=505)
    parser.add_argument("--skip-expand", action="store_true")
    parser.add_argument("--status-file", type=Path, default=DEFAULT_STATUS_PATH)
    args = parser.parse_args()

    torch.set_num_threads(min(10, os.cpu_count() or 8))
    GUITAR_V4_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if not args.skip_expand:
        expand_5ch_guitar_cache(args, manifest)
    build_beat_synced_cache(args, manifest)


if __name__ == "__main__":
    main()
