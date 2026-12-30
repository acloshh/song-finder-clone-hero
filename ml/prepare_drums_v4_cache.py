"""Prepare pure 8-class Pro Drums v4 cache: 7-ch (Mix + 6 DrumSep stems) across RB Pro & Community Pro."""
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
from config import FPS, SAMPLE_RATE
from drums_v4_model import compute_drums_v4_features
from eval_uvr import load_stereo_mix
from guitar_config import DATA_DIR, DRUMS_V4_CACHE_DIR, GUITAR_SAMPLE_RATE, MANIFEST_V4_PATH
from midi_parser import parse_drums_from_sng_bytes, parse_rock_band_drums
from pro_separator import separate_drum_parts_drumsep, separate_vocals_mdx_gpu
from sng_format import read_sng
from train import DEFAULT_STATUS_PATH, write_status

SHARED_SEP_LEADS_DIR = DATA_DIR / "shared_sep_leads"


def _pick_dense_drum_window(events: list[tuple[float, int]], dur: float, win_sec: float) -> float:
    if dur <= win_sec + 1.0 or not events:
        return 0.0
    best_t, best_sc = 0.0, -1.0
    step = 8.0
    t = 0.0
    while t + win_sec <= dur + 0.5:
        t1 = t + win_sec
        seg = [c for ev_t, c in events if t <= ev_t < t1]
        if seg:
            n_toms = sum(1 for c in seg if c in (3, 5, 7))
            n_cym = sum(1 for c in seg if c in (2, 4, 6))
            sc = len(seg) + 4.5 * n_toms + 1.5 * n_cym
            if sc > best_sc:
                best_sc, best_t = sc, t
        t += step
    return best_t


def _load_community_sng_audio(sng_path: Path, need_mix: bool, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    sng = read_sng(sng_path.read_bytes())
    by_low = {f["name"].lower(): f for f in sng.get("files", []) if re.search(r"\.(ogg|opus|mp3|wav)$", f["name"], re.I)}
    if not need_mix:
        d_files = sorted([v for k, v in by_low.items() if re.match(r"^drums(_[1-4])?\.", k)], key=lambda x: x["name"].lower())
        if d_files:
            stems = [decode_audio_bytes_ffmpeg(f["data"], ext=Path(f["name"]).suffix or ".ogg", target_sr=target_sr) for f in d_files]
            n_max = max(s.shape[1] for s in stems)
            mix = np.zeros((2, n_max), dtype=np.float32)
            for s in stems:
                mix[:, : s.shape[1]] += s
            return mix
    # Full mix: sum non-drums/or all song audio files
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
    parser = argparse.ArgumentParser(description="Build 7-ch DrumSep v4 cache (pure 8-class Pro Drums)")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_V4_PATH)
    parser.add_argument("--rb-demucs", type=int, default=65)
    parser.add_argument("--rb-studio", type=int, default=160)
    parser.add_argument("--rb-val", type=int, default=36)
    parser.add_argument("--adapt-sec", type=float, default=45.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--status-file", type=Path, default=DEFAULT_STATUS_PATH)
    args = parser.parse_args()

    torch.set_num_threads(min(10, os.cpu_count() or 8))
    DRUMS_V4_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    SHARED_SEP_LEADS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    songs = manifest["songs"]
    rng = random.Random(args.seed)

    # Strict 8-class filter: ONLY rb_pro & community_pro (ZERO gh5 3-class!)
    rb_train_all = [
        s for s in songs
        if s["split"] == "train" and s.get("drum_format") == "rb_pro" and s.get("drum_stems") and s.get("accomp_stems")
    ]
    rb_val_all = [
        s for s in songs
        if s["split"] == "val" and s.get("drum_format") == "rb_pro" and s.get("drum_stems") and s.get("accomp_stems")
    ]
    comm_all = [
        s for s in songs
        if s["split"] in ("train", "val") and s.get("drum_format") == "community_pro" and s.get("sng_path")
    ]

    rng.shuffle(rb_train_all)
    rng.shuffle(rb_val_all)
    rb_demucs_sel = rb_train_all[: args.rb_demucs]
    rb_studio_sel = rb_train_all[args.rb_demucs : args.rb_demucs + args.rb_studio]
    rb_val_half = args.rb_val // 2
    rb_val_demucs = rb_val_all[:rb_val_half]
    rb_val_studio = rb_val_all[rb_val_half : rb_val_half + (args.rb_val - rb_val_half)]

    jobs: list[tuple[dict, bool]] = []  # (song_dict, run_full_sep)
    for s in rb_demucs_sel + rb_val_demucs:
        jobs.append((s, True))
    for s in rb_studio_sel + rb_val_studio:
        jobs.append((s, False))
    for s in comm_all:
        jobs.append((s, not bool(s.get("has_multitrack_drums"))))

    todo_count = sum(1 for s, _ in jobs if not (DRUMS_V4_CACHE_DIR / f"{s['id']}.npz").is_file())
    print(
        f"[Drums v4 Cache] Jobs={len(jobs)} (todo={todo_count}) | RB_Demucs={len(rb_demucs_sel)}+{len(rb_val_demucs)}v | "
        f"RB_Studio={len(rb_studio_sel)}+{len(rb_val_studio)}v | Community_Pro={len(comm_all)}",
        flush=True,
    )

    demucs_6s = None
    d_idx = None
    t0 = time.perf_counter()
    ok = skip = err = 0

    for idx, (s, need_sep) in enumerate(jobs, 1):
        out_path = DRUMS_V4_CACHE_DIR / f"{s['id']}.npz"
        if out_path.is_file():
            skip += 1
            continue
        try:
            is_comm = bool(s.get("is_community"))
            if is_comm:
                sng = read_sng(Path(s["sng_path"]).read_bytes())
                parsed = parse_drums_from_sng_bytes(sng, delay_sec=float(s.get("delay_sec", 0.0)))
                audio_st = _load_community_sng_audio(Path(s["sng_path"]), need_mix=need_sep, target_sr=SAMPLE_RATE)
            else:
                parsed = parse_rock_band_drums(Path(s["midi_path"]), delay_sec=float(s.get("delay_sec", 0.0)))
                if need_sep:
                    mix_paths = [Path(p) for p in s["drum_stems"]] + [
                        Path(p) for p in s["accomp_stems"] if Path(p).name.lower() != "song.ogg"
                    ]
                else:
                    mix_paths = [Path(p) for p in s["drum_stems"]]
                audio_st = load_stereo_mix(mix_paths, target_sr=SAMPLE_RATE)

            events = parsed["events"]
            if len(events) < 30 or audio_st.shape[1] < 8 * SAMPLE_RATE:
                continue

            dur = audio_st.shape[1] / float(SAMPLE_RATE)
            win_sec = min(args.adapt_sec, dur)
            s0 = _pick_dense_drum_window(events, dur, win_sec)
            i0 = int(round(s0 * SAMPLE_RATE))
            i1 = min(audio_st.shape[1], i0 + int(round(win_sec * SAMPLE_RATE)))
            seg = audio_st[:, i0:i1]
            if seg.shape[1] < 8 * SAMPLE_RATE:
                continue

            if need_sep:
                if demucs_6s is None:
                    demucs_6s = get_model("htdemucs_6s")
                    demucs_6s.eval()
                    d_idx = demucs_6s.sources.index("drums")
                seg_n = normalize_loudness_stereo(seg, sr=SAMPLE_RATE)
                vox = separate_vocals_mdx_gpu(seg_n, sr=SAMPLE_RATE)
                sep_in = vox["instrumental"] if vox is not None else seg_n
                wav_t = torch.from_numpy(np.ascontiguousarray(sep_in, dtype=np.float32)).unsqueeze(0)
                with torch.no_grad():
                    src = apply_model(demucs_6s, wav_t, device="cpu", shifts=0, split=True, overlap=0.15, progress=False)
                stems_d = {sn: src[0, si].cpu().numpy().astype(np.float32) for si, sn in enumerate(demucs_6s.sources)}
                drums_seg = stems_d["drums"]
                # Share separated guitar/lead stem with Guitar v4 cache builder so HTDemucs 6s runs only once!
                if is_comm and s.get("has_valid_guitar") and not s.get("has_guitar_stem"):
                    lead_out = SHARED_SEP_LEADS_DIR / f"{s['id']}.npz"
                    if not lead_out.is_file():
                        lead_st, _ = build_smart_lead_stem(stems_d, sr=SAMPLE_RATE)
                        lead_m = lead_st.mean(axis=0).astype(np.float16)
                        tmp_l = lead_out.with_name(lead_out.stem + ".tmp.npz")
                        np.savez(tmp_l, lead_mono=lead_m, s0=np.float32(s0), sr=np.int32(GUITAR_SAMPLE_RATE))
                        os.replace(tmp_l, lead_out)
            else:
                drums_seg = seg.astype(np.float32)

            ds_parts = separate_drum_parts_drumsep(drums_seg, sr=SAMPLE_RATE, overlap=1)
            feat = compute_drums_v4_features(drums_seg, ds_parts, sr=SAMPLE_RATE).astype(np.float16)
            nf = feat.shape[1]
            ev_f, ev_c = [], []
            for ev_t, cls in events:
                tr = ev_t - s0
                if 0.0 <= tr:
                    f = int(round(tr * FPS))
                    if f < nf:
                        ev_f.append(f)
                        ev_c.append(cls)
            if len(ev_f) < 15:
                continue

            tmp = out_path.with_name(out_path.stem + ".tmp.npz")
            np.savez(
                tmp,
                feat=feat,
                event_frames=np.asarray(ev_f, dtype=np.int32),
                event_classes=np.asarray(ev_c, dtype=np.uint8),
                is_demucs=np.bool_(need_sep),
                is_community=np.bool_(is_comm),
                split=np.str_(s["split"]),
                duration_sec=np.float32(drums_seg.shape[1] / SAMPLE_RATE),
                fps=np.float32(FPS),
            )
            os.replace(tmp, out_path)
            ok += 1
        except Exception as exc:
            err += 1
            print(f"[DrumsV4Cache WARN] {s['id']}: {exc}", flush=True)

        if (ok + err) % 5 == 0 or idx == len(jobs):
            now = time.perf_counter()
            pct = 100.0 * idx / max(1, len(jobs))
            rate = max(0, ok + err) / max(0.5, now - t0)
            rem = max(0, todo_count - (ok + err))
            eta = rem / rate if rate > 0 else None
            write_status(args.status_file, {
                "mode": "drums_v4_cache",
                "run_name": "drums_v4_cache",
                "device": "RX 6600 DirectML (MDX+DrumSep) + CPU HTDemucs",
                "phase": "caching_drums_v4",
                "phase_badge": f"Drums v4 Cache ({idx}/{len(jobs)})",
                "overall_pct": pct,
                "overall_label": f"Extrayendo 7 canales DrumSep ({idx}/{len(jobs)} · ok={ok} skip={skip})",
                "phase_pct": pct,
                "phase_label": f"Pro Drums 8-clases puros: nuevas={ok} | saltadas={skip} | err={err}",
                "elapsed_sec": now - t0,
                "eta_sec": eta,
                "steps_per_sec": rate,
                "history": [],
            })
            if idx % 20 == 0 or idx == len(jobs):
                print(f"  [{idx}/{len(jobs)}] ok={ok} skip={skip} err={err} ({now-t0:.1f}s)", flush=True)

    print(f"[Drums v4 Cache] Complete: ok={ok}, skip={skip}, err={err}", flush=True)


if __name__ == "__main__":
    main()
