"""Build massive pure 8-class DrumSep 7-ch v5 cache (~1,700+ songs), reusing all v4 files cleanly."""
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

from chart_builder import build_smart_lead_stem, normalize_loudness_stereo
from config import FPS, SAMPLE_RATE
from drums_v4_model import compute_drums_v4_features
from eval_uvr import load_stereo_mix
from guitar_config import DATA_DIR, DRUMS_V4_CACHE_DIR, GUITAR_SAMPLE_RATE, MANIFEST_V5_PATH
from midi_parser import parse_chart_drums, parse_drums_from_sng_bytes, parse_rock_band_drums
from prepare_drums_v4_cache import SHARED_SEP_LEADS_DIR, _load_community_sng_audio, _pick_dense_drum_window
from pro_separator import preload_vocal_cleaner, separate_drum_parts_drumsep, separate_vocals_mdx_gpu
from sng_format import read_sng
from train import DEFAULT_STATUS_PATH, write_status

AUDIO_ANY_RE = re.compile(r"\.(ogg|opus|mp3|wav)$", re.IGNORECASE)
IGNORED_RE = re.compile(r"^(preview|crowd)\.", re.IGNORECASE)


def _tom_score(s: dict) -> tuple[float, int]:
    c = s.get("counts") or {}
    toms = int(c.get("tom1", 0)) + int(c.get("tom2", 0)) + int(c.get("floor_tom", 0))
    tot = max(1, int(s.get("num_events", 1)))
    return (toms / tot, toms)


def _load_folder_mix(song_dir: Path, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    files = sorted(
        [f for f in song_dir.iterdir() if f.is_file() and AUDIO_ANY_RE.search(f.name) and not IGNORED_RE.match(f.name)],
        key=lambda p: p.name.lower(),
    )
    song_f = [f for f in files if re.match(r"^song\.", f.name, re.I)]
    drums_f = [f for f in files if re.match(r"^drums", f.name, re.I)]
    # If separate stems exist without a pre-baked song.ogg, sum all stems
    if drums_f or not song_f:
        return load_stereo_mix(files, target_sr=target_sr)
    return load_stereo_mix(song_f[:1], target_sr=target_sr)


def main() -> None:
    parser = argparse.ArgumentParser(description="Expand 7-ch DrumSep cache for Pro Drums v5 (~1,700+ songs)")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_V5_PATH)
    parser.add_argument("--rb-studio", type=int, default=1300)
    parser.add_argument("--rb-demucs", type=int, default=140)
    parser.add_argument("--rb-val", type=int, default=90)
    parser.add_argument("--adapt-sec", type=float, default=45.0)
    parser.add_argument("--seed", type=int, default=505)
    parser.add_argument("--status-file", type=Path, default=DEFAULT_STATUS_PATH)
    args = parser.parse_args()

    torch.set_num_threads(min(10, os.cpu_count() or 8))
    preload_vocal_cleaner()
    DRUMS_V4_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    SHARED_SEP_LEADS_DIR.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    songs = manifest["songs"]
    rng = random.Random(args.seed)

    # Pure 8-class Pro Drums ONLY (ZERO gh5 3-class!)
    rb_train = [
        s for s in songs
        if s["split"] == "train" and s.get("drum_format") == "rb_pro" and s.get("drum_stems") and s.get("accomp_stems")
    ]
    rb_val = [
        s for s in songs
        if s["split"] == "val" and s.get("drum_format") == "rb_pro" and s.get("drum_stems") and s.get("accomp_stems")
    ]
    comm_csc = [
        s for s in songs
        if s["split"] in ("train", "val") and s.get("drum_format") in ("community_pro", "csc_pro")
    ]

    # Put already-cached RB train songs first so existing v4 cache is 100% preserved, then prioritize tom-rich + RB3_DLC + Blitz
    existing_ids = {p.stem for p in DRUMS_V4_CACHE_DIR.glob("*.npz")}
    rb_train_cached = [s for s in rb_train if s["id"] in existing_ids]
    rb_train_new = [s for s in rb_train if s["id"] not in existing_ids]
    # Stratified mix: 65% tom-richest new songs, 35% uniform random (keeps zero-tom rock clean!)
    rb_train_by_tom = sorted(rb_train_new, key=_tom_score, reverse=True)
    n_new_target = max(0, (args.rb_studio + args.rb_demucs) - len(rb_train_cached))
    n_tom_rich = int(round(0.65 * n_new_target))
    tom_picks = rb_train_by_tom[:n_tom_rich]
    rem_pool = rb_train_by_tom[n_tom_rich:]
    rng.shuffle(rem_pool)
    new_picks = tom_picks + rem_pool[: max(0, n_new_target - len(tom_picks))]
    rng.shuffle(new_picks)

    # Allocate Demucs+MDX separation quota from RB new picks & val
    n_dem_new = min(args.rb_demucs, len(new_picks))
    rb_dem_sel = new_picks[:n_dem_new]
    rb_stu_sel = new_picks[n_dem_new:]

    rb_val_cached = [s for s in rb_val if s["id"] in existing_ids]
    rb_val_new = [s for s in rb_val if s["id"] not in existing_ids]
    rng.shuffle(rb_val_new)
    n_val_need = max(0, args.rb_val - len(rb_val_cached))
    rb_val_picks = rb_val_new[:n_val_need]
    v_dem_n = len(rb_val_picks) // 3
    rb_val_dem = rb_val_picks[:v_dem_n]
    rb_val_stu = rb_val_picks[v_dem_n:]

    jobs: list[tuple[dict, bool]] = []
    # Community & CSC first, then Val, then Demucs RB, then Studio RB
    for s in comm_csc:
        jobs.append((s, not bool(s.get("has_multitrack_drums"))))
    for s in rb_val_cached + rb_val_stu:
        jobs.append((s, False))
    for s in rb_val_dem:
        jobs.append((s, True))
    for s in rb_train_cached + rb_stu_sel:
        jobs.append((s, False))
    for s in rb_dem_sel:
        jobs.append((s, True))

    todo = sum(1 for s, _ in jobs if not (DRUMS_V4_CACHE_DIR / f"{s['id']}.npz").is_file())
    print(
        f"[Drums v5 Cache] Total jobs={len(jobs)} (already_cached={len(jobs)-todo}, todo={todo}) | "
        f"Comm+CSC={len(comm_csc)} | RB_Val={len(rb_val_cached)+len(rb_val_picks)} | RB_Train={len(rb_train_cached)+len(new_picks)}",
        flush=True,
    )

    demucs_6s = None
    t0 = time.perf_counter()
    ok = skip = err = 0

    for idx, (s, need_sep) in enumerate(jobs, 1):
        out_path = DRUMS_V4_CACHE_DIR / f"{s['id']}.npz"
        if out_path.is_file():
            skip += 1
            continue
        try:
            is_sng = bool(s.get("is_community") or s.get("chart_format") == "sng")
            is_comm_style = s.get("drum_format") in ("community_pro", "csc_pro")
            delay = float(s.get("delay_sec", 0.0))

            if is_sng:
                sng = read_sng(Path(s["sng_path"]).read_bytes())
                parsed = parse_drums_from_sng_bytes(sng, delay_sec=delay)
                audio_st = _load_community_sng_audio(Path(s["sng_path"]), need_mix=need_sep, target_sr=SAMPLE_RATE)
            elif s.get("chart_format") == "chart":
                parsed = parse_chart_drums(Path(s["chart_path"]), delay_sec=delay)
                if not need_sep and s.get("drum_stems"):
                    audio_st = load_stereo_mix([Path(p) for p in s["drum_stems"]], target_sr=SAMPLE_RATE)
                else:
                    audio_st = _load_folder_mix(Path(s["song_dir"]), target_sr=SAMPLE_RATE)
            else:
                parsed = parse_rock_band_drums(Path(s["midi_path"]), delay_sec=delay)
                if need_sep:
                    mix_paths = [Path(p) for p in s["drum_stems"]] + [
                        Path(p) for p in s["accomp_stems"] if Path(p).name.lower() != "song.ogg"
                    ]
                    if not mix_paths:
                        audio_st = _load_folder_mix(Path(s["song_dir"]), target_sr=SAMPLE_RATE)
                    else:
                        audio_st = load_stereo_mix(mix_paths, target_sr=SAMPLE_RATE)
                else:
                    audio_st = load_stereo_mix([Path(p) for p in s["drum_stems"]], target_sr=SAMPLE_RATE)

            events = parsed.get("events", [])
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
                seg_n = normalize_loudness_stereo(seg, sr=SAMPLE_RATE)
                vox = separate_vocals_mdx_gpu(seg_n, sr=SAMPLE_RATE)
                sep_in = vox["instrumental"] if vox is not None else seg_n
                wav_t = torch.from_numpy(np.ascontiguousarray(sep_in, dtype=np.float32)).unsqueeze(0)
                with torch.no_grad():
                    src = apply_model(demucs_6s, wav_t, device="cpu", shifts=0, split=True, overlap=0.15, progress=False)
                stems_d = {sn: src[0, si].cpu().numpy().astype(np.float32) for si, sn in enumerate(demucs_6s.sources)}
                drums_seg = stems_d["drums"]
                if s.get("has_valid_guitar") and not s.get("has_guitar_stem"):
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
                is_community=np.bool_(is_comm_style),
                split=np.str_(s["split"]),
                duration_sec=np.float32(drums_seg.shape[1] / SAMPLE_RATE),
                fps=np.float32(FPS),
            )
            os.replace(tmp, out_path)
            ok += 1
        except Exception as exc:
            err += 1
            print(f"[DrumsV5Cache WARN] {s['id']}: {exc}", flush=True)

        if (ok + err) % 10 == 0 or idx == len(jobs):
            now = time.perf_counter()
            done_new = ok + err
            pct = 100.0 * idx / max(1, len(jobs))
            rate = done_new / max(0.5, now - t0) if done_new > 0 else 0.0
            rem = max(0, todo - done_new)
            eta = rem / rate if rate > 0 else None
            write_status(args.status_file, {
                "mode": "drums_v5_cache",
                "run_name": "drums_v5_cache",
                "device": "RX 6600 DirectML (DrumSep+MDX) + CPU HTDemucs",
                "phase": "caching_drums_v5",
                "phase_badge": f"Drums v5 Cache ({done_new}/{todo} nuevas)",
                "overall_pct": pct,
                "overall_label": f"Caché masiva DrumSep 7ch ({skip+ok}/{len(jobs)} · ok={ok} skip={skip})",
                "phase_pct": 100.0 * done_new / max(1, todo) if todo else 100.0,
                "phase_label": f"Pro Drums 8-clases: nuevas={ok} | reutilizadas={skip} | err={err}",
                "elapsed_sec": now - t0,
                "eta_sec": eta,
                "steps_per_sec": rate,
                "history": [],
            })
            if ok % 50 == 0 and ok > 0:
                print(f"  [{idx}/{len(jobs)}] new_ok={ok} skip={skip} err={err} ({now-t0:.1f}s)", flush=True)

    print(f"[Drums v5 Cache] Complete: new_ok={ok}, reused_skip={skip}, err={err}", flush=True)


if __name__ == "__main__":
    main()
