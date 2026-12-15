"""Fase 1 (V11 Turbo Lossless): Construye el cache 100% real BS-Roformer-SW + MDX23C-DrumSep en 2 pasadas residentes (FP16 autocast + single_stem='drums' + batch_size=2 + fast np.savez)."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import tempfile
import time

import numpy as np

from chart_builder import normalize_loudness_stereo
from config import CHECKPOINTS_DIR, FPS, NUM_CLASSES, SAMPLE_RATE
from drums_v4_model import compute_drums_v4_features
from eval_v7_tune import DS_TAGS
from midi_parser import parse_chart_drums, parse_rock_band_drums
from pro_separator import (
    compute_drumsep_envelopes,
    separate_drum_parts_drumsep,
    separate_roformer_6s,
    unload_separator_models,
)
from v8_limits import apply_resource_limits, gpu_cooldown
from v8_utils import compute_tom_cqt_3ch, load_folder_mix_linux
import v11_progress as vp

INDEX_PATH = CHECKPOINTS_DIR / "v11_drums_index.json"
DEFAULT_OUT_DIR = Path("/run/media/santi/1TB 1/ch_v11_drums_cache")


def _parse_events(entry: dict) -> tuple[np.ndarray, np.ndarray]:
    delay = float(entry.get("delay_sec", 0.0))
    cp = Path(entry["chart_path"])
    if entry.get("chart_format") == "mid":
        pd = parse_rock_band_drums(cp, delay_sec=delay)
    else:
        pd = parse_chart_drums(cp, delay_sec=delay)
    evs = pd.get("events") or []
    frames = np.asarray([int(round(t * FPS)) for t, _ in evs], dtype=np.int32)
    classes = np.asarray([int(c) for _, c in evs], dtype=np.uint8)
    return frames, classes


def process_mini_batch(
    mini_batch: list[dict],
    out_dir: Path,
    failed_map: dict[str, str],
    failed_log: Path,
    done_ref: list[int],
    target_n: int,
    wave_t0: float,
    processed_ref: list[int],
) -> None:
    """Two-pass resident GPU processing: load BS-Roformer ONCE for all N songs -> unload -> load DrumSep ONCE for all N songs."""
    tmp_dir = Path(tempfile.gettempdir()) / "v11_ro_drums_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    staged: list[tuple[dict, Path, np.ndarray, np.ndarray, float]] = []

    # PASS 1: BS-Roformer-SW stays resident in VRAM (FP16 autocast, single_stem="drums", batch_size=2)
    for entry in mini_batch:
        sid = entry["id"]
        t0 = time.perf_counter()
        try:
            ev_f, ev_c = _parse_events(entry)
            if len(ev_f) < 100:
                raise ValueError(f"Too few drum events ({len(ev_f)})")
            mix = load_folder_mix_linux(Path(entry["song_dir"]), target_sr=SAMPLE_RATE)
            if mix.shape[1] < SAMPLE_RATE * 30:
                raise ValueError("Decoded mix too short")
            stereo = normalize_loudness_stereo(mix, sr=SAMPLE_RATE, target_lufs=-13.5, max_peak=0.94)
            del mix

            stems = separate_roformer_6s(
                stereo,
                sr=SAMPLE_RATE,
                overlap=1,
                batch_size=2,
                single_stem="drums",
                use_autocast=True,
            )
            del stereo
            if stems is None or "drums" not in stems:
                # Safe fallback to fp32 batch=1 if fp16 ever fails
                unload_separator_models()
                mix2 = load_folder_mix_linux(Path(entry["song_dir"]), target_sr=SAMPLE_RATE)
                stereo2 = normalize_loudness_stereo(mix2, sr=SAMPLE_RATE, target_lufs=-13.5, max_peak=0.94)
                del mix2
                stems = separate_roformer_6s(stereo2, sr=SAMPLE_RATE, overlap=1, batch_size=1, single_stem="drums", use_autocast=False)
                del stereo2
            if stems is None or "drums" not in stems:
                raise RuntimeError("BS-Roformer-SW failed to return drums stem")

            drums_fp = tmp_dir / f"{sid}_drums.npy"
            np.save(drums_fp, stems["drums"].astype(np.float32, copy=False))
            del stems
            staged.append((entry, drums_fp, ev_f, ev_c, time.perf_counter() - t0))
        except Exception as exc:
            failed_map[sid] = str(exc)[:200]
            failed_log.write_text(json.dumps(failed_map, indent=2), encoding="utf-8")
            print(f"  SKIP [RoFormer] {sid}: {exc}", flush=True)

    # Free BS-Roformer-SW ONCE after the whole mini-batch
    unload_separator_models()
    gc.collect()

    # PASS 2: MDX23C-DrumSep stays resident in VRAM (FP16 autocast, batch_size=2) + fast uncompressed np.savez
    for entry, drums_fp, ev_f, ev_c, t_ro in staged:
        sid = entry["id"]
        out_p = out_dir / f"{sid}.npz"
        t1 = time.perf_counter()
        try:
            drums_stereo = np.load(drums_fp).astype(np.float32, copy=False)
            ds_parts = separate_drum_parts_drumsep(
                drums_stereo,
                sr=SAMPLE_RATE,
                overlap=2,
                batch_size=2,
                use_autocast=True,
            )
            if ds_parts is None:
                unload_separator_models("drumsep")
                ds_parts = separate_drum_parts_drumsep(drums_stereo, sr=SAMPLE_RATE, overlap=2, batch_size=1, use_autocast=False)
            if ds_parts is None:
                raise RuntimeError("MDX23C-DrumSep failed")

            f7 = compute_drums_v4_features(drums_stereo, ds_parts, sr=SAMPLE_RATE)
            n_frames = f7.shape[1]
            tom_cqt = compute_tom_cqt_3ch(ds_parts, n_frames, sr=SAMPLE_RATE)
            ds_env_dict = compute_drumsep_envelopes(ds_parts, n_frames, sr=SAMPLE_RATE)
            ds_envs = np.stack([ds_env_dict[tag][:n_frames].astype(np.float32) for tag in DS_TAGS], axis=0)
            del drums_stereo, ds_parts, ds_env_dict

            valid = (ev_f >= 0) & (ev_f < n_frames) & (ev_c < NUM_CLASSES)
            ev_f = ev_f[valid]
            ev_c = ev_c[valid]

            out_dir.mkdir(parents=True, exist_ok=True)
            tmp_path = out_p.with_suffix(".tmp.npz")
            # Fast uncompressed np.savez on 1TB 1 (320 GB free) -> saves ~7s/song + 5x faster Phase 2/3 disk reads!
            np.savez(
                tmp_path,
                feat=f7.astype(np.float16),
                tom_cqt=tom_cqt.astype(np.float16),
                ds_envs=ds_envs.astype(np.float16),
                event_frames=ev_f,
                event_classes=ev_c,
                split=np.array(str(entry.get("split", "train"))),
                is_community=np.array(bool(entry.get("is_community", False))),
            )
            tmp_path.replace(out_p)
            del f7, tom_cqt, ds_envs

            done_ref[0] += 1
            processed_ref[0] += 1
            tot_s = round(t_ro + (time.perf_counter() - t1), 1)
            pct = 100.0 * (done_ref[0] + len(failed_map)) / max(1, target_n)
            avg_s = (time.perf_counter() - wave_t0) / max(1, processed_ref[0])
            rem = max(0, target_n - done_ref[0] - len(failed_map))
            eta_h = (rem * avg_s) / 3600.0
            msg = f"[{done_ref[0]}/{target_n}] {entry['artist']} - {entry['name']} ({tot_s}s, {len(ev_f)} hits, ETA {eta_h:.1f}h)"
            print(f"  OK {msg}", flush=True)
            vp.update_phase(
                1,
                status="running",
                pct=pct,
                detail=f"{done_ref[0]}/{target_n} canciones reales BS-Roformer+DrumSep ({done_ref[0]+450} total) · ~{avg_s:.0f}s/canción (Turbo FP16) · ETA {eta_h:.1f}h",
                substep=msg,
                log_msg=msg if (done_ref[0] % 10 == 0 or done_ref[0] == 1) else None,
                write_md=(done_ref[0] % 5 == 0 or done_ref[0] == 1),
            )
        except Exception as exc:
            failed_map[sid] = str(exc)[:200]
            failed_log.write_text(json.dumps(failed_map, indent=2), encoding="utf-8")
            print(f"  SKIP [DrumSep] {sid}: {exc}", flush=True)
        finally:
            try:
                drums_fp.unlink(missing_ok=True)
            except Exception:
                pass

    unload_separator_models()
    gpu_cooldown(0.5)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--max-new", type=int, default=20)
    ap.add_argument("--mini-batch", type=int, default=10)
    ap.add_argument("--limit-total", type=int, default=350)
    args = ap.parse_args()

    apply_resource_limits(cpu_threads=4, vram_fraction=0.78, nice_delta=10)
    idx_data = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    songs = idx_data["selected_songs"][: args.limit_total]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    failed_log = args.out_dir / "_failed.json"
    failed_map: dict[str, str] = json.loads(failed_log.read_text(encoding="utf-8")) if failed_log.is_file() else {}

    done_ids = {p.stem for p in args.out_dir.glob("*.npz") if not p.name.endswith(".tmp.npz")}
    pending = [s for s in songs if s["id"] not in done_ids and s["id"] not in failed_map]
    target_n = len(songs)
    done_ref = [len(done_ids)]
    processed_ref = [0]

    print(f"[V11 Turbo Cache] Progress: {done_ref[0]}/{target_n} done, {len(failed_map)} failed, {len(pending)} pending (wave={args.max_new}, mini={args.mini_batch})", flush=True)
    if not pending:
        vp.update_phase(
            1,
            status="done",
            pct=100.0,
            detail=f"Completado · {done_ref[0]}/{target_n} canciones nuevas 100% reales BS-Roformer+DrumSep (+450 V9 = {done_ref[0]+450} full songs!)",
            substep="Fase 1 completada -> arrancando Fase 2 (DrumsConformerV11)",
            log_msg=f"Fase 1 completada: {done_ref[0]} canciones nuevas reales + 450 V9 = {done_ref[0]+450} full songs reales!",
        )
        return

    batch = pending[: args.max_new]
    wave_t0 = time.perf_counter()
    for i in range(0, len(batch), args.mini_batch):
        process_mini_batch(
            batch[i : i + args.mini_batch],
            args.out_dir,
            failed_map,
            failed_log,
            done_ref,
            target_n,
            wave_t0,
            processed_ref,
        )

    if (done_ref[0] + len(failed_map)) >= target_n:
        vp.update_phase(
            1,
            status="done",
            pct=100.0,
            detail=f"Completado · {done_ref[0]} canciones nuevas 100% reales (+450 V9 = {done_ref[0]+450} full songs!)",
            substep="Fase 1 completada!",
            log_msg=f"Fase 1 completada: {done_ref[0]} canciones nuevas reales + 450 V9 = {done_ref[0]+450} full songs reales!",
        )


if __name__ == "__main__":
    main()
