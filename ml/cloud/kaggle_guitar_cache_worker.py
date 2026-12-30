"""Kaggle 2xT4 Streaming Guitar V12 + YourMT3+ Cache Builder (HF Auto-Resume & Disk-Safe).

Designed specifically for Kaggle free tier (2x NVIDIA T4 15 GB, ~57 GB /tmp, 12h session limit):
  1. Streams raw `.tar` shards from a private Hugging Face dataset (`santiagod912/chb-v12-raw`)
     one shard at a time per GPU worker (GPU 0 + GPU 1 in parallel -> only ~8 GB /tmp peak).
  2. Runs Mel-Band RoFormer Guitar (`becruily_guitar.ckpt`) directly on `full_mix.ogg` for the
     stratified separated tier (same deterministic `build_hybrid_separation_plan` seed as V12)
     and keeps compact mono `guitar.ogg` for the clean-stem tier.
  3. Computes mono `residuals/<id>_non_guitar.ogg` bleed audio and mandatory `YourMT3+` polyphonic
     MIDI rolls (`ymt3_cache/<id>.json`) for every valid guitar song in each shard.
  4. Packs each shard's compact Guitar cache (~400-550 MB) into `guitar_cache_shard_XXXX.tar`
     (~12-16 GB total across all 32 shards!) and uploads immediately to `santiagod912/chb-v12-guitar-cache`
     on Hugging Face, then deletes all temporary files before fetching the next shard.
  5. Strict auto-resume (skips shards already present in HF) and clean wall-clock stop before 12h.
"""
from __future__ import annotations

import argparse
import fcntl
import gc
import json
import logging
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tarfile
import time
from typing import Any

import numpy as np

_ML_DIR = Path(__file__).resolve().parent.parent
if str(_ML_DIR) not in sys.path:
    sys.path.insert(0, str(_ML_DIR))

from cloud.cloud_prepare_cache import (
    _compute_residual_mono,
    _dry_run_pseudo_ymt3,
    build_hybrid_separation_plan,
)
from cloud.cloud_utils import (
    atomic_write_json,
    configure_cuda_speed,
    format_duration,
    load_audio_stereo,
    resolve_song_files,
    write_audio_ogg,
)
from config import DATA_DIR, SAMPLE_RATE
from pipeline.audio_io import normalize_loudness_stereo

log = logging.getLogger("kaggle_guitar_cache_worker")


def _hf_retry(fn, *, retries: int = 5, base_sleep: float = 4.0, desc: str = "HF API"):
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            wait = min(60.0, base_sleep * (2 ** (attempt - 1))) + random.uniform(0.5, 2.5)
            log.warning("%s failed (attempt %d/%d): %s -> retrying in %.1fs", desc, attempt, retries, exc, wait)
            time.sleep(wait)
    assert last_exc is not None
    raise last_exc


def _get_hf_api(token: str | None = None):
    from huggingface_hub import HfApi

    tok = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    return HfApi(token=tok), tok


def _list_completed_guitar_shards(out_repo: str | None, local_out_dir: Path | None, token: str | None) -> set[int]:
    done: set[int] = set()
    if local_out_dir is not None and local_out_dir.is_dir():
        for p in (local_out_dir / "shards").glob("guitar_cache_shard_*.tar"):
            if p.stat().st_size > 1024:
                try:
                    done.add(int(p.stem.split("_")[-1]))
                except ValueError:
                    pass
    if out_repo:
        api, _ = _get_hf_api(token)
        files = _hf_retry(
            lambda: api.list_repo_files(repo_id=out_repo, repo_type="dataset"),
            desc=f"list_repo_files({out_repo})",
        )
        for f in files:
            if f.startswith("shards/guitar_cache_shard_") and f.endswith(".tar"):
                stem = Path(f).stem
                try:
                    done.add(int(stem.split("_")[-1]))
                except ValueError:
                    pass
    return done


def _download_raw_shard(
    shard_idx: int,
    *,
    raw_repo: str | None,
    local_shards_dir: Path | None,
    dest_dir: Path,
    token: str | None,
) -> Path:
    fname = f"v12_raw_shard_{shard_idx:04d}.tar"
    if local_shards_dir is not None:
        src = local_shards_dir / fname
        if not src.is_file():
            src = local_shards_dir / "shards" / fname
        if not src.is_file():
            raise FileNotFoundError(f"Local raw shard not found: {src}")
        return src

    assert raw_repo is not None
    from huggingface_hub import hf_hub_download

    dest_dir.mkdir(parents=True, exist_ok=True)
    # Download directly into dest_dir (not HF global cache) so deleting dest_dir frees 100% of disk!
    local_p = _hf_retry(
        lambda: hf_hub_download(
            repo_id=raw_repo,
            repo_type="dataset",
            filename=f"shards/{fname}",
            local_dir=str(dest_dir),
            token=token,
        ),
        desc=f"download shards/{fname}",
    )
    return Path(local_p)


def _upload_file_to_hf(
    local_path: Path,
    path_in_repo: str,
    *,
    out_repo: str,
    token: str | None,
    commit_message: str,
    lock_path: Path | None = None,
) -> None:
    api, _ = _get_hf_api(token)

    def _do_upload():
        api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=path_in_repo,
            repo_id=out_repo,
            repo_type="dataset",
            commit_message=commit_message,
        )

    if lock_path is not None:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with open(lock_path, "w") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            try:
                _hf_retry(_do_upload, desc=f"upload {path_in_repo}")
            finally:
                fcntl.flock(lf, fcntl.LOCK_UN)
    else:
        _hf_retry(_do_upload, desc=f"upload {path_in_repo}")


def _extract_tar_safely(tar_path: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r") as tf:
        for m in tf.getmembers():
            if m.name.startswith("/") or ".." in Path(m.name).parts:
                raise RuntimeError(f"Unsafe tar member path: {m.name}")
        tf.extractall(dest_dir)


def _pack_directory_to_tar(src_dir: Path, tar_path: Path) -> int:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_tar = tar_path.with_name(tar_path.name + ".tmp")
    count = 0
    with tarfile.open(tmp_tar, "w") as tf:
        for fp in sorted(src_dir.rglob("*")):
            if fp.is_file():
                rel = fp.relative_to(src_dir).as_posix()
                tf.add(fp, arcname=rel, recursive=False)
                count += 1
    os.replace(tmp_tar, tar_path)
    return count


def process_single_shard_guitar(
    shard_idx: int,
    *,
    by_id: dict[str, dict[str, Any]],
    sep_set: set[str],
    raw_repo: str | None,
    out_repo: str | None,
    local_shards_dir: Path | None,
    local_out_dir: Path | None,
    work_dir: Path,
    overlap: int,
    ymt3_bsz: int,
    device: str,
    dry_run: bool,
    max_songs_per_shard: int | None,
    token: str | None,
    worker_tag: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    shard_work = work_dir / f"shard_{shard_idx:04d}"
    if shard_work.exists():
        shutil.rmtree(shard_work, ignore_errors=True)
    dl_dir = shard_work / "dl"
    raw_dir = shard_work / "raw"
    stage_dir = shard_work / "stage"
    out_dir = shard_work / "out"
    for d in (
        raw_dir,
        stage_dir,
        out_dir / "raw_songs",
        out_dir / "cache" / "guitar_sep",
        out_dir / "cache" / "residuals",
        out_dir / "cache" / "ymt3_cache",
    ):
        d.mkdir(parents=True, exist_ok=True)

    failed: dict[str, str] = {}
    n_sep = 0
    n_clean = 0
    n_skipped_no_guitar = 0

    try:
        print(f"[{worker_tag}] Shard {shard_idx:04d}: downloading raw shard...", flush=True)
        raw_tar = _download_raw_shard(
            shard_idx,
            raw_repo=raw_repo,
            local_shards_dir=local_shards_dir,
            dest_dir=dl_dir,
            token=token,
        )
        _extract_tar_safely(raw_tar, raw_dir)
        # Free downloaded raw tar immediately (never delete user's local_shards_dir!)
        if local_shards_dir is None and dl_dir.exists():
            shutil.rmtree(dl_dir, ignore_errors=True)

        song_dirs = sorted(p for p in raw_dir.iterdir() if p.is_dir())
        sep_entries: list[dict[str, Any]] = []
        clean_entries: list[dict[str, Any]] = []
        for sdir in song_dirs:
            sid = sdir.name
            entry = by_id.get(sid)
            if entry is None:
                continue
            if not bool(entry.get("has_valid_guitar", False)):
                n_skipped_no_guitar += 1
                continue
            if sid in sep_set:
                sep_entries.append(entry)
            else:
                clean_entries.append(entry)

        if max_songs_per_shard is not None and max_songs_per_shard > 0:
            half = max(1, max_songs_per_shard // 2)
            sep_entries = sep_entries[:half]
            clean_entries = clean_entries[: max(0, max_songs_per_shard - len(sep_entries))]

        print(
            f"[{worker_tag}] Shard {shard_idx:04d}: {len(sep_entries)} sep + {len(clean_entries)} clean guitar songs "
            f"(skipped_no_guitar={n_skipped_no_guitar})",
            flush=True,
        )

        import torch

        if not dry_run:
            from pro_separator import (
                separate_guitar_mel_roformer,
                separate_roformer_6s,
                unload_separator_models,
            )
            from yourmt3_transcriber import transcribe_guitar_yourmt3, unload_yourmt3

        ymt3_queue: list[tuple[str, Path]] = []

        # --- PASS 1A: Separated tier via Mel-Band RoFormer Guitar (becruily_guitar.ckpt) ---
        for idx_s, entry in enumerate(sep_entries, 1):
            sid = entry["id"]
            try:
                files = resolve_song_files(entry, raw_dir)
                chart_path = files["chart_path"]
                if chart_path is None:
                    raise FileNotFoundError(f"Missing chart for {sid}")
                mix_paths = files["full_mix_paths"] or (files["drum_paths"] + files["guitar_paths"] + files["other_paths"])
                if not mix_paths:
                    raise FileNotFoundError(f"Missing audio stems for {sid}")

                full_mix = load_audio_stereo(mix_paths, target_sr=SAMPLE_RATE)
                if full_mix.shape[1] < SAMPLE_RATE:
                    raise ValueError(f"Audio too short ({full_mix.shape[1]} samples)")
                full_mix = normalize_loudness_stereo(full_mix, sr=SAMPLE_RATE, target_lufs=-13.5, max_peak=0.94)

                lead_stereo: np.ndarray | None = None
                if dry_run:
                    g_paths = files["guitar_paths"]
                    lead_stereo = load_audio_stereo(g_paths, target_sr=SAMPLE_RATE) if g_paths else (full_mix * 0.5)
                    if lead_stereo.shape[1] == 0:
                        lead_stereo = full_mix * 0.5
                else:
                    mel_res = separate_guitar_mel_roformer(full_mix, sr=SAMPLE_RATE, overlap=overlap, fast_mode=False)
                    if mel_res is not None and "guitar" in mel_res:
                        g_arr = mel_res["guitar"].astype(np.float32)
                        if float(np.sqrt(np.mean(g_arr * g_arr))) > 1e-4:
                            lead_stereo = g_arr
                    del mel_res
                    if lead_stereo is None:
                        ro_res = separate_roformer_6s(
                            full_mix,
                            sr=SAMPLE_RATE,
                            overlap=overlap,
                            batch_size=1,
                            single_stem="guitar",
                            use_autocast=(device == "cuda"),
                        )
                        if ro_res is not None and "guitar" in ro_res:
                            lead_stereo = ro_res["guitar"].astype(np.float32)
                        del ro_res
                    if lead_stereo is None and files["guitar_paths"]:
                        lead_stereo = load_audio_stereo(files["guitar_paths"], target_sr=SAMPLE_RATE)
                if lead_stereo is None or lead_stereo.shape[1] < SAMPLE_RATE // 2:
                    raise RuntimeError("Failed to obtain separated guitar stem")

                lead_mono = lead_stereo.mean(axis=0).astype(np.float32)
                non_guitar_mono = _compute_residual_mono(full_mix, lead_stereo)

                dst_song = out_dir / "raw_songs" / sid
                dst_song.mkdir(parents=True, exist_ok=True)
                shutil.copy2(chart_path, dst_song / chart_path.name)
                meta_src = raw_dir / sid / "meta.json"
                if meta_src.is_file():
                    shutil.copy2(meta_src, dst_song / "meta.json")

                write_audio_ogg(lead_mono, out_dir / "cache" / "guitar_sep" / f"{sid}.ogg", sr=SAMPLE_RATE, quality=5)
                if non_guitar_mono.size >= SAMPLE_RATE // 4:
                    write_audio_ogg(
                        non_guitar_mono,
                        out_dir / "cache" / "residuals" / f"{sid}_non_guitar.ogg",
                        sr=SAMPLE_RATE,
                        quality=3,
                    )

                gm_fp = stage_dir / f"{sid}_gmono.npy"
                np.save(gm_fp, lead_mono)
                ymt3_queue.append((sid, gm_fp))
                n_sep += 1
                del full_mix, lead_stereo, lead_mono, non_guitar_mono
                if idx_s % 20 == 0 or idx_s == len(sep_entries):
                    print(f"[{worker_tag}] Shard {shard_idx:04d} [sep] {idx_s}/{len(sep_entries)}", flush=True)
            except Exception as exc:
                log.warning("[%s] SKIP [Sep] %s: %s", worker_tag, sid, exc)
                failed[sid] = f"sep: {exc}"[:240]

        if not dry_run and sep_entries:
            unload_separator_models()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # --- PASS 1B: Clean-stem tier (compact mono guitar.ogg + non_guitar residual, CPU only) ---
        for entry in clean_entries:
            sid = entry["id"]
            try:
                files = resolve_song_files(entry, raw_dir)
                chart_path = files["chart_path"]
                if chart_path is None:
                    raise FileNotFoundError(f"Missing chart for {sid}")
                if not files["guitar_paths"]:
                    raise FileNotFoundError(f"Missing guitar stem for {sid}")

                guitar_stereo = load_audio_stereo(files["guitar_paths"], target_sr=SAMPLE_RATE)
                if guitar_stereo.shape[1] < SAMPLE_RATE:
                    raise ValueError(f"Guitar stem too short for {sid}")
                guitar_mono = guitar_stereo.mean(axis=0).astype(np.float32)

                mix_paths = files["full_mix_paths"]
                if mix_paths:
                    full_mix = load_audio_stereo(mix_paths, target_sr=SAMPLE_RATE)
                    ng_mono = _compute_residual_mono(full_mix, guitar_stereo)
                    del full_mix
                else:
                    ng_mono = np.zeros(0, dtype=np.float32)

                dst_song = out_dir / "raw_songs" / sid
                dst_song.mkdir(parents=True, exist_ok=True)
                shutil.copy2(chart_path, dst_song / chart_path.name)
                meta_src = raw_dir / sid / "meta.json"
                if meta_src.is_file():
                    shutil.copy2(meta_src, dst_song / "meta.json")

                write_audio_ogg(guitar_mono, dst_song / "guitar.ogg", sr=SAMPLE_RATE, quality=5)
                if ng_mono.size >= SAMPLE_RATE // 4:
                    write_audio_ogg(
                        ng_mono,
                        out_dir / "cache" / "residuals" / f"{sid}_non_guitar.ogg",
                        sr=SAMPLE_RATE,
                        quality=3,
                    )

                gm_fp = stage_dir / f"{sid}_gmono.npy"
                np.save(gm_fp, guitar_mono)
                ymt3_queue.append((sid, gm_fp))
                n_clean += 1
                del guitar_stereo, guitar_mono, ng_mono
            except Exception as exc:
                log.warning("[%s] SKIP [Clean] %s: %s", worker_tag, sid, exc)
                failed[sid] = f"clean: {exc}"[:240]

        # Delete extracted raw songs now that all audio is staged (frees ~2 GB before YourMT3+)
        shutil.rmtree(raw_dir, ignore_errors=True)

        # --- PASS 2: Resident GPU YourMT3+ transcription for all guitar songs in shard ---
        n_ymt3 = 0
        for idx_y, (sid, gm_fp) in enumerate(ymt3_queue, 1):
            try:
                guitar_mono = np.load(gm_fp).astype(np.float32, copy=False)
                if dry_run:
                    notes = _dry_run_pseudo_ymt3(guitar_mono, sr=SAMPLE_RATE)
                else:
                    notes = transcribe_guitar_yourmt3(
                        guitar_mono,
                        sr=SAMPLE_RATE,
                        device=device,
                        bsz=ymt3_bsz,
                        isolated_guitar_stem=True,
                    )
                atomic_write_json(notes, out_dir / "cache" / "ymt3_cache" / f"{sid}.json")
                n_ymt3 += 1
                del guitar_mono
                if idx_y % 25 == 0 or idx_y == len(ymt3_queue):
                    print(f"[{worker_tag}] Shard {shard_idx:04d} [YourMT3+] {idx_y}/{len(ymt3_queue)}", flush=True)
            except Exception as exc:
                log.warning("[%s] SKIP [YourMT3+] %s: %s", worker_tag, sid, exc)
                failed[sid] = f"yourmt3: {exc}"[:240]
            finally:
                gm_fp.unlink(missing_ok=True)

        if not dry_run and ymt3_queue:
            unload_yourmt3()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        shutil.rmtree(stage_dir, ignore_errors=True)

        shard_summary = {
            "shard_idx": shard_idx,
            "n_sep": n_sep,
            "n_clean": n_clean,
            "n_ymt3": n_ymt3,
            "n_skipped_no_guitar": n_skipped_no_guitar,
            "n_failed": len(failed),
            "failed": failed,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        atomic_write_json(shard_summary, out_dir / f"shard_meta_{shard_idx:04d}.json")

        out_tar_name = f"guitar_cache_shard_{shard_idx:04d}.tar"
        out_tar = shard_work / out_tar_name
        n_files = _pack_directory_to_tar(out_dir, out_tar)
        sz_mb = round(out_tar.stat().st_size / (1024 * 1024), 2)
        shard_summary["tar_files"] = n_files
        shard_summary["tar_size_mb"] = sz_mb

        if local_out_dir is not None:
            dst_local = local_out_dir / "shards" / out_tar_name
            dst_local.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(out_tar, dst_local)
            print(f"[{worker_tag}] Shard {shard_idx:04d} saved locally -> {dst_local} ({sz_mb} MB)", flush=True)

        if out_repo:
            print(f"[{worker_tag}] Shard {shard_idx:04d}: uploading {out_tar_name} ({sz_mb} MB) to {out_repo}...", flush=True)
            _upload_file_to_hf(
                out_tar,
                f"shards/{out_tar_name}",
                out_repo=out_repo,
                token=token,
                commit_message=f"Add guitar cache shard {shard_idx:04d} ({n_ymt3} songs, {sz_mb} MB)",
                lock_path=work_dir.parent / ".hf_upload.lock",
            )
            print(
                f"[{worker_tag}] Shard {shard_idx:04d} DONE & SYNCED in {format_duration(time.perf_counter() - t0)} "
                f"(sep={n_sep}, clean={n_clean}, ymt3={n_ymt3}, fail={len(failed)}, {sz_mb} MB)",
                flush=True,
            )
        return shard_summary
    finally:
        shutil.rmtree(shard_work, ignore_errors=True)


def _run_worker(args: argparse.Namespace, shard_indices: list[int]) -> None:
    t_start = time.perf_counter()
    device = "cpu" if args.dry_run else ("cuda" if __import__("torch").cuda.is_available() else "cpu")
    hw = configure_cuda_speed(device)
    worker_tag = f"W{args.worker_id}/{args.num_workers}:{hw['gpu_name'][:18]}"

    catalog = json.loads(Path(args.catalog).read_text(encoding="utf-8"))
    splits_doc = json.loads(Path(args.splits).read_text(encoding="utf-8"))
    plan = build_hybrid_separation_plan(catalog, splits_doc, target_sep_songs=int(args.sep_count), seed=int(args.seed))
    sep_set = set(plan["separated_ids"])

    id_to_split = {
        sid: sp_name
        for sp_name, sids in (splits_doc.get("splits") or {}).items()
        for sid in sids
    }
    by_id = {
        s["id"]: dict(s, split=id_to_split.get(s["id"], s.get("split", "train")))
        for s in catalog.get("songs", [])
    }

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    work_dir = Path(args.work_dir) / f"worker_{args.worker_id}"
    work_dir.mkdir(parents=True, exist_ok=True)
    max_wall_sec = float(args.max_wall_hours) * 3600.0 if args.max_wall_hours else None

    print(
        f"[{worker_tag}] Starting on {len(shard_indices)} shards: {shard_indices} | "
        f"max_wall_hours={args.max_wall_hours} | dry_run={args.dry_run}",
        flush=True,
    )

    processed = 0
    for sidx in shard_indices:
        elapsed = time.perf_counter() - t_start
        if max_wall_sec is not None and elapsed >= max_wall_sec:
            print(
                f"[{worker_tag}] Reached safe wall-clock limit ({format_duration(elapsed)} >= {args.max_wall_hours}h). "
                f"Stopping cleanly; re-run notebook to resume remaining shards!",
                flush=True,
            )
            break

        # Re-check HF right before starting each shard (idempotent auto-resume)
        done_now = _list_completed_guitar_shards(args.out_repo, args.local_out_dir, token)
        if sidx in done_now and not args.force_recompute:
            print(f"[{worker_tag}] Shard {sidx:04d} already completed -> skipping", flush=True)
            continue

        process_single_shard_guitar(
            sidx,
            by_id=by_id,
            sep_set=sep_set,
            raw_repo=args.raw_repo,
            out_repo=args.out_repo,
            local_shards_dir=args.local_shards_dir,
            local_out_dir=args.local_out_dir,
            work_dir=work_dir,
            overlap=int(args.overlap),
            ymt3_bsz=int(args.ymt3_bsz),
            device=device,
            dry_run=bool(args.dry_run),
            max_songs_per_shard=args.max_songs_per_shard,
            token=token,
            worker_tag=worker_tag,
        )
        processed += 1

    print(
        f"[{worker_tag}] Finished {processed} shard(s) in {format_duration(time.perf_counter() - t_start)}.",
        flush=True,
    )


def _bootstrap_out_repo(args: argparse.Namespace, token: str | None) -> list[int]:
    """Ensure out_repo exists, sync manifests/hybrid_plan, and return pending shard indices."""
    catalog = json.loads(Path(args.catalog).read_text(encoding="utf-8"))
    splits_doc = json.loads(Path(args.splits).read_text(encoding="utf-8"))
    plan = build_hybrid_separation_plan(catalog, splits_doc, target_sep_songs=int(args.sep_count), seed=int(args.seed))

    if args.local_out_dir is not None:
        args.local_out_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.catalog, args.local_out_dir / "v12_catalog.json")
        shutil.copy2(args.splits, args.local_out_dir / "v12_splits.json")
        atomic_write_json(plan, args.local_out_dir / "hybrid_plan.json")

    if args.out_repo:
        api, _ = _get_hf_api(token)
        _hf_retry(
            lambda: api.create_repo(repo_id=args.out_repo, repo_type="dataset", private=True, exist_ok=True),
            desc=f"create_repo({args.out_repo})",
        )
        existing = set(
            _hf_retry(
                lambda: api.list_repo_files(repo_id=args.out_repo, repo_type="dataset"),
                desc=f"list_repo_files({args.out_repo})",
            )
        )
        plan_tmp = Path(args.work_dir) / "hybrid_plan.json"
        plan_tmp.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(plan, plan_tmp)
        for lp, remote in (
            (Path(args.catalog), "v12_catalog.json"),
            (Path(args.splits), "v12_splits.json"),
            (plan_tmp, "hybrid_plan.json"),
        ):
            if remote not in existing:
                _upload_file_to_hf(
                    lp,
                    remote,
                    out_repo=args.out_repo,
                    token=token,
                    commit_message=f"Add {remote}",
                )

    if args.shard_indices:
        all_shards = [int(x.strip()) for x in args.shard_indices.split(",") if x.strip()]
    else:
        all_shards = list(range(int(args.total_shards)))

    done = set() if args.force_recompute else _list_completed_guitar_shards(args.out_repo, args.local_out_dir, token)
    pending = [s for s in all_shards if s not in done]
    print(
        f"[Coordinator] Total shards={len(all_shards)} | Already done={len(done)} | Pending={len(pending)}",
        flush=True,
    )
    return pending


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    ap = argparse.ArgumentParser(
        description="Kaggle 2xT4 Streaming Guitar V12 + YourMT3+ Cache Builder (HF Auto-Resume)."
    )
    ap.add_argument("--raw-repo", type=str, default="santiagod912/chb-v12-raw", help="HF dataset repo with raw shards")
    ap.add_argument("--out-repo", type=str, default="santiagod912/chb-v12-guitar-cache", help="HF dataset repo for compact guitar cache")
    ap.add_argument("--local-shards-dir", type=Path, default=None, help="Optional local shards dir (skips HF download)")
    ap.add_argument("--local-out-dir", type=Path, default=None, help="Optional local output dir (for offline/dry-run)")
    ap.add_argument("--no-hf-upload", action="store_true", help="Disable HF uploads (local testing only)")
    ap.add_argument("--catalog", type=Path, default=DATA_DIR / "v12" / "v12_catalog.json")
    ap.add_argument("--splits", type=Path, default=DATA_DIR / "v12" / "v12_splits.json")
    ap.add_argument("--work-dir", type=Path, default=Path("/tmp/v12_guitar_cache_work"))
    ap.add_argument("--total-shards", type=int, default=32)
    ap.add_argument("--shard-indices", type=str, default=None, help="Comma-separated shard indices (e.g. 0,1,2)")
    ap.add_argument("--sep-count", type=int, default=1350)
    ap.add_argument("--overlap", type=int, default=2)
    ap.add_argument("--ymt3-bsz", type=int, default=12)
    ap.add_argument("--max-wall-hours", type=float, default=10.0, help="Clean stop before Kaggle 12h timeout")
    ap.add_argument("--max-songs-per-shard", type=int, default=None, help="Optional cap per shard (testing)")
    ap.add_argument("--multi-gpu", action="store_true", help="Spawn 1 parallel worker per visible CUDA GPU (2x T4)")
    ap.add_argument("--worker-id", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=1)
    ap.add_argument("--force-recompute", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--seed", type=int, default=20261214)
    args = ap.parse_args()

    if args.no_hf_upload:
        args.out_repo = None
    if args.local_shards_dir is not None:
        args.raw_repo = None

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    # Multi-GPU coordinator mode: launch 1 isolated subprocess per GPU (ideal for Kaggle 2x T4!)
    if args.multi_gpu and not args.dry_run:
        import torch

        n_gpus = torch.cuda.device_count()
        pending = _bootstrap_out_repo(args, token)
        if not pending:
            print("[Coordinator] ALL shards are already complete on Hugging Face! Nothing left to do.", flush=True)
            return

        if n_gpus <= 1:
            print(f"[Coordinator] Detected {n_gpus} GPU; running single worker inline.", flush=True)
            _run_worker(args, pending)
            return

        print(f"[Coordinator] Launching {n_gpus} parallel GPU workers across {len(pending)} pending shards...", flush=True)
        procs: list[tuple[int, subprocess.Popen]] = []
        for gpu_id in range(n_gpus):
            sub_shards = pending[gpu_id::n_gpus]
            if not sub_shards:
                continue
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            worker_tmp = Path(args.work_dir) / f"tmp_w{gpu_id}"
            worker_tmp.mkdir(parents=True, exist_ok=True)
            env["TMPDIR"] = str(worker_tmp)
            cmd = [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "--catalog", str(args.catalog),
                "--splits", str(args.splits),
                "--work-dir", str(args.work_dir),
                "--shard-indices", ",".join(str(s) for s in sub_shards),
                "--sep-count", str(args.sep_count),
                "--overlap", str(args.overlap),
                "--ymt3-bsz", str(args.ymt3_bsz),
                "--max-wall-hours", str(args.max_wall_hours),
                "--worker-id", str(gpu_id),
                "--num-workers", str(n_gpus),
                "--seed", str(args.seed),
            ]
            if args.raw_repo:
                cmd.extend(["--raw-repo", args.raw_repo])
            if args.out_repo:
                cmd.extend(["--out-repo", args.out_repo])
            if args.local_shards_dir:
                cmd.extend(["--local-shards-dir", str(args.local_shards_dir)])
            if args.local_out_dir:
                cmd.extend(["--local-out-dir", str(args.local_out_dir)])
            if args.no_hf_upload:
                cmd.append("--no-hf-upload")
            if args.force_recompute:
                cmd.append("--force-recompute")
            if args.max_songs_per_shard is not None:
                cmd.extend(["--max-songs-per-shard", str(args.max_songs_per_shard)])
            procs.append((gpu_id, subprocess.Popen(cmd, env=env)))

        exit_codes = []
        for gpu_id, p in procs:
            rc = p.wait()
            exit_codes.append((gpu_id, rc))
            print(f"[Coordinator] GPU worker {gpu_id} exited with code {rc}", flush=True)

        done_after = _list_completed_guitar_shards(args.out_repo, args.local_out_dir, token)
        print(
            f"\n=== Guitar Cache Session Summary: {len(done_after)}/{args.total_shards} shards complete ===",
            flush=True,
        )
        if any(rc != 0 for _, rc in exit_codes):
            raise SystemExit(1)
        return

    # Single-worker execution
    pending = _bootstrap_out_repo(args, token)
    if not pending:
        print("[Worker] ALL requested shards are already complete!", flush=True)
        return
    _run_worker(args, pending)


if __name__ == "__main__":
    main()
