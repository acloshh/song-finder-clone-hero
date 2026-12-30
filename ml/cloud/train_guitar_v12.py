"""Phase 5 (V12, Cloud RTX 4090 / 5090 & Kaggle 2x T4 DDP): Guitar V12 Seq2Seq Transformer Trainer.

Trains `GuitarTransformerV12` (~47M params, pure SDPA + KV-cache + RMSNorm + SwiGLU, zero LSTM) on
the frozen V12 `train` / `val` splits (0% Blind Test leakage) with:
  * RB 70% / RBN 30% weighted sampling (fast >= 150 BPM & dense >= 4 NPS RBN prioritized)
  * Real YourMT3+ MIDI rolls from `ymt3_cache/<id>.json` (with built-in modality dropout)
  * Pre-separated RoFormer/Mel-Guitar stems (`cache_dir/guitar_sep/`) + clean stems with
    on-the-fly synthetic residual bleed (`cache_dir/residuals/<id>_non_guitar.ogg`)
  * Native 2x GPU DDP (`torchrun --nproc_per_node=2`) for Kaggle 2x T4 (`--precision fp16`)
    as well as single-GPU RTX 4090/5090 (`--precision bf16`) and ROCm.
  * Automatic Hugging Face checkpoint sync (`--hf-sync-repo`) + safe wall-clock stop
    (`--max-wall-hours 10.5`) so Kaggle's 12h timeout never loses training progress.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import timedelta
import json
import logging
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

# Ensure ml/ is importable when invoked as `python ml/cloud/train_guitar_v12.py`
_ML_DIR = Path(__file__).resolve().parent.parent
if str(_ML_DIR) not in sys.path:
    sys.path.insert(0, str(_ML_DIR))

from cloud.cloud_utils import (
    ModelEMA,
    atomic_torch_save,
    atomic_write_json,
    auto_num_workers,
    configure_cuda_speed,
    format_duration,
    maybe_compile_model,
    resolve_amp_config,
    safe_scheduler_step,
    strip_compiled_state_dict,
    unwrap_model,
)
from config import CHECKPOINTS_DIR, DATA_DIR
from guitar_transformer_v12 import (
    GuitarTransformerV12,
    GuitarV12Config,
    save_guitar_v12_checkpoint,
    sequence_loss,
)
from guitar_v12_dataset import (
    GuitarV12Dataset,
    _resolve_guitar_song_paths,
    build_guitar_v12_sampler,
    collate_guitar_v12,
    load_split_records,
)

log = logging.getLogger("train_guitar_v12")


def _hf_sync_download_resume(
    hf_repo: str,
    prefix: str,
    *,
    last_path: Path,
    best_path: Path,
    hist_path: Path,
) -> bool:
    """Download existing resume checkpoints from a private Hugging Face repo when missing locally."""
    try:
        from huggingface_hub import HfApi, hf_hub_download

        tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        api = HfApi(token=tok)
        api.create_repo(repo_id=hf_repo, repo_type="dataset", private=True, exist_ok=True)
        remote_files = set(api.list_repo_files(repo_id=hf_repo, repo_type="dataset"))
        pref = prefix.strip("/")
        restored = False
        for fname, dst in (
            ("guitar_transformer_v12_last.pt", last_path),
            ("guitar_transformer_v12_best.pt", best_path),
            ("guitar_transformer_v12_history.json", hist_path),
        ):
            rpath = f"{pref}/{fname}" if pref else fname
            if rpath in remote_files and not dst.is_file():
                dst.parent.mkdir(parents=True, exist_ok=True)
                dl_p = hf_hub_download(
                    repo_id=hf_repo,
                    repo_type="dataset",
                    filename=rpath,
                    token=tok,
                )
                shutil.copy2(dl_p, dst)
                print(f"[HF Auto-Resume] Restored {rpath} -> {dst}", flush=True)
                if fname == "guitar_transformer_v12_last.pt":
                    restored = True
        return restored
    except Exception as exc:
        log.warning("HF auto-resume check failed (%s); continuing with local state", exc)
        return False


def _hf_sync_upload_files(
    hf_repo: str,
    prefix: str,
    files: list[tuple[Path, str]],
    *,
    commit_message: str,
) -> bool:
    """Upload checkpoints/history atomically to a private Hugging Face dataset repo with retries."""
    existing_pairs = [(lp, name) for lp, name in files if lp.is_file()]
    if not existing_pairs:
        return False
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    pref = prefix.strip("/")
    for attempt in range(1, 5):
        try:
            from huggingface_hub import CommitOperationAdd, HfApi

            api = HfApi(token=tok)
            api.create_repo(repo_id=hf_repo, repo_type="dataset", private=True, exist_ok=True)
            ops = [
                CommitOperationAdd(
                    path_in_repo=(f"{pref}/{name}" if pref else name),
                    path_or_fileobj=str(lp),
                )
                for lp, name in existing_pairs
            ]
            api.create_commit(
                repo_id=hf_repo,
                repo_type="dataset",
                operations=ops,
                commit_message=commit_message,
            )
            print(f"[HF Auto-Sync] Uploaded {[n for _, n in existing_pairs]} -> {hf_repo} ({commit_message})", flush=True)
            return True
        except Exception as exc:
            wait = min(30.0, 3.0 * (2 ** (attempt - 1)))
            log.warning("HF sync upload failed (attempt %d/4): %s -> retrying in %.1fs", attempt, exc, wait)
            time.sleep(wait)
    log.error("HF sync upload failed after 4 attempts; local checkpoints remain intact.")
    return False


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_name: str,
    *,
    lr: float,
    total_steps: int,
    pct_start: float = 0.03,
):
    steps = max(1, int(total_steps))
    if scheduler_name == "onecycle":
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=float(lr),
            total_steps=steps,
            pct_start=min(0.3, max(0.01, float(pct_start))),
            anneal_strategy="cos",
            div_factor=10.0,
            final_div_factor=100.0,
        )
    if scheduler_name == "cosine":
        import math

        warmup = max(1, int(round(steps * pct_start)))
        if steps <= 2:
            return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=lr * 0.02)

        def _lr_lambda(step: int) -> float:
            if step < warmup:
                return float(step + 1) / float(warmup)
            prog = float(step - warmup) / float(max(1, steps - warmup))
            return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    raise ValueError(f"Unsupported scheduler: {scheduler_name!r}")


def inspect_guitar_data_coverage(
    records: list[dict[str, Any]],
    songs_root: Path,
    *,
    cache_dir: Path | None,
    ymt3_cache_dir: Path | None,
) -> dict[str, int]:
    """Audit how many split songs resolve audio/chart, YourMT3+ cache, separated stems, and bleed sources."""
    g_sep_dir = (cache_dir / "guitar_sep") if (cache_dir and (cache_dir / "guitar_sep").is_dir()) else None
    res_dir = (cache_dir / "residuals") if (cache_dir and (cache_dir / "residuals").is_dir()) else None

    usable = 0
    with_ymt3 = 0
    with_sep = 0
    with_bleed = 0
    for rec in records:
        chart_p, g_p, bleed_cands, is_sep = _resolve_guitar_song_paths(
            rec, songs_root, guitar_sep_dir=g_sep_dir, residuals_dir=res_dir
        )
        if chart_p is not None and g_p is not None:
            usable += 1
        if is_sep:
            with_sep += 1
        if bleed_cands:
            with_bleed += 1
        if ymt3_cache_dir is not None and (ymt3_cache_dir / f"{rec['id']}.json").is_file():
            with_ymt3 += 1
    return {
        "total_records": len(records),
        "usable_audio_chart": usable,
        "with_ymt3_cache": with_ymt3,
        "with_separated_stem": with_sep,
        "with_bleed_source": with_bleed,
    }


def _guitar_worker_init(_worker_id: int) -> None:
    """Prevent OpenBLAS/OMP/PyTorch thread oversubscription across DataLoader workers."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


def _evaluate_val_loss(
    model: GuitarTransformerV12,
    vdl: DataLoader,
    *,
    device: str,
    amp_dtype: torch.dtype,
    use_amp: bool,
    max_val_batches: int | None = None,
    gpu_feat_extractor: Any | None = None,
) -> float:
    model.eval()
    is_cuda = device.startswith("cuda")
    tot = 0.0
    n = 0
    with torch.no_grad():
        for b_i, batch in enumerate(vdl):
            if batch is None:
                continue
            vf, vt = batch
            vf = {k: v.to(device, non_blocking=is_cuda) for k, v in vf.items()}
            if gpu_feat_extractor is not None:
                vf = gpu_feat_extractor(vf)
            vt = vt.to(device, non_blocking=is_cuda)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                loss = sequence_loss(model, vf, vt)
            if torch.isfinite(loss):
                tot += float(loss.item())
                n += 1
            if max_val_batches is not None and (b_i + 1) >= max_val_batches:
                break
    return tot / max(1, n)


def run_guitar_v12_training(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = (not args.dry_run) and world_size > 1 and torch.cuda.is_available()

    if is_ddp:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=30))
        device = f"cuda:{local_rank}"
    else:
        device = "cpu" if args.dry_run else ("cuda" if torch.cuda.is_available() else "cpu")

    is_main = (rank == 0)
    is_cuda = device.startswith("cuda")

    try:
        hw = configure_cuda_speed(device)
        amp_dtype, use_amp, use_scaler = resolve_amp_config(device, args.precision)
        if args.dry_run:
            workers = 0
        elif args.workers >= 0:
            workers = int(args.workers)
        else:
            workers = max(1, auto_num_workers(-1, device=device) // max(1, world_size))

        out_dir = Path(args.out_dir)
        work_dir = Path(args.work_dir or (out_dir / "_work_guitar_v12"))
        if is_main:
            out_dir.mkdir(parents=True, exist_ok=True)
            work_dir.mkdir(parents=True, exist_ok=True)

        best_path = out_dir / "guitar_transformer_v12_best.pt"
        last_path = work_dir / "guitar_transformer_v12_last.pt"
        hist_path = out_dir / "guitar_transformer_v12_history.json"

        # Auto-download previous session checkpoint from Hugging Face (rank 0 before barrier)
        if is_main and args.hf_sync_repo and (not args.no_resume) and (not last_path.is_file()):
            _hf_sync_download_resume(
                args.hf_sync_repo,
                args.hf_sync_prefix,
                last_path=last_path,
                best_path=best_path,
                hist_path=hist_path,
            )
        if is_ddp:
            dist.barrier()

        cache_dir: Path | None = Path(args.cache_dir) if args.cache_dir else None
        if args.ymt3_cache is not None:
            ymt3_dir: Path | None = Path(args.ymt3_cache)
        elif cache_dir is not None and (cache_dir / "ymt3_cache").is_dir():
            ymt3_dir = cache_dir / "ymt3_cache"
        else:
            ymt3_dir = None

        train_all = load_split_records(args.catalog, args.splits, "train")
        val_all = load_split_records(args.catalog, args.splits, "val")

        g_sep_dir = (cache_dir / "guitar_sep") if (cache_dir and (cache_dir / "guitar_sep").is_dir()) else None
        res_dir = (cache_dir / "residuals") if (cache_dir and (cache_dir / "residuals").is_dir()) else None

        def _present(recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
            out = []
            for r in recs:
                cp, gp, _, _ = _resolve_guitar_song_paths(
                    r, args.songs_root, guitar_sep_dir=g_sep_dir, residuals_dir=res_dir
                )
                if cp is not None and gp is not None:
                    out.append(r)
            return out

        train_recs = _present(train_all)
        val_recs = _present(val_all)
        if not train_recs:
            raise RuntimeError(f"No usable train guitar songs found under {args.songs_root}")
        if not val_recs:
            val_recs = train_recs[: max(1, min(4, len(train_recs)))]

        train_cov = inspect_guitar_data_coverage(train_recs, args.songs_root, cache_dir=cache_dir, ymt3_cache_dir=ymt3_dir)
        val_cov = inspect_guitar_data_coverage(val_recs, args.songs_root, cache_dir=cache_dir, ymt3_cache_dir=ymt3_dir)

        if is_main:
            print(
                f"[Guitar V12] device={hw['gpu_name']} (world_size={world_size}) | "
                f"amp={amp_dtype if use_amp else 'fp32'} | workers/rank={workers} | "
                f"hf_sync={args.hf_sync_repo or 'off'} | max_wall_h={args.max_wall_hours}",
                flush=True,
            )
            print(f"[Guitar V12] Train coverage: {train_cov}", flush=True)
            print(f"[Guitar V12] Val coverage:   {val_cov}", flush=True)

        if args.require_ymt3_cache and train_cov["with_ymt3_cache"] == 0:
            raise RuntimeError(
                f"YourMT3+ cache is mandatory for Guitar V12 (--require-ymt3-cache), "
                f"but 0 train songs had ymt3_cache/<id>.json in {ymt3_dir}. "
                f"Run cloud_prepare_cache.py / kaggle_guitar_cache_worker.py first or pass --ymt3-cache / --allow-missing-ymt3."
            )

        cfg = (
            GuitarV12Config(d_model=64, n_heads=4, enc_layers=1, dec_layers=2, ffn_dim=128, dropout=0.0, max_ref_tokens=128)
            if args.dry_run
            else GuitarV12Config()
        )
        base_model = GuitarTransformerV12(cfg).to(device)
        ema = (
            ModelEMA(base_model, decay=float(args.ema_decay), warmup_steps=10 if args.dry_run else 300).to(device)
            if is_main
            else None
        )

        max_steps = int(args.max_steps) if (not args.dry_run or args.max_steps <= 10) else 2
        batch_size = min(2, max(1, len(train_recs))) if args.dry_run else int(args.batch_size)
        grad_accum = 1 if args.dry_run else max(1, int(args.grad_accum))
        eval_every = 1 if args.dry_run else max(1, int(args.eval_every))
        save_every = 1 if args.dry_run else max(1, int(args.save_every))

        opt = torch.optim.AdamW(
            base_model.parameters(),
            lr=float(args.lr),
            betas=(0.9, 0.95),
            weight_decay=float(args.weight_decay),
        )
        sched = _build_scheduler(opt, args.scheduler, lr=float(args.lr), total_steps=max_steps, pct_start=0.03)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        start_step = 0
        best_val_loss = float("inf")
        history: list[dict[str, Any]] = []

        if (not args.no_resume) and last_path.is_file():
            ck = torch.load(last_path, map_location="cpu", weights_only=False)
            base_model.load_state_dict(strip_compiled_state_dict(ck["model_state_dict"]), strict=True)
            if ema is not None:
                ema.load_state_dict(ck["ema_state_dict"])
            opt.load_state_dict(ck["optimizer_state_dict"])
            if "scheduler_state_dict" in ck:
                try:
                    sched.load_state_dict(ck["scheduler_state_dict"])
                except Exception as exc:
                    log.warning("Could not restore Guitar scheduler state (%s); continuing", exc)
            if use_scaler and ck.get("scaler_state_dict") is not None:
                scaler.load_state_dict(ck["scaler_state_dict"])
            start_step = int(ck.get("step", 0))
            best_val_loss = float(ck.get("best_val_loss", float("inf")))
            history = list(ck.get("history", []))
            if is_main:
                print(
                    f"[Guitar V12] Auto-resumed from {last_path.name} "
                    f"(step={start_step}/{max_steps}, best_val_loss={best_val_loss:.4f})",
                    flush=True,
                )

        use_compile = False if (args.dry_run or is_ddp) else (not args.no_compile)
        model, compiled_ok = maybe_compile_model(base_model, enabled=use_compile, device=device)
        if is_ddp:
            # ref_tokens is conditionally absent on batches with ref_prob < 1.0 -> find_unused_parameters=True
            model = DDP(
                model,
                device_ids=[local_rank],
                output_device=local_rank,
                find_unused_parameters=True,
            )

        remaining_steps = max(0, max_steps - start_step)
        n_micro_needed = max(1, remaining_steps * grad_accum)
        n_train_samples = max(batch_size, n_micro_needed * batch_size)
        rank_seed = int(args.seed) + start_step + rank * 100003

        use_gpu_feats = bool(getattr(args, "gpu_features", False)) and is_cuda
        gpu_feat_extractor = None
        if use_gpu_feats:
            from guitar_v12_gpu_feats import GuitarAudioFeatureExtractorGPU

            gpu_feat_extractor = GuitarAudioFeatureExtractorGPU().to(device).eval()

        ds = GuitarV12Dataset(
            train_recs,
            args.songs_root,
            ymt3_cache_dir=ymt3_dir,
            cache_dir=cache_dir,
            bleed_prob=float(args.bleed_prob),
            sep_bleed_prob=float(args.sep_bleed_prob),
            ref_prob=float(args.ref_prob),
            seed=rank_seed,
            epoch_len=n_train_samples,
            raw_audio_for_gpu=use_gpu_feats,
        )
        if (not args.dry_run) and (not getattr(args, "no_preload_meta", False)) and workers > 0:
            ds.preload_metadata(workers=max(2, workers))
        sampler = build_guitar_v12_sampler(train_recs, num_samples=n_train_samples, seed=rank_seed)
        dl_kwargs: dict[str, Any] = dict(
            batch_size=batch_size,
            sampler=sampler,
            num_workers=workers,
            pin_memory=is_cuda,
            persistent_workers=(workers > 0),
            collate_fn=collate_guitar_v12,
            drop_last=(n_train_samples >= batch_size),
            worker_init_fn=_guitar_worker_init if workers > 0 else None,
        )
        if workers > 0:
            dl_kwargs["prefetch_factor"] = 4
        dl = DataLoader(ds, **dl_kwargs)

        vdl = None
        if is_main:
            val_epoch_len = min(4, max(batch_size, len(val_recs))) if args.dry_run else int(args.val_samples)
            vds = GuitarV12Dataset(
                val_recs,
                args.songs_root,
                ymt3_cache_dir=ymt3_dir,
                cache_dir=cache_dir,
                bleed_prob=0.0,
                sep_bleed_prob=0.0,
                ref_prob=0.0,
                seed=7,
                epoch_len=val_epoch_len,
                raw_audio_for_gpu=use_gpu_feats,
            )
            if (not args.dry_run) and (not getattr(args, "no_preload_meta", False)) and workers > 0:
                vds.preload_metadata(workers=min(max(2, workers), 8))
            vdl = DataLoader(
                vds,
                batch_size=batch_size,
                num_workers=min(workers, 4),
                pin_memory=is_cuda,
                persistent_workers=(workers > 0),
                collate_fn=collate_guitar_v12,
                worker_init_fn=_guitar_worker_init if workers > 0 else None,
            )

        eff_bs = batch_size * grad_accum * world_size
        if is_main:
            print(
                f"[Guitar V12] params={base_model.count_params()} | compile={compiled_ok} | gpu_feats={use_gpu_feats} | ddp={is_ddp} | "
                f"steps={start_step}->{max_steps} bs={batch_size}x{grad_accum}x{world_size}gpu (eff={eff_bs})",
                flush=True,
            )

        max_wall_sec = float(args.max_wall_hours) * 3600.0 if args.max_wall_hours else None
        stopped_by_wall_clock = False

        step = start_step
        micro_idx = 0
        loss_accum = 0.0
        log_loss_sum = 0.0
        log_loss_n = 0

        def _save_and_sync(tag: str, include_best: bool = False) -> None:
            if not is_main:
                return
            assert ema is not None
            atomic_torch_save(
                {
                    "version": "v12_guitar_resume",
                    "config": cfg.to_dict(),
                    "model_state_dict": strip_compiled_state_dict(unwrap_model(model).state_dict()),
                    "ema_state_dict": ema.state_dict(),
                    "optimizer_state_dict": opt.state_dict(),
                    "scheduler_state_dict": sched.state_dict(),
                    "scaler_state_dict": scaler.state_dict() if use_scaler else None,
                    "step": step,
                    "best_val_loss": best_val_loss,
                    "history": history,
                },
                last_path,
            )
            if args.hf_sync_repo:
                up_files: list[tuple[Path, str]] = [
                    (last_path, "guitar_transformer_v12_last.pt"),
                    (hist_path, "guitar_transformer_v12_history.json"),
                ]
                if include_best or best_path.is_file():
                    up_files.append((best_path, "guitar_transformer_v12_best.pt"))
                _hf_sync_upload_files(
                    args.hf_sync_repo,
                    args.hf_sync_prefix,
                    up_files,
                    commit_message=f"Guitar V12 {tag} (step {step}/{max_steps})",
                )

        if remaining_steps > 0:
            model.train()
            opt.zero_grad(set_to_none=True)
            for batch in dl:
                if step >= max_steps:
                    break

                # Synchronize batch-presence across ranks in DDP so no rank drops out mid-step
                has_batch = batch is not None
                if is_ddp:
                    hb_t = torch.tensor([1 if has_batch else 0], device=device, dtype=torch.int32)
                    dist.all_reduce(hb_t, op=dist.ReduceOp.MIN)
                    if int(hb_t.item()) == 0:
                        continue
                elif not has_batch:
                    continue

                assert batch is not None
                feats, toks = batch
                feats = {k: v.to(device, non_blocking=is_cuda) for k, v in feats.items()}
                if gpu_feat_extractor is not None:
                    feats = gpu_feat_extractor(feats)
                toks = toks.to(device, non_blocking=is_cuda)

                is_sync_micro = ((micro_idx + 1) % grad_accum == 0)
                sync_ctx = model.no_sync() if (is_ddp and not is_sync_micro) else nullcontext()

                with sync_ctx:
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        raw_loss = sequence_loss(model, feats, toks)
                        loss = raw_loss / grad_accum

                    is_finite = bool(torch.isfinite(loss).item())
                    if is_ddp:
                        fin_t = torch.tensor([1 if is_finite else 0], device=device, dtype=torch.int32)
                        dist.all_reduce(fin_t, op=dist.ReduceOp.MIN)
                        is_finite = int(fin_t.item()) == 1

                    if not is_finite:
                        if is_main:
                            log.warning("Non-finite guitar loss at step %d; skipping microbatch", step)
                        opt.zero_grad(set_to_none=True)
                        micro_idx = 0
                        loss_accum = 0.0
                        continue

                    if use_scaler:
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()

                loss_accum += float(raw_loss.item())
                micro_idx += 1

                if not is_sync_micro:
                    continue

                if use_scaler:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
                    opt.step()
                opt.zero_grad(set_to_none=True)

                if step < max_steps:
                    safe_scheduler_step(sched)
                if ema is not None:
                    ema.update(base_model)
                step += 1

                step_loss = loss_accum / grad_accum
                loss_accum = 0.0
                log_loss_sum += step_loss
                log_loss_n += 1

                if is_main and (step % 100 == 0 or args.dry_run):
                    cur_lr = float(opt.param_groups[0]["lr"])
                    print(
                        f"  [Guitar V12] step={step}/{max_steps} loss={log_loss_sum/max(1, log_loss_n):.4f} "
                        f"lr={cur_lr:.2e} elapsed={format_duration(time.perf_counter() - t0)}",
                        flush=True,
                    )
                    log_loss_sum = 0.0
                    log_loss_n = 0

                # Check wall-clock budget safely across all DDP ranks
                wall_hit = False
                if max_wall_sec is not None:
                    if is_ddp:
                        wt = torch.tensor(
                            [1 if (is_main and (time.perf_counter() - t0) >= max_wall_sec) else 0],
                            device=device,
                            dtype=torch.int32,
                        )
                        dist.broadcast(wt, src=0)
                        wall_hit = int(wt.item()) == 1
                    else:
                        wall_hit = (time.perf_counter() - t0) >= max_wall_sec

                need_eval = (step % eval_every == 0) or (step == max_steps) or wall_hit
                need_save = need_eval or (step % save_every == 0)

                improved_best = False
                if need_eval:
                    if is_main:
                        assert ema is not None and vdl is not None
                        val_loss = _evaluate_val_loss(
                            ema.module,
                            vdl,
                            device=device,
                            amp_dtype=amp_dtype,
                            use_amp=use_amp,
                            max_val_batches=2 if args.dry_run else None,
                            gpu_feat_extractor=gpu_feat_extractor,
                        )
                        print(f"[Guitar V12 Eval] step={step}/{max_steps} val_loss={val_loss:.4f}", flush=True)
                        history.append({
                            "step": step,
                            "train_loss": round(step_loss, 4),
                            "val_loss": round(val_loss, 4),
                            "lr": float(opt.param_groups[0]["lr"]),
                            "elapsed_sec": round(time.perf_counter() - t0, 2),
                        })
                        if val_loss < best_val_loss or not best_path.is_file():
                            best_val_loss = min(best_val_loss, val_loss)
                            improved_best = True
                            save_guitar_v12_checkpoint(
                                ema.module,
                                best_path,
                                {
                                    "version": "v12_guitar_ema",
                                    "step": step,
                                    "val_loss": val_loss,
                                    "train_coverage": train_cov,
                                    "val_coverage": val_cov,
                                },
                            )
                        atomic_write_json(history, hist_path)
                        model.train()

                if need_save:
                    tag = "wall_stop" if wall_hit else ("eval" if need_eval else "ckpt")
                    _save_and_sync(tag, include_best=improved_best)
                    if is_ddp:
                        dist.barrier()

                if wall_hit:
                    stopped_by_wall_clock = True
                    if is_main:
                        print(
                            f"[Guitar V12] Reached --max-wall-hours ({args.max_wall_hours}h) at step {step}/{max_steps}. "
                            f"Checkpoint saved & synced cleanly — re-run to resume!",
                            flush=True,
                        )
                    break

        summary = {
            "device": hw,
            "world_size": world_size,
            "ddp": is_ddp,
            "dry_run": bool(args.dry_run),
            "compiled": compiled_ok,
            "final_step": step,
            "max_steps": max_steps,
            "completed": step >= max_steps,
            "stopped_by_wall_clock": stopped_by_wall_clock,
            "best_val_loss": None if best_val_loss == float("inf") else round(best_val_loss, 4),
            "best_ckpt": str(best_path),
            "last_ckpt": str(last_path),
            "hf_sync_repo": args.hf_sync_repo,
            "train_coverage": train_cov,
            "val_coverage": val_cov,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        if is_main:
            atomic_write_json(summary, out_dir / "guitar_v12_train_summary.json")
            print(
                f"\n[Guitar V12 Training Done] step={step}/{max_steps} completed={summary['completed']} "
                f"elapsed={format_duration(summary['elapsed_sec'])}",
                flush=True,
            )
        return summary
    finally:
        if is_ddp and dist.is_initialized():
            dist.destroy_process_group()


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Train Guitar V12 Seq2Seq Transformer (47M, SDPA, YourMT3+, synthetic bleed, DDP + HF sync)."
    )
    ap.add_argument("--songs-root", type=Path, required=True, help="Unpacked cloud shards dir or local songs root")
    ap.add_argument("--cache-dir", type=Path, default=None, help="Output dir from cloud_prepare_cache.py (ymt3_cache, guitar_sep, residuals)")
    ap.add_argument("--ymt3-cache", type=Path, default=None, help="Explicit override for ymt3_cache/<id>.json directory")
    ap.add_argument("--catalog", type=Path, default=DATA_DIR / "v12" / "v12_catalog.json")
    ap.add_argument("--splits", type=Path, default=DATA_DIR / "v12" / "v12_splits.json")
    ap.add_argument("--out-dir", type=Path, default=CHECKPOINTS_DIR)
    ap.add_argument("--work-dir", type=Path, default=None)
    ap.add_argument("--max-steps", type=int, default=60000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--scheduler", choices=("onecycle", "cosine"), default="onecycle")
    ap.add_argument("--ema-decay", type=float, default=0.996)
    ap.add_argument("--bleed-prob", type=float, default=0.80, help="Synthetic bleed probability on clean stems")
    ap.add_argument("--sep-bleed-prob", type=float, default=0.20, help="Extra bleed probability on pre-separated stems")
    ap.add_argument("--ref-prob", type=float, default=0.35, help="Probability of conditioning on prior block ref_tokens")
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--val-samples", type=int, default=256)
    ap.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--gpu-features", action="store_true", help="Compute bleed EQ + Mel/onset/RMS on CUDA GPU instead of CPU workers")
    ap.add_argument("--no-preload-meta", action="store_true", help="Skip pre-parsing MIDI/YourMT3 metadata once before DataLoader fork")
    ap.add_argument("--workers", type=int, default=-1, help="DataLoader num_workers per rank (-1 = auto)")
    ap.add_argument("--no-resume", action="store_true", help="Start fresh instead of auto-resuming")
    ap.add_argument("--allow-missing-ymt3", dest="require_ymt3_cache", action="store_false", default=True)
    ap.add_argument("--hf-sync-repo", type=str, default=None, help="Private HF dataset repo for auto-resume & periodic checkpoint backup")
    ap.add_argument("--hf-sync-prefix", type=str, default="guitar_v12", help="Subfolder inside --hf-sync-repo")
    ap.add_argument("--max-wall-hours", type=float, default=None, help="Clean stop + sync before Kaggle 12h timeout (e.g. 10.5)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--dry-run", action="store_true", help="Fast CPU smoke test with tiny Transformer")
    return ap


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = build_arg_parser().parse_args()
    run_guitar_v12_training(args)


if __name__ == "__main__":
    main()
