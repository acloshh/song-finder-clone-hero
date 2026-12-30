"""Phase 5 (V12, Cloud RTX 4090 / 5090): End-to-End 2-Stage Pro Drums V12 Trainer.

Pipeline trained strictly on frozen V12 `train` / `val` splits (0% Blind Test leakage):
  Stage 1   : `DrumsConformerV11` (7-ch DrumSep Mel + 3-ch TomCQT) with bleed/SpecAugment/tom pitch-shift,
              tom & fast-song (>165 BPM) oversampling, and ASL + Focal Multi-Task loss.
  Stage 1.5 : `PerClassTemperatureScaler` calibration on `val` logits + per-class threshold tuning,
              embedded directly inside `drums_conformer_v12_best.pt`.
  Stage 2   : `DrumOnsetRefinerV11` (7-ch Mel + 6-ch Song-Relative TomCQT + 108-dim context) trained on
              calibrated Stage-1 `p_base`, exported to verified `drum_onset_refiner_v11.onnx` & `.pt`.

Supports: `bfloat16` (auto fallback fp16/fp32), `torch.compile` (safe fallback), `EMA`,
`OneCycleLR` / `CosineAnnealingLR`, `pin_memory=True`, automatic `num_workers`, and strict auto-resume.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import logging
from pathlib import Path
import random
import sys
import threading
import time
from typing import Any

import numpy as np
from scipy.signal import find_peaks
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

# Ensure ml/ is importable when invoked as `python ml/cloud/train_drums_v12.py`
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
from config import CHECKPOINTS_DIR, DATA_DIR, DRUM_CLASSES, FPS, NUM_CLASSES
from device_utils import get_ort_providers
from drum_onset_refiner_v11 import (
    CQT_BINS,
    CQT_IN_CH,
    CTX_DIM,
    MEL_POOLED_BINS,
    POST_FRAMES,
    PRE_FRAMES,
    WIN_FRAMES,
    DrumOnsetRefinerV11,
    DrumOnsetRefinerV11Inference,
    compute_song_tom_stats,
    extract_candidate_context_v11,
    extract_onset_patch_v11,
)
from drums_conformer_v11 import (
    DrumsConformerV11,
    infer_drums_conformer_v11_probs,
    load_drums_conformer_v11,
)
from drums_v12_core import (
    AsymmetricDrumLoss,
    DrumsV12Dataset,
    DrumsV12MultiTaskLoss,
    FocalDrumLoss,
    PerClassTemperatureScaler,
    build_drums_v12_sampler,
    build_soft_drum_targets,
    compute_segment_sampling_weights,
)
from eval_v12_suite import evaluate_pro_drums_from_probs
from metrics import MIN_GAP_FRAMES, _prf, match_onsets, pick_peaks

log = logging.getLogger("train_drums_v12")


# ---------------------------------------------------------------------------
# 1. Dataset Discovery (strictly train/val from frozen v12_splits.json)
# ---------------------------------------------------------------------------

def collect_drums_split_records(
    cache_dir: Path,
    catalog_path: Path,
    splits_path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load cached `drums/*.npz` entries strictly partitioned by frozen `train` and `val` splits."""
    drums_dir = Path(cache_dir) / "drums"
    if not drums_dir.is_dir():
        raise FileNotFoundError(f"Drums cache directory not found: {drums_dir}")

    cat = json.loads(Path(catalog_path).read_text(encoding="utf-8"))
    sp = json.loads(Path(splits_path).read_text(encoding="utf-8"))["splits"]
    train_ids = set(sp.get("train", []))
    val_ids = set(sp.get("val", []))
    by_id = {s["id"]: s for s in cat.get("songs", [])}

    # Explicit guard against blind test leakage
    blind_ids = set()
    for k, v in sp.items():
        if k.startswith("blind"):
            blind_ids.update(v)
    train_ids -= blind_ids
    val_ids -= blind_ids

    train_recs: list[dict[str, Any]] = []
    val_recs: list[dict[str, Any]] = []

    for p in sorted(drums_dir.glob("*.npz")):
        if p.name.endswith(".tmp.npz"):
            continue
        sid = p.stem
        if sid in blind_ids:
            continue
        in_train = sid in train_ids
        in_val = sid in val_ids
        if not (in_train or in_val):
            continue
        entry = by_id.get(sid, {})
        try:
            with np.load(p) as z:
                if "feat" not in z.files or "event_frames" not in z.files:
                    continue
                ev_f = z["event_frames"].astype(np.int32)
                ev_c = z["event_classes"].astype(np.uint8)
                is_clean = bool(z["is_clean_stem"].item()) if "is_clean_stem" in z.files else True
                bpm = float(z["bpm"].item()) if "bpm" in z.files else float(entry.get("bpm_median") or 120.0)
                has_ds = bool(z["has_drumsep"].item()) if "has_drumsep" in z.files else ("tom_cqt" in z.files)
        except Exception as exc:
            log.warning("Skipping corrupt drums cache %s: %s", p.name, exc)
            continue
        if len(ev_f) < 4:
            continue
        rec = {
            "id": sid,
            "path": str(p),
            "split": "val" if in_val else "train",
            "bpm": bpm,
            "is_clean_stem": is_clean,
            "has_drumsep": has_ds,
            "drum_counts": entry.get("drum_counts") or {},
            "event_frames": ev_f,
            "event_classes": ev_c,
        }
        if in_val:
            val_recs.append(rec)
        else:
            train_recs.append(rec)

    return train_recs, val_recs


def _compute_conformer_norm_stats(
    train_recs: list[dict[str, Any]],
    max_songs: int = 200,
    seed: int = 1201,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = random.Random(seed)
    sample = list(train_recs)
    rng.shuffle(sample)
    sample = sample[: max(1, min(len(sample), max_songs))]

    m_sum = np.zeros((7, 128), dtype=np.float64)
    m_sq = np.zeros((7, 128), dtype=np.float64)
    q_sum = np.zeros((3, 96), dtype=np.float64)
    q_sq = np.zeros((3, 96), dtype=np.float64)
    n_m = 0
    n_q = 0
    for rec in sample:
        with np.load(rec["path"]) as z:
            f = z["feat"].astype(np.float64)  # (7, T, 128) or (7, 128, T)
            if f.ndim == 3 and f.shape[1] == 128 and f.shape[2] != 128:
                f = np.transpose(f, (0, 2, 1))
            m_sum += f.sum(axis=1)
            m_sq += (f * f).sum(axis=1)
            n_m += int(f.shape[1])

            if "tom_cqt" in z.files and bool(rec.get("has_drumsep", True)):
                q = z["tom_cqt"].astype(np.float64)
                if q.ndim == 3 and q.shape[1] == 96 and q.shape[2] != 96:
                    q = np.transpose(q, (0, 2, 1))
                q_sum += q.sum(axis=1)
                q_sq += (q * q).sum(axis=1)
                n_q += int(q.shape[1])

    fm = (m_sum / max(1, n_m)).astype(np.float32)
    fs = np.sqrt(np.maximum(1e-5, m_sq / max(1, n_m) - fm.astype(np.float64) ** 2)).astype(np.float32)
    if n_q > 0:
        qm = (q_sum / n_q).astype(np.float32)
        qs = np.sqrt(np.maximum(1e-5, q_sq / n_q - qm.astype(np.float64) ** 2)).astype(np.float32)
    else:
        qm = np.zeros((3, 96), dtype=np.float32)
        qs = np.ones((3, 96), dtype=np.float32)
    return fm, fs, qm, qs


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_name: str,
    *,
    lr: float,
    total_steps: int,
    pct_start: float = 0.05,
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
        warmup = max(1, int(round(steps * pct_start)))
        if steps <= 2:
            return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=lr * 0.02)

        def _lr_lambda(step: int) -> float:
            if step < warmup:
                return float(step + 1) / float(warmup)
            progress = float(step - warmup) / float(max(1, steps - warmup))
            return 0.02 + 0.98 * 0.5 * (1.0 + float(np.cos(np.pi * min(1.0, progress))))

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    raise ValueError(f"Unsupported scheduler: {scheduler_name!r}")


# ---------------------------------------------------------------------------
# 1.5 Bounded Thread-Safe Float16 Song RAM Cache & Song-Grouped Double-Buffered Loader
# ---------------------------------------------------------------------------

def _detect_safe_ram_cache_bytes(reserve_gb: float = 24.0, max_gb: float = 40.0) -> int:
    """Auto-size a safe float16 RAM cache budget from /proc/meminfo (0 on low-RAM machines)."""
    try:
        mem_info = Path("/proc/meminfo").read_text(encoding="utf-8")
        for line in mem_info.splitlines():
            if line.startswith("MemAvailable:"):
                avail_kb = int(line.split()[1])
                avail_gb = avail_kb / (1024.0 * 1024.0)
                if avail_gb <= reserve_gb + 4.0:
                    return 0
                budget_gb = min(max_gb, (avail_gb - reserve_gb) * 0.72)
                return int(budget_gb * (1024 ** 3))
    except Exception:
        return 0
    return 0


class _SongFloat16Cache:
    """Thread-safe bounded float16 cache for decompressed .npz drum features.

    Avoids repeated zlib decompression of the most frequently sampled songs (tom-rich & fast BPM)
    and validation songs while strictly capping memory usage.
    """

    def __init__(self, budget_bytes: int = 0, allowed_ids: set[str] | None = None):
        self.budget_bytes = max(0, int(budget_bytes))
        self.allowed_ids = allowed_ids
        self._lock = threading.Lock()
        self._store: dict[str, tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]] = {}
        self._used_bytes = 0

    def get_or_load(
        self,
        rec: dict[str, Any],
        *,
        need_ds_envs: bool = False,
        force_cache: bool = False,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
        sid = str(rec["id"])
        cached = self._store.get(sid)
        if cached is not None and (not need_ds_envs or cached[5] is not None):
            return cached

        with np.load(rec["path"]) as z:
            feat = z["feat"]
            cqt = z["tom_cqt"] if "tom_cqt" in z.files else None
            ev_f = z["event_frames"].astype(np.int32)
            ev_c = z["event_classes"].astype(np.uint8)
            bleed = z["bleed_mel"] if "bleed_mel" in z.files else None
            ds_envs = z["ds_envs"] if (need_ds_envs and "ds_envs" in z.files) else None

        item = (feat, cqt, ev_f, ev_c, bleed, ds_envs)
        if self.budget_bytes > 0 and (force_cache or self.allowed_ids is None or sid in self.allowed_ids):
            sz = int(feat.nbytes)
            if cqt is not None:
                sz += int(cqt.nbytes)
            if bleed is not None:
                sz += int(bleed.nbytes)
            if ds_envs is not None:
                sz += int(ds_envs.nbytes)
            with self._lock:
                if sid not in self._store and (self._used_bytes + sz) <= self.budget_bytes:
                    self._store[sid] = item
                    self._used_bytes += sz
        return item

    def stats(self) -> tuple[int, float]:
        with self._lock:
            return len(self._store), self._used_bytes / (1024 ** 3)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            self._used_bytes = 0


def _iter_song_grouped_batches(
    ds: DrumsV12Dataset,
    sampled_indices: list[int],
    *,
    batch_size: int,
    drop_last: bool,
    num_workers: int,
    pin_memory: bool,
    ram_cache: _SongFloat16Cache,
    seed: int,
    pool_songs: int = 96,
):
    """Yield shuffled batches with 1x .npz decompression per song per epoch + 1-chunk double-buffering."""
    counts_by_song: dict[int, int] = {}
    for idx in sampled_indices:
        counts_by_song[idx] = counts_by_song.get(idx, 0) + 1

    song_ids = list(counts_by_song.keys())
    rng_order = np.random.default_rng(seed)
    rng_order.shuffle(song_ids)
    chunks = [song_ids[i : i + pool_songs] for i in range(0, len(song_ids), pool_songs)]
    if not chunks:
        return

    n_threads = max(1, int(num_workers)) if int(num_workers) > 0 else 1

    def _process_song(args_pair: tuple[int, int, int]) -> list[dict[str, torch.Tensor]]:
        s_idx, n_crops, s_seed = args_pair
        rec = ds.records[s_idx]
        feat, cqt, ev_f, ev_c, bleed, _ = ram_cache.get_or_load(rec, need_ds_envs=False)
        g = np.random.default_rng(s_seed)
        return [ds.extract_crop_from_raw(rec, feat, cqt, ev_f, ev_c, bleed, g) for _ in range(n_crops)]

    def _build_chunk(chunk_idx: int, chunk_song_ids: list[int]) -> list[dict[str, torch.Tensor]]:
        jobs = [
            (s_idx, counts_by_song[s_idx], seed * 131 + chunk_idx * 10007 + j * 97)
            for j, s_idx in enumerate(chunk_song_ids)
        ]
        crops: list[dict[str, torch.Tensor]] = []
        if n_threads <= 1 or len(jobs) <= 1:
            for jb in jobs:
                crops.extend(_process_song(jb))
        else:
            with ThreadPoolExecutor(max_workers=min(n_threads, len(jobs))) as ex:
                for res_list in ex.map(_process_song, jobs):
                    crops.extend(res_list)
        rng_shuf = np.random.default_rng(seed + chunk_idx * 7919 + 17)
        perm = rng_shuf.permutation(len(crops))
        return [crops[int(p)] for p in perm]

    def _collate(items: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        batch = {
            "f7": torch.stack([it["f7"] for it in items], dim=0),
            "cqt3": torch.stack([it["cqt3"] for it in items], dim=0),
            "has_cqt": torch.stack([it["has_cqt"] for it in items], dim=0),
            "y_soft": torch.stack([it["y_soft"] for it in items], dim=0),
            "y_hard": torch.stack([it["y_hard"] for it in items], dim=0),
        }
        if pin_memory:
            batch = {k: v.pin_memory() for k, v in batch.items()}
        return batch

    carry: list[dict[str, torch.Tensor]] = []
    if n_threads <= 1 or len(chunks) <= 1:
        for ci, ch in enumerate(chunks):
            carry.extend(_build_chunk(ci, ch))
            while len(carry) >= batch_size:
                yield _collate(carry[:batch_size])
                carry = carry[batch_size:]
    else:
        with ThreadPoolExecutor(max_workers=1) as prefetch_ex:
            fut = prefetch_ex.submit(_build_chunk, 0, chunks[0])
            for ci in range(len(chunks)):
                crops_cur = fut.result()
                if ci + 1 < len(chunks):
                    fut = prefetch_ex.submit(_build_chunk, ci + 1, chunks[ci + 1])
                carry.extend(crops_cur)
                while len(carry) >= batch_size:
                    yield _collate(carry[:batch_size])
                    carry = carry[batch_size:]

    if carry and not drop_last:
        yield _collate(carry)


# ---------------------------------------------------------------------------
# 2. Stage 1: DrumsConformerV11 Training (bf16, compile, EMA, OneCycle/Cosine, resume)
# ---------------------------------------------------------------------------

def _eval_conformer_val(
    model: DrumsConformerV11,
    val_recs: list[dict[str, Any]],
    *,
    device: str,
    seg_frames: int,
    max_val_songs: int = 60,
    thresholds: list[float] | None = None,
    ram_cache: _SongFloat16Cache | None = None,
) -> dict[str, Any]:
    model.eval()
    sub = val_recs[: max(1, min(len(val_recs), max_val_songs))]
    probs_list: list[np.ndarray] = []
    refs_list: list[list[np.ndarray]] = []
    for rec in sub:
        if ram_cache is not None:
            f7_raw, cqt_raw, _, _, _, _ = ram_cache.get_or_load(rec, need_ds_envs=False, force_cache=True)
            f7 = f7_raw.astype(np.float32, copy=False)
            cqt = None if cqt_raw is None else cqt_raw.astype(np.float32, copy=False)
        else:
            with np.load(rec["path"]) as z:
                f7 = z["feat"].astype(np.float32)
                cqt = z["tom_cqt"].astype(np.float32) if "tom_cqt" in z.files else None
        p = infer_drums_conformer_v11_probs(
            f7,
            cqt,
            model=model,
            device=device,
            seg_frames=seg_frames,
            overlap=0.5,
            apply_temperature=True,
        )
        probs_list.append(p)
        ev_f = rec["event_frames"]
        ev_c = rec["event_classes"]
        refs_list.append([np.sort(ev_f[ev_c == c].astype(np.float64) / FPS) for c in range(NUM_CLASSES)])

    if thresholds is not None:
        ths = [float(x) for x in thresholds]
    else:
        # Fast per-class threshold sweep (prevents ASL probability shift from falsely penalizing later epochs)
        grid = np.linspace(0.32, 0.78, 12)
        ths = [0.50] * NUM_CLASSES
        for c in range(NUM_CLASSES):
            best_f1 = -1.0
            best_th = 0.50
            for th in grid:
                tp = fp = fn = 0
                for pr, rf in zip(probs_list, refs_list):
                    pred_t = pick_peaks(pr[:, c], float(th), MIN_GAP_FRAMES[c], fps=FPS)
                    tpi, fpi, fni = match_onsets(pred_t, rf[c], tolerance_sec=0.050)
                    tp += tpi
                    fp += fpi
                    fn += fni
                _, _, f1 = _prf(tp, fp, fn)
                if f1 > best_f1:
                    best_f1 = f1
                    best_th = float(th)
            ths[c] = round(best_th, 3)

    res = evaluate_pro_drums_from_probs(probs_list, refs_list, ths, fps=FPS)
    res["tuned_thresholds"] = ths
    return res


def train_stage1_conformer(
    train_recs: list[dict[str, Any]],
    val_recs: list[dict[str, Any]],
    *,
    out_dir: Path,
    work_dir: Path,
    model_cfg: dict[str, int],
    epochs: int,
    samples_per_epoch: int,
    batch_size: int,
    grad_accum: int,
    lr: float,
    weight_decay: float,
    scheduler_name: str,
    loss_mode: str,
    ema_decay: float,
    seg_frames: int,
    precision: str,
    use_compile: bool,
    num_workers: int,
    device: str,
    resume: bool,
    max_steps: int | None,
    max_val_songs: int,
    seed: int,
) -> dict[str, Any]:
    """Train DrumsConformerV11 with bf16, torch.compile (safe fallback), EMA, and auto-resume."""
    best_path = out_dir / "drums_conformer_v12_best.pt"
    last_path = work_dir / "drums_conformer_v12_last.pt"
    hist_path = out_dir / "drums_conformer_v12_history.json"

    amp_dtype, use_amp, use_scaler = resolve_amp_config(device, precision)
    base_model = DrumsConformerV11(**model_cfg, dropout=0.20)
    fm, fs, qm, qs = _compute_conformer_norm_stats(train_recs, max_songs=min(200, len(train_recs)), seed=seed)
    base_model.f7_mean.copy_(torch.from_numpy(fm).view(1, 7, 128, 1))
    base_model.f7_std.copy_(torch.from_numpy(fs).view(1, 7, 128, 1))
    base_model.cqt_mean.copy_(torch.from_numpy(qm).view(1, 3, 96, 1))
    base_model.cqt_std.copy_(torch.from_numpy(qs).view(1, 3, 96, 1))
    base_model.to(device)

    ema = ModelEMA(base_model, decay=ema_decay, warmup_steps=min(200, max(10, samples_per_epoch // max(1, batch_size))))
    ema.to(device)

    eff_samples = max(batch_size, int(samples_per_epoch))
    steps_per_epoch = max(1, (eff_samples // max(1, batch_size)) // max(1, grad_accum))
    total_opt_steps = max(1, epochs * steps_per_epoch)
    if max_steps is not None and max_steps > 0:
        total_opt_steps = min(total_opt_steps, int(max_steps))

    opt = torch.optim.AdamW(base_model.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=weight_decay)
    sched = _build_scheduler(opt, scheduler_name, lr=lr, total_steps=total_opt_steps, pct_start=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    loss_fn = DrumsV12MultiTaskLoss(mode=loss_mode).to(device)

    start_epoch = 0
    global_step = 0
    best_val_total = -1.0
    history: list[dict[str, Any]] = []

    if resume and last_path.is_file():
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        base_model.load_state_dict(strip_compiled_state_dict(ck["model_state_dict"]), strict=True)
        ema.load_state_dict(ck["ema_state_dict"])
        opt.load_state_dict(ck["optimizer_state_dict"])
        if "scheduler_state_dict" in ck:
            try:
                sched.load_state_dict(ck["scheduler_state_dict"])
            except Exception as exc:
                log.warning("Could not restore Conformer scheduler state (%s); continuing", exc)
        if use_scaler and "scaler_state_dict" in ck and ck["scaler_state_dict"] is not None:
            scaler.load_state_dict(ck["scaler_state_dict"])
        start_epoch = int(ck.get("epoch", 0))
        global_step = int(ck.get("global_step", 0))
        best_val_total = float(ck.get("best_val_total", -1.0))
        history = list(ck.get("history", []))
        print(
            f"[Stage 1 Conformer] Auto-resumed from {last_path.name} "
            f"(epoch={start_epoch}/{epochs}, step={global_step}, best_val={best_val_total:.4f})",
            flush=True,
        )

    model, compiled_ok = maybe_compile_model(base_model, enabled=use_compile, device=device)

    # Lightweight dataset records without keeping huge arrays duplicated across workers
    ds_records = [
        {
            "id": r["id"],
            "path": r["path"],
            "bpm": r["bpm"],
            "is_clean_stem": r["is_clean_stem"],
            "drum_counts": r["drum_counts"],
            "event_classes": r["event_classes"],
        }
        for r in train_recs
    ]
    ds = DrumsV12Dataset(ds_records, seg_frames=seg_frames, augment=True, seed=seed)

    # Bounded float16 RAM cache prioritized for highest-weight (tom-rich / fast-BPM) + val songs
    ram_budget = 0 if (device != "cuda" or num_workers == 0) else _detect_safe_ram_cache_bytes(reserve_gb=24.0, max_gb=40.0)
    priority_ids: set[str] | None = None
    if ram_budget > 0:
        w_arr = compute_segment_sampling_weights(ds_records)
        order_w = np.argsort(-w_arr)
        max_cache_songs = max(60, int(ram_budget // (45 * 1024 * 1024)))
        priority_ids = {ds_records[int(i)]["id"] for i in order_w[:max_cache_songs]}
        for vr in val_recs[: max(1, min(len(val_recs), max_val_songs))]:
            priority_ids.add(str(vr["id"]))
    ram_cache = _SongFloat16Cache(budget_bytes=ram_budget, allowed_ids=priority_ids)

    pool_songs_ep = 96 if ram_budget > 0 else 16
    use_pin_mem = (device == "cuda" and ram_budget > 0)

    print(
        f"[Stage 1 Conformer] train={len(train_recs)} val={len(val_recs)} | "
        f"params={sum(p.numel() for p in base_model.parameters())/1e6:.2f}M | "
        f"amp={amp_dtype if use_amp else 'fp32'} compile={compiled_ok} workers={num_workers} "
        f"ram_cache={ram_budget/(1024**3):.1f}GB pool={pool_songs_ep} (song-grouped)",
        flush=True,
    )

    for ep in range(start_epoch, epochs):
        if max_steps is not None and global_step >= max_steps:
            break
        t_ep = time.perf_counter()
        gen = torch.Generator().manual_seed(seed + ep * 97)
        sampler = build_drums_v12_sampler(ds_records, num_samples=eff_samples, generator=gen)
        sampled_indices = list(sampler)
        drop_last_ep = len(ds) >= batch_size
        n_expected_batches = (len(sampled_indices) // batch_size) if drop_last_ep else ((len(sampled_indices) + batch_size - 1) // batch_size)

        model.train()
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        n_batches = 0

        for step_i, batch in enumerate(
            _iter_song_grouped_batches(
                ds,
                sampled_indices,
                batch_size=batch_size,
                drop_last=drop_last_ep,
                num_workers=num_workers,
                pin_memory=use_pin_mem,
                ram_cache=ram_cache,
                seed=seed + ep * 997 + 13,
                pool_songs=pool_songs_ep,
            ),
            1,
        ):
            f7 = batch["f7"].to(device, non_blocking=(device == "cuda"))
            cqt3 = batch["cqt3"].to(device, non_blocking=(device == "cuda"))
            has_cqt = batch["has_cqt"].to(device, non_blocking=(device == "cuda"))
            y_soft = batch["y_soft"].to(device, non_blocking=(device == "cuda"))
            y_hard = batch["y_hard"].to(device, non_blocking=(device == "cuda"))

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out = model(f7, cqt3, has_cqt=has_cqt)
                ld = loss_fn(out, y_soft, y_hard)
                loss = ld["loss"] / max(1, grad_accum)

            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            loss_sum += float(ld["loss"].item())
            n_batches += 1

            do_step = (step_i % max(1, grad_accum) == 0) or (step_i == n_expected_batches)
            if do_step:
                if use_scaler:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
                    opt.step()
                opt.zero_grad(set_to_none=True)
                if global_step < total_opt_steps:
                    safe_scheduler_step(sched)
                ema.update(base_model)
                global_step += 1

                if global_step % 100 == 0:
                    cur_lr = float(opt.param_groups[0]["lr"])
                    print(
                        f"  [Conformer Ep {ep+1:02d}/{epochs}] step={global_step}/{total_opt_steps} "
                        f"loss={loss_sum/n_batches:.4f} lr={cur_lr:.2e}",
                        flush=True,
                    )
                if max_steps is not None and global_step >= max_steps:
                    break

        val_res = _eval_conformer_val(
            ema.module,
            val_recs if val_recs else train_recs[:2],
            device=device,
            seg_frames=seg_frames,
            max_val_songs=max_val_songs,
            ram_cache=ram_cache,
        )
        val_total = float(val_res["total"])
        val_toms = float(val_res["toms_macro_f1"])
        ep_sec = round(time.perf_counter() - t_ep, 2)
        n_cached, gb_cached = ram_cache.stats()

        ep_rec = {
            "epoch": ep + 1,
            "global_step": global_step,
            "train_loss": round(loss_sum / max(1, n_batches), 4),
            "val_total": val_total,
            "val_micro_f1": float(val_res["micro_f1"]),
            "val_macro_f1": float(val_res["macro_f1"]),
            "val_toms_f1": val_toms,
            "tuned_thresholds": val_res.get("tuned_thresholds"),
            "elapsed_sec": ep_sec,
        }
        history.append(ep_rec)
        print(
            f"[Conformer Ep {ep+1:02d}/{epochs}] loss={ep_rec['train_loss']:.4f} | "
            f"Val Total={val_total*100:.2f}% (Mic={val_res['micro_f1']*100:.2f}%, "
            f"Mac={val_res['macro_f1']*100:.2f}%, Toms={val_toms*100:.2f}%) "
            f"[{ep_sec}s | ram={n_cached}s/{gb_cached:.1f}GB | ths={val_res.get('tuned_thresholds')}]",
            flush=True,
        )

        clean_model_sd = strip_compiled_state_dict(unwrap_model(model).state_dict())
        clean_ema_sd = strip_compiled_state_dict(ema.module.state_dict())

        is_best = val_total >= best_val_total or not best_path.is_file()
        if is_best:
            best_val_total = max(best_val_total, val_total)
            atomic_torch_save(
                {
                    "version": "v12_conformer",
                    "model_cfg": dict(model_cfg),
                    "model_state_dict": clean_model_sd,
                    "ema_state_dict": clean_ema_sd,
                    "use_ema": True,
                    "class_temperatures": [1.0] * NUM_CLASSES,
                    "best_val_total": best_val_total,
                    "val_metrics": val_res,
                    "epoch": ep + 1,
                    "global_step": global_step,
                },
                best_path,
            )

        # Save resumable checkpoint atomically after every epoch
        atomic_torch_save(
            {
                "version": "v12_conformer_resume",
                "model_cfg": dict(model_cfg),
                "model_state_dict": clean_model_sd,
                "ema_state_dict": ema.state_dict(),
                "optimizer_state_dict": opt.state_dict(),
                "scheduler_state_dict": sched.state_dict(),
                "scaler_state_dict": scaler.state_dict() if use_scaler else None,
                "epoch": ep + 1,
                "global_step": global_step,
                "best_val_total": best_val_total,
                "history": history,
            },
            last_path,
        )
        atomic_write_json(history, hist_path)

    # Guarantee best_path exists even if resumed already past epochs
    if not best_path.is_file() and last_path.is_file():
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        ema_sd = ck["ema_state_dict"]["module"] if "module" in ck["ema_state_dict"] else ck["ema_state_dict"]
        atomic_torch_save(
            {
                "version": "v12_conformer",
                "model_cfg": dict(model_cfg),
                "model_state_dict": strip_compiled_state_dict(ck["model_state_dict"]),
                "ema_state_dict": strip_compiled_state_dict(ema_sd),
                "use_ema": True,
                "class_temperatures": [1.0] * NUM_CLASSES,
                "best_val_total": float(ck.get("best_val_total", 0.0)),
                "epoch": int(ck.get("epoch", 0)),
                "global_step": int(ck.get("global_step", 0)),
            },
            best_path,
        )

    ram_cache.clear()
    del model, base_model, ema
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "best_ckpt": str(best_path),
        "last_ckpt": str(last_path),
        "best_val_total": best_val_total,
        "global_step": global_step,
        "compiled": compiled_ok,
    }


# ---------------------------------------------------------------------------
# 3. Stage 1.5: PerClassTemperatureScaler Calibration + Threshold Tuning
# ---------------------------------------------------------------------------

def calibrate_stage1_temperature_scaling(
    val_recs: list[dict[str, Any]],
    *,
    conformer_ckpt: Path,
    out_dir: Path,
    device: str,
    seg_frames: int,
    max_cal_songs: int = 120,
) -> dict[str, Any]:
    """Fit PerClassTemperatureScaler on validation logits and embed temperatures in checkpoint."""
    model = load_drums_conformer_v11(conformer_ckpt, device=device)
    sub = val_recs[: max(1, min(len(val_recs), max_cal_songs))]

    logits_chunks: list[np.ndarray] = []
    targets_chunks: list[np.ndarray] = []
    song_logits: list[np.ndarray] = []
    song_refs: list[list[np.ndarray]] = []

    for rec in sub:
        with np.load(rec["path"]) as z:
            f7 = z["feat"].astype(np.float32)
            cqt = z["tom_cqt"].astype(np.float32) if "tom_cqt" in z.files else None
        lg = infer_drums_conformer_v11_probs(
            f7,
            cqt,
            model=model,
            device=device,
            seg_frames=seg_frames,
            overlap=0.5,
            apply_temperature=False,
            return_logits=True,
        )
        t_len = lg.shape[0]
        _, y_hard = build_soft_drum_targets(rec["event_frames"], rec["event_classes"], t_len, neighbor_val=0.0)
        song_logits.append(lg)
        song_refs.append([np.sort(rec["event_frames"][rec["event_classes"] == c].astype(np.float64) / FPS) for c in range(NUM_CLASSES)])

        # Subsample easy-background frames if huge so L-BFGS stays fast and balanced
        pos_mask = y_hard.max(axis=1) > 0.5
        neg_idx = np.flatnonzero(~pos_mask)
        if len(neg_idx) > 4000:
            step = max(1, len(neg_idx) // 4000)
            neg_idx = neg_idx[::step]
        keep = np.sort(np.concatenate([np.flatnonzero(pos_mask), neg_idx]))
        logits_chunks.append(lg[keep])
        targets_chunks.append(y_hard[keep])

    all_lg = np.concatenate(logits_chunks, axis=0)
    all_y = np.concatenate(targets_chunks, axis=0)

    scaler = PerClassTemperatureScaler(num_classes=NUM_CLASSES)
    cal_report = scaler.fit(all_lg, all_y)
    temps = cal_report["temperatures"]

    # Tune per-class validation thresholds on calibrated probabilities
    cal_probs_list = [
        1.0 / (1.0 + np.exp(-np.clip(lg / np.asarray(temps, dtype=np.float32)[None, :], -30.0, 30.0)))
        for lg in song_logits
    ]
    tuned_ths = [0.50] * NUM_CLASSES
    grid = np.linspace(0.32, 0.74, 15)
    for c in range(NUM_CLASSES):
        best_f1 = -1.0
        best_th = 0.50
        for th in grid:
            tp = fp = fn = 0
            for pr, rf in zip(cal_probs_list, song_refs):
                pred_t = pick_peaks(pr[:, c], float(th), MIN_GAP_FRAMES[c], fps=FPS)
                tpi, fpi, fni = match_onsets(pred_t, rf[c], tolerance_sec=0.050)
                tp += tpi
                fp += fpi
                fn += fni
            _, _, f1 = _prf(tp, fp, fn)
            if f1 > best_f1:
                best_f1 = f1
                best_th = float(th)
        tuned_ths[c] = round(best_th, 4)

    val_after = evaluate_pro_drums_from_probs(cal_probs_list, song_refs, tuned_ths, fps=FPS)

    # Embed calibrated temperatures & tuned thresholds back into conformer_ckpt
    ck = torch.load(conformer_ckpt, map_location="cpu", weights_only=False)
    t_tensor = torch.as_tensor(temps, dtype=torch.float32).clamp(0.25, 5.0)
    for key in ("model_state_dict", "ema_state_dict"):
        if key in ck and isinstance(ck[key], dict):
            ck[key]["class_temperatures"] = t_tensor.clone()
    ck["class_temperatures"] = list(temps)
    ck["val_thresholds"] = list(tuned_ths)
    ck["temperature_calibration"] = cal_report
    ck["val_calibrated_metrics"] = val_after
    atomic_torch_save(ck, conformer_ckpt)

    out_report = {
        "temperatures": temps,
        "val_thresholds": tuned_ths,
        "calibration": cal_report,
        "val_calibrated_metrics": val_after,
    }
    atomic_write_json(out_report, out_dir / "drums_conformer_v12_calibration.json")
    print(
        f"[Stage 1.5 Calibration] NLL {cal_report['mean_nll_before']:.5f}->{cal_report['mean_nll_after']:.5f} | "
        f"ECE {cal_report['mean_ece_before']:.5f}->{cal_report['mean_ece_after']:.5f} | "
        f"temps={temps} | ths={tuned_ths}",
        flush=True,
    )

    model.to("cpu")
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return out_report


# ---------------------------------------------------------------------------
# 4. Stage 2: DrumOnsetRefinerV11 Training + ONNX Export & Parity Check
# ---------------------------------------------------------------------------

def _ensure_calibrated_pbase(
    rec: dict[str, Any],
    pbase_dir: Path,
    conf_model: DrumsConformerV11,
    device: str,
    seg_frames: int,
) -> np.ndarray:
    pbase_dir.mkdir(parents=True, exist_ok=True)
    out_p = pbase_dir / f"{rec['id']}.npy"
    if out_p.is_file():
        try:
            return np.load(out_p).astype(np.float32)
        except Exception as exc:
            log.warning("Recomputing corrupt p_base %s: %s", out_p.name, exc)
    with np.load(rec["path"]) as z:
        f7 = z["feat"].astype(np.float32)
        cqt = z["tom_cqt"].astype(np.float32) if "tom_cqt" in z.files else None
    probs = infer_drums_conformer_v11_probs(
        f7,
        cqt,
        model=conf_model,
        device=device,
        seg_frames=seg_frames,
        overlap=0.5,
        apply_temperature=True,
    )
    tmp = out_p.with_suffix(".tmp.npy")
    np.save(tmp, probs.astype(np.float16))
    tmp.replace(out_p)
    return probs


def _index_refiner_candidates(rec: dict[str, Any], p_base: np.ndarray) -> dict[str, Any]:
    ev_f = rec["event_frames"]
    ev_c = rec["event_classes"]
    t_len = int(p_base.shape[0])

    order = np.argsort(ev_f)
    ev_f, ev_c = ev_f[order], ev_c[order]
    gt_frames: list[int] = []
    gt_labels: list[np.ndarray] = []
    for f, c in zip(ev_f, ev_c):
        fi, ci = int(f), int(c)
        if not (0 <= fi < t_len and 0 <= ci < NUM_CLASSES):
            continue
        if gt_frames and (fi - gt_frames[-1]) <= 2:
            gt_labels[-1][ci] = 1.0
        else:
            gt_frames.append(fi)
            lbl = np.zeros(NUM_CLASSES, dtype=np.float32)
            lbl[ci] = 1.0
            gt_labels.append(lbl)
    gt_arr = np.asarray(gt_frames, dtype=np.int32)

    neg_set: set[int] = set()
    for c in range(NUM_CLASSES):
        pks, _ = find_peaks(p_base[:, c], height=0.18, distance=4)
        for pk in pks:
            neg_set.add(int(pk))

    neg_frames: list[int] = []
    for f in sorted(neg_set):
        if neg_frames and (f - neg_frames[-1]) <= 2:
            continue
        if len(gt_arr) > 0:
            ix = int(np.searchsorted(gt_arr, f))
            if any(0 <= j < len(gt_arr) and abs(int(gt_arr[j]) - f) <= 5 for j in (ix - 1, ix)):
                continue
        neg_frames.append(f)

    all_f = list(gt_frames) + neg_frames
    all_y = list(gt_labels) + [np.zeros(NUM_CLASSES, dtype=np.float32) for _ in neg_frames]
    if not all_f:
        return {
            **rec,
            "frames": np.zeros(0, dtype=np.int32),
            "labels": np.zeros((0, NUM_CLASSES), dtype=np.float32),
            "rare_idx": np.zeros(0, dtype=np.int32),
            "neg_idx": np.zeros(0, dtype=np.int32),
        }

    perm = np.argsort(all_f)
    frames = np.asarray(all_f, dtype=np.int32)[perm]
    labels = np.stack(all_y, axis=0)[perm].astype(np.float32)
    is_rare = (labels[:, 3] > 0.5) | (labels[:, 4] > 0.5) | (labels[:, 5] > 0.5) | (labels[:, 6] > 0.5) | (labels[:, 7] > 0.5)
    is_neg = labels.sum(axis=1) < 0.5
    return {
        **rec,
        "frames": frames,
        "labels": labels,
        "rare_idx": np.flatnonzero(is_rare).astype(np.int32),
        "neg_idx": np.flatnonzero(is_neg).astype(np.int32),
    }


class _RefinerFeatureCache:
    """Compact thread-safe float16 cache for Stage-2 Refiner song features `(f64_f16, q6_f16)`.

    Stores Mel-pooled (7, T, 64) + raw/song-relative TomCQT (6, T, 96) in float16 (~35% smaller than
    full Conformer .npz tensors) so Stage-2 avoids repeated zlib decompression and recomputation.
    """

    def __init__(self, budget_bytes: int = 0):
        self.budget_bytes = max(0, int(budget_bytes))
        self._lock = threading.Lock()
        self._store: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._used_bytes = 0

    def get(self, sid: str) -> tuple[np.ndarray, np.ndarray] | None:
        return self._store.get(sid)

    def put(self, sid: str, f64_f16: np.ndarray, q6_f16: np.ndarray) -> None:
        if self.budget_bytes <= 0 or sid in self._store:
            return
        sz = int(f64_f16.nbytes + q6_f16.nbytes)
        with self._lock:
            if sid not in self._store and (self._used_bytes + sz) <= self.budget_bytes:
                self._store[sid] = (f64_f16, q6_f16)
                self._used_bytes += sz

    def stats(self) -> tuple[int, float]:
        with self._lock:
            return len(self._store), self._used_bytes / (1024 ** 3)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            self._used_bytes = 0


_PATCH_OFFSETS = np.arange(-PRE_FRAMES, POST_FRAMES, dtype=np.int64)


def _extract_refiner_song_arrays(
    entry: dict[str, Any],
    pbase_dir: Path,
    *,
    is_train: bool,
    rng: np.random.Generator | None,
    ram_cache: _RefinerFeatureCache | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized Stage-2 patch & context extractor (bit-for-bit equivalent to `extract_onset_patch_v11`).

    Returns float16 `(mel_arr, cqt_arr, ctx_arr, labels_arr)` to minimize RAM traffic.
    Deterministic song-level `(s_mean, s_std, ctx_clean)` are computed once per song and cached on `entry`.
    """
    sid = str(entry["id"])
    frames = entry["frames"]
    labels = entry["labels"]

    cached_fq = ram_cache.get(sid) if ram_cache is not None else None
    has_ctx = "_ctx_clean" in entry and "_s_mean" in entry and "_s_std" in entry

    if cached_fq is not None and has_ctx:
        f64_f16, q6_f16 = cached_fq
        ctx_clean = entry["_ctx_clean"]
    else:
        with np.load(entry["path"]) as z:
            f7_r = z["feat"]
            cqt3_r = z["tom_cqt"] if "tom_cqt" in z.files else None
            ds_r = z["ds_envs"] if (not has_ctx and "ds_envs" in z.files) else None

        f7 = np.nan_to_num(f7_r.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
        np.clip(f7, -25.0, 25.0, out=f7)
        t_len = int(f7.shape[1])
        if cqt3_r is not None:
            cqt3 = np.nan_to_num(cqt3_r.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
            np.clip(cqt3, -25.0, 25.0, out=cqt3)
        else:
            cqt3 = np.zeros((3, t_len, CQT_BINS), dtype=np.float32)

        if has_ctx:
            s_mean = entry["_s_mean"]
            s_std = entry["_s_std"]
            ctx_clean = entry["_ctx_clean"]
        else:
            ds_envs = (
                np.nan_to_num(ds_r.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
                if ds_r is not None
                else np.zeros((6, t_len), dtype=np.float32)
            )
            p_base = np.nan_to_num(np.load(pbase_dir / f"{sid}.npy").astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
            np.clip(p_base, 0.0, 1.0, out=p_base)
            s_mean, s_std, cents = compute_song_tom_stats(cqt3, ds_envs, frames, p_base)
            s_mean = np.nan_to_num(s_mean, nan=0.0, posinf=0.0, neginf=0.0)
            s_std = np.maximum(np.nan_to_num(s_std, nan=1.0, posinf=1.0, neginf=1.0), 0.35)
            cents = np.nan_to_num(cents, nan=0.0, posinf=1.0, neginf=0.0)
            ctx_raw = extract_candidate_context_v11(
                frames,
                ds_envs,
                p_base,
                cents,
                p_base_drop_prob=0.0,
                rng=None,
            )
            ctx_clean = np.clip(np.nan_to_num(ctx_raw, nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0).astype(np.float16)
            entry["_s_mean"] = s_mean
            entry["_s_std"] = s_std
            entry["_ctx_clean"] = ctx_clean

        f64_f16 = np.clip(0.5 * (f7[:, :, 0::2] + f7[:, :, 1::2]), -25.0, 25.0).astype(np.float16)
        q_rel = np.clip((cqt3 - s_mean[:, None, :]) / s_std[:, None, :], -4.0, 4.0)
        q6_f16 = np.clip(np.concatenate([cqt3, q_rel], axis=0), -25.0, 25.0).astype(np.float16)
        if ram_cache is not None:
            ram_cache.put(sid, f64_f16, q6_f16)

    if is_train and rng is not None and len(frames) > 16:
        keep_mask = np.zeros(len(frames), dtype=bool)
        keep_mask[entry["rare_idx"]] = True
        keep_mask[entry["neg_idx"]] = True
        common = np.flatnonzero(~keep_mask)
        if len(common) > 0:
            n_c = max(1, int(round(len(common) * 0.60)))
            keep_mask[rng.choice(common, size=n_c, replace=False)] = True
        sel = np.flatnonzero(keep_mask)
        if len(sel) == 0:
            sel = np.arange(len(frames))
    else:
        sel = np.arange(len(frames))

    n = len(sel)
    if n == 0:
        return (
            np.zeros((0, 7, WIN_FRAMES, MEL_POOLED_BINS), dtype=np.float16),
            np.zeros((0, CQT_IN_CH, WIN_FRAMES, CQT_BINS), dtype=np.float16),
            np.zeros((0, CTX_DIM), dtype=np.float16),
            np.zeros((0, NUM_CLASSES), dtype=np.float16),
        )

    f_sel = frames[sel].astype(np.int64, copy=True)
    if is_train and rng is not None:
        jit_mask = rng.random(n) < 0.45
        if np.any(jit_mask):
            f_sel[jit_mask] += rng.integers(-1, 2, size=int(jit_mask.sum()))

    t_mel = int(f64_f16.shape[1])
    t_cqt = int(q6_f16.shape[1])
    t_idx_m = np.clip(f_sel[:, None] + _PATCH_OFFSETS[None, :], 0, max(0, t_mel - 1))
    t_idx_q = t_idx_m if t_cqt == t_mel else np.clip(f_sel[:, None] + _PATCH_OFFSETS[None, :], 0, max(0, t_cqt - 1))

    mel_arr = np.ascontiguousarray(np.transpose(f64_f16[:, t_idx_m, :], (1, 0, 2, 3)))
    cqt_arr = np.ascontiguousarray(np.transpose(q6_f16[:, t_idx_q, :], (1, 0, 2, 3)))

    ctx_sel = ctx_clean[sel].copy()
    if is_train and rng is not None:
        drop_mask = rng.random(n) < 0.35
        if np.any(drop_mask):
            ctx_sel[drop_mask, 36:44] = 0.0

    return mel_arr, cqt_arr, ctx_sel, labels[sel].astype(np.float16, copy=False)


class _RefinerPatchDataset(Dataset):
    """In-RAM compact float16 patch dataset for fast RTX 4090 DataLoader batches."""

    def __init__(self, m: np.ndarray, q: np.ndarray, c: np.ndarray, y: np.ndarray):
        self.m = m
        self.q = q
        self.c = c
        self.y = y

    def __len__(self) -> int:
        return int(len(self.y))

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.from_numpy(self.m[idx].astype(np.float32)),
            torch.from_numpy(self.q[idx].astype(np.float32)),
            torch.from_numpy(self.c[idx].astype(np.float32)),
            torch.from_numpy(self.y[idx].astype(np.float32)),
        )


def export_refiner_v11_onnx(
    refiner_pt_path: Path,
    onnx_out_path: Path,
    meta_out_path: Path | None = None,
) -> float:
    """Export `DrumOnsetRefinerV11Inference` from `.pt` to ONNX opset 17 and verify ORT parity."""
    import onnxruntime as ort

    ck = torch.load(refiner_pt_path, map_location="cpu", weights_only=False)
    sd = strip_compiled_state_dict(ck.get("ema_state_dict") or ck["model_state_dict"])
    m_cpu = DrumOnsetRefinerV11(dropout=0.0).eval()
    m_cpu.load_state_dict(sd, strict=True)
    wrapper = DrumOnsetRefinerV11Inference(
        m_cpu,
        torch.as_tensor(ck["mel_mean"], dtype=torch.float32),
        torch.as_tensor(ck["mel_std"], dtype=torch.float32),
        torch.as_tensor(ck["cqt_mean"], dtype=torch.float32),
        torch.as_tensor(ck["cqt_std"], dtype=torch.float32),
    ).eval()

    onnx_out_path = Path(onnx_out_path)
    onnx_out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_onnx = onnx_out_path.with_name(onnx_out_path.stem + ".tmp.onnx")

    dm = torch.randn(4, 7, WIN_FRAMES, MEL_POOLED_BINS)
    dq = torch.randn(4, CQT_IN_CH, WIN_FRAMES, CQT_BINS)
    dc = torch.randn(4, CTX_DIM)
    torch.onnx.export(
        wrapper,
        (dm, dq, dc),
        str(tmp_onnx),
        input_names=["mel_p", "cqt_p", "ctx"],
        output_names=["probs"],
        dynamic_axes={"mel_p": {0: "B"}, "cqt_p": {0: "B"}, "ctx": {0: "B"}, "probs": {0: "B"}},
        opset_version=17,
        dynamo=False,
    )
    tmp_onnx.replace(onnx_out_path)

    sess = ort.InferenceSession(str(onnx_out_path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = wrapper(dm, dq, dc).numpy()
    got = sess.run(["probs"], {"mel_p": dm.numpy(), "cqt_p": dq.numpy(), "ctx": dc.numpy()})[0]
    diff = float(np.max(np.abs(ref - got)))
    if diff >= 1e-4:
        raise RuntimeError(f"DrumOnsetRefinerV11 ONNX parity check failed: max_diff={diff:.2e}")

    if meta_out_path is not None:
        meta = {
            "version": "v12_refiner_v11",
            "best_score": float(ck.get("best_score", 0.0)),
            "val_macro": float(ck.get("val_macro", 0.0)),
            "val_micro": float(ck.get("val_micro", 0.0)),
            "val_tom_f1": float(ck.get("val_tom_f1", 0.0)),
            "val_thresholds": ck.get("val_thresholds"),
            "per_class": ck.get("per_class", {}),
            "epoch": int(ck.get("epoch", 0)),
            "onnx_max_diff": diff,
            "ort_providers_checked": get_ort_providers(),
        }
        atomic_write_json(meta, meta_out_path)
    return diff


def train_stage2_refiner(
    train_recs: list[dict[str, Any]],
    val_recs: list[dict[str, Any]],
    *,
    conformer_ckpt: Path,
    out_dir: Path,
    work_dir: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    scheduler_name: str,
    ema_decay: float,
    seg_frames: int,
    precision: str,
    use_compile: bool,
    num_workers: int,
    device: str,
    resume: bool,
    max_steps: int | None,
    max_refiner_songs: int | None,
    seed: int,
) -> dict[str, Any]:
    """Train DrumOnsetRefinerV11 on calibrated Conformer p_base and export verified ONNX."""
    pbase_dir = work_dir / "pbase_v12"
    best_pt = out_dir / "drum_onset_refiner_v11_best.pt"
    last_pt = work_dir / "drum_onset_refiner_v11_last.pt"
    onnx_out = out_dir / "drum_onset_refiner_v11.onnx"
    meta_out = out_dir / "drum_onset_refiner_v11_meta.json"

    # Prefer DrumSep songs (real 7-ch + 3-ch TomCQT) when available
    ds_train = [r for r in train_recs if r.get("has_drumsep", True)] or list(train_recs)
    ds_val = [r for r in val_recs if r.get("has_drumsep", True)] or (list(val_recs) if val_recs else ds_train[:2])
    if max_refiner_songs is not None and max_refiner_songs > 0:
        ds_train = ds_train[:max_refiner_songs]
        ds_val = ds_val[: max(1, min(len(ds_val), max_refiner_songs))]

    # 1. Precompute calibrated Stage-1 p_base (auto-resumed per song, prefetched in parallel!)
    t_pbase = time.perf_counter()
    pbase_dir.mkdir(parents=True, exist_ok=True)
    ref_threads = max(1, min(int(num_workers), 10)) if int(num_workers) > 0 else 1
    all_needed = ds_train + ds_val
    missing_pbase = [r for r in all_needed if not (pbase_dir / f"{r['id']}.npy").is_file()]
    if missing_pbase:
        print(
            f"[Stage 2 Refiner] Precomputing p_base for {len(missing_pbase)}/{len(all_needed)} missing songs...",
            flush=True,
        )
        conf_model = load_drums_conformer_v11(conformer_ckpt, device=device)

        def _load_npz_for_pbase(rec: dict[str, Any]) -> tuple[dict[str, Any], np.ndarray, np.ndarray | None]:
            with np.load(rec["path"]) as z:
                f7 = z["feat"].astype(np.float32)
                cqt = z["tom_cqt"].astype(np.float32) if "tom_cqt" in z.files else None
            return rec, f7, cqt

        def _run_and_save(rec: dict[str, Any], f7: np.ndarray, cqt: np.ndarray | None) -> None:
            out_p = pbase_dir / f"{rec['id']}.npy"
            probs = infer_drums_conformer_v11_probs(
                f7,
                cqt,
                model=conf_model,
                device=device,
                seg_frames=seg_frames,
                overlap=0.5,
                apply_temperature=True,
            )
            tmp = out_p.with_suffix(".tmp.npy")
            np.save(tmp, probs.astype(np.float16))
            tmp.replace(out_p)

        if ref_threads > 1 and len(missing_pbase) > 4:
            pb_workers = min(ref_threads, 4)
            with ThreadPoolExecutor(max_workers=pb_workers) as pb_ex:
                in_flight = []
                it = iter(missing_pbase)
                for _ in range(pb_workers * 2):
                    r_next = next(it, None)
                    if r_next is not None:
                        in_flight.append(pb_ex.submit(_load_npz_for_pbase, r_next))
                pi = 0
                while in_flight:
                    rec_c, f7_c, cqt_c = in_flight.pop(0).result()
                    r_next = next(it, None)
                    if r_next is not None:
                        in_flight.append(pb_ex.submit(_load_npz_for_pbase, r_next))
                    _run_and_save(rec_c, f7_c, cqt_c)
                    pi += 1
                    if pi % 200 == 0 or pi == len(missing_pbase):
                        print(
                            f"  [p_base] {pi}/{len(missing_pbase)} ({format_duration(time.perf_counter() - t_pbase)})",
                            flush=True,
                        )
        else:
            for pi, r in enumerate(missing_pbase, 1):
                rec_c, f7_c, cqt_c = _load_npz_for_pbase(r)
                _run_and_save(rec_c, f7_c, cqt_c)
                if pi % 200 == 0 or pi == len(missing_pbase):
                    print(
                        f"  [p_base] {pi}/{len(missing_pbase)} ({format_duration(time.perf_counter() - t_pbase)})",
                        flush=True,
                    )
        conf_model.to("cpu")
        del conf_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _index_one(r: dict[str, Any]) -> dict[str, Any]:
        pb = np.load(pbase_dir / f"{r['id']}.npy").astype(np.float32)
        return _index_refiner_candidates(r, pb)

    if ref_threads > 1 and len(all_needed) > 16:
        with ThreadPoolExecutor(max_workers=ref_threads) as ex:
            tr_all = list(ex.map(_index_one, ds_train))
            va_all = list(ex.map(_index_one, ds_val))
    else:
        tr_all = [_index_one(r) for r in ds_train]
        va_all = [_index_one(r) for r in ds_val]

    train_indexed = [x for x in tr_all if len(x["frames"]) >= 2]
    val_indexed = [x for x in va_all if len(x["frames"]) >= 2]

    if not train_indexed:
        raise RuntimeError("No valid refiner training candidates indexed from Stage-1 Conformer!")
    if not val_indexed:
        val_indexed = train_indexed[:1]

    ref_ram_budget = 0 if (device != "cuda" or num_workers == 0) else _detect_safe_ram_cache_bytes(reserve_gb=26.0, max_gb=34.0)
    ref_ram_cache = _RefinerFeatureCache(budget_bytes=ref_ram_budget)

    # 2. Compute channel normalization stats on subset of train songs (parallel!)
    norm_entries = train_indexed[: min(80, len(train_indexed))]
    val_max_songs = 40 if ref_ram_budget > 0 else 24
    val_entries = val_indexed[: min(val_max_songs, len(val_indexed))]

    def _extract_eval(e: dict[str, Any]):
        return _extract_refiner_song_arrays(e, pbase_dir, is_train=False, rng=None, ram_cache=ref_ram_cache)

    if ref_threads > 1 and len(norm_entries) > 4:
        with ThreadPoolExecutor(max_workers=min(ref_threads, 8)) as ex:
            norm_res = list(ex.map(_extract_eval, norm_entries))
            val_res = list(ex.map(_extract_eval, val_entries))
    else:
        norm_res = [_extract_eval(e) for e in norm_entries]
        val_res = [_extract_eval(e) for e in val_entries]

    ms = np.zeros(7, dtype=np.float64)
    msq = np.zeros(7, dtype=np.float64)
    qs = np.zeros(CQT_IN_CH, dtype=np.float64)
    qsq = np.zeros(CQT_IN_CH, dtype=np.float64)
    mn = qn = 0
    for m, q, _, _ in norm_res:
        if len(m) == 0:
            continue
        mf = m.astype(np.float64)
        qf = q.astype(np.float64)
        ms += mf.sum(axis=(0, 2, 3))
        msq += (mf * mf).sum(axis=(0, 2, 3))
        mn += m.shape[0] * m.shape[2] * m.shape[3]
        qs += qf.sum(axis=(0, 2, 3))
        qsq += (qf * qf).sum(axis=(0, 2, 3))
        qn += q.shape[0] * q.shape[2] * q.shape[3]
    mm = (ms / max(1, mn)).astype(np.float32)
    mstd = np.sqrt(np.maximum(1e-5, msq / max(1, mn) - mm.astype(np.float64) ** 2)).astype(np.float32)
    qm = (qs / max(1, qn)).astype(np.float32)
    qstd = np.sqrt(np.maximum(1e-5, qsq / max(1, qn) - qm.astype(np.float64) ** 2)).astype(np.float32)
    del norm_res

    # 3. Build compact float16 validation arrays
    vm_l, vq_l, vc_l, vy_l = [], [], [], []
    for m, q, c, y in val_res:
        if len(y) == 0:
            continue
        vm_l.append(m)
        vq_l.append(q)
        vc_l.append(c)
        vy_l.append(y)
    del val_res
    val_m = np.concatenate(vm_l, axis=0)
    val_q = np.concatenate(vq_l, axis=0)
    val_c = np.concatenate(vc_l, axis=0)
    val_y = np.concatenate(vy_l, axis=0)
    del vm_l, vq_l, vc_l, vy_l

    amp_dtype, use_amp, use_scaler = resolve_amp_config(device, precision)
    base_model = DrumOnsetRefinerV11(dropout=0.25).to(device)
    ema = ModelEMA(base_model, decay=ema_decay, warmup_steps=50).to(device)
    asl_loss = AsymmetricDrumLoss().to(device)
    focal_loss = FocalDrumLoss().to(device)

    est_cands = sum(len(e["frames"]) for e in train_indexed)
    est_steps_per_ep = max(1, int(round(est_cands * 0.78)) // max(1, batch_size))
    total_steps = max(1, epochs * est_steps_per_ep)
    if max_steps is not None and max_steps > 0:
        total_steps = min(total_steps, int(max_steps))

    opt = torch.optim.AdamW(base_model.parameters(), lr=lr, weight_decay=2e-4)
    sched = _build_scheduler(opt, scheduler_name, lr=lr, total_steps=total_steps, pct_start=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_epoch = 0
    global_step = 0
    best_sc = -1.0

    if resume and last_pt.is_file():
        ck = torch.load(last_pt, map_location="cpu", weights_only=False)
        base_model.load_state_dict(strip_compiled_state_dict(ck["model_state_dict"]), strict=True)
        ema.load_state_dict(ck["ema_state_dict"])
        opt.load_state_dict(ck["optimizer_state_dict"])
        if "scheduler_state_dict" in ck:
            try:
                sched.load_state_dict(ck["scheduler_state_dict"])
            except Exception as exc:
                log.warning("Could not restore Refiner scheduler state (%s); continuing", exc)
        if use_scaler and ck.get("scaler_state_dict") is not None:
            scaler.load_state_dict(ck["scaler_state_dict"])
        start_epoch = int(ck.get("epoch", 0))
        global_step = int(ck.get("global_step", 0))
        best_sc = float(ck.get("best_score", -1.0))
        print(f"[Stage 2 Refiner] Auto-resumed from {last_pt.name} (epoch={start_epoch}/{epochs}, step={global_step})", flush=True)

    model, compiled_ok = maybe_compile_model(base_model, enabled=use_compile, device=device)

    mm_t = torch.from_numpy(mm).view(1, 7, 1, 1).to(device)
    ms_t = torch.from_numpy(mstd).view(1, 7, 1, 1).to(device)
    qm_t = torch.from_numpy(qm).view(1, CQT_IN_CH, 1, 1).to(device)
    qs_t = torch.from_numpy(qstd).view(1, CQT_IN_CH, 1, 1).to(device)
    rng = np.random.default_rng(seed + 77)

    print(
        f"[Stage 2 Refiner] train_songs={len(train_indexed)} val_cands={len(val_y):,} | "
        f"amp={amp_dtype if use_amp else 'fp32'} compile={compiled_ok} threads={ref_threads} "
        f"ram_cache={ref_ram_budget/(1024**3):.1f}GB (vectorized, zero-fork) | setup={time.perf_counter()-t_pbase:.1f}s",
        flush=True,
    )

    shard_songs = (24 if ref_ram_budget > 0 else 8) if device == "cuda" else 4
    non_block = device == "cuda"
    val_th_grid = np.linspace(0.34, 0.70, 13)

    def _extract_ref_shard(
        shard_entries: list[dict[str, Any]],
        base_seed: int,
        pool: ThreadPoolExecutor | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        def _one(pair: tuple[int, dict[str, Any]]):
            j, e = pair
            return _extract_refiner_song_arrays(
                e, pbase_dir, is_train=True, rng=np.random.default_rng(base_seed + j * 97), ram_cache=ref_ram_cache
            )

        if pool is None or len(shard_entries) <= 1:
            results = [_one((j, e)) for j, e in enumerate(shard_entries)]
        else:
            results = list(pool.map(_one, enumerate(shard_entries)))

        ms_l, qs_l, cs_l, ys_l = [], [], [], []
        for m, q, c, y in results:
            if len(y) == 0:
                continue
            ms_l.append(m)
            qs_l.append(q)
            cs_l.append(c)
            ys_l.append(y)
        if not ys_l:
            return None
        return (
            np.concatenate(ms_l, axis=0),
            np.concatenate(qs_l, axis=0),
            np.concatenate(cs_l, axis=0),
            np.concatenate(ys_l, axis=0),
        )

    extract_pool = ThreadPoolExecutor(max_workers=ref_threads) if ref_threads > 1 else None
    prefetch_pool = ThreadPoolExecutor(max_workers=1) if ref_threads > 1 else None
    try:
        for ep in range(start_epoch, epochs):
            if max_steps is not None and global_step >= max_steps:
                break
            t_ep = time.perf_counter()
            model.train()
            order = list(train_indexed)
            rng.shuffle(order)
            loss_sum = 0.0
            n_b = 0

            shards = [order[s0 : s0 + shard_songs] for s0 in range(0, len(order), shard_songs)]
            n_shards = len(shards)

            def _submit_shard(si: int):
                return _extract_ref_shard(
                    shards[si], seed * 1009 + ep * 100003 + si * 31, extract_pool
                )

            next_fut = prefetch_pool.submit(_submit_shard, 0) if (prefetch_pool is not None and n_shards > 0) else None

            for si in range(n_shards):
                if max_steps is not None and global_step >= max_steps:
                    break
                if next_fut is not None:
                    shard_data = next_fut.result()
                    next_fut = prefetch_pool.submit(_submit_shard, si + 1) if (si + 1 < n_shards) else None
                else:
                    shard_data = _submit_shard(si)

                if shard_data is None:
                    continue
                m_sh, q_sh, c_sh, y_sh = shard_data
                n_sh = int(len(y_sh))
                perm = rng.permutation(n_sh)
                eff_bs = min(batch_size, max(2, n_sh))

                for b0 in range(0, n_sh, eff_bs):
                    idx = perm[b0 : b0 + eff_bs]
                    if len(idx) < 2 and n_sh >= 2:
                        continue
                    mt = (torch.from_numpy(m_sh[idx]).to(device, dtype=torch.float32, non_blocking=non_block) - mm_t) / (ms_t + 1e-5)
                    qt = (torch.from_numpy(q_sh[idx]).to(device, dtype=torch.float32, non_blocking=non_block) - qm_t) / (qs_t + 1e-5)
                    ct = torch.from_numpy(c_sh[idx]).to(device, dtype=torch.float32, non_blocking=non_block)
                    yt = torch.from_numpy(y_sh[idx]).to(device, dtype=torch.float32, non_blocking=non_block)

                    # Hard guard: never feed non-finite tensors into BatchNorm (prevents permanent running_mean/var NaN!)
                    if not (torch.isfinite(mt).all() and torch.isfinite(qt).all() and torch.isfinite(ct).all()):
                        mt = torch.nan_to_num(mt, nan=0.0, posinf=0.0, neginf=0.0).clamp_(-15.0, 15.0)
                        qt = torch.nan_to_num(qt, nan=0.0, posinf=0.0, neginf=0.0).clamp_(-15.0, 15.0)
                        ct = torch.nan_to_num(ct, nan=0.0, posinf=0.0, neginf=0.0).clamp_(-10.0, 10.0)
                    else:
                        mt.clamp_(-15.0, 15.0)
                        qt.clamp_(-15.0, 15.0)
                        ct.clamp_(-10.0, 10.0)

                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        lg = model(mt, qt, ct)
                        loss = 0.60 * asl_loss(lg, yt) + 0.40 * focal_loss(lg, yt)

                    if not torch.isfinite(loss):
                        opt.zero_grad(set_to_none=True)
                        continue

                    if use_scaler:
                        prev_scale = scaler.get_scale()
                        scaler.scale(loss).backward()
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
                        scaler.step(opt)
                        scaler.update()
                        step_ok = scaler.get_scale() >= prev_scale
                    else:
                        loss.backward()
                        grad_norm = torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
                        step_ok = bool(torch.isfinite(grad_norm))
                        if step_ok:
                            opt.step()
                        else:
                            opt.zero_grad(set_to_none=True)

                    if global_step < total_steps:
                        safe_scheduler_step(sched)
                    if step_ok:
                        ema.update(base_model)
                    global_step += 1
                    loss_sum += float(loss.item())
                    n_b += 1
                    if max_steps is not None and global_step >= max_steps:
                        break

                del shard_data, m_sh, q_sh, c_sh, y_sh
                if ref_ram_budget == 0 and (si + 1) % 25 == 0:
                    gc.collect()

                if (si + 1) % 25 == 0 and n_shards >= 25:
                    n_rc, gb_rc = ref_ram_cache.stats()
                    print(
                        f"  [Refiner Ep {ep+1:02d}/{epochs}] shard={si+1}/{n_shards} "
                        f"loss={loss_sum/max(1, n_b):.4f} lr={opt.param_groups[0]['lr']:.2e} "
                        f"ram={n_rc}s/{gb_rc:.1f}GB elapsed={time.perf_counter()-t_ep:.0f}s",
                        flush=True,
                    )

            # Evaluate EMA on validation candidates with fast per-class threshold sweep
            ema.module.eval()
            preds = np.empty((len(val_y), NUM_CLASSES), dtype=np.float32)
            with torch.no_grad():
                for b0 in range(0, len(val_y), 1024):
                    b1 = min(len(val_y), b0 + 1024)
                    mt = (torch.from_numpy(val_m[b0:b1]).to(device, dtype=torch.float32, non_blocking=non_block) - mm_t) / (ms_t + 1e-5)
                    qt = (torch.from_numpy(val_q[b0:b1]).to(device, dtype=torch.float32, non_blocking=non_block) - qm_t) / (qs_t + 1e-5)
                    ct = torch.from_numpy(val_c[b0:b1]).to(device, dtype=torch.float32, non_blocking=non_block)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        preds[b0:b1] = torch.sigmoid(ema.module(mt, qt, ct)).float().cpu().numpy()

            yt_np = val_y.astype(np.float32)
            f1s: dict[str, float] = {}
            tuned_ref_ths: list[float] = []
            tp_all = fp_all = fn_all = 0
            for ci, cn in enumerate(DRUM_CLASSES):
                yb = yt_np[:, ci] >= 0.5
                best_c_f1 = -1.0
                best_c_th = 0.50
                best_c_counts = (0, 0, 0)
                col = preds[:, ci]
                for th in val_th_grid:
                    pb = col >= float(th)
                    tp = int((pb & yb).sum())
                    fp = int((pb & ~yb).sum())
                    fn = int((~pb & yb).sum())
                    f1_c = 2.0 * tp / max(1, 2 * tp + fp + fn)
                    if f1_c > best_c_f1:
                        best_c_f1 = f1_c
                        best_c_th = float(th)
                        best_c_counts = (tp, fp, fn)
                tp_all += best_c_counts[0]
                fp_all += best_c_counts[1]
                fn_all += best_c_counts[2]
                f1s[cn] = round(best_c_f1, 4)
                tuned_ref_ths.append(round(best_c_th, 3))
            mac = float(np.mean(list(f1s.values())))
            mic = float(2.0 * tp_all / max(1, 2 * tp_all + fp_all + fn_all))
            tom_f1 = float((f1s["tom1"] + f1s["tom2"] + f1s["floor_tom"]) / 3.0)
            sc = 0.45 * mac + 0.30 * mic + 0.25 * tom_f1
            ep_s = round(time.perf_counter() - t_ep, 2)

            clean_model_sd = strip_compiled_state_dict(unwrap_model(model).state_dict())
            clean_ema_sd = strip_compiled_state_dict(ema.module.state_dict())

            is_best = bool(np.isfinite(sc) and sc > 0.0 and (sc >= best_sc or not best_pt.is_file()))
            if is_best:
                best_sc = max(best_sc, sc)
                atomic_torch_save(
                    {
                        "version": "v12_refiner_v11",
                        "model_state_dict": clean_model_sd,
                        "ema_state_dict": clean_ema_sd,
                        "use_ema": True,
                        "mel_mean": mm,
                        "mel_std": mstd,
                        "cqt_mean": qm,
                        "cqt_std": qstd,
                        "best_score": best_sc,
                        "val_macro": mac,
                        "val_micro": mic,
                        "val_tom_f1": tom_f1,
                        "val_thresholds": tuned_ref_ths,
                        "per_class": f1s,
                        "epoch": ep + 1,
                        "global_step": global_step,
                    },
                    best_pt,
                )

            atomic_torch_save(
                {
                    "model_state_dict": clean_model_sd,
                    "ema_state_dict": ema.state_dict(),
                    "optimizer_state_dict": opt.state_dict(),
                    "scheduler_state_dict": sched.state_dict(),
                    "scaler_state_dict": scaler.state_dict() if use_scaler else None,
                    "mel_mean": mm,
                    "mel_std": mstd,
                    "cqt_mean": qm,
                    "cqt_std": qstd,
                    "val_thresholds": tuned_ref_ths,
                    "epoch": ep + 1,
                    "global_step": global_step,
                    "best_score": best_sc,
                },
                last_pt,
            )
            n_rc, gb_rc = ref_ram_cache.stats()
            print(
                f"[Refiner Ep {ep+1:02d}/{epochs}] loss={loss_sum/max(1, n_b):.4f} | "
                f"sc={sc:.4f} (Mac={mac*100:.2f}%, Mic={mic*100:.2f}%, TomF1={tom_f1*100:.2f}%) "
                f"[{ep_s}s | ram={n_rc}s/{gb_rc:.1f}GB | ths={tuned_ref_ths}]"
                + (" [BEST]" if is_best else ""),
                flush=True,
            )
    finally:
        if prefetch_pool is not None:
            prefetch_pool.shutdown(wait=False)
        if extract_pool is not None:
            extract_pool.shutdown(wait=False)

    ref_ram_cache.clear()
    diff = export_refiner_v11_onnx(best_pt, onnx_out, meta_out)
    print(f"[Stage 2 Refiner ONNX] Exported {onnx_out} | max_diff={diff:.2e}", flush=True)

    del model, base_model, ema
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "best_pt": str(best_pt),
        "last_pt": str(last_pt),
        "onnx_path": str(onnx_out),
        "meta_path": str(meta_out),
        "onnx_max_diff": diff,
        "best_score": best_sc,
        "global_step": global_step,
        "compiled": compiled_ok,
    }


# ---------------------------------------------------------------------------
# 5. CLI Entry Point
# ---------------------------------------------------------------------------

def run_drums_v12_training(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    device = "cpu" if args.dry_run else ("cuda" if torch.cuda.is_available() else "cpu")
    hw = configure_cuda_speed(device)
    workers = 0 if args.dry_run else auto_num_workers(args.workers, device=device)

    out_dir = Path(args.out_dir)
    work_dir = Path(args.work_dir or (out_dir / "_work_drums_v12"))
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    train_recs, val_recs = collect_drums_split_records(args.cache_dir, args.catalog, args.splits)
    if not train_recs:
        raise RuntimeError(f"No cached train drums .npz files found in {args.cache_dir / 'drums'}")

    model_cfg = (
        {"d_model": 64, "n_layers": 1, "n_heads": 4, "ffn_dim": 128}
        if args.dry_run
        else {"d_model": 512, "n_layers": 8, "n_heads": 8, "ffn_dim": 1536}
    )
    seg_frames = 128 if args.dry_run else int(args.seg_frames)
    c_epochs = 1 if args.dry_run else int(args.conformer_epochs)
    r_epochs = 1 if args.dry_run else int(args.refiner_epochs)
    c_bs = min(2, len(train_recs)) if args.dry_run else int(args.batch_size)
    r_bs = 8 if args.dry_run else int(args.refiner_batch_size)
    samples_ep = max(c_bs, 2) if args.dry_run else int(args.samples_per_epoch or len(train_recs) * 6)
    max_steps = 1 if args.dry_run else args.max_steps
    use_compile = False if args.dry_run else (not args.no_compile)

    stages = set(args.stages)
    if "all" in stages:
        stages = {"conformer", "calibrate", "refiner"}

    summary: dict[str, Any] = {
        "device": hw,
        "dry_run": bool(args.dry_run),
        "train_songs": len(train_recs),
        "val_songs": len(val_recs),
        "stages": {},
    }

    conf_ckpt = out_dir / "drums_conformer_v12_best.pt"

    if "conformer" in stages:
        summary["stages"]["conformer"] = train_stage1_conformer(
            train_recs,
            val_recs,
            out_dir=out_dir,
            work_dir=work_dir,
            model_cfg=model_cfg,
            epochs=c_epochs,
            samples_per_epoch=samples_ep,
            batch_size=c_bs,
            grad_accum=1 if args.dry_run else int(args.grad_accum),
            lr=float(args.lr),
            weight_decay=float(args.weight_decay),
            scheduler_name=args.scheduler,
            loss_mode=args.loss_mode,
            ema_decay=float(args.ema_decay),
            seg_frames=seg_frames,
            precision=args.precision,
            use_compile=use_compile,
            num_workers=workers,
            device=device,
            resume=not args.no_resume,
            max_steps=max_steps,
            max_val_songs=2 if args.dry_run else int(args.max_val_songs),
            seed=int(args.seed),
        )

    if "calibrate" in stages:
        if not conf_ckpt.is_file():
            raise FileNotFoundError(f"Cannot calibrate: missing {conf_ckpt}")
        summary["stages"]["calibrate"] = calibrate_stage1_temperature_scaling(
            val_recs if val_recs else train_recs[:2],
            conformer_ckpt=conf_ckpt,
            out_dir=out_dir,
            device=device,
            seg_frames=seg_frames,
            max_cal_songs=2 if args.dry_run else int(args.max_cal_songs),
        )

    if "refiner" in stages:
        if not conf_ckpt.is_file():
            raise FileNotFoundError(f"Cannot train refiner: missing {conf_ckpt}")
        summary["stages"]["refiner"] = train_stage2_refiner(
            train_recs,
            val_recs,
            conformer_ckpt=conf_ckpt,
            out_dir=out_dir,
            work_dir=work_dir,
            epochs=r_epochs,
            batch_size=r_bs,
            lr=float(args.refiner_lr),
            scheduler_name=args.scheduler,
            ema_decay=float(args.ema_decay),
            seg_frames=seg_frames,
            precision=args.precision,
            use_compile=use_compile,
            num_workers=workers,
            device=device,
            resume=not args.no_resume,
            max_steps=max_steps,
            max_refiner_songs=2 if args.dry_run else None,
            seed=int(args.seed),
        )

    summary["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    atomic_write_json(summary, out_dir / "drums_v12_train_summary.json")
    print(f"\n[Drums V12 Training Done] elapsed={format_duration(summary['elapsed_sec'])}", flush=True)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Train Pro Drums V12 (DrumsConformerV11 -> Temperature Scaling -> DrumOnsetRefinerV11)."
    )
    ap.add_argument("--cache-dir", type=Path, required=True, help="Output dir from cloud_prepare_cache.py")
    ap.add_argument("--catalog", type=Path, default=DATA_DIR / "v12" / "v12_catalog.json")
    ap.add_argument("--splits", type=Path, default=DATA_DIR / "v12" / "v12_splits.json")
    ap.add_argument("--out-dir", type=Path, default=CHECKPOINTS_DIR, help="Directory for release checkpoints")
    ap.add_argument("--work-dir", type=Path, default=None, help="Directory for auto-resume checkpoints & p_base")
    ap.add_argument(
        "--stages",
        nargs="+",
        choices=("all", "conformer", "calibrate", "refiner"),
        default=["all"],
    )
    ap.add_argument("--conformer-epochs", type=int, default=24)
    ap.add_argument("--refiner-epochs", type=int, default=18)
    ap.add_argument("--samples-per-epoch", type=int, default=None, help="Weighted crops per epoch (default: 6x train songs)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--refiner-batch-size", type=int, default=512)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--refiner-lr", type=float, default=8e-4)
    ap.add_argument("--weight-decay", type=float, default=2e-4)
    ap.add_argument("--scheduler", choices=("onecycle", "cosine"), default="onecycle")
    ap.add_argument("--loss-mode", choices=("asl", "focal", "asl+focal"), default="asl+focal")
    ap.add_argument("--ema-decay", type=float, default=0.996)
    ap.add_argument("--seg-frames", type=int, default=1024)
    ap.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    ap.add_argument("--no-compile", action="store_true", help="Disable torch.compile")
    ap.add_argument("--workers", type=int, default=-1, help="DataLoader num_workers (-1 = auto)")
    ap.add_argument("--no-resume", action="store_true", help="Start fresh instead of auto-resuming last checkpoint")
    ap.add_argument("--max-steps", type=int, default=None, help="Optional hard cap on optimizer steps per stage")
    ap.add_argument("--max-val-songs", type=int, default=60)
    ap.add_argument("--max-cal-songs", type=int, default=150)
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--dry-run", action="store_true", help="Tiny CPU 1-step smoke test across all stages")
    return ap


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = build_arg_parser().parse_args()
    run_drums_v12_training(args)


if __name__ == "__main__":
    main()
