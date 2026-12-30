"""Phase 5 (V12, Cloud RTX 4090 / 5090): Hybrid Feature & YourMT3+ Cache Preparation.

Hybrid strategy for the full V12 catalog (4,037 RB + RBN songs):
  1. Stratified separated tier (~1,200-1,500 songs, ALWAYS including all 60 Blind Test
     songs + Val split + stratified Train songs across RB/RBN, tom-rich & fast/dense):
       - Runs BS-Roformer-SW (overlap=2) + Mel-Band RoFormer Guitar (overlap=2)
         + MDX23C-DrumSep (overlap=2) on `full_mix.ogg`.
       - Saves float16 features:
           * `drums/<id>.npz`:  7-ch DrumSep Log-Mel, 3-ch TomCQT, 6-ch ds_envs, bleed_mel, GT events
           * `guitar/<id>.npz`: Mel-Guitar (64-ch log-mel, onset, rms)
           * `guitar_sep/<id>.ogg`: separated guitar stem audio
           * `residuals/<id>_non_guitar.ogg`: residual audio for optional light bleed
  2. Clean-stem tier (remaining catalog songs):
       - Extracts features directly from original `drums.ogg` and `guitar.ogg`
         (optionally running fast MDX23C-DrumSep directly on `drums.ogg` without BS-Roformer).
       - Saves residual bleed stems (`residuals/<id>_non_guitar.ogg`, `residuals/<id>_non_drums.ogg`,
         plus `bleed_mel` inside `drums/<id>.npz`) required for on-the-fly synthetic bleed.
  3. Mandatory for Guitar V12 (ALL valid guitar songs in both tiers):
       - Precomputes and saves YourMT3+ polyphonic MIDI rolls in `ymt3_cache/<id>.json`.
  4. Strict per-song auto-resume + atomic writes so spot-instance interruptions resume cleanly.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import json
import logging
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import numpy as np

# Ensure ml/ is importable when invoked as `python ml/cloud/cloud_prepare_cache.py`
_ML_DIR = Path(__file__).resolve().parent.parent
if str(_ML_DIR) not in sys.path:
    sys.path.insert(0, str(_ML_DIR))

from cloud.cloud_utils import (
    atomic_save_npz,
    atomic_write_json,
    configure_cuda_speed,
    format_duration,
    load_audio_stereo,
    resolve_song_files,
    write_audio_ogg,
)
from config import DATA_DIR, FPS, NUM_CLASSES, SAMPLE_RATE
from drums_v4_model import compute_drums_v4_features
from features import compute_log_mel
from guitar_transformer_v12 import compute_stem_features
from midi_parser import parse_chart_drums, parse_rock_band_drums
from pipeline.audio_io import normalize_loudness_stereo
from pro_separator import compute_drumsep_envelopes
from v8_utils import compute_tom_cqt_3ch

log = logging.getLogger("cloud_prepare_cache")

DS_TAGS = ("kick", "snare", "toms", "hh", "ride", "crash")
BLIND_SPLITS = ("blind_standard", "blind_toms_rich", "blind_fast_dense")


# ---------------------------------------------------------------------------
# 1. Deterministic Stratified Hybrid Plan (~1,200-1,500 separated + rest clean)
# ---------------------------------------------------------------------------

def _is_tom_rich(entry: dict[str, Any]) -> bool:
    dc = entry.get("drum_counts") or {}
    ft = int(dc.get("floor_tom", 0))
    toms = int(dc.get("tom1", 0)) + int(dc.get("tom2", 0)) + ft
    return ft >= 15 or toms >= 60


def _is_fast_dense(entry: dict[str, Any]) -> bool:
    return (
        float(entry.get("bpm_median") or 0.0) > 165.0
        or float(entry.get("drum_nps") or 0.0) >= 5.5
        or float(entry.get("guitar_nps") or 0.0) >= 4.2
    )


def _round_robin_by_artist(entries: list[dict[str, Any]], quota: int, rng: np.random.Generator) -> list[dict[str, Any]]:
    """Select up to `quota` songs maximizing artist diversity via shuffled artist round-robin."""
    if quota <= 0 or not entries:
        return []
    by_artist: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in entries:
        akey = str(e.get("artist_key") or e.get("artist") or e["id"]).lower()
        by_artist[akey].append(e)

    artists = sorted(by_artist.keys())
    rng.shuffle(artists)
    for a in artists:
        rng.shuffle(by_artist[a])

    picked: list[dict[str, Any]] = []
    while len(picked) < quota:
        progressed = False
        for a in artists:
            bucket = by_artist[a]
            if bucket:
                picked.append(bucket.pop())
                progressed = True
                if len(picked) >= quota:
                    break
        if not progressed:
            break
    return picked


def build_hybrid_separation_plan(
    catalog: dict[str, Any],
    splits_doc: dict[str, Any],
    *,
    target_sep_songs: int = 1350,
    seed: int = 20261214,
) -> dict[str, Any]:
    """Build deterministic stratified plan partitioning songs into `separated` vs `clean_stem` tiers."""
    rng = np.random.default_rng(int(seed))
    splits = splits_doc.get("splits") or {}
    id_to_split: dict[str, str] = {}
    for sp_name, sids in splits.items():
        for sid in sids:
            id_to_split[sid] = sp_name

    songs = [dict(s, split=id_to_split.get(s["id"], s.get("split", "train"))) for s in catalog.get("songs", [])]
    by_id = {s["id"]: s for s in songs}

    separated_ids: list[str] = []
    sep_set: set[str] = set()

    def _add_sep(sid: str) -> None:
        if sid in by_id and sid not in sep_set:
            sep_set.add(sid)
            separated_ids.append(sid)

    # Priority 1: ALL frozen Blind Test slices (60 songs) -> ALWAYS separated from full_mix
    for sl in BLIND_SPLITS:
        for sid in splits.get(sl, []):
            _add_sep(sid)

    # Priority 2: Validation split -> separated so Val & Temperature Scaling match production domain
    val_ids = list(splits.get("val", []))
    val_budget = max(0, int(target_sep_songs) - len(separated_ids))
    if val_ids and val_budget > 0:
        if len(val_ids) <= val_budget:
            for sid in val_ids:
                _add_sep(sid)
        else:
            val_entries = [by_id[sid] for sid in val_ids if sid in by_id]
            for e in _round_robin_by_artist(val_entries, val_budget, rng):
                _add_sep(e["id"])

    # Priority 3: Stratified Train songs (RB 65% / RBN 35%, emphasizing tom-rich & fast/dense)
    rem_budget = max(0, int(target_sep_songs) - len(separated_ids))
    train_pool = [by_id[sid] for sid in splits.get("train", []) if sid in by_id and sid not in sep_set]

    if rem_budget > 0 and train_pool:
        strata: dict[str, list[dict[str, Any]]] = {
            "rb_toms": [],
            "rb_fast": [],
            "rb_std": [],
            "rbn_toms": [],
            "rbn_fast": [],
            "rbn_std": [],
        }
        for e in train_pool:
            pref = "rb" if e.get("source") == "rb_official" else "rbn"
            if _is_tom_rich(e):
                strata[f"{pref}_toms"].append(e)
            elif _is_fast_dense(e):
                strata[f"{pref}_fast"].append(e)
            else:
                strata[f"{pref}_std"].append(e)

        # Shares summing to 1.0 (65% RB official, 35% RBN; strong toms & fast/dense coverage)
        shares = {
            "rb_toms": 0.24,
            "rb_fast": 0.16,
            "rb_std": 0.25,
            "rbn_toms": 0.13,
            "rbn_fast": 0.12,
            "rbn_std": 0.10,
        }
        for k, sh in shares.items():
            q = int(round(rem_budget * sh))
            for e in _round_robin_by_artist(strata[k], q, rng):
                _add_sep(e["id"])

        # Top up any leftover slots if a stratum had fewer songs than its quota
        still_need = max(0, int(target_sep_songs) - len(separated_ids))
        if still_need > 0:
            leftover = [e for e in train_pool if e["id"] not in sep_set]
            for e in _round_robin_by_artist(leftover, still_need, rng):
                _add_sep(e["id"])

    clean_ids = [s["id"] for s in songs if s["id"] not in sep_set]

    # Build summary stats
    sep_by_split: dict[str, int] = defaultdict(int)
    sep_by_source: dict[str, int] = defaultdict(int)
    for sid in separated_ids:
        e = by_id[sid]
        sep_by_split[str(e.get("split", "unknown"))] += 1
        sep_by_source[str(e.get("source", "unknown"))] += 1

    return {
        "version": "v12_hybrid_plan_v1",
        "seed": int(seed),
        "target_sep_songs": int(target_sep_songs),
        "total_catalog_songs": len(songs),
        "n_separated": len(separated_ids),
        "n_clean_stem": len(clean_ids),
        "separated_by_split": dict(sorted(sep_by_split.items())),
        "separated_by_source": dict(sorted(sep_by_source.items())),
        "separated_ids": separated_ids,
        "clean_ids": clean_ids,
    }


# ---------------------------------------------------------------------------
# 2. Strict Per-Song Auto-Resume Checks
# ---------------------------------------------------------------------------

def _is_valid_npz(path: Path, required_keys: tuple[str, ...]) -> bool:
    if not path.is_file() or path.stat().st_size < 128:
        return False
    try:
        with np.load(path) as z:
            return all(k in z.files for k in required_keys)
    except Exception as exc:
        log.warning("Corrupt npz detected (%s): %s -> will recompute", path.name, exc)
        return False


def _is_valid_ymt3_json(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 2:
        return False
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return isinstance(obj, list)
    except Exception as exc:
        log.warning("Corrupt ymt3 JSON detected (%s): %s -> will recompute", path.name, exc)
        return False


def song_artifact_status(
    entry: dict[str, Any],
    tier: str,
    cache_dir: Path,
    *,
    require_ymt3: bool = True,
    mode: str = "both",
) -> dict[str, bool]:
    """Return per-artifact completion booleans for strict per-song auto-resume."""
    sid = entry["id"]
    want_drums = (mode in ("both", "drums")) and bool(entry.get("has_valid_drums", False))
    want_guitar = (mode in ("both", "guitar")) and bool(entry.get("has_valid_guitar", False))

    drums_ok = (not want_drums) or _is_valid_npz(
        cache_dir / "drums" / f"{sid}.npz",
        ("feat", "tom_cqt", "ds_envs", "event_frames", "event_classes"),
    )
    guitar_feat_ok = (not want_guitar) or _is_valid_npz(
        cache_dir / "guitar" / f"{sid}.npz",
        ("mel", "onset", "rms", "fps"),
    )
    if want_guitar and tier == "separated":
        guitar_audio_ok = (cache_dir / "guitar_sep" / f"{sid}.ogg").is_file()
    elif want_guitar:
        guitar_audio_ok = (cache_dir / "residuals" / f"{sid}_non_guitar.ogg").is_file()
    else:
        guitar_audio_ok = True

    ymt3_ok = (not want_guitar) or (not require_ymt3) or _is_valid_ymt3_json(cache_dir / "ymt3_cache" / f"{sid}.json")
    return {
        "drums_ok": drums_ok,
        "guitar_ok": guitar_feat_ok and guitar_audio_ok,
        "ymt3_ok": ymt3_ok,
        "all_ok": drums_ok and guitar_feat_ok and guitar_audio_ok and ymt3_ok,
    }


# ---------------------------------------------------------------------------
# 3. Chart Parsing & Lightweight Dry-Run DSP Proxies (CPU-only smoke testing)
# ---------------------------------------------------------------------------

def _parse_drum_events(chart_path: Path, delay_sec: float) -> tuple[np.ndarray, np.ndarray]:
    if chart_path.suffix.lower() == ".chart":
        pd = parse_chart_drums(chart_path, delay_sec=delay_sec)
    else:
        pd = parse_rock_band_drums(chart_path, delay_sec=delay_sec)
    evs = pd.get("events") or []
    frames = np.asarray([int(round(t * FPS)) for t, _ in evs], dtype=np.int32)
    classes = np.asarray([int(c) for _, c in evs], dtype=np.uint8)
    return frames, classes


def _dry_run_pseudo_drumsep(drums_stereo: np.ndarray) -> dict[str, np.ndarray]:
    """Fast CPU-only frequency-band proxy for MDX23C-DrumSep used strictly in `--dry-run`."""
    n = drums_stereo.shape[1]
    if n < 16:
        return {tag: np.zeros((2, n), dtype=np.float32) for tag in DS_TAGS}
    spec = np.fft.rfft(drums_stereo, axis=-1)
    freqs = np.fft.rfftfreq(n, d=1.0 / float(SAMPLE_RATE))
    bands = {
        "kick": (20.0, 140.0),
        "snare": (160.0, 2200.0),
        "toms": (70.0, 420.0),
        "hh": (4500.0, 14000.0),
        "ride": (2500.0, 9500.0),
        "crash": (3000.0, 16000.0),
    }
    parts: dict[str, np.ndarray] = {}
    for tag, (lo, hi) in bands.items():
        mask = ((freqs >= lo) & (freqs <= hi)).astype(np.float32)[None, :]
        parts[tag] = np.fft.irfft(spec * mask, n=n, axis=-1).astype(np.float32)
    return parts


def _dry_run_pseudo_ymt3(guitar_mono: np.ndarray, sr: int = SAMPLE_RATE) -> list[dict[str, Any]]:
    """Fast CPU-only spectral-onset proxy for YourMT3+ used strictly in `--dry-run`."""
    import librosa

    y = np.asarray(guitar_mono, dtype=np.float32)
    if len(y) < sr // 4:
        return []
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=441)
    peaks = librosa.util.peak_pick(
        onset_env,
        pre_max=4,
        post_max=4,
        pre_avg=6,
        post_avg=6,
        delta=float(np.std(onset_env) * 0.4 + 1e-4),
        wait=8,
    )
    notes: list[dict[str, Any]] = []
    for idx, pk in enumerate(peaks[:400]):
        st = float(pk) / FPS
        en = st + 0.18
        pitch = 48 + int((idx * 3) % 24)
        notes.append({
            "start": round(st, 5),
            "end": round(en, 5),
            "pitch": int(pitch),
            "amp": 0.85,
            "program": 29,
        })
    return notes


def _compute_residual_mono(full_mix: np.ndarray, target_stem: np.ndarray) -> np.ndarray:
    """Compute phase-aligned mono residual (`full_mix - target_stem`) for on-the-fly synthetic bleed."""
    if full_mix.size == 0:
        return np.zeros(0, dtype=np.float32)
    if target_stem.size == 0:
        return full_mix.mean(axis=0).astype(np.float32)
    n = min(full_mix.shape[1], target_stem.shape[1])
    res = (full_mix[:, :n] - target_stem[:, :n]).mean(axis=0).astype(np.float32)
    pk = float(np.max(np.abs(res))) if res.size else 0.0
    if pk > 0.98:
        res = res * (0.98 / pk)
    return res


def _save_drums_feature_npz(
    out_path: Path,
    drums_stereo: np.ndarray,
    ds_parts: dict[str, np.ndarray] | None,
    bleed_mono: np.ndarray | None,
    ev_f: np.ndarray,
    ev_c: np.ndarray,
    entry: dict[str, Any],
    *,
    tier: str,
    is_clean_stem: bool,
    compressed_npz: bool = False,
) -> dict[str, Any]:
    f7 = compute_drums_v4_features(drums_stereo, ds_parts, sr=SAMPLE_RATE)
    n_frames = int(f7.shape[1])
    if n_frames < 16:
        raise ValueError(f"Drums feature sequence too short ({n_frames} frames)")

    has_ds = ds_parts is not None
    tom_cqt = compute_tom_cqt_3ch(ds_parts, n_frames, sr=SAMPLE_RATE) if has_ds else np.zeros((3, n_frames, 96), dtype=np.float32)
    if has_ds:
        env_d = compute_drumsep_envelopes(ds_parts, n_frames, sr=SAMPLE_RATE)
        ds_envs = np.stack([env_d[tag][:n_frames].astype(np.float32) for tag in DS_TAGS], axis=0)
    else:
        ds_envs = np.zeros((len(DS_TAGS), n_frames), dtype=np.float32)

    valid = (ev_f >= 0) & (ev_f < n_frames) & (ev_c < NUM_CLASSES)
    ev_f_v = ev_f[valid].astype(np.int32)
    ev_c_v = ev_c[valid].astype(np.uint8)

    payload: dict[str, Any] = {
        "feat": f7.astype(np.float16),
        "tom_cqt": tom_cqt.astype(np.float16),
        "ds_envs": ds_envs.astype(np.float16),
        "event_frames": ev_f_v,
        "event_classes": ev_c_v,
        "split": np.array(str(entry.get("split", "train"))),
        "source": np.array(str(entry.get("source", "rb_official"))),
        "bpm": np.array(float(entry.get("bpm_median") or 120.0), dtype=np.float32),
        "is_clean_stem": np.array(bool(is_clean_stem)),
        "has_drumsep": np.array(bool(has_ds)),
        "tier": np.array(str(tier)),
    }
    if bleed_mono is not None and bleed_mono.size >= SAMPLE_RATE // 4:
        b_mel = compute_log_mel(bleed_mono.astype(np.float32), sr=SAMPLE_RATE).T  # (128, T_b)
        payload["bleed_mel"] = b_mel.astype(np.float16)

    # Free ~560 MB of raw float32 stems before zlib compression so async CPU threads stay lean in RAM
    del drums_stereo, ds_parts, bleed_mono, f7, tom_cqt, ds_envs
    atomic_save_npz(out_path, compressed=compressed_npz, **payload)
    return {"n_frames": n_frames, "n_events": int(len(ev_f_v)), "has_drumsep": has_ds}


class _BoundedAsyncDrumsSaver:
    """Runs CPU Mel/CQT/zlib-NPZ saves in background threads while the GPU separates the next song."""

    def __init__(self, max_workers: int, failed_map: dict[str, str], failed_path: Path, tag: str) -> None:
        from concurrent.futures import ThreadPoolExecutor
        import threading

        self.max_workers = max(0, int(max_workers))
        self.max_inflight = max(2, self.max_workers)
        self.failed_map = failed_map
        self.failed_path = failed_path
        self.tag = tag
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=self.max_workers) if self.max_workers > 0 else None
        self._inflight: dict[Any, str] = {}
        self.succeeded_ids: set[str] = set()
        self.failed_ids: set[str] = set()

    def _collect_done(self, done_futs) -> None:
        for fut in done_futs:
            sid = self._inflight.pop(fut)
            try:
                fut.result()
                self.succeeded_ids.add(sid)
            except Exception as exc:
                log.warning("SKIP [%s] %s: %s", self.tag, sid, exc)
                with self._lock:
                    self.failed_map[sid] = f"{self.tag.lower()}: {exc}"[:240]
                    atomic_write_json(self.failed_map, self.failed_path)
                self.failed_ids.add(sid)

    def submit(self, sid: str, fn, *args, **kwargs) -> None:
        if self._pool is None:
            try:
                fn(*args, **kwargs)
                self.succeeded_ids.add(sid)
            except Exception as exc:
                log.warning("SKIP [%s] %s: %s", self.tag, sid, exc)
                self.failed_map[sid] = f"{self.tag.lower()}: {exc}"[:240]
                atomic_write_json(self.failed_map, self.failed_path)
                self.failed_ids.add(sid)
            return

        from concurrent.futures import FIRST_COMPLETED, wait

        while len(self._inflight) >= self.max_inflight:
            done, _ = wait(list(self._inflight.keys()), return_when=FIRST_COMPLETED)
            self._collect_done(done)
        fut = self._pool.submit(fn, *args, **kwargs)
        self._inflight[fut] = sid

    def drain(self) -> None:
        if self._pool is None:
            return
        from concurrent.futures import wait

        if self._inflight:
            done, _ = wait(list(self._inflight.keys()))
            self._collect_done(done)
        self._pool.shutdown(wait=True)
        self._pool = None


def _save_guitar_feature_npz(
    out_path: Path,
    guitar_mono: np.ndarray,
    entry: dict[str, Any],
    *,
    tier: str,
    is_clean_stem: bool,
) -> dict[str, Any]:
    sf = compute_stem_features(guitar_mono.astype(np.float32), sr=SAMPLE_RATE, hop=441)
    atomic_save_npz(
        out_path,
        mel=sf.mel.astype(np.float16),
        onset=sf.onset.astype(np.float16),
        rms=sf.rms.astype(np.float16),
        fps=np.array(float(sf.fps), dtype=np.float32),
        split=np.array(str(entry.get("split", "train"))),
        source=np.array(str(entry.get("source", "rb_official"))),
        bpm=np.array(float(entry.get("bpm_median") or 120.0), dtype=np.float32),
        is_clean_stem=np.array(bool(is_clean_stem)),
        tier=np.array(str(tier)),
    )
    return {"n_frames": int(sf.n_frames)}


# ---------------------------------------------------------------------------
# 4. Resident-GPU Mini-Batch Processors (Separated Tier & Clean-Stem Tier)
# ---------------------------------------------------------------------------

def _process_separated_mini_batch(
    mini_batch: list[dict[str, Any]],
    songs_root: Path,
    cache_dir: Path,
    *,
    overlap: int,
    sep_batch_size: int,
    ymt3_bsz: int,
    device: str,
    dry_run: bool,
    failed_map: dict[str, str],
    failed_path: Path,
    mode: str = "both",
    compressed_npz: bool = False,
    cpu_workers: int = 0,
    keep_drumsep_loaded: bool = False,
) -> dict[str, int]:
    """Process a mini-batch of stratified songs via BS-Roformer-SW + Mel-Band Guitar + MDX23C-DrumSep + YourMT3+."""
    stats = {"processed": 0, "skipped": 0, "failed": 0}
    pending: list[tuple[dict[str, Any], dict[str, bool]]] = []
    for entry in mini_batch:
        st = song_artifact_status(entry, "separated", cache_dir, require_ymt3=True, mode=mode)
        if st["all_ok"]:
            stats["skipped"] += 1
        else:
            pending.append((entry, st))
    if not pending:
        return stats

    from pro_separator import (
        separate_drum_parts_drumsep,
        separate_guitar_mel_roformer,
        separate_roformer_6s,
        unload_separator_models,
    )
    from yourmt3_transcriber import transcribe_guitar_yourmt3, unload_yourmt3

    with tempfile.TemporaryDirectory(prefix="v12_sep_stage_") as td:
        stage_dir = Path(td)
        # Keep paths on fast local tmp between resident GPU passes
        staged: dict[str, dict[str, Any]] = {}

        # --- PASS 1: BS-Roformer-SW (overlap=2) on full_mix ---
        for entry, art_st in pending:
            sid = entry["id"]
            try:
                files = resolve_song_files(entry, songs_root)
                chart_path = files["chart_path"]
                if chart_path is None:
                    raise FileNotFoundError(f"Chart missing for {sid}")
                mix_paths = files["full_mix_paths"] or (files["drum_paths"] + files["guitar_paths"] + files["other_paths"])
                if not mix_paths:
                    raise FileNotFoundError(f"No audio stems found for {sid}")

                full_mix = load_audio_stereo(mix_paths, target_sr=SAMPLE_RATE)
                if full_mix.shape[1] < SAMPLE_RATE:
                    raise ValueError(f"Audio too short ({full_mix.shape[1]} samples)")
                full_mix = normalize_loudness_stereo(full_mix, sr=SAMPLE_RATE, target_lufs=-13.5, max_peak=0.94)
                mix_fp = stage_dir / f"{sid}_mix.npy"
                np.save(mix_fp, full_mix)

                need_drums = (mode in ("both", "drums")) and bool(entry.get("has_valid_drums")) and not art_st["drums_ok"]
                need_guitar = (mode in ("both", "guitar")) and bool(entry.get("has_valid_guitar")) and (
                    not art_st["guitar_ok"] or not art_st["ymt3_ok"]
                )

                drums_fp: Path | None = None
                ro_guitar_fp: Path | None = None

                if dry_run:
                    if need_drums:
                        d_arr = load_audio_stereo(files["drum_paths"], target_sr=SAMPLE_RATE) if files["drum_paths"] else full_mix * 0.5
                        if d_arr.shape[1] == 0:
                            d_arr = full_mix * 0.5
                        drums_fp = stage_dir / f"{sid}_drums.npy"
                        np.save(drums_fp, d_arr)
                    if need_guitar:
                        g_arr = load_audio_stereo(files["guitar_paths"], target_sr=SAMPLE_RATE) if files["guitar_paths"] else full_mix * 0.5
                        if g_arr.shape[1] == 0:
                            g_arr = full_mix * 0.5
                        ro_guitar_fp = stage_dir / f"{sid}_ro_guitar.npy"
                        np.save(ro_guitar_fp, g_arr)
                elif need_drums or (need_guitar and mode == "both"):
                    req_single = "drums" if (need_drums and not need_guitar) else None
                    ro_stems = separate_roformer_6s(
                        full_mix,
                        sr=SAMPLE_RATE,
                        overlap=overlap,
                        batch_size=sep_batch_size,
                        single_stem=req_single,
                        use_autocast=(device == "cuda"),
                    )
                    if ro_stems is None:
                        unload_separator_models("Roformer")
                        ro_stems = separate_roformer_6s(
                            full_mix,
                            sr=SAMPLE_RATE,
                            overlap=overlap,
                            batch_size=1,
                            single_stem=req_single,
                            use_autocast=False,
                        )
                    if ro_stems is None or (need_drums and "drums" not in ro_stems):
                        raise RuntimeError("BS-Roformer-SW failed to separate full_mix")
                    if need_drums:
                        drums_fp = stage_dir / f"{sid}_drums.npy"
                        np.save(drums_fp, ro_stems["drums"].astype(np.float32, copy=False))
                    if need_guitar and "guitar" in ro_stems:
                        ro_guitar_fp = stage_dir / f"{sid}_ro_guitar.npy"
                        np.save(ro_guitar_fp, ro_stems["guitar"].astype(np.float32, copy=False))
                    del ro_stems

                staged[sid] = {
                    "entry": entry,
                    "art_st": art_st,
                    "chart_path": chart_path,
                    "mix_fp": mix_fp,
                    "drums_fp": drums_fp,
                    "ro_guitar_fp": ro_guitar_fp,
                    "guitar_mono_fp": None,
                }
                del full_mix
            except Exception as exc:
                log.warning("SKIP [Sep/RoFormer] %s: %s", sid, exc)
                failed_map[sid] = f"roformer: {exc}"[:240]
                atomic_write_json(failed_map, failed_path)
                stats["failed"] += 1

        if not dry_run:
            unload_separator_models()
            gc.collect()

        # --- PASS 2: Mel-Band RoFormer Guitar (overlap=2) ---
        if mode in ("both", "guitar"):
          for sid, info in list(staged.items()):
            entry = info["entry"]
            art_st = info["art_st"]
            if not bool(entry.get("has_valid_guitar")):
                continue
            guitar_sep_ogg = cache_dir / "guitar_sep" / f"{sid}.ogg"
            if art_st["guitar_ok"] and guitar_sep_ogg.is_file():
                # Already have guitar features & separated stem; load mono only if ymt3 missing
                if not art_st["ymt3_ok"]:
                    g_st = load_audio_stereo([guitar_sep_ogg], target_sr=SAMPLE_RATE)
                    gm_fp = stage_dir / f"{sid}_gmono.npy"
                    np.save(gm_fp, g_st.mean(axis=0).astype(np.float32))
                    info["guitar_mono_fp"] = gm_fp
                continue

            try:
                full_mix = np.load(info["mix_fp"]).astype(np.float32, copy=False)
                lead_stereo: np.ndarray | None = None
                if not dry_run:
                    mel_res = separate_guitar_mel_roformer(full_mix, sr=SAMPLE_RATE, overlap=overlap, fast_mode=False)
                    if mel_res is not None and "guitar" in mel_res:
                        g_arr = mel_res["guitar"].astype(np.float32)
                        if float(np.sqrt(np.mean(g_arr * g_arr))) > 1e-4:
                            lead_stereo = g_arr
                    del mel_res
                if lead_stereo is None and info["ro_guitar_fp"] is not None:
                    lead_stereo = np.load(info["ro_guitar_fp"]).astype(np.float32, copy=False)
                if lead_stereo is None:
                    raise RuntimeError("Neither Mel-Band Guitar nor BS-Roformer returned guitar stem")

                lead_mono = lead_stereo.mean(axis=0).astype(np.float32)
                _save_guitar_feature_npz(
                    cache_dir / "guitar" / f"{sid}.npz",
                    lead_mono,
                    entry,
                    tier="separated",
                    is_clean_stem=False,
                )
                write_audio_ogg(lead_mono, guitar_sep_ogg, sr=SAMPLE_RATE, quality=5)

                non_guitar_mono = _compute_residual_mono(full_mix, lead_stereo)
                if non_guitar_mono.size >= SAMPLE_RATE // 4:
                    write_audio_ogg(
                        non_guitar_mono,
                        cache_dir / "residuals" / f"{sid}_non_guitar.ogg",
                        sr=SAMPLE_RATE,
                        quality=3,
                    )

                gm_fp = stage_dir / f"{sid}_gmono.npy"
                np.save(gm_fp, lead_mono)
                info["guitar_mono_fp"] = gm_fp
                del full_mix, lead_stereo, lead_mono, non_guitar_mono
            except Exception as exc:
                log.warning("SKIP [Sep/MelGuitar] %s: %s", sid, exc)
                failed_map[sid] = f"mel_guitar: {exc}"[:240]
                atomic_write_json(failed_map, failed_path)
                staged.pop(sid, None)
                stats["failed"] += 1

        if not dry_run:
            unload_separator_models()
            gc.collect()

        # --- PASS 3: MDX23C-DrumSep (overlap=2) -> 7-ch DrumSep + 3-ch TomCQT + 6-ch ds_envs ---
        if mode in ("both", "drums"):
          saver_sep = _BoundedAsyncDrumsSaver(
              0 if dry_run else cpu_workers, failed_map, failed_path, "Sep/DrumSep"
          )
          for sid, info in list(staged.items()):
            entry = info["entry"]
            art_st = info["art_st"]
            if not bool(entry.get("has_valid_drums")) or art_st["drums_ok"]:
                continue
            try:
                if info["drums_fp"] is None:
                    raise RuntimeError("Missing drums stem from Pass 1")
                drums_stereo = np.load(info["drums_fp"]).astype(np.float32, copy=False)
                full_mix = np.load(info["mix_fp"]).astype(np.float32, copy=False)
                bleed_mono = _compute_residual_mono(full_mix, drums_stereo)
                del full_mix

                if dry_run:
                    ds_parts = _dry_run_pseudo_drumsep(drums_stereo)
                else:
                    ds_parts = separate_drum_parts_drumsep(
                        drums_stereo,
                        sr=SAMPLE_RATE,
                        overlap=overlap,
                        batch_size=sep_batch_size,
                        use_autocast=(device == "cuda"),
                    )
                    if ds_parts is None:
                        unload_separator_models("drumsep")
                        ds_parts = separate_drum_parts_drumsep(
                            drums_stereo,
                            sr=SAMPLE_RATE,
                            overlap=overlap,
                            batch_size=1,
                            use_autocast=False,
                        )
                    if ds_parts is None:
                        raise RuntimeError("MDX23C-DrumSep failed")

                ev_f, ev_c = _parse_drum_events(info["chart_path"], float(entry.get("delay_sec", 0.0)))
                saver_sep.submit(
                    sid,
                    _save_drums_feature_npz,
                    cache_dir / "drums" / f"{sid}.npz",
                    drums_stereo,
                    ds_parts,
                    bleed_mono,
                    ev_f,
                    ev_c,
                    entry,
                    tier="separated",
                    is_clean_stem=False,
                    compressed_npz=compressed_npz,
                )
                del drums_stereo, bleed_mono, ds_parts
            except Exception as exc:
                log.warning("SKIP [Sep/DrumSep] %s: %s", sid, exc)
                failed_map[sid] = f"drumsep: {exc}"[:240]
                atomic_write_json(failed_map, failed_path)
                staged.pop(sid, None)
                stats["failed"] += 1
          saver_sep.drain()
          for fsid in saver_sep.failed_ids:
              staged.pop(fsid, None)
              stats["failed"] += 1

        if not dry_run and not keep_drumsep_loaded:
            unload_separator_models()
            gc.collect()

        # --- PASS 4: YourMT3+ (mandatory for Guitar V12) -> ymt3_cache/<id>.json ---
        if mode in ("both", "guitar"):
          for sid, info in list(staged.items()):
            entry = info["entry"]
            art_st = info["art_st"]
            if not bool(entry.get("has_valid_guitar")) or art_st["ymt3_ok"]:
                continue
            try:
                gm_fp = info.get("guitar_mono_fp")
                if gm_fp is None:
                    g_sep = cache_dir / "guitar_sep" / f"{sid}.ogg"
                    if not g_sep.is_file():
                        raise FileNotFoundError(f"Missing separated guitar stem for YourMT3+: {g_sep}")
                    guitar_mono = load_audio_stereo([g_sep], target_sr=SAMPLE_RATE).mean(axis=0)
                else:
                    guitar_mono = np.load(gm_fp).astype(np.float32, copy=False)

                if dry_run:
                    ymt3_notes = _dry_run_pseudo_ymt3(guitar_mono, sr=SAMPLE_RATE)
                else:
                    ymt3_notes = transcribe_guitar_yourmt3(
                        guitar_mono,
                        sr=SAMPLE_RATE,
                        device=device,
                        bsz=ymt3_bsz,
                        isolated_guitar_stem=True,
                    )
                atomic_write_json(ymt3_notes, cache_dir / "ymt3_cache" / f"{sid}.json")
                del guitar_mono
            except Exception as exc:
                log.warning("SKIP [Sep/YourMT3+] %s: %s", sid, exc)
                failed_map[sid] = f"yourmt3: {exc}"[:240]
                atomic_write_json(failed_map, failed_path)
                staged.pop(sid, None)
                stats["failed"] += 1

        if not dry_run:
            unload_yourmt3()
            gc.collect()

        stats["processed"] = len(staged)

    return stats


def _process_clean_mini_batch(
    mini_batch: list[dict[str, Any]],
    songs_root: Path,
    cache_dir: Path,
    *,
    clean_run_drumsep: bool,
    overlap: int,
    sep_batch_size: int,
    ymt3_bsz: int,
    device: str,
    dry_run: bool,
    failed_map: dict[str, str],
    failed_path: Path,
    mode: str = "both",
    compressed_npz: bool = False,
    cpu_workers: int = 0,
    keep_drumsep_loaded: bool = False,
) -> dict[str, int]:
    """Process clean-stem tier directly from original `drums.ogg` & `guitar.ogg` + residual stems + YourMT3+."""
    stats = {"processed": 0, "skipped": 0, "failed": 0}
    pending: list[tuple[dict[str, Any], dict[str, bool]]] = []
    for entry in mini_batch:
        st = song_artifact_status(entry, "clean_stem", cache_dir, require_ymt3=True, mode=mode)
        if st["all_ok"]:
            stats["skipped"] += 1
        else:
            pending.append((entry, st))
    if not pending:
        return stats

    from concurrent.futures import ThreadPoolExecutor
    from pro_separator import separate_drum_parts_drumsep, unload_separator_models
    from yourmt3_transcriber import transcribe_guitar_yourmt3, unload_yourmt3

    # Pre-decode OGG stems + MIDI on 1-2 background threads in drums-only mode so GPU never stalls on I/O
    def _prefetch_clean_drums(item: tuple[dict[str, Any], dict[str, bool]]):
        entry, art_st = item
        sid = entry["id"]
        files = resolve_song_files(entry, songs_root)
        chart_path = files["chart_path"]
        if chart_path is None:
            raise FileNotFoundError(f"Chart missing for {sid}")
        if not files["drum_paths"]:
            raise FileNotFoundError(f"Missing drums stem for {sid}")
        drums_stereo = load_audio_stereo(files["drum_paths"], target_sr=SAMPLE_RATE)
        if drums_stereo.shape[1] < SAMPLE_RATE:
            raise ValueError(f"Drums stem too short for {sid}")
        if files["other_paths"] or files["guitar_paths"]:
            bleed_stereo = load_audio_stereo(files["guitar_paths"] + files["other_paths"], target_sr=SAMPLE_RATE)
            bleed_mono = bleed_stereo.mean(axis=0).astype(np.float32)
        else:
            mp = files["full_mix_paths"] or (files["drum_paths"] + files["guitar_paths"] + files["other_paths"])
            fm = load_audio_stereo(mp, target_sr=SAMPLE_RATE) if mp else np.zeros((2, 0), dtype=np.float32)
            bleed_mono = _compute_residual_mono(fm, drums_stereo)
        ev_f, ev_c = _parse_drum_events(chart_path, float(entry.get("delay_sec", 0.0)))
        return drums_stereo, bleed_mono, ev_f, ev_c

    with tempfile.TemporaryDirectory(prefix="v12_clean_stage_") as td:
        stage_dir = Path(td)
        ymt3_queue: list[tuple[dict[str, Any], Path]] = []
        succeeded: set[str] = set()
        saver_clean = _BoundedAsyncDrumsSaver(
            0 if dry_run else cpu_workers, failed_map, failed_path, "Clean/Drums"
        )

        # Fast pipelined path for `--mode drums` (overlap OGG decode + GPU DrumSep + multi-thread CPU NPZ save!)
        if mode == "drums":
            pf_pool = ThreadPoolExecutor(max_workers=2) if (not dry_run and cpu_workers > 0) else None
            pf_futs: dict[int, Any] = {}
            try:
                if pf_pool is not None:
                    for k in range(min(2, len(pending))):
                        pf_futs[k] = pf_pool.submit(_prefetch_clean_drums, pending[k])
                for idx_p, (entry, art_st) in enumerate(pending):
                    sid = entry["id"]
                    if pf_pool is not None and (idx_p + 2) < len(pending):
                        pf_futs[idx_p + 2] = pf_pool.submit(_prefetch_clean_drums, pending[idx_p + 2])
                    if not bool(entry.get("has_valid_drums")) or art_st["drums_ok"]:
                        pf_futs.pop(idx_p, None)
                        succeeded.add(sid)
                        continue
                    try:
                        if idx_p in pf_futs:
                            drums_stereo, bleed_mono, ev_f, ev_c = pf_futs.pop(idx_p).result()
                        else:
                            drums_stereo, bleed_mono, ev_f, ev_c = _prefetch_clean_drums((entry, art_st))
                        ds_parts: dict[str, np.ndarray] | None = None
                        if dry_run:
                            ds_parts = _dry_run_pseudo_drumsep(drums_stereo) if clean_run_drumsep else None
                        elif clean_run_drumsep:
                            ds_parts = separate_drum_parts_drumsep(
                                drums_stereo,
                                sr=SAMPLE_RATE,
                                overlap=overlap,
                                batch_size=sep_batch_size,
                                use_autocast=(device == "cuda"),
                            )
                            if ds_parts is None:
                                unload_separator_models("drumsep")
                                ds_parts = separate_drum_parts_drumsep(
                                    drums_stereo,
                                    sr=SAMPLE_RATE,
                                    overlap=overlap,
                                    batch_size=1,
                                    use_autocast=False,
                                )
                        saver_clean.submit(
                            sid,
                            _save_drums_feature_npz,
                            cache_dir / "drums" / f"{sid}.npz",
                            drums_stereo,
                            ds_parts,
                            bleed_mono,
                            ev_f,
                            ev_c,
                            entry,
                            tier="clean_stem",
                            is_clean_stem=True,
                            compressed_npz=compressed_npz,
                        )
                        del drums_stereo, bleed_mono, ds_parts
                    except Exception as exc:
                        log.warning("SKIP [Clean] %s: %s", sid, exc)
                        failed_map[sid] = f"clean: {exc}"[:240]
                        atomic_write_json(failed_map, failed_path)
                        stats["failed"] += 1
            finally:
                if pf_pool is not None:
                    pf_pool.shutdown(wait=False)
            saver_clean.drain()
            succeeded.update(saver_clean.succeeded_ids)
            stats["failed"] += len(saver_clean.failed_ids)
            if not dry_run and clean_run_drumsep and not keep_drumsep_loaded:
                unload_separator_models()
                gc.collect()
            stats["processed"] = len(succeeded)
            return stats

        # --- PASS 1: Drums (optional fast DrumSep on isolated drums.ogg) + Guitar features + Residuals ---
        for entry, art_st in pending:
            sid = entry["id"]
            try:
                files = resolve_song_files(entry, songs_root)
                chart_path = files["chart_path"]
                if chart_path is None:
                    raise FileNotFoundError(f"Chart missing for {sid}")

                full_mix: np.ndarray | None = None

                def _get_full_mix() -> np.ndarray:
                    nonlocal full_mix
                    if full_mix is None:
                        mp = files["full_mix_paths"] or (files["drum_paths"] + files["guitar_paths"] + files["other_paths"])
                        full_mix = load_audio_stereo(mp, target_sr=SAMPLE_RATE) if mp else np.zeros((2, 0), dtype=np.float32)
                    return full_mix

                # 1A. Clean Drums features + non-drums residual bleed
                if (mode in ("both", "drums")) and bool(entry.get("has_valid_drums")) and not art_st["drums_ok"]:
                    if not files["drum_paths"]:
                        raise FileNotFoundError(f"Missing drums stem for {sid}")
                    drums_stereo = load_audio_stereo(files["drum_paths"], target_sr=SAMPLE_RATE)
                    if drums_stereo.shape[1] < SAMPLE_RATE:
                        raise ValueError(f"Drums stem too short for {sid}")

                    if files["other_paths"] or files["guitar_paths"]:
                        bleed_stereo = load_audio_stereo(files["guitar_paths"] + files["other_paths"], target_sr=SAMPLE_RATE)
                        bleed_mono = bleed_stereo.mean(axis=0).astype(np.float32)
                    else:
                        bleed_mono = _compute_residual_mono(_get_full_mix(), drums_stereo)

                    if mode == "both" and bleed_mono.size >= SAMPLE_RATE // 4:
                        write_audio_ogg(
                            bleed_mono,
                            cache_dir / "residuals" / f"{sid}_non_drums.ogg",
                            sr=SAMPLE_RATE,
                            quality=3,
                        )

                    ds_parts: dict[str, np.ndarray] | None = None
                    if dry_run:
                        ds_parts = _dry_run_pseudo_drumsep(drums_stereo) if clean_run_drumsep else None
                    elif clean_run_drumsep:
                        ds_parts = separate_drum_parts_drumsep(
                            drums_stereo,
                            sr=SAMPLE_RATE,
                            overlap=overlap,
                            batch_size=sep_batch_size,
                            use_autocast=(device == "cuda"),
                        )
                        if ds_parts is None:
                            unload_separator_models("drumsep")
                            ds_parts = separate_drum_parts_drumsep(
                                drums_stereo,
                                sr=SAMPLE_RATE,
                                overlap=overlap,
                                batch_size=1,
                                use_autocast=False,
                            )

                    ev_f, ev_c = _parse_drum_events(chart_path, float(entry.get("delay_sec", 0.0)))
                    _save_drums_feature_npz(
                        cache_dir / "drums" / f"{sid}.npz",
                        drums_stereo,
                        ds_parts,
                        bleed_mono,
                        ev_f,
                        ev_c,
                        entry,
                        tier="clean_stem",
                        is_clean_stem=True,
                        compressed_npz=compressed_npz,
                    )
                    del drums_stereo, bleed_mono, ds_parts

                # 1B. Clean Guitar features + non-guitar residual bleed
                if (mode in ("both", "guitar")) and bool(entry.get("has_valid_guitar")) and (
                    not art_st["guitar_ok"] or not art_st["ymt3_ok"]
                ):
                    if not files["guitar_paths"]:
                        raise FileNotFoundError(f"Missing guitar stem for {sid}")
                    guitar_stereo = load_audio_stereo(files["guitar_paths"], target_sr=SAMPLE_RATE)
                    if guitar_stereo.shape[1] < SAMPLE_RATE:
                        raise ValueError(f"Guitar stem too short for {sid}")
                    guitar_mono = guitar_stereo.mean(axis=0).astype(np.float32)

                    if not art_st["guitar_ok"]:
                        _save_guitar_feature_npz(
                            cache_dir / "guitar" / f"{sid}.npz",
                            guitar_mono,
                            entry,
                            tier="clean_stem",
                            is_clean_stem=True,
                        )
                        if files["other_paths"] or files["drum_paths"]:
                            ng_stereo = load_audio_stereo(files["drum_paths"] + files["other_paths"], target_sr=SAMPLE_RATE)
                            ng_mono = ng_stereo.mean(axis=0).astype(np.float32)
                        else:
                            ng_mono = _compute_residual_mono(_get_full_mix(), guitar_stereo)
                        if ng_mono.size < SAMPLE_RATE // 4:
                            ng_mono = guitar_mono * 0.0
                        write_audio_ogg(
                            ng_mono,
                            cache_dir / "residuals" / f"{sid}_non_guitar.ogg",
                            sr=SAMPLE_RATE,
                            quality=3,
                        )
                        del ng_mono

                    if not art_st["ymt3_ok"]:
                        gm_fp = stage_dir / f"{sid}_gmono.npy"
                        np.save(gm_fp, guitar_mono)
                        ymt3_queue.append((entry, gm_fp))
                    del guitar_stereo, guitar_mono

                succeeded.add(sid)
            except Exception as exc:
                log.warning("SKIP [Clean] %s: %s", sid, exc)
                failed_map[sid] = f"clean: {exc}"[:240]
                atomic_write_json(failed_map, failed_path)
                stats["failed"] += 1

        if not dry_run and clean_run_drumsep:
            unload_separator_models()
            gc.collect()

        # --- PASS 2: Resident GPU YourMT3+ for clean-stem guitar songs ---
        for entry, gm_fp in ymt3_queue:
            sid = entry["id"]
            try:
                guitar_mono = np.load(gm_fp).astype(np.float32, copy=False)
                if dry_run:
                    ymt3_notes = _dry_run_pseudo_ymt3(guitar_mono, sr=SAMPLE_RATE)
                else:
                    ymt3_notes = transcribe_guitar_yourmt3(
                        guitar_mono,
                        sr=SAMPLE_RATE,
                        device=device,
                        bsz=ymt3_bsz,
                        isolated_guitar_stem=True,
                    )
                atomic_write_json(ymt3_notes, cache_dir / "ymt3_cache" / f"{sid}.json")
                del guitar_mono
            except Exception as exc:
                log.warning("SKIP [Clean/YourMT3+] %s: %s", sid, exc)
                failed_map[sid] = f"clean_yourmt3: {exc}"[:240]
                atomic_write_json(failed_map, failed_path)
                succeeded.discard(sid)
                stats["failed"] += 1

        if not dry_run and ymt3_queue:
            unload_yourmt3()
            gc.collect()

        stats["processed"] = len(succeeded)

    return stats


# ---------------------------------------------------------------------------
# 5. Orchestrator & CLI
# ---------------------------------------------------------------------------

def prepare_cloud_cache(
    *,
    catalog_path: Path,
    splits_path: Path,
    songs_root: Path,
    cache_dir: Path,
    sep_count: int = 1350,
    overlap: int = 2,
    mini_batch: int = 16,
    sep_batch_size: int = 2,
    ymt3_bsz: int = 16,
    clean_run_drumsep: bool = True,
    mode: str = "both",
    compressed_npz: bool = False,
    only_present_songs: bool = False,
    cpu_workers: int = -1,
    max_songs: int | None = None,
    retry_failed: bool = False,
    recompute_plan: bool = False,
    dry_run: bool = False,
    seed: int = 20261214,
) -> dict[str, Any]:
    """Run hybrid cache preparation with strict per-song auto-resume."""
    t0 = time.perf_counter()
    if mode not in ("both", "drums", "guitar"):
        raise ValueError(f"Unsupported mode: {mode!r} (expected both, drums, or guitar)")
    cache_dir = Path(cache_dir)
    for sub in ("drums", "guitar", "guitar_sep", "residuals", "ymt3_cache"):
        (cache_dir / sub).mkdir(parents=True, exist_ok=True)

    device = "cpu" if dry_run else ("cuda" if __import__("torch").cuda.is_available() else "cpu")
    hw = configure_cuda_speed(device)
    if cpu_workers < 0:
        cpu_workers = 0 if dry_run else min(6, max(2, (os.cpu_count() or 4) - 2))

    catalog = json.loads(Path(catalog_path).read_text(encoding="utf-8"))
    splits_doc = json.loads(Path(splits_path).read_text(encoding="utf-8"))

    plan_path = cache_dir / "hybrid_plan.json"
    if plan_path.is_file() and not recompute_plan:
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
    else:
        plan = build_hybrid_separation_plan(catalog, splits_doc, target_sep_songs=sep_count, seed=seed)
        atomic_write_json(plan, plan_path)

    id_to_split = {
        sid: sp_name
        for sp_name, sids in (splits_doc.get("splits") or {}).items()
        for sid in sids
    }
    by_id = {
        s["id"]: dict(s, split=id_to_split.get(s["id"], s.get("split", "train")))
        for s in catalog.get("songs", [])
    }

    failed_path = cache_dir / "failed_songs.json"
    failed_map: dict[str, str] = (
        json.loads(failed_path.read_text(encoding="utf-8")) if failed_path.is_file() and not retry_failed else {}
    )
    if retry_failed and failed_path.is_file():
        atomic_write_json({}, failed_path)

    sep_entries = [by_id[sid] for sid in plan["separated_ids"] if sid in by_id and sid not in failed_map]
    clean_entries = [by_id[sid] for sid in plan["clean_ids"] if sid in by_id and sid not in failed_map]
    if only_present_songs:
        sr_path = Path(songs_root)
        def _is_present(e: dict[str, Any]) -> bool:
            return (sr_path / e["id"]).is_dir() or (sr_path / e.get("rel_song_dir", "")).is_dir()
        sep_entries = [e for e in sep_entries if _is_present(e)]
        clean_entries = [e for e in clean_entries if _is_present(e)]

    if max_songs is not None and max_songs > 0:
        half = max(1, max_songs // 2)
        sep_entries = sep_entries[:half]
        clean_entries = clean_entries[: max(0, max_songs - len(sep_entries))]

    tot_processed = 0
    tot_skipped = 0
    tot_failed = 0

    print(
        f"[V12 Cloud Cache] device={hw['gpu_name']} | mode={mode} | dry_run={dry_run} | "
        f"sep_tier={len(sep_entries)} | clean_tier={len(clean_entries)} | overlap={overlap} | cpu_workers={cpu_workers}",
        flush=True,
    )

    # 1. Process separated tier
    for i in range(0, len(sep_entries), max(1, int(mini_batch))):
        mb = sep_entries[i : i + max(1, int(mini_batch))]
        is_last_sep = (i + len(mb)) >= len(sep_entries)
        st = _process_separated_mini_batch(
            mb,
            songs_root,
            cache_dir,
            overlap=overlap,
            sep_batch_size=sep_batch_size,
            ymt3_bsz=ymt3_bsz,
            device=device,
            dry_run=dry_run,
            failed_map=failed_map,
            failed_path=failed_path,
            mode=mode,
            compressed_npz=compressed_npz,
            cpu_workers=cpu_workers,
            keep_drumsep_loaded=(mode == "drums" and is_last_sep and bool(clean_entries)),
        )
        tot_processed += st["processed"]
        tot_skipped += st["skipped"]
        tot_failed += st["failed"]
        if not dry_run:
            elapsed = time.perf_counter() - t0
            print(
                f"  [sep] {min(len(sep_entries), i + len(mb))}/{len(sep_entries)} "
                f"(new={tot_processed}, skip={tot_skipped}, fail={tot_failed}, elapsed={format_duration(elapsed)})",
                flush=True,
            )

    # 2. Process clean-stem tier (keep MDX23C-DrumSep resident across mini-batches in drums-only mode!)
    for i in range(0, len(clean_entries), max(1, int(mini_batch))):
        mb = clean_entries[i : i + max(1, int(mini_batch))]
        is_last_clean = (i + len(mb)) >= len(clean_entries)
        st = _process_clean_mini_batch(
            mb,
            songs_root,
            cache_dir,
            clean_run_drumsep=clean_run_drumsep,
            overlap=overlap,
            sep_batch_size=sep_batch_size,
            ymt3_bsz=ymt3_bsz,
            device=device,
            dry_run=dry_run,
            failed_map=failed_map,
            failed_path=failed_path,
            mode=mode,
            compressed_npz=compressed_npz,
            cpu_workers=cpu_workers,
            keep_drumsep_loaded=(mode == "drums" and not is_last_clean),
        )
        tot_processed += st["processed"]
        tot_skipped += st["skipped"]
        tot_failed += st["failed"]
        if not dry_run:
            elapsed = time.perf_counter() - t0
            print(
                f"  [clean] {min(len(clean_entries), i + len(mb))}/{len(clean_entries)} "
                f"(new={tot_processed}, skip={tot_skipped}, fail={tot_failed}, elapsed={format_duration(elapsed)})",
                flush=True,
            )

    # Final manifest summarizing available cached artifacts
    n_drums_npz = len(list((cache_dir / "drums").glob("*.npz")))
    n_guitar_npz = len(list((cache_dir / "guitar").glob("*.npz")))
    n_guitar_sep = len(list((cache_dir / "guitar_sep").glob("*.ogg")))
    n_ymt3 = len(list((cache_dir / "ymt3_cache").glob("*.json")))
    n_res_ng = len(list((cache_dir / "residuals").glob("*_non_guitar.ogg")))
    n_res_nd = len(list((cache_dir / "residuals").glob("*_non_drums.ogg")))

    summary = {
        "created_at": time.time(),
        "mode": str(mode),
        "dry_run": bool(dry_run),
        "device": hw,
        "cache_dir": str(cache_dir),
        "songs_root": str(songs_root),
        "overlap": int(overlap),
        "plan_n_separated": int(plan["n_separated"]),
        "plan_n_clean_stem": int(plan["n_clean_stem"]),
        "processed_this_run": tot_processed,
        "skipped_auto_resume": tot_skipped,
        "failed_this_run": tot_failed,
        "total_failed_recorded": len(failed_map),
        "artifacts": {
            "drums_npz": n_drums_npz,
            "guitar_npz": n_guitar_npz,
            "guitar_sep_ogg": n_guitar_sep,
            "ymt3_json": n_ymt3,
            "residuals_non_guitar_ogg": n_res_ng,
            "residuals_non_drums_ogg": n_res_nd,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    atomic_write_json(summary, cache_dir / "cache_manifest.json")
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    ap = argparse.ArgumentParser(
        description="Prepare hybrid V12 float16 features + YourMT3+ cache on Cloud GPU (RTX 4090 / 5090)."
    )
    ap.add_argument("--songs-root", type=Path, required=True, help="Unpacked cloud shards dir or local songs root")
    ap.add_argument("--cache-dir", type=Path, required=True, help="Output directory for float16 cache & ymt3_cache")
    ap.add_argument("--catalog", type=Path, default=DATA_DIR / "v12" / "v12_catalog.json")
    ap.add_argument("--splits", type=Path, default=DATA_DIR / "v12" / "v12_splits.json")
    ap.add_argument("--sep-count", type=int, default=1350, help="Stratified songs separated via BS-Roformer+MelGuitar+DrumSep")
    ap.add_argument("--overlap", type=int, default=2, help="MDXC overlap for BS-Roformer, Mel-Guitar & DrumSep")
    ap.add_argument("--mini-batch", type=int, default=16, help="Songs per resident-GPU pass")
    ap.add_argument("--sep-batch-size", type=int, default=2, help="Internal MDXC chunk batch size on RTX 4090")
    ap.add_argument("--ymt3-bsz", type=int, default=16, help="YourMT3+ inference batch size on RTX 4090")
    ap.add_argument(
        "--mode",
        choices=("both", "drums", "guitar"),
        default="both",
        help="Cache scope: both (default), drums (skip Mel-Guitar & YourMT3+), or guitar (skip BS-Roformer/DrumSep)",
    )
    ap.add_argument("--no-clean-drumsep", action="store_true", help="Skip MDX23C-DrumSep on clean-stem drums.ogg")
    ap.add_argument("--compressed-npz", action="store_true", help="Save drums .npz with lossless zlib compression (~21% smaller)")
    ap.add_argument("--only-present-songs", action="store_true", help="Only process songs currently unpacked in --songs-root (shard streaming)")
    ap.add_argument("--cpu-workers", type=int, default=-1, help="Async CPU threads for Mel/CQT/NPZ saves (-1 = auto, 0 = sync)")
    ap.add_argument("--max-songs", type=int, default=None, help="Optional cap on songs processed (testing/waves)")
    ap.add_argument("--retry-failed", action="store_true", help="Clear failed_songs.json and retry failed songs")
    ap.add_argument("--recompute-plan", action="store_true", help="Regenerate hybrid_plan.json")
    ap.add_argument("--dry-run", action="store_true", help="Fast CPU-only smoke mode (zero heavy GPU models)")
    ap.add_argument("--seed", type=int, default=20261214)
    args = ap.parse_args()

    summary = prepare_cloud_cache(
        catalog_path=args.catalog,
        splits_path=args.splits,
        songs_root=args.songs_root,
        cache_dir=args.cache_dir,
        sep_count=args.sep_count,
        overlap=args.overlap,
        mini_batch=args.mini_batch,
        sep_batch_size=args.sep_batch_size,
        ymt3_bsz=args.ymt3_bsz,
        clean_run_drumsep=not args.no_clean_drumsep,
        mode=args.mode,
        compressed_npz=args.compressed_npz,
        only_present_songs=args.only_present_songs,
        cpu_workers=int(args.cpu_workers),
        max_songs=args.max_songs,
        retry_failed=args.retry_failed,
        recompute_plan=args.recompute_plan,
        dry_run=args.dry_run,
        seed=args.seed,
    )
    print("\n=== V12 Cloud Cache Preparation Summary ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
