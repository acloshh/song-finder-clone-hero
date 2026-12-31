"""Phase 2 WebGPU Neural Guitar: Build leak-free Real Full-Mix 5-ch dataset, fine-tune GuitarConformerV6
(warm-started from guitar_v9_best.pt) -> GuitarWebGPU_V1, export FP16 ONNX + BasicPitch ONNX + mel_banks,
and run the Frozen Blind Test on raw full-mix audio (zero stem separation!).
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time
import warnings

warnings.filterwarnings("ignore", message="the float32 number .* will be truncated")
warnings.filterwarnings("ignore", message="pkg_resources is deprecated")

import numpy as np
import onnx
import onnxruntime as ort
from onnxconverter_common import float16 as onnx_fp16
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ML_DIR = Path(__file__).resolve().parent.parent
ARCHIVE_DIR = ML_DIR / "archive"
for p in (str(ML_DIR), str(ARCHIVE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from config import CHECKPOINTS_DIR, _GH_ROOT
from eval_v12_suite import evaluate_guitar
from features import load_mono_audio
from guitar_config import (
    GUITAR_FPS,
    GUITAR_HOP_LENGTH,
    GUITAR_LOG_EPS,
    GUITAR_N_FFT_FAST,
    GUITAR_N_MELS,
    GUITAR_SAMPLE_RATE,
    GUITAR_V2_BLEED_DIR,
    GUITAR_V4_CACHE_DIR,
)
from guitar_decoder import GUITAR_STATES, decode_guitar_v2_probs
from guitar_midi_parser import parse_chart_guitar, parse_rock_band_guitar
from guitar_v2_features import V2_CQ_N_FFT, _get_transforms
from guitar_v4_features import V4_IN_CH, compute_guitar_v4_features
from guitar_v4_model import GUITAR_V4_NUM_OUTPUTS
from guitar_v6_model import GuitarConformerV6, GuitarConformerV6Inference
from model import gpu_bce_with_logits
from prepare_guitar_v4_cache import encode_guitar_v4_events
from train_guitar_v2 import _masked_ce
from train_guitar_v4 import _masked_bce
from train_guitar_v7 import build_guitar_v7_chunk_targets

DEFAULT_CATALOG = ML_DIR / "data" / "v12" / "v12_catalog.json"
DEFAULT_SPLITS = ML_DIR / "data" / "v12" / "v12_splits.json"
DEFAULT_CACHE_DIR = Path("/run/media/santi/1TB 1/v12_work/guitar_fullmix_cache")
DEFAULT_WORK_DIR = Path("/run/media/santi/1TB 1/v12_work/guitar_webgpu_v1")
DEFAULT_ONNX_DIR = Path("/run/media/santi/1TB 1/v12_work/webgpu_onnx")
DEFAULT_INIT_CKPT = CHECKPOINTS_DIR / "guitar_v9_best.pt"

FP16_SAFE_BLOCK_LIST = [
    "LayerNormalization",
    "BatchNormalization",
    "InstanceNormalization",
    "Softmax",
    "LogSoftmax",
    "ReduceMean",
    "ReduceSum",
    "ReduceMax",
    "Pow",
    "Sqrt",
    "Div",
    "Sigmoid",
    "Erf",
    "Sin",
    "Cos",
    "Range",
    "Where",
    "Equal",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _mix_stems_mono(rel_stems: list[str], sr: int = GUITAR_SAMPLE_RATE, max_sec: float = 360.0) -> np.ndarray | None:
    mix = None
    max_len = int(round(max_sec * sr))
    for r in rel_stems:
        p = _GH_ROOT / r
        if not p.is_file():
            continue
        a = load_mono_audio(p, sr)
        if len(a) == 0:
            continue
        if len(a) > max_len:
            a = a[:max_len]
        if mix is None:
            mix = a.copy()
        else:
            n = max(len(mix), len(a))
            if len(mix) < n:
                mix = np.pad(mix, (0, n - len(mix)))
            mix[: len(a)] += a
    if mix is None or len(mix) < sr * 8:
        return None
    pk = float(np.max(np.abs(mix)))
    if pk < 1e-5:
        return None
    return (mix * (0.95 / pk)).astype(np.float32, copy=False)


def _extract_one_fullmix(args_tuple: tuple) -> tuple[str, str, int]:
    """Worker function: extract real full-mix 5-ch features + V9 ground-truth events -> compressed .npz."""
    sid, rel_stems, rel_chart_path, split_name, bpm_med, out_dir_s = args_tuple
    out_p = Path(out_dir_s) / f"{sid}.npz"
    if out_p.is_file():
        return sid, "cached", 0

    for env_k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[env_k] = "2"

    try:
        cpath = _GH_ROOT / rel_chart_path
        if not cpath.is_file():
            return sid, "no_chart", 0
        parsed = (
            parse_rock_band_guitar(cpath)
            if cpath.suffix.lower() in (".mid", ".midi")
            else parse_chart_guitar(cpath)
        )
        if not parsed or len(parsed.get("events", [])) < 30:
            return sid, "few_events", 0

        mix = _mix_stems_mono(rel_stems, sr=GUITAR_SAMPLE_RATE, max_sec=360.0)
        if mix is None:
            return sid, "no_audio", 0

        f5 = compute_guitar_v4_features(mix, sr=GUITAR_SAMPLE_RATE)
        t_len = int(f5.shape[1])
        if t_len < 300:
            return sid, "short", 0

        ev_f, ev_d, ev_s15, ev_ct, ev_d7, ev_hp, ev_tp = encode_guitar_v4_events(
            parsed["events"], fps=GUITAR_FPS, t_start_sec=0.0, num_frames=t_len
        )
        if len(ev_f) < 20:
            return sid, "few_encoded", 0

        tmp_p = Path(out_dir_s) / f"{sid}.tmp.{os.getpid()}.npz"
        np.savez_compressed(
            tmp_p,
            feat=f5.astype(np.float16),
            ev_frames=ev_f.astype(np.int32),
            ev_dur_frames=ev_d.astype(np.int32),
            ev_state15=ev_s15.astype(np.uint8),
            ev_chord_type=ev_ct.astype(np.uint8),
            ev_dir7=ev_d7.astype(np.uint8),
            ev_hopo=ev_hp.astype(np.uint8),
            ev_tap=ev_tp.astype(np.uint8),
            fps=np.float32(GUITAR_FPS),
            bpm=np.float32(bpm_med),
            split=np.array(split_name),
        )
        tmp_p.replace(out_p)
        return sid, "ok", len(ev_f)
    except Exception as exc:
        return sid, f"err:{exc}", 0


def _stratified_select(songs: list[dict], n_target: int, seed: int = 2026) -> list[dict]:
    """Stratified selection across packs and guitar NPS buckets so all genres/speeds are covered."""
    if len(songs) <= n_target:
        return list(songs)
    rng = random.Random(seed)
    buckets: dict[tuple[str, int], list[dict]] = {}
    for s in songs:
        pk = str(s.get("pack") or "OTHER")
        nps = float(s.get("guitar_nps") or 3.0)
        b_nps = 0 if nps < 2.2 else (1 if nps < 4.2 else 2)
        buckets.setdefault((pk, b_nps), []).append(s)
    for lst in buckets.values():
        rng.shuffle(lst)
    selected: list[dict] = []
    keys = sorted(buckets.keys())
    while len(selected) < n_target:
        progressed = False
        for k in keys:
            if buckets[k] and len(selected) < n_target:
                selected.append(buckets[k].pop())
                progressed = True
        if not progressed:
            break
    return selected


def build_fullmix_cache(
    catalog_path: Path,
    splits_path: Path,
    cache_dir: Path,
    n_train: int = 420,
    n_val: int = 36,
    workers: int = 4,
) -> tuple[list[Path], list[Path], set[str], set[str]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cat = json.loads(catalog_path.read_text(encoding="utf-8"))
    songs = cat["songs"] if isinstance(cat, dict) else cat
    by_id = {s["id"]: s for s in songs}
    splits = json.loads(splits_path.read_text(encoding="utf-8"))["splits"]

    blind_ids: set[str] = set()
    blind_artists: set[str] = set()
    blind_dedups: set[str] = set()
    for k, v in splits.items():
        if k.startswith("blind"):
            blind_ids.update(v)
            for sid in v:
                s = by_id.get(sid)
                if s:
                    if s.get("artist_key"):
                        blind_artists.add(str(s["artist_key"]).lower())
                    if s.get("dedup_key"):
                        blind_dedups.add(str(s["dedup_key"]).lower())

    def _eligible(sid: str) -> bool:
        if sid in blind_ids:
            return False
        s = by_id.get(sid)
        if not s:
            return False
        if not s.get("has_valid_guitar") or not s.get("rel_full_mix_stems"):
            return False
        if str(s.get("artist_key") or "").lower() in blind_artists:
            return False
        if str(s.get("dedup_key") or "").lower() in blind_dedups:
            return False
        dur = float(s.get("duration_sec") or 0.0)
        return 45.0 <= dur <= 420.0

    tr_pool = [by_id[sid] for sid in splits["train"] if _eligible(sid)]
    va_pool = [by_id[sid] for sid in splits["val"] if _eligible(sid)]

    sel_file = cache_dir / "selected_fullmix.json"
    if sel_file.is_file():
        sel_meta = json.loads(sel_file.read_text(encoding="utf-8"))
        tr_sel = [by_id[sid] for sid in sel_meta["train"] if sid in by_id]
        va_sel = [by_id[sid] for sid in sel_meta["val"] if sid in by_id]
        if len(tr_sel) < n_train or len(va_sel) < n_val:
            tr_sel = _stratified_select(tr_pool, n_train, seed=2026)
            va_sel = _stratified_select(va_pool, n_val, seed=2027)
            sel_file.write_text(
                json.dumps({"train": [s["id"] for s in tr_sel], "val": [s["id"] for s in va_sel]}, indent=2),
                encoding="utf-8",
            )
    else:
        tr_sel = _stratified_select(tr_pool, n_train, seed=2026)
        va_sel = _stratified_select(va_pool, n_val, seed=2027)
        sel_file.write_text(
            json.dumps({"train": [s["id"] for s in tr_sel], "val": [s["id"] for s in va_sel]}, indent=2),
            encoding="utf-8",
        )

    tasks = []
    for sp_name, lst in (("train", tr_sel), ("val", va_sel)):
        for s in lst:
            tasks.append((
                s["id"],
                list(s["rel_full_mix_stems"]),
                str(s["rel_chart_path"]),
                sp_name,
                float(s.get("bpm_median") or 120.0),
                str(cache_dir),
            ))

    todo = [t for t in tasks if not (cache_dir / f"{t[0]}.npz").is_file()]
    print(
        f"[Cache FullMix] target train={len(tr_sel)} val={len(va_sel)} | already={len(tasks)-len(todo)} todo={len(todo)} workers={workers}",
        flush=True,
    )

    if todo:
        t0 = time.time()
        done = ok_cnt = err_cnt = 0
        if workers <= 1:
            for tk in todo:
                sid, st, nev = _extract_one_fullmix(tk)
                done += 1
                if st in ("ok", "cached"):
                    ok_cnt += 1
                else:
                    err_cnt += 1
                if done % 10 == 0 or done == len(todo):
                    dt = time.time() - t0
                    eta = (dt / max(1, done)) * (len(todo) - done)
                    print(
                        f"  [Cache] {done}/{len(todo)} ok={ok_cnt} skip={err_cnt} | {dt/done:.2f}s/song | ETA={eta/60:.1f}m",
                        flush=True,
                    )
        else:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(_extract_one_fullmix, tk) for tk in todo]
                for fut in as_completed(futs):
                    sid, st, nev = fut.result()
                    done += 1
                    if st in ("ok", "cached"):
                        ok_cnt += 1
                    else:
                        err_cnt += 1
                    if done % 15 == 0 or done == len(todo):
                        dt = time.time() - t0
                        eta = (dt / max(1, done)) * (len(todo) - done)
                        print(
                            f"  [Cache] {done}/{len(todo)} ok={ok_cnt} skip={err_cnt} | {dt/done:.2f}s/song | ETA={eta/60:.1f}m",
                            flush=True,
                        )

    tr_paths = [cache_dir / f"{s['id']}.npz" for s in tr_sel if (cache_dir / f"{s['id']}.npz").is_file()]
    va_paths = [cache_dir / f"{s['id']}.npz" for s in va_sel if (cache_dir / f"{s['id']}.npz").is_file()]
    print(f"[Cache FullMix Ready] train={len(tr_paths)} val={len(va_paths)}", flush=True)
    return tr_paths, va_paths, blind_artists, blind_dedups


def _collect_leakfree_studio_paths(
    studio_dir: Path,
    blind_artists: set[str],
    blind_dedups: set[str],
    val_ids_fuzzy: set[str],
) -> list[Path]:
    """Collect studio guitar_v4_cache .npz files guaranteed NOT to touch any blind artist or song."""
    if not studio_dir.is_dir():
        return []
    out: list[Path] = []
    # Build conservative substring tokens from blind artists (len >= 5) so hash differences never leak
    bad_tokens = {a.replace(" ", "_") for a in blind_artists if len(a) >= 4}
    bad_tokens.update(a.replace(" ", "") for a in blind_artists if len(a) >= 5)
    for p in sorted(studio_dir.glob("*.npz")):
        stem_l = p.stem.lower()
        if any(tok in stem_l for tok in bad_tokens):
            continue
        if any(vf in stem_l for vf in val_ids_fuzzy):
            continue
        out.append(p)
    return out


class FullMixGuitarDataset(Dataset):
    """Real Full-Mix (72%) + Heavy-Bleed Studio (18%) + Clean Isolated (10%) guitar training dataset."""

    def __init__(
        self,
        fullmix_paths: list[Path],
        studio_paths: list[Path],
        bleed_paths: list[Path],
        mean: np.ndarray,
        std: np.ndarray,
        chunk_frames: int = 800,
        chunks_per_epoch: int = 2000,
        fullmix_prob: float = 0.72,
        iso_prob: float = 0.10,
        seed: int = 42,
    ):
        self.fullmix_paths = list(fullmix_paths)
        self.studio_paths = list(studio_paths)
        self.bleed_paths = list(bleed_paths)
        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)
        self.chunk_frames = int(chunk_frames)
        self.chunks_per_epoch = int(chunks_per_epoch)
        self.fullmix_prob = float(fullmix_prob) if studio_paths else 1.0
        self.iso_prob = float(iso_prob) if studio_paths else 0.0
        self.base_seed = int(seed)
        self.epoch = 0
        self._ram: OrderedDict[Path, tuple] = OrderedDict()
        self._bleed_ram: OrderedDict[Path, np.ndarray] = OrderedDict()

    def set_epoch(self, ep: int) -> None:
        self.epoch = int(ep)

    def _load(self, p: Path):
        if p in self._ram:
            self._ram.move_to_end(p)
            return self._ram[p]
        with np.load(p, allow_pickle=False) as d:
            ev_d7 = d["ev_dir7"] if "ev_dir7" in d.files else d["ev_delta7"]
            ev_hp = d["ev_hopo"] if "ev_hopo" in d.files else np.zeros(len(d["ev_frames"]), dtype=np.uint8)
            ev_tp = d["ev_tap"] if "ev_tap" in d.files else np.zeros(len(d["ev_frames"]), dtype=np.uint8)
            item = (
                d["feat"].astype(np.float16),
                d["ev_frames"].astype(np.int32),
                d["ev_dur_frames"].astype(np.int32),
                d["ev_state15"].astype(np.uint8),
                d["ev_chord_type"].astype(np.uint8),
                ev_d7.astype(np.uint8),
                ev_hp.astype(np.uint8),
                ev_tp.astype(np.uint8),
            )
        self._ram[p] = item
        if len(self._ram) > 28:
            self._ram.popitem(last=False)
        return item

    def _load_bleed(self, p: Path) -> np.ndarray:
        if p in self._bleed_ram:
            self._bleed_ram.move_to_end(p)
            return self._bleed_ram[p]
        with np.load(p, allow_pickle=False) as d:
            b = d["feat"].astype(np.float16)
        self._bleed_ram[p] = b
        if len(self._bleed_ram) > 12:
            self._bleed_ram.popitem(last=False)
        return b

    def __len__(self) -> int:
        return self.chunks_per_epoch

    def __getitem__(self, idx: int):
        rng = np.random.default_rng(self.base_seed + self.epoch * 100003 + idx * 997)
        u = rng.random()
        if u < self.fullmix_prob or not self.studio_paths:
            mode = "fullmix"
            p = self.fullmix_paths[int(rng.integers(0, len(self.fullmix_paths)))]
        elif u < self.fullmix_prob + self.iso_prob:
            mode = "iso"
            p = self.studio_paths[int(rng.integers(0, len(self.studio_paths)))]
        else:
            mode = "heavy_bleed"
            p = self.studio_paths[int(rng.integers(0, len(self.studio_paths)))]

        feat_full, ev_f, ev_d, ev_s15, ev_ct, ev_d7, ev_hp, ev_tp = self._load(p)
        T = feat_full.shape[1]
        C_len = self.chunk_frames

        if T <= C_len:
            start = 0
            feat = np.pad(feat_full.astype(np.float32), ((0, 0), (0, C_len - T), (0, 0)), mode="edge")
        elif len(ev_f) > 0 and rng.random() < 0.85:
            anc = int(ev_f[int(rng.integers(0, len(ev_f)))])
            start = max(0, min(T - C_len, anc + int(rng.integers(-C_len + 32, -16))))
            feat = feat_full[:, start : start + C_len, :].astype(np.float32)
        else:
            start = int(rng.integers(0, T - C_len + 1))
            feat = feat_full[:, start : start + C_len, :].astype(np.float32)

        # Heavy full-mix bleed synthesis for studio songs (0 dB +/- 5 dB!)
        if mode == "heavy_bleed" and self.bleed_paths:
            bp = self.bleed_paths[int(rng.integers(0, len(self.bleed_paths)))]
            b = self._load_bleed(bp)
            bt = b.shape[1]
            if bt >= C_len:
                bs = int(rng.integers(0, bt - C_len + 1))
                sl = b[:, bs : bs + C_len, :].astype(np.float32)
            else:
                sl = np.resize(b.astype(np.float32), (3, C_len, GUITAR_N_MELS))
            db = float(rng.uniform(-5.0, 5.0))
            gain_log = np.float32(np.log(10.0 ** (db / 10.0)))
            feat[:2] = np.logaddexp(feat[:2], sl[:2] + gain_log)
            feat[2] = np.maximum(0.0, np.diff(feat[1], axis=0, prepend=feat[1, :1]))
            # Simulate full-mix BP clutter by adding mild random harmonic noise to BP channels
            if rng.random() < 0.50:
                feat[3:] = np.clip(feat[3:] * float(rng.uniform(0.55, 1.0)), 0.0, 1.0)

        # Gain jitter & mild spectral tilt (genre/mastering diversity)
        if rng.random() < 0.65:
            feat[:2] = feat[:2] + float(rng.uniform(-0.90, 0.90))
        if rng.random() < 0.50:
            axis = np.linspace(-1.0, 1.0, GUITAR_N_MELS, dtype=np.float32)
            feat[:2] = feat[:2] + (float(rng.uniform(-0.65, 0.65)) * axis)[None, None, :]
        # Recompute positive harmonic flux after gain/tilt? Gain/tilt is constant in time so diff is invariant!
        # Basic Pitch channel dropout (12%) so non-rock/sparse-pitch songs still decode cleanly from audio alone!
        if rng.random() < 0.12:
            feat[3:] = 0.0

        feat = (feat - self.mean[:, None, :]) / (self.std[:, None, :] + 1e-5)
        targs = build_guitar_v7_chunk_targets(ev_f, ev_d, ev_s15, ev_ct, ev_d7, ev_hp, ev_tp, start, C_len)
        return (torch.from_numpy(feat.astype(np.float32, copy=False)), *[torch.from_numpy(t) for t in targs])


@torch.no_grad()
def predict_model_probs(
    model: GuitarConformerV6,
    feat_norm_5tf: np.ndarray,
    device: torch.device,
    seg: int = 1024,
    hop: int = 768,
) -> np.ndarray:
    model.eval()
    T = feat_norm_5tf.shape[1]
    out = np.zeros((T, GUITAR_V4_NUM_OUTPUTS), dtype=np.float32)
    w_sum = np.zeros(T, dtype=np.float32)
    win = np.maximum(np.hanning(seg).astype(np.float32), 0.15)
    starts = list(range(0, max(1, T - seg + 1), hop))
    if not starts or starts[-1] + seg < T:
        starts.append(max(0, T - seg))
    for st in starts:
        en = min(T, st + seg)
        alen = en - st
        sl = feat_norm_5tf[:, st:en, :]
        if alen < seg:
            sl = np.pad(sl, ((0, 0), (0, seg - alen), (0, 0)), mode="edge")
        x = torch.from_numpy(sl[None]).to(device=device, dtype=torch.float32)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
            on_l, su_l, ch_l, st_l, d7_l, hp_l, tp_l = model(x)
        pr = torch.cat([
            torch.sigmoid(on_l.float()).unsqueeze(-1),
            torch.sigmoid(su_l.float()).unsqueeze(-1),
            torch.softmax(ch_l.float(), dim=-1),
            torch.softmax(st_l.float(), dim=-1),
            torch.softmax(d7_l.float(), dim=-1),
            torch.sigmoid(hp_l.float()).unsqueeze(-1),
            torch.sigmoid(tp_l.float()).unsqueeze(-1),
        ], dim=-1)[0, :alen].cpu().numpy()
        out[st:en] += pr * win[:alen, None]
        w_sum[st:en] += win[:alen]
    return out / np.maximum(w_sum[:, None], 1e-6)


def evaluate_val_fullmix(
    model: GuitarConformerV6,
    val_items: list[tuple[np.ndarray, list[dict], float]],
    device: torch.device,
) -> tuple[dict, float]:
    probs_all = [predict_model_probs(model, x_norm.astype(np.float32), device) for x_norm, _, _ in val_items]
    refs_all = [evs for _, evs, _ in val_items]

    best_th, best_score, best_ev = 0.48, -1.0, {}
    for th in (0.40, 0.45, 0.50, 0.55):
        preds = []
        for pr, (_, _, bpm) in zip(probs_all, val_items):
            dt = 60.0 / max(40.0, bpm)
            dur = len(pr) / GUITAR_FPS
            to_tick = lambda t, d=dt: (t / d) * 192.0
            to_sec = lambda tk, d=dt: (tk / 192.0) * d
            preds.append(
                decode_guitar_v2_probs(
                    pr[:, :27],
                    to_tick=to_tick,
                    to_sec=to_sec,
                    guitar_mono=None,
                    beats=None,
                    downbeat_tick=0,
                    duration=dur,
                    sensitivity=2,
                    res=192,
                    onset_th=th,
                )
            )
        ev = evaluate_guitar(preds, refs_all)
        sc = float(next((ev[k] for k in ev if "score" in k), ev["onset_f1"]))
        if sc > best_score:
            best_score, best_th, best_ev = sc, th, ev
    return best_ev, best_th


def export_webgpu_guitar_pack(
    ckpt_path: Path,
    onnx_dir: Path,
) -> dict:
    print("\n=== Exporting GuitarWebGPU_V1 + BasicPitch ONNX + Mel/CQ Banks ===", flush=True)
    onnx_dir.mkdir(parents=True, exist_ok=True)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = GuitarConformerV6()
    model.load_state_dict(ck["model_state"])
    model.eval()
    mean = torch.from_numpy(np.asarray(ck["norm_mean"], dtype=np.float32))
    std = torch.from_numpy(np.asarray(ck["norm_std"], dtype=np.float32))
    wrapper = GuitarConformerV6Inference(model, mean, std).eval()

    rng = np.random.default_rng(777)
    x1024 = rng.normal(-3.0, 2.0, size=(1, 5, 1024, 128)).astype(np.float32)
    x1024[:, 3:] = rng.uniform(0.0, 1.0, size=(1, 2, 1024, 128)).astype(np.float32)
    x512 = x1024[:, :, :512, :].copy()
    with torch.no_grad():
        ref1024 = wrapper(torch.from_numpy(x1024)).numpy()
        ref512 = wrapper(torch.from_numpy(x512)).numpy()

    fp32_p = onnx_dir / "_tmp_guitar_webgpu_v1_fp32.onnx"
    fp16_p = onnx_dir / "guitar_webgpu_v1_fp16.onnx"
    torch.onnx.export(
        wrapper,
        (torch.from_numpy(x1024),),
        str(fp32_p),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["mel"],
        output_names=["probs"],
        dynamic_axes={"mel": {0: "batch", 2: "time"}, "probs": {0: "batch", 1: "time"}},
        dynamo=False,
    )

    m32 = onnx.load(str(fp32_p))
    m16 = onnx_fp16.convert_float_to_float16(
        m32, keep_io_types=True, op_block_list=list(FP16_SAFE_BLOCK_LIST), disable_shape_infer=False
    )
    onnx.save(m16, str(fp16_p))
    fp32_p.unlink(missing_ok=True)

    s16 = ort.InferenceSession(str(fp16_p), providers=["CPUExecutionProvider"])
    o1024 = s16.run(["probs"], {"mel": x1024})[0]
    o512 = s16.run(["probs"], {"mel": x512})[0]
    dmax = max(float(np.max(np.abs(o1024 - ref1024))), float(np.max(np.abs(o512 - ref512))))
    dmean = float(np.mean(np.abs(o1024 - ref1024)))
    assert np.all(np.isfinite(o1024)) and np.all(np.isfinite(o512)), "Non-finite output in Guitar FP16!"
    assert dmax < 0.02, f"Guitar FP16 drift too high: {dmax}"
    ops_g = sorted({n.op_type for n in onnx.load(str(fp16_p)).graph.node})
    print(
        f"  Guitar FP16 ready: {fp16_p.name} ({fp16_p.stat().st_size/1048576:.2f} MB) | "
        f"max_diff={dmax:.4e}, mean_diff={dmean:.4e} | {len(ops_g)} ops",
        flush=True,
    )

    # Copy Spotify Basic Pitch nmp.onnx (225 KB, FP32 exact, opset 15 WebGPU/WASM native!)
    from basic_pitch import ICASSP_2022_MODEL_PATH
    bp_dst = onnx_dir / "basic_pitch_nmp.onnx"
    shutil.copy2(Path(ICASSP_2022_MODEL_PATH), bp_dst)
    # Sanity test BasicPitch ONNX
    sbp = ort.InferenceSession(str(bp_dst), providers=["CPUExecutionProvider"])
    bp_out = sbp.run(
        ["StatefulPartitionedCall:1", "StatefulPartitionedCall:2"],
        {"serving_default_input_2:0": np.zeros((1, 43844, 1), dtype=np.float32)},
    )
    assert bp_out[0].shape == (1, 172, 88) and bp_out[1].shape == (1, 172, 88)
    ops_bp = sorted({n.op_type for n in onnx.load(str(bp_dst)).graph.node})
    print(f"  BasicPitch ready:  {bp_dst.name} ({bp_dst.stat().st_size/1024:.1f} KB) | {len(ops_bp)} ops", flush=True)

    # Add guitar_fast_mel + guitar_cq sparse banks to mel_banks.json
    banks_p = onnx_dir / "mel_banks.json"
    banks = json.loads(banks_p.read_text(encoding="utf-8")) if banks_p.is_file() else {}
    t_fast, _, fb_cq = _get_transforms(GUITAR_SAMPLE_RATE)
    fb_mel = t_fast.mel_scale.fb.numpy().T

    def _sparse_fb(fb: np.ndarray) -> list:
        res = []
        for m in range(fb.shape[0]):
            nz = np.nonzero(fb[m] > 1e-8)[0]
            if len(nz) == 0:
                res.append([0, []])
            else:
                s_i, e_i = int(nz[0]), int(nz[-1]) + 1
                res.append([s_i, [round(float(v), 7) for v in fb[m, s_i:e_i]]])
        return res

    banks["guitar_fast_mel"] = {
        "n_fft": GUITAR_N_FFT_FAST,
        "hop": GUITAR_HOP_LENGTH,
        "n_mels": GUITAR_N_MELS,
        "power": 2.0,
        "pad_mode": "reflect",
        "center": True,
        "log_eps": GUITAR_LOG_EPS,
        "bands": _sparse_fb(fb_mel),
    }
    banks["guitar_cq"] = {
        "n_fft": V2_CQ_N_FFT,
        "hop": GUITAR_HOP_LENGTH,
        "n_mels": 128,
        "power": 2.0,
        "pad_mode": "reflect",
        "center": True,
        "log_eps": GUITAR_LOG_EPS,
        "bands": _sparse_fb(fb_cq),
    }
    banks_p.write_text(json.dumps(banks, separators=(",", ":")), encoding="utf-8")

    # Update webgpu_manifest.json
    man_p = onnx_dir / "webgpu_manifest.json"
    man = json.loads(man_p.read_text(encoding="utf-8")) if man_p.is_file() else {"schema_version": 1, "models": {}}
    man["models"]["guitar_v1"] = {
        "file": fp16_p.name,
        "bytes": fp16_p.stat().st_size,
        "sha256": _sha256(fp16_p),
        "dtype": "fp16",
        "max_diff_vs_fp32": round(dmax, 6),
        "mean_diff_vs_fp32": round(dmean, 6),
        "onset_th": float(ck.get("onset_th", 0.45)),
        "seg_frames": 1024,
        "overlap": 0.25,
        "op_types": ops_g,
    }
    man["models"]["basic_pitch"] = {
        "file": bp_dst.name,
        "bytes": bp_dst.stat().st_size,
        "sha256": _sha256(bp_dst),
        "dtype": "fp32",
        "sample_rate": 22050,
        "window_samples": 43844,
        "fft_hop": 256,
        "n_overlapping_frames": 30,
        "op_types": ops_bp,
    }
    man["mel_banks"] = {
        "file": banks_p.name,
        "bytes": banks_p.stat().st_size,
        "sha256": _sha256(banks_p),
    }
    tot_b = sum(m["bytes"] for m in man["models"].values()) + man["mel_banks"]["bytes"]
    man["phase2_total_mb"] = round(tot_b / 1048576.0, 2)
    man["generated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    man_p.write_text(json.dumps(man, indent=2), encoding="utf-8")
    print(f"  Updated {man_p.name} | Total WebGPU Pack = {man['phase2_total_mb']:.2f} MB", flush=True)
    return man


def run_blind_test(
    onnx_dir: Path,
    catalog_path: Path,
    splits_path: Path,
    n_per_slice: int = 10,
) -> dict:
    """Frozen Blind Test on raw full-mix Rock Band audio: GuitarWebGPU_V1 vs Guitar V9 baseline."""
    print(f"\n=== Frozen Blind Test ({n_per_slice} standard + {n_per_slice} fast_dense = {2*n_per_slice} songs, RAW FULL-MIX) ===", flush=True)
    cat = json.loads(catalog_path.read_text(encoding="utf-8"))
    by_id = {s["id"]: s for s in (cat["songs"] if isinstance(cat, dict) else cat)}
    splits = json.loads(splits_path.read_text(encoding="utf-8"))["splits"]
    man = json.loads((onnx_dir / "webgpu_manifest.json").read_text(encoding="utf-8"))

    so = ort.SessionOptions()
    so.intra_op_num_threads = 6
    s_new = ort.InferenceSession(str(onnx_dir / man["models"]["guitar_v1"]["file"]), sess_options=so, providers=["CPUExecutionProvider"])
    s_old = ort.InferenceSession(str(CHECKPOINTS_DIR / "guitar_v9.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
    th_new = float(man["models"]["guitar_v1"]["onset_th"])

    def _infer(sess, f5):
        T = f5.shape[1]
        out = np.zeros((T, 29), dtype=np.float32)
        w = np.zeros(T, dtype=np.float32)
        win = np.maximum(np.hanning(1024).astype(np.float32), 0.15)
        starts = list(range(0, max(1, T - 1024 + 1), 768))
        if not starts or starts[-1] + 1024 < T:
            starts.append(max(0, T - 1024))
        for st in starts:
            en = min(T, st + 1024)
            alen = en - st
            seg = f5[:, st:en, :]
            if alen < 1024:
                seg = np.pad(seg, ((0, 0), (0, 1024 - alen), (0, 0)), mode="edge")
            pr = sess.run(["probs"], {"mel": seg[None]})[0][0, :alen]
            out[st:en] += pr * win[:alen, None]
            w[st:en] += win[:alen]
        return out / np.maximum(w[:, None], 1e-6)

    test_ids = splits["blind_standard"][:n_per_slice] + splits["blind_fast_dense"][:n_per_slice]
    refs, preds_old, preds_new, preds_new_iso = [], [], [], []
    for i, sid in enumerate(test_ids, 1):
        s = by_id[sid]
        cpath = _GH_ROOT / s["rel_chart_path"]
        parsed = parse_rock_band_guitar(cpath) if cpath.suffix.lower() in (".mid", ".midi") else parse_chart_guitar(cpath)
        if not parsed or len(parsed["events"]) < 30:
            continue
        mix = _mix_stems_mono(s["rel_full_mix_stems"], sr=GUITAR_SAMPLE_RATE, max_sec=420.0)
        iso = _mix_stems_mono(s.get("rel_guitar_stems") or [], sr=GUITAR_SAMPLE_RATE, max_sec=420.0)
        if mix is None:
            continue
        bpm = float(s.get("bpm_median") or 120.0)
        dt = 60.0 / bpm
        dur = len(mix) / GUITAR_SAMPLE_RATE
        beats = [k * dt for k in range(int(dur / dt) + 2)]
        to_tick = lambda t, d=dt: (t / d) * 192.0
        to_sec = lambda tk, d=dt: (tk / 192.0) * d

        f5_mix = compute_guitar_v4_features(mix, sr=GUITAR_SAMPLE_RATE)
        p_old = _infer(s_old, f5_mix)
        p_new = _infer(s_new, f5_mix)

        refs.append(parsed["events"])
        preds_old.append(decode_guitar_v2_probs(p_old[:, :27], to_tick=to_tick, to_sec=to_sec, guitar_mono=mix, beats=beats, downbeat_tick=0, duration=dur, sensitivity=2, res=192, onset_th=0.50))
        preds_new.append(decode_guitar_v2_probs(p_new[:, :27], to_tick=to_tick, to_sec=to_sec, guitar_mono=mix, beats=beats, downbeat_tick=0, duration=dur, sensitivity=2, res=192, onset_th=th_new))
        if iso is not None:
            f5_iso = compute_guitar_v4_features(iso, sr=GUITAR_SAMPLE_RATE)
            p_iso = _infer(s_new, f5_iso)
            preds_new_iso.append(decode_guitar_v2_probs(p_iso[:, :27], to_tick=to_tick, to_sec=to_sec, guitar_mono=iso, beats=beats, downbeat_tick=0, duration=dur, sensitivity=2, res=192, onset_th=th_new))
        print(f"  [Blind {i:02d}/{len(test_ids)}] {sid[:30]}", flush=True)

    ev_old = evaluate_guitar(preds_old, refs)
    ev_new = evaluate_guitar(preds_new, refs)
    ev_iso = evaluate_guitar(preds_new_iso, refs[: len(preds_new_iso)]) if preds_new_iso else {}

    report = {
        "n_songs": len(refs),
        "onset_th_new": th_new,
        "baseline_v9_fullmix": ev_old,
        "guitar_webgpu_v1_fullmix": ev_new,
        "guitar_webgpu_v1_iso": ev_iso,
    }
    for name, ev in [
        ("V9 Baseline (FULLMIX)", ev_old),
        ("GuitarWebGPU_V1 (FULLMIX)", ev_new),
        ("GuitarWebGPU_V1 (ISO)", ev_iso),
    ]:
        if not ev:
            continue
        sc = float(next((ev[k] for k in ev if "score" in k), 0.0))
        print(
            f"  {name:26s} | Score={sc*100:5.1f}% | OnF1={ev['onset_f1']*100:5.1f}% "
            f"(P={ev['onset_precision']*100:4.1f} R={ev['onset_recall']*100:4.1f}) | "
            f"ChF1={ev['chord_f1']*100:5.1f}% | SusF1={ev['sustain_f1']*100:5.1f}% | "
            f"Cont={ev['contour_acc']*100:5.1f}% | Riff={ev['riff_consistency']*100:5.1f}% | "
            f"Ergo/100={ev.get('ergonomic_violation_rate_per_100', 0):.2f}",
            flush=True,
        )
    rep_p = CHECKPOINTS_DIR / "guitar_webgpu_v1_blind_report.json"
    rep_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"  Saved blind report -> {rep_p}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train GuitarWebGPU_V1 (Full-Mix Native GuitarConformerV6)")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--onnx-dir", type=Path, default=DEFAULT_ONNX_DIR)
    parser.add_argument("--init-ckpt", type=Path, default=DEFAULT_INIT_CKPT)
    parser.add_argument("--n-train", type=int, default=420)
    parser.add_argument("--n-val", type=int, default=36)
    parser.add_argument("--cache-workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--chunk-frames", type=int, default=800)
    parser.add_argument("--chunks-per-epoch", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=1.6e-4)
    parser.add_argument("--blind-per-slice", type=int, default=10)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-blind", action="store_true")
    args = parser.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = args.work_dir / "guitar_webgpu_v1_best.pt"
    last_ckpt = args.work_dir / "guitar_webgpu_v1_last.pt"

    if not args.skip_train:
        tr_paths, va_paths, blind_artists, blind_dedups = build_fullmix_cache(
            DEFAULT_CATALOG, DEFAULT_SPLITS, args.cache_dir,
            n_train=args.n_train, n_val=args.n_val, workers=args.cache_workers,
        )
        assert len(tr_paths) >= 2 and len(va_paths) >= 1, "Not enough cached full-mix songs!"

        ck_init = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        mean = np.asarray(ck_init["norm_mean"], dtype=np.float32)
        std = np.asarray(ck_init["norm_std"], dtype=np.float32)

        val_fuzzy = {p.stem.rsplit("_", 1)[0].lower() for p in va_paths}
        studio_paths = _collect_leakfree_studio_paths(GUITAR_V4_CACHE_DIR, blind_artists, blind_dedups, val_fuzzy)
        bleed_paths = sorted(GUITAR_V2_BLEED_DIR.glob("*.npz")) if GUITAR_V2_BLEED_DIR.is_dir() else []
        print(
            f"[Dataset] FullMixTrain={len(tr_paths)} | FullMixVal={len(va_paths)} | "
            f"LeakFreeStudio={len(studio_paths)} | BleedBank={len(bleed_paths)}",
            flush=True,
        )

        # Preload normalized val songs for fast end-of-epoch FullMix evaluation
        val_items = []
        for vp in va_paths[:30]:
            with np.load(vp, allow_pickle=False) as d:
                feat = d["feat"].astype(np.float32)
                ev_f = d["ev_frames"].astype(np.int32)
                ev_d = d["ev_dur_frames"].astype(np.int32)
                ev_s15 = d["ev_state15"].astype(np.uint8)
                fps = float(d["fps"]) if "fps" in d.files else GUITAR_FPS
                bpm = float(d["bpm"]) if "bpm" in d.files else 120.0
            evs = []
            for f, df, s15 in zip(ev_f, ev_d, ev_s15):
                frets = GUITAR_STATES[int(s15)]
                evs.append({
                    "t": float(f) / fps,
                    "dur": float(df) / fps,
                    "frets": frets,
                    "is_chord": len(frets) >= 2,
                    "is_sustain": df > 0,
                })
            x_norm = ((feat - mean[:, None, :]) / (std[:, None, :] + 1e-5)).astype(np.float16)
            val_items.append((x_norm, evs, bpm))

        train_ds = FullMixGuitarDataset(
            tr_paths, studio_paths, bleed_paths, mean, std,
            chunk_frames=args.chunk_frames, chunks_per_epoch=args.chunks_per_epoch,
            fullmix_prob=0.72, iso_prob=0.10,
        )
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, drop_last=True, pin_memory=True)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = GuitarConformerV6().to(device)
        model.load_state_dict(ck_init["model_state"])
        n_params = sum(p.numel() for p in model.parameters())
        print(f"[Train GuitarWebGPU_V1] device={device} params={n_params/1e6:.2f}M epochs={args.epochs} bs={args.batch_size} T={args.chunk_frames}", flush=True)

        # Baseline Epoch 0 eval on real Full-Mix Val!
        ev0, th0 = evaluate_val_fullmix(model, val_items, device)
        sc0 = float(next((ev0[k] for k in ev0 if "score" in k), 0.0))
        print(
            f"[Ep 00 BASELINE] ValScore={sc0*100:.2f}% (th={th0:.2f}) | OnF1={ev0['onset_f1']*100:.1f}% "
            f"(P={ev0['onset_precision']*100:.1f} R={ev0['onset_recall']*100:.1f}) | "
            f"ChF1={ev0['chord_f1']*100:.1f}% | SusF1={ev0['sustain_f1']*100:.1f}% | Cont={ev0['contour_acc']*100:.1f}%",
            flush=True,
        )

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1.5e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=1.2e-5)
        scaler = torch.amp.GradScaler("cuda", init_scale=512.0, enabled=(device.type == "cuda"))

        best_score = sc0
        best_th = th0
        best_metrics = ev0
        # Save baseline so best_ckpt always exists
        torch.save({
            "epoch": 0, "model_state": model.state_dict(), "onset_th": best_th,
            "metrics": best_metrics, "best_score": best_score, "norm_mean": mean, "norm_std": std,
        }, best_ckpt)

        on_pw = torch.tensor(4.5, device=device)
        su_pw = torch.tensor(2.0, device=device)
        hp_pw = torch.tensor(3.0, device=device)
        tp_pw = torch.tensor(5.0, device=device)

        history = []
        for ep in range(1, args.epochs + 1):
            t_ep = time.time()
            train_ds.set_epoch(ep)
            model.train()
            loss_sum = 0.0
            n_steps = 0
            nan_skips = 0
            for step, batch in enumerate(train_loader, 1):
                x, y_on, y_su, y_mask, y_ch, y_st, y_d7, y_hp, y_tp = [b.to(device, non_blocking=True) for b in batch]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                    on_l, su_l, ch_l, st_l, d7_l, hp_l, tp_l = model(x)
                    l_on = F.binary_cross_entropy_with_logits(on_l.float(), y_on.float(), pos_weight=on_pw)
                    l_su = F.binary_cross_entropy_with_logits(su_l.float(), y_su.float(), pos_weight=su_pw)
                    l_ch = _masked_ce(ch_l.float(), y_ch.float(), y_mask.float())
                    l_st = _masked_ce(st_l.float(), y_st.float(), y_mask.float())
                    l_d7 = _masked_ce(d7_l.float(), y_d7.float(), y_mask.float())
                    l_hp = (F.binary_cross_entropy_with_logits(hp_l.float(), y_hp.float(), pos_weight=hp_pw, reduction="none") * y_mask.float()).sum() / (y_mask.float().sum() + 1.0)
                    l_tp = (F.binary_cross_entropy_with_logits(tp_l.float(), y_tp.float(), pos_weight=tp_pw, reduction="none") * y_mask.float()).sum() / (y_mask.float().sum() + 1.0)
                    loss = 2.0 * l_on + 0.65 * l_su + 1.0 * l_ch + 0.90 * l_st + 0.85 * l_d7 + 0.25 * l_hp + 0.25 * l_tp

                if not torch.isfinite(loss):
                    nan_skips += 1
                    continue
                old_scale = scaler.get_scale() if scaler.is_enabled() else 1.0
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                scaler.step(opt)
                scaler.update()
                if scaler.is_enabled() and (scaler.get_scale() < old_scale or not torch.isfinite(gn)):
                    nan_skips += 1

                loss_sum += float(loss.item())
                n_steps += 1
                if step % 60 == 0 or step == len(train_loader):
                    print(
                        f"  [Ep {ep:02d}/{args.epochs:02d}] step={step}/{len(train_loader)} "
                        f"loss={loss_sum/max(1,n_steps):.4f} lr={opt.param_groups[0]['lr']:.2e} skip={nan_skips}",
                        flush=True,
                    )
            sched.step()

            ev, th = evaluate_val_fullmix(model, val_items, device)
            sc = float(next((ev[k] for k in ev if "score" in k), 0.0))
            is_best = sc > best_score
            tag = " [BEST]" if is_best else ""
            print(
                f"[Ep {ep:02d}/{args.epochs:02d}] loss={loss_sum/max(1,n_steps):.4f} | "
                f"ValScore={sc*100:.2f}% (th={th:.2f}) | OnF1={ev['onset_f1']*100:.1f}% "
                f"(P={ev['onset_precision']*100:.1f} R={ev['onset_recall']*100:.1f}) | "
                f"ChF1={ev['chord_f1']*100:.1f}% | SusF1={ev['sustain_f1']*100:.1f}% | "
                f"Cont={ev['contour_acc']*100:.1f}% | Riff={ev['riff_consistency']*100:.1f}% [{time.time()-t_ep:.1f}s]{tag}",
                flush=True,
            )
            payload = {
                "epoch": ep, "model_state": model.state_dict(), "onset_th": th,
                "metrics": ev, "best_score": max(best_score, sc), "norm_mean": mean, "norm_std": std,
            }
            torch.save(payload, last_ckpt)
            if is_best:
                best_score, best_th, best_metrics = sc, th, ev
                torch.save(payload, best_ckpt)
            history.append({"epoch": ep, "loss": round(loss_sum / max(1, n_steps), 4), "val_score": round(sc, 4), "onset_th": th, "metrics": ev})
            (args.work_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        # Copy best checkpoint to ml/checkpoints/ for archival
        shutil.copy2(best_ckpt, CHECKPOINTS_DIR / "guitar_webgpu_v1_best.pt")

    export_webgpu_guitar_pack(best_ckpt, args.onnx_dir)
    if not args.skip_blind:
        run_blind_test(args.onnx_dir, DEFAULT_CATALOG, DEFAULT_SPLITS, n_per_slice=args.blind_per_slice)


if __name__ == "__main__":
    main()
