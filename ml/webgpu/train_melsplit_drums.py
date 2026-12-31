"""Train MelSplitDrumsV1 locally on AMD RX 6600 ROCm via cached NPZ full-mix synthesis + frozen Conformer V12 distillation.

Key properties:
  - Uses ONLY `train` split (3,190 cached NPZs) and `val` split (352 cached NPZs) from `v12_splits.json`.
    The 60 frozen Blind Test songs are NEVER touched during training or selection!
  - Synthesizes realistic full-mix Log-Mel directly from `feat[0]` (drums) + `bleed_mel` (non-drums)
    (verified corr = 0.993-0.998 against real Rock Band full mixes!), with wide random drum/bleed gain
    ratios, global mastering gain shift, EQ coloration on bleed, plus 15% isolated-stem (`is_iso=1.0`) samples!
  - Jointly optimizes:
      1. Weighted SmoothL1 on `feat7 (7, 128, T)` (extra weight on active frames + toms/snare/cymbals)
      2. Weighted SmoothL1 on `tom_cqt (3, 96, T)` (extra weight on active tom frames)
      3. L1 on `ds_envs (6, T)`
      4. End-to-end Frozen `DrumsConformerV12` calibrated logit distillation (`BCEWithLogits`)
         + ground-truth onset supervision (`Focal/Weighted BCE`)!
  - Evaluates REAL end-to-end validation Pro Drums F1 (Micro/Macro/Toms) on full-mix val songs after each epoch,
    saves best checkpoint, exports `melsplit_drums_v1_fp16.onnx`, and optionally runs the frozen 60-song Blind Test!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxconverter_common import float16 as onnx_fp16
from torch.utils.data import DataLoader, Dataset

warnings.filterwarnings("ignore", message="the float32 number .* will be truncated")

ML_DIR = Path(__file__).resolve().parent.parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import DRUM_CLASSES, FPS, LOG_EPS, NUM_CLASSES
from drums_conformer_v11 import V12_CONF_CKPT, load_drums_conformer_v11
from drums_v12_core import V12_CLASS_LOSS_WEIGHTS, V12_CLASS_POS_WEIGHTS
from eval_v12_suite import evaluate_pro_drums_from_probs
from melsplit_drums import MelSplitDrumsV1

DEFAULT_CACHE_DIR = Path("/run/media/santi/1TB 1/v12_drums_cache/drums")
DEFAULT_SPLITS = ML_DIR / "data" / "v12" / "v12_splits.json"
DEFAULT_WORK_DIR = Path("/run/media/santi/1TB 1/v12_work/melsplit_drums_v1")
DEFAULT_ONNX_DIR = Path("/run/media/santi/1TB 1/v12_work/webgpu_onnx")


def _synthesize_mix_mel(
    f0_tf: np.ndarray,
    bleed_tf: np.ndarray | None,
    rng: np.random.Generator,
    *,
    force_full_mix: bool = False,
) -> tuple[np.ndarray, float]:
    """Synthesize realistic full-mix (or isolated-drums) Log-Mel matching `compute_log_mel(peak_norm(mix))`."""
    T, F_dim = f0_tf.shape
    p_d = np.maximum(0.0, np.exp(np.clip(f0_tf, -14.0, 9.0)) - LOG_EPS)

    if (not force_full_mix) and (bleed_tf is None or rng.random() < 0.16):
        # Isolated drums.ogg branch (`is_iso = 1.0`), mild gain jitter
        g_iso = float(np.exp(rng.uniform(-0.45, 0.35)))
        mel_in = np.log(p_d * g_iso + LOG_EPS).astype(np.float32)
        return mel_in, 1.0

    # Full-mix branch (`is_iso = 0.0`)
    if bleed_tf is not None and bleed_tf.shape[0] >= T:
        b_seg = bleed_tf[:T]
    elif bleed_tf is not None and bleed_tf.shape[0] > 0:
        reps = (T + bleed_tf.shape[0] - 1) // bleed_tf.shape[0]
        b_seg = np.tile(bleed_tf, (reps, 1))[:T]
    else:
        b_seg = f0_tf

    # Mild smooth spectral EQ coloration on bleed (real-world genre/mix diversity)
    if not force_full_mix and rng.random() < 0.65:
        bins = np.linspace(0.0, 1.0, F_dim, dtype=np.float32)
        tilt = float(rng.uniform(-1.0, 1.0)) * (bins - 0.5)
        mu = float(rng.uniform(0.15, 0.85))
        sig = float(rng.uniform(0.08, 0.25))
        bump = float(rng.uniform(-1.2, 1.2)) * np.exp(-0.5 * ((bins - mu) / sig) ** 2)
        b_seg = b_seg + (tilt + bump)[None, :]

    p_b = np.maximum(0.0, np.exp(np.clip(b_seg, -14.0, 9.0)) - LOG_EPS)

    if force_full_mix:
        # Deterministic realistic full-mix scaling matching our 5-song RB calibration (-0.50 log shift -> scale ~0.60)
        p_mix = 0.62 * (p_d + p_b)
    else:
        # Wide physical mix ratios (quiet/loud drums in mix + global mastering loudness shift)
        # Recall real RB full mix has offset ~ -0.3..-0.7 log units vs raw `p_d + p_b`
        g_global = float(np.exp(rng.uniform(-1.15, 0.30)))
        g_bleed_rel = float(np.exp(rng.uniform(-0.85, 0.95)))
        p_mix = g_global * (p_d + g_bleed_rel * p_b)

    mel_in = np.log(np.maximum(0.0, p_mix) + LOG_EPS).astype(np.float32)
    return mel_in, 0.0


def _build_event_targets(ev_f: np.ndarray, ev_c: np.ndarray, st: int, seg_len: int) -> np.ndarray:
    """Build soft Gaussian-smoothed (seg_len, 8) onset targets matching Conformer V12 training."""
    y = np.zeros((seg_len, NUM_CLASSES), dtype=np.float32)
    if len(ev_f) == 0:
        return y
    rel = ev_f - st
    mask = (rel >= -2) & (rel < seg_len + 2) & (ev_c < NUM_CLASSES)
    for f0, c in zip(rel[mask], ev_c[mask]):
        fi = int(f0)
        ci = int(c)
        for df, val in ((-2, 0.15), (-1, 0.60), (0, 1.0), (1, 0.60), (2, 0.15)):
            idx = fi + df
            if 0 <= idx < seg_len and val > y[idx, ci]:
                y[idx, ci] = val
    return y


class MelSplitSongDataset(Dataset):
    """Opens each song NPZ once per epoch and returns `windows_per_song` diverse 512-frame crops."""

    def __init__(
        self,
        npz_paths: list[Path],
        seg_frames: int = 512,
        windows_per_song: int = 4,
        seed: int = 42,
        drumless_prob: float = 0.0,
    ):
        self.npz_paths = list(npz_paths)
        self.seg_frames = int(seg_frames)
        self.windows_per_song = int(windows_per_song)
        self.base_seed = int(seed)
        self.drumless_prob = float(drumless_prob)
        self.epoch = 0

    def set_epoch(self, ep: int) -> None:
        self.epoch = int(ep)

    def __len__(self) -> int:
        return len(self.npz_paths)

    def __getitem__(self, idx: int):
        p = self.npz_paths[idx]
        rng = np.random.default_rng(self.base_seed + self.epoch * 100003 + idx * 997)
        with np.load(p, allow_pickle=False) as d:
            # Keep full-song arrays in float16; convert ONLY sliced 384-frame crops to float32 (60x less RAM/CPU!)
            feat = d["feat"]       # (7, T, 128) fp16
            cqt = d["tom_cqt"]     # (3, T, 96) fp16
            envs = d["ds_envs"]    # (6, T) fp16
            bleed = d["bleed_mel"] if "bleed_mel" in d.files else None  # (128, T_b) fp16
            ev_f = d["event_frames"].astype(np.int32)
            ev_c = d["event_classes"].astype(np.int32)

        T = feat.shape[1]
        T_b = bleed.shape[1] if bleed is not None else 0
        seg = self.seg_frames
        tom_frames = ev_f[(ev_c == 3) | (ev_c == 5) | (ev_c == 7)]

        xs, f7s, cqts, env_l, ys = [], [], [], [], []
        for wi in range(self.windows_per_song):
            if T <= seg:
                st = 0
            elif wi < max(1, self.windows_per_song // 3) and len(tom_frames) > 0 and rng.random() < 0.72:
                # Oversample tom-rich passages so Toms F1 stays razor-sharp!
                tf = int(tom_frames[int(rng.integers(0, len(tom_frames)))])
                st = int(np.clip(tf - int(rng.integers(seg // 5, (4 * seg) // 5)), 0, T - seg))
            elif len(ev_f) > 0 and rng.random() < 0.80:
                ef = int(ev_f[int(rng.integers(0, len(ev_f)))])
                st = int(np.clip(ef - int(rng.integers(seg // 6, (5 * seg) // 6)), 0, T - seg))
            else:
                st = int(rng.integers(0, T - seg + 1))

            en = min(T, st + seg)
            f_sl = feat[:, st:en, :].astype(np.float32)
            q_sl = cqt[:, st:en, :].astype(np.float32)
            e_sl = envs[:, st:en].astype(np.float32)
            b_sl = bleed[:, st:min(T_b, en)].T.astype(np.float32) if (bleed is not None and st < T_b) else None

            alen = f_sl.shape[1]
            if alen < seg:
                pad_r = seg - alen
                f_sl = np.pad(f_sl, ((0, 0), (0, pad_r), (0, 0)), mode="edge")
                q_sl = np.pad(q_sl, ((0, 0), (0, pad_r), (0, 0)), mode="edge")
                e_sl = np.pad(e_sl, ((0, 0), (0, pad_r)), mode="edge")
                if b_sl is not None and len(b_sl) > 0:
                    if len(b_sl) < seg:
                        b_sl = np.pad(b_sl, ((0, seg - len(b_sl)), (0, 0)), mode="edge")
            elif b_sl is not None and len(b_sl) < seg and len(b_sl) > 0:
                b_sl = np.pad(b_sl, ((0, seg - len(b_sl)), (0, 0)), mode="edge")

            # Anti-hallucination drumless music branch: pure non-drum bleed (guitars/bass/vocals/keys) -> ZERO drums!
            if (
                self.drumless_prob > 0.0
                and b_sl is not None
                and len(b_sl) >= seg
                and float(np.max(b_sl)) > -10.0
                and rng.random() < self.drumless_prob
            ):
                b_mod = b_sl[:seg].copy()
                # Add diverse EQ tilt/mid-bump & occasional percussive acoustic/bass transient coloration
                bins = np.linspace(0.0, 1.0, b_mod.shape[1], dtype=np.float32)
                if rng.random() < 0.75:
                    tilt = float(rng.uniform(-1.3, 1.3)) * (bins - 0.5)
                    mu = float(rng.uniform(0.10, 0.85))
                    sig = float(rng.uniform(0.08, 0.25))
                    bump = float(rng.uniform(-1.4, 1.6)) * np.exp(-0.5 * ((bins - mu) / sig) ** 2)
                    b_mod = b_mod + (tilt + bump)[None, :]
                p_b = np.maximum(0.0, np.exp(np.clip(b_mod, -14.0, 9.0)) - LOG_EPS)
                g_glob = float(np.exp(rng.uniform(-1.1, 0.55)))
                mel_in = np.log(np.maximum(0.0, g_glob * p_b) + LOG_EPS).astype(np.float32)
                is_iso = 0.0
                f_sl = np.full((7, seg, 128), -13.8155, dtype=np.float32)
                q_sl = np.zeros((3, seg, 96), dtype=np.float32)
                e_sl = np.zeros((6, seg), dtype=np.float32)
                y_ev = np.zeros((seg, NUM_CLASSES), dtype=np.float32)
            else:
                mel_in, is_iso = _synthesize_mix_mel(f_sl[0], b_sl, rng, force_full_mix=False)
                y_ev = _build_event_targets(ev_f, ev_c, st, seg)

            # Pack NCHW: x=(2, 128, seg), f7=(7, 128, seg), q=(3, 96, seg), e=(6, seg), y=(seg, 8)
            iso_plane = np.full((128, seg), is_iso, dtype=np.float32)
            x_in = np.stack([mel_in.T, iso_plane], axis=0)
            xs.append(x_in)
            f7s.append(np.transpose(f_sl, (0, 2, 1)))
            cqts.append(np.transpose(q_sl, (0, 2, 1)))
            env_l.append(e_sl)
            ys.append(y_ev)

        return (
            np.stack(xs, axis=0),
            np.stack(f7s, axis=0),
            np.stack(cqts, axis=0),
            np.stack(env_l, axis=0),
            np.stack(ys, axis=0),
        )


def _collate_song_windows(batch):
    x = torch.from_numpy(np.concatenate([b[0] for b in batch], axis=0))
    f7 = torch.from_numpy(np.concatenate([b[1] for b in batch], axis=0))
    q3 = torch.from_numpy(np.concatenate([b[2] for b in batch], axis=0))
    e6 = torch.from_numpy(np.concatenate([b[3] for b in batch], axis=0))
    y = torch.from_numpy(np.concatenate([b[4] for b in batch], axis=0))
    return x, f7, q3, e6, y


@torch.no_grad()
def infer_melsplit_full_song(
    model: MelSplitDrumsV1,
    mix_mel_tf: np.ndarray,
    *,
    is_isolated: bool = False,
    device: str = "cuda",
    seg_frames: int = 512,
    overlap: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Overlap-windowed inference -> feat7 (7, T, 128), tom_cqt (3, T, 96), ds_envs (6, T)."""
    T = int(mix_mel_tf.shape[0])
    if T == 0:
        return (
            np.zeros((7, 0, 128), dtype=np.float32),
            np.zeros((3, 0, 96), dtype=np.float32),
            np.zeros((6, 0), dtype=np.float32),
        )

    hop = max(8, int(round(seg_frames * (1.0 - overlap))))
    win = np.maximum(np.hanning(seg_frames).astype(np.float32), 0.15)
    starts = list(range(0, max(1, T - seg_frames + 1), hop))
    if not starts or starts[-1] + seg_frames < T:
        starts.append(max(0, T - seg_frames))

    acc_f7 = np.zeros((7, T, 128), dtype=np.float32)
    acc_q3 = np.zeros((3, T, 96), dtype=np.float32)
    acc_e6 = np.zeros((6, T), dtype=np.float32)
    w_sum = np.zeros(T, dtype=np.float32)

    iso_val = 1.0 if is_isolated else 0.0
    m_ft = mix_mel_tf.T.astype(np.float32, copy=False)  # (128, T)

    bs = 8
    for bi in range(0, len(starts), bs):
        b_starts = starts[bi : bi + bs]
        x_list, alens = [], []
        for st in b_starts:
            en = min(T, st + seg_frames)
            sl = m_ft[:, st:en]
            alen = sl.shape[1]
            alens.append(alen)
            if alen < seg_frames:
                sl = np.pad(sl, ((0, 0), (0, seg_frames - alen)), mode="edge")
            iso_p = np.full((128, seg_frames), iso_val, dtype=np.float32)
            x_list.append(np.stack([sl, iso_p], axis=0))

        xb = torch.from_numpy(np.ascontiguousarray(np.stack(x_list, axis=0))).to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
            pf7, pq3, pe6 = model(xb)
        pf7_np = pf7.float().cpu().numpy()  # (B, 7, 128, seg)
        pq3_np = pq3.float().cpu().numpy()  # (B, 3, 96, seg)
        pe6_np = pe6.float().cpu().numpy()  # (B, 6, seg)

        for k, st in enumerate(b_starts):
            alen = alens[k]
            en = st + alen
            w = win[:alen]
            if st == 0:
                w = np.ones(alen, dtype=np.float32) if T <= seg_frames else np.where(np.arange(alen) < seg_frames // 2, 1.0, w)
            if en == T and T > seg_frames:
                w = np.where(np.arange(alen) >= alen // 2, 1.0, w)
            acc_f7[:, st:en, :] += np.transpose(pf7_np[k, :, :, :alen], (0, 2, 1)) * w[None, :, None]
            acc_q3[:, st:en, :] += np.transpose(pq3_np[k, :, :, :alen], (0, 2, 1)) * w[None, :, None]
            acc_e6[:, st:en] += pe6_np[k, :, :alen] * w[None, :]
            w_sum[st:en] += w

    inv_w = 1.0 / np.maximum(w_sum, 1e-6)
    return (
        (acc_f7 * inv_w[None, :, None]).astype(np.float32, copy=False),
        (acc_q3 * inv_w[None, :, None]).astype(np.float32, copy=False),
        (acc_e6 * inv_w[None, :]).astype(np.float32, copy=False),
    )


@torch.no_grad()
def evaluate_melsplit_songs(
    model: MelSplitDrumsV1,
    conformer: nn.Module,
    npz_paths: list[Path],
    thresholds: list[float],
    *,
    device: str = "cuda",
    max_songs: int | None = None,
    refiner_sess=None,
    refiner_weights=None,
) -> dict:
    """Evaluate REAL end-to-end Full-Mix -> MelSplit -> Conformer V12 (+ optional Refiner) F1."""
    from drums_conformer_v11 import infer_drums_conformer_v11_probs
    from drum_onset_refiner_v11 import refine_drum_probs_with_v11_refiner

    model.eval()
    conformer.eval()
    paths = npz_paths[:max_songs] if max_songs else npz_paths
    rng = np.random.default_rng(777)

    probs_list = []
    refs_list = []
    mel_maes = []
    cqt_maes = []

    for p in paths:
        with np.load(p, allow_pickle=False) as d:
            gt_f7 = d["feat"].astype(np.float32)
            gt_q3 = d["tom_cqt"].astype(np.float32)
            bleed = d["bleed_mel"].astype(np.float32).T if "bleed_mel" in d.files else None
            ev_f = d["event_frames"].astype(np.int32)
            ev_c = d["event_classes"].astype(np.int32)

        mix_mel, _ = _synthesize_mix_mel(gt_f7[0], bleed, rng, force_full_mix=True)
        pf7, pq3, pe6 = infer_melsplit_full_song(model, mix_mel, is_isolated=False, device=device)

        T = min(gt_f7.shape[1], pf7.shape[1])
        mel_maes.append(float(np.mean(np.abs(pf7[:, :T, :] - gt_f7[:, :T, :]))))
        cqt_maes.append(float(np.mean(np.abs(pq3[:, :T, :] - gt_q3[:, :T, :]))))

        probs = infer_drums_conformer_v11_probs(
            pf7,
            pq3,
            model=conformer,
            device=device,
            seg_frames=1024,
            overlap=0.5,
            apply_temperature=True,
            window_batch_size=8,
        )
        if refiner_sess is not None and refiner_weights is not None:
            probs = refine_drum_probs_with_v11_refiner(
                probs,
                pf7,
                pq3,
                pe6,
                refiner_sess,
                class_weights=refiner_weights,
                cand_min_prob=0.20,
                two_pass=True,
                fps=FPS,
            )

        refs = [np.sort(ev_f[ev_c == c].astype(np.float64) / FPS) for c in range(NUM_CLASSES)]
        probs_list.append(probs)
        refs_list.append(refs)

    res = evaluate_pro_drums_from_probs(probs_list, refs_list, thresholds, fps=FPS, tolerance_sec=0.050)
    res["mel_mae"] = round(float(np.mean(mel_maes)), 4)
    res["cqt_mae"] = round(float(np.mean(cqt_maes)), 4)
    return res


def export_melsplit_onnx(model: MelSplitDrumsV1, onnx_dir: Path, device: str = "cpu") -> dict:
    """Export MelSplitDrumsV1 -> melsplit_drums_v1_fp16.onnx and verify parity vs PyTorch."""
    import hashlib

    onnx_dir.mkdir(parents=True, exist_ok=True)
    m_cpu = model.to("cpu").eval()
    rng = np.random.default_rng(2026)
    x512 = np.stack([rng.normal(-4.0, 2.5, (128, 512)), np.zeros((128, 512))], axis=0)[None].astype(np.float32)
    x256 = np.stack([rng.normal(-4.0, 2.5, (128, 256)), np.ones((128, 256))], axis=0)[None].astype(np.float32)

    with torch.no_grad():
        rf512, rq512, re512 = [t.numpy() for t in m_cpu(torch.from_numpy(x512))]
        rf256, rq256, re256 = [t.numpy() for t in m_cpu(torch.from_numpy(x256))]

    fp32_path = onnx_dir / "_tmp_melsplit_fp32.onnx"
    fp16_path = onnx_dir / "melsplit_drums_v1_fp16.onnx"

    torch.onnx.export(
        m_cpu,
        (torch.from_numpy(x512),),
        str(fp32_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["mix_and_iso"],
        output_names=["feat7", "tom_cqt", "ds_envs"],
        dynamic_axes={
            "mix_and_iso": {3: "time"},
            "feat7": {3: "time"},
            "tom_cqt": {3: "time"},
            "ds_envs": {2: "time"},
        },
        dynamo=False,
    )

    m32 = onnx.load(str(fp32_path))
    op_block = [
        "GroupNormalization", "LayerNormalization", "InstanceNormalization",
        "ReduceMean", "ReduceSum", "Pow", "Sqrt", "Div", "Sigmoid", "Softplus",
    ]
    m16 = onnx_fp16.convert_float_to_float16(m32, keep_io_types=True, op_block_list=op_block, disable_shape_infer=False)
    onnx.save(m16, str(fp16_path))

    sess = ort.InferenceSession(str(fp16_path), providers=["CPUExecutionProvider"])
    of512, oq512, oe512 = sess.run(["feat7", "tom_cqt", "ds_envs"], {"mix_and_iso": x512})
    of256, oq256, oe256 = sess.run(["feat7", "tom_cqt", "ds_envs"], {"mix_and_iso": x256})
    del sess
    fp32_path.unlink(missing_ok=True)

    d_f7 = max(float(np.max(np.abs(of512 - rf512))), float(np.max(np.abs(of256 - rf256))))
    d_q3 = max(float(np.max(np.abs(oq512 - rq512))), float(np.max(np.abs(oq256 - rq256))))
    d_e6 = max(float(np.max(np.abs(oe512 - re512))), float(np.max(np.abs(oe256 - re256))))
    assert np.all(np.isfinite(of512)) and np.all(np.isfinite(oq512)) and np.all(np.isfinite(oe512))

    h = hashlib.sha256()
    with fp16_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)

    ops = sorted({n.op_type for n in onnx.load(str(fp16_path)).graph.node})
    sz_mb = fp16_path.stat().st_size / (1024 ** 2)
    print(
        f"[ONNX] Exported {fp16_path.name} ({sz_mb:.2f} MB) | max_diff f7={d_f7:.4e} q3={d_q3:.4e} e6={d_e6:.4e} | ops={len(ops)}",
        flush=True,
    )
    model.to(device)
    return {
        "file": fp16_path.name,
        "bytes": fp16_path.stat().st_size,
        "sha256": h.hexdigest(),
        "dtype": "fp16",
        "max_diff_f7": round(d_f7, 6),
        "max_diff_q3": round(d_q3, 6),
        "max_diff_e6": round(d_e6, 6),
        "seg_frames": 512,
        "overlap": 0.5,
        "op_types": ops,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    ap.add_argument("--onnx-dir", type=Path, default=DEFAULT_ONNX_DIR)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--songs-per-batch", type=int, default=4)
    ap.add_argument("--windows-per-song", type=int, default=2)
    ap.add_argument("--seg-frames", type=int, default=384)
    ap.add_argument("--distill-batch", type=int, default=4)
    ap.add_argument("--distill-every", type=int, default=1)
    ap.add_argument("--amp", action="store_true", default=True)
    ap.add_argument("--no-amp", dest="amp", action="store_false")
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--val-songs", type=int, default=25)
    ap.add_argument("--drumless-prob", type=float, default=0.0, help="Fraction of pure drumless music windows -> silence (kills intro hallucinations)")
    ap.add_argument("--init-weights", type=Path, default=None, help="Warm-start model weights from existing checkpoint (fresh optimizer)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--eval-blind", action="store_true")
    args = ap.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== MelSplitDrumsV1 Trainer | device={device} | epochs={args.epochs} | bs={args.songs_per_batch}x{args.windows_per_song}={args.songs_per_batch*args.windows_per_song} ===", flush=True)

    splits = json.loads(args.splits.read_text(encoding="utf-8"))["splits"]
    train_paths = sorted([args.cache_dir / f"{sid}.npz" for sid in splits["train"] if (args.cache_dir / f"{sid}.npz").is_file()])
    val_paths = sorted([args.cache_dir / f"{sid}.npz" for sid in splits["val"] if (args.cache_dir / f"{sid}.npz").is_file()])
    blind_slices = {
        k: sorted([args.cache_dir / f"{sid}.npz" for sid in splits[k] if (args.cache_dir / f"{sid}.npz").is_file()])
        for k in ("blind_standard", "blind_toms_rich", "blind_fast_dense")
    }
    print(f"Datasets: train={len(train_paths)} val={len(val_paths)} blind={sum(len(v) for v in blind_slices.values())}", flush=True)

    # Load frozen DrumsConformerV12 teacher
    conformer = load_drums_conformer_v11(V12_CONF_CKPT, device=device)
    conformer.eval()
    for p in conformer.parameters():
        p.requires_grad_(False)
    val_ths = list(conformer.val_thresholds) if conformer.val_thresholds else [0.53, 0.62, 0.50, 0.74, 0.71, 0.74, 0.65, 0.65]
    class_temps = conformer.class_temperatures.detach().to(device).clamp(min=0.05).view(1, 1, NUM_CLASSES)
    cls_w = torch.tensor(V12_CLASS_LOSS_WEIGHTS, dtype=torch.float32, device=device).view(1, 1, NUM_CLASSES)
    pos_w = torch.tensor(V12_CLASS_POS_WEIGHTS, dtype=torch.float32, device=device).view(1, 1, NUM_CLASSES)
    # Channel weights for 7-ch DrumSep Log-Mel: [mix, kick, snare, toms, hh, ride, crash]
    mel_ch_w = torch.tensor([1.0, 1.0, 1.25, 1.50, 1.15, 1.35, 1.25], dtype=torch.float32, device=device).view(1, 7, 1, 1)

    model = MelSplitDrumsV1(base_ch=44).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"MelSplitDrumsV1 params={n_params/1e6:.2f}M (~{n_params*2/1e6:.1f} MB FP16)", flush=True)

    if args.dry_run:
        train_paths = train_paths[:36]
        val_paths = val_paths[:6]
        args.epochs = 1
        args.val_songs = 6

    ds = MelSplitSongDataset(
        train_paths, seg_frames=args.seg_frames, windows_per_song=args.windows_per_song,
        drumless_prob=args.drumless_prob,
    )
    loader = DataLoader(
        ds,
        batch_size=args.songs_per_batch,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device == "cuda"),
        collate_fn=_collate_song_windows,
        drop_last=True,
        persistent_workers=(args.workers > 0),
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total_windows_per_batch = args.songs_per_batch * args.windows_per_song
    n_micro = max(1, (total_windows_per_batch + args.micro_batch - 1) // args.micro_batch)
    total_steps = max(1, len(loader) * n_micro * args.epochs)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=args.lr,
        total_steps=total_steps,
        pct_start=0.10,
        anneal_strategy="cos",
        div_factor=10.0,
        final_div_factor=25.0,
    )

    last_ckpt = args.work_dir / "melsplit_drums_v1_last.pt"
    best_ckpt = args.work_dir / "melsplit_drums_v1_best.pt"
    start_ep = 1
    best_val_total = -1.0
    history = []

    if (not args.dry_run) and args.init_weights is not None and args.init_weights.is_file() and not last_ckpt.is_file():
        ck_w = torch.load(args.init_weights, map_location="cpu", weights_only=False)
        model.load_state_dict(ck_w["model_state_dict"])
        print(f"Warm-started weights from {args.init_weights} (drumless_prob={args.drumless_prob:.2f})", flush=True)
    elif (not args.dry_run) and last_ckpt.is_file():
        ck = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        opt.load_state_dict(ck["opt_state_dict"])
        try:
            sched.load_state_dict(ck["sched_state_dict"])
        except Exception:
            pass
        start_ep = int(ck.get("epoch", 0)) + 1
        best_val_total = float(ck.get("best_val_total", -1.0))
        history = list(ck.get("history", []))
        print(f"Resumed from {last_ckpt.name}: epoch={start_ep-1}/{args.epochs} best_val={best_val_total:.4f}", flush=True)

    use_amp = bool(args.amp and device == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    for ep in range(start_ep, args.epochs + 1):
        ds.set_epoch(ep)
        model.train()
        t_ep = time.time()
        run_loss = run_mel = run_cqt = run_dist = run_ev = 0.0
        n_steps = 0
        nan_skips = 0

        global_substep = 0
        for step_i, (x_all, gt_f7_all, gt_q3_all, gt_e6_all, gt_y_all) in enumerate(loader, 1):
            # Shuffle windows across the songs in this batch, then run micro-steps of size `args.micro_batch`!
            perm = torch.randperm(x_all.shape[0])
            mb = max(1, int(args.micro_batch))
            for st_m in range(0, x_all.shape[0], mb):
                global_substep += 1
                idx_m = perm[st_m : st_m + mb]
                x = x_all[idx_m].to(device, non_blocking=True)
                gt_f7 = gt_f7_all[idx_m].to(device, non_blocking=True)
                gt_q3 = gt_q3_all[idx_m].to(device, non_blocking=True)
                gt_e6 = gt_e6_all[idx_m].to(device, non_blocking=True)
                gt_y = gt_y_all[idx_m].to(device, non_blocking=True)

                opt.zero_grad(set_to_none=True)

                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    pred_f7, pred_q3, pred_e6 = model(x)

                # Compute reconstruction losses in FP32 for rock-solid numerical stability
                pf7_f = pred_f7.float()
                pq3_f = pred_q3.float()
                pe6_f = pred_e6.float()

                active_m = 1.0 + 1.5 * (gt_f7 > -11.5).float()
                l_mel = (F.smooth_l1_loss(pf7_f, gt_f7, reduction="none", beta=0.5) * mel_ch_w * active_m).mean()

                active_q = 1.0 + 2.5 * (gt_q3 > 0.35).float()
                l_cqt = (F.smooth_l1_loss(pq3_f, gt_q3, reduction="none", beta=0.35) * active_q).mean()

                l_env = F.l1_loss(pe6_f, gt_e6)

                # Frozen DrumsConformerV12 distillation on sub-batch (keeps RX 6600 fast!)
                do_distill = (global_substep % max(1, int(args.distill_every)) == 0)
                if do_distill:
                    db = min(x.shape[0], max(1, int(args.distill_batch)))
                    with torch.no_grad():
                        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                            gt_conf_lg = conformer(gt_f7[:db], gt_q3[:db], apply_temperature=False)["mc_onset_logits"]
                        gt_conf_p = torch.sigmoid(gt_conf_lg.float() / class_temps)

                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                        pr_conf_lg = conformer(pf7_f[:db], pq3_f[:db], apply_temperature=False)["mc_onset_logits"]
                    pr_conf_lg_f = pr_conf_lg.float()

                    # Extra false-positive penalty on drumless windows so MelSplit never hallucinates kick/toms on acoustic/vocal intros
                    is_drumless_w = (gt_y[:db].amax(dim=(1, 2), keepdim=True) < 0.01).float()
                    peak_w = 1.0 + 3.0 * (gt_conf_p > 0.15).float() + 2.5 * is_drumless_w
                    gt_conf_clean = gt_conf_p * (1.0 - is_drumless_w)
                    l_dist = (
                        F.binary_cross_entropy_with_logits(pr_conf_lg_f / class_temps, gt_conf_clean, reduction="none")
                        * cls_w * peak_w
                    ).mean()
                    bce_ev = F.binary_cross_entropy_with_logits(pr_conf_lg_f, gt_y[:db], pos_weight=pos_w, reduction="none")
                    l_ev = (bce_ev * cls_w * (1.0 + 1.5 * is_drumless_w)).mean()
                    loss = 1.0 * l_mel + 0.8 * l_cqt + 0.6 * l_env + 2.4 * l_dist + 1.0 * l_ev
                else:
                    l_dist = torch.zeros((), device=device)
                    l_ev = torch.zeros((), device=device)
                    loss = 1.0 * l_mel + 0.8 * l_cqt + 0.6 * l_env

                if not torch.isfinite(loss):
                    nan_skips += 1
                    opt.zero_grad(set_to_none=True)
                    continue

                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                    opt.step()
                sched.step()

                run_loss += float(loss.item())
                run_mel += float(l_mel.item())
                run_cqt += float(l_cqt.item())
                run_dist += float(l_dist.item())
                run_ev += float(l_ev.item())
                n_steps += 1

            if step_i % 100 == 0 or step_i == len(loader):
                lr_now = opt.param_groups[0]["lr"]
                el = time.time() - t_ep
                print(
                    f"  [Ep {ep:02d}/{args.epochs:02d}] batch={step_i}/{len(loader)} (upd={n_steps}) "
                    f"loss={run_loss/max(1,n_steps):.4f} (mel={run_mel/max(1,n_steps):.3f} cqt={run_cqt/max(1,n_steps):.3f} "
                    f"dist={run_dist/max(1,n_steps):.3f} ev={run_ev/max(1,n_steps):.3f}) lr={lr_now:.2e} t={el:.0f}s nan={nan_skips}",
                    flush=True,
                )

        # End-of-epoch full-mix validation through frozen DrumsConformerV12!
        val_m = evaluate_melsplit_songs(
            model, conformer, val_paths, val_ths, device=device, max_songs=args.val_songs
        )
        val_tot = float(val_m["total"])
        is_best = val_tot > best_val_total
        if is_best:
            best_val_total = val_tot
            if not args.dry_run:
                torch.save(
                    {
                        "epoch": ep,
                        "model_state_dict": model.state_dict(),
                        "val_metrics": val_m,
                        "base_ch": 44,
                    },
                    best_ckpt,
                )

        rec = {
            "epoch": ep,
            "train_loss": round(run_loss / max(1, n_steps), 4),
            "val_total": val_tot,
            "val_micro": val_m["micro_f1"],
            "val_macro": val_m["macro_f1"],
            "val_toms": val_m["toms_macro_f1"],
            "val_cymbals": val_m["cymbals_macro_f1"],
            "mel_mae": val_m["mel_mae"],
            "cqt_mae": val_m["cqt_mae"],
            "sec": round(time.time() - t_ep, 1),
        }
        history.append(rec)
        print(
            f"[Ep {ep:02d}/{args.epochs:02d}] Val Full-Mix Total={val_tot*100:.2f}% "
            f"(Mic={val_m['micro_f1']*100:.2f}% Mac={val_m['macro_f1']*100:.2f}% "
            f"Toms={val_m['toms_macro_f1']*100:.2f}% Cym={val_m['cymbals_macro_f1']*100:.2f}%) "
            f"melMAE={val_m['mel_mae']:.3f} cqtMAE={val_m['cqt_mae']:.3f} [{rec['sec']:.0f}s]"
            + (" [BEST]" if is_best else ""),
            flush=True,
        )

        if not args.dry_run:
            torch.save(
                {
                    "epoch": ep,
                    "model_state_dict": model.state_dict(),
                    "opt_state_dict": opt.state_dict(),
                    "sched_state_dict": sched.state_dict(),
                    "best_val_total": best_val_total,
                    "history": history,
                    "base_ch": 44,
                },
                last_ckpt,
            )
            (args.work_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    # Export best model to WebGPU ONNX FP16
    if (not args.dry_run) and best_ckpt.is_file():
        ck_best = torch.load(best_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck_best["model_state_dict"])
        model.to(device).eval()

    onnx_info = export_melsplit_onnx(model, args.onnx_dir, device=device)

    # Update webgpu_manifest.json with melsplit_drums entry
    man_path = args.onnx_dir / "webgpu_manifest.json"
    if (not args.dry_run) and man_path.is_file():
        man = json.loads(man_path.read_text(encoding="utf-8"))
        man["models"]["melsplit_drums"] = onnx_info
        total_mb = (sum(m["bytes"] for m in man["models"].values()) + man["mel_banks"]["bytes"]) / (1024 ** 2)
        man["phase1_total_mb"] = round(total_mb, 2)
        man_path.write_text(json.dumps(man, indent=2), encoding="utf-8")
        print(f"Updated {man_path} -> total Phase 1 WebGPU pack: {total_mb:.2f} MB", flush=True)

    # Honest Frozen 60-Song Blind Test (with AND without DrumOnsetRefinerV11!)
    if args.eval_blind and not args.dry_run:
        from pipeline.drums_pipeline import V12_DRUM_REF11_WEIGHTS

        ref_path = ML_DIR / "checkpoints" / "drum_onset_refiner_v11.onnx"
        ref_sess = ort.InferenceSession(str(ref_path), providers=["CPUExecutionProvider"]) if ref_path.is_file() else None
        all_blind = blind_slices["blind_standard"] + blind_slices["blind_toms_rich"] + blind_slices["blind_fast_dense"]
        print(f"\n=== FROZEN 60-SONG BLIND TEST (Full Mix -> MelSplitDrumsV1 -> ConformerV12 + RefinerV11) ===", flush=True)
        blind_report = {}
        for name, sl_paths in [("overall_60", all_blind), *blind_slices.items()]:
            m_con = evaluate_melsplit_songs(model, conformer, sl_paths, val_ths, device=device)
            m_full = evaluate_melsplit_songs(
                model, conformer, sl_paths, val_ths, device=device,
                refiner_sess=ref_sess, refiner_weights=V12_DRUM_REF11_WEIGHTS,
            )
            blind_report[name] = {"conformer_only": m_con, "with_refiner": m_full}
            print(
                f"  [{name:16s}] Conformer={m_con['total']*100:.2f}% (Mic={m_con['micro_f1']*100:.2f}% Mac={m_con['macro_f1']*100:.2f}% Toms={m_con['toms_macro_f1']*100:.2f}%) | "
                f"+Refiner={m_full['total']*100:.2f}% (Mic={m_full['micro_f1']*100:.2f}% Mac={m_full['macro_f1']*100:.2f}% Toms={m_full['toms_macro_f1']*100:.2f}%)",
                flush=True,
            )
        rep_path = args.work_dir / "melsplit_drums_v1_blind_report.json"
        rep_path.write_text(json.dumps(blind_report, indent=2), encoding="utf-8")
        print(f"Saved blind report -> {rep_path}", flush=True)


if __name__ == "__main__":
    main()
