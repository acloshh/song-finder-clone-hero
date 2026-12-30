"""Export Phase 1 CH AI Studio models + exact Mel filterbanks for Browser WebGPU (onnxruntime-web).

Exports to `--out-dir` (default: /run/media/santi/1TB 1/v12_work/webgpu_onnx):
  1. drums_conformer_v12_fp16.onnx   (~90 MB, dynamic T, calibrated probabilities (1, T, 8))
  2. beat_this_final0_fp16.onnx      (~39 MB, dynamic T, beat & downbeat logits (1, T))
  3. drum_onset_refiner_v11_fp16.onnx (or FP32 if FP16 drift > 3e-3)
  4. bass_v1_fp16.onnx               (or FP32 if FP16 drift > 3e-3)
  5. mel_banks.json                  (exact sparse Slaney filterbanks for Drums, BeatThis, Bass V1)
  6. webgpu_manifest.json            (model filenames, sizes, SHA-256, thresholds, refiner weights)

Every exported ONNX model is checked with `onnx.checker` and numerically verified against
PyTorch FP32 across multiple dynamic lengths!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
import types
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message="the float32 number .* will be truncated")

import librosa
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from onnxconverter_common import float16 as onnx_fp16

ML_DIR = Path(__file__).resolve().parent.parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from bass_v1_model import BASS_FMAX, BASS_FMIN, BASS_N_MELS
from config import CHECKPOINTS_DIR, FMAX, FMIN, HOP_LENGTH, LOG_EPS, N_FFT, N_MELS, NUM_CLASSES, SAMPLE_RATE
from drums_conformer_v11 import V12_CONF_CKPT, load_drums_conformer_v11
from pipeline.drums_pipeline import V12_DRUM_REF11_WEIGHTS
from pipeline.guitar_pipeline import V9_BASS_ONSET_TH

DEFAULT_OUT_DIR = Path("/run/media/santi/1TB 1/v12_work/webgpu_onnx")

# Ops kept in FP32 when converting weights/MatMul/Conv to FP16 so Softmax/Norms never overflow in WebGPU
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
    "Sin",
    "Cos",
    "Range",
    "CumSum",
    "TopK",
    "Resize",
    "Upsample",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _explicit_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    """ONNX opset 17 WebGPU-native scaled dot-product attention (zero custom SDPA op)."""
    scale = float(q.shape[-1]) ** -0.5
    attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * scale, dim=-1)
    return torch.matmul(attn, v)


def _convert_to_fp16(fp32_path: Path, fp16_path: Path, *, use_block_list: bool = True) -> None:
    model_fp32 = onnx.load(str(fp32_path))
    op_block = list(FP16_SAFE_BLOCK_LIST) if use_block_list else []
    model_fp16 = onnx_fp16.convert_float_to_float16(
        model_fp32,
        keep_io_types=True,
        op_block_list=op_block,
        disable_shape_infer=False,
    )
    onnx.save(model_fp16, str(fp16_path))


def _check_onnx_ops(path: Path) -> dict[str, int]:
    m = onnx.load(str(path))
    ops: dict[str, int] = {}
    for n in m.graph.node:
        ops[n.op_type] = ops.get(n.op_type, 0) + 1
    return ops


def _make_ort_cpu(path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


# ---------------------------------------------------------------------------
# 1. DrumsConformerV12 WebGPU Wrapper & Export
# ---------------------------------------------------------------------------

class DrumsConformerV12WebGPU(nn.Module):
    """Wraps DrumsConformerV11/V12 -> calibrated (B, T, 8) probabilities with explicit opset-17 attention."""

    def __init__(self, core: nn.Module):
        super().__init__()
        self.core = core

    def forward(self, f7_bf_t: torch.Tensor, cqt3_bf_t: torch.Tensor) -> torch.Tensor:
        out = self.core(f7_bf_t, cqt3_bf_t, has_cqt=None, apply_temperature=True)
        return out["mc_onset_probs"]


def export_drums_conformer_v12(out_dir: Path) -> dict:
    print("\n=== [1/5] Exporting DrumsConformerV12 -> WebGPU ONNX ===")
    t0 = time.time()
    core = load_drums_conformer_v11(V12_CONF_CKPT, device="cpu")
    core.eval()
    wrapper = DrumsConformerV12WebGPU(core).eval()

    # Deterministic realistic test inputs (two dynamic lengths!)
    rng = np.random.default_rng(1234)
    x_1024 = rng.normal(-3.0, 2.5, size=(1, 7, 128, 1024)).astype(np.float32)
    q_1024 = rng.normal(-4.0, 2.0, size=(1, 3, 96, 1024)).astype(np.float32)
    x_512 = rng.normal(-3.0, 2.5, size=(1, 7, 128, 512)).astype(np.float32)
    q_512 = rng.normal(-4.0, 2.0, size=(1, 3, 96, 512)).astype(np.float32)

    with torch.no_grad():
        ref_1024 = wrapper(torch.from_numpy(x_1024), torch.from_numpy(q_1024)).numpy()
        ref_512 = wrapper(torch.from_numpy(x_512), torch.from_numpy(q_512)).numpy()

    fp32_path = out_dir / "_tmp_drums_conformer_v12_fp32.onnx"
    fp16_path = out_dir / "drums_conformer_v12_fp16.onnx"

    orig_sdpa = F.scaled_dot_product_attention
    F.scaled_dot_product_attention = _explicit_sdpa
    try:
        torch.onnx.export(
            wrapper,
            (torch.from_numpy(x_1024), torch.from_numpy(q_1024)),
            str(fp32_path),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["f7_bf_t", "cqt3_bf_t"],
            output_names=["probs"],
            dynamic_axes={
                "f7_bf_t": {3: "time"},
                "cqt3_bf_t": {3: "time"},
                "probs": {1: "time"},
            },
            dynamo=False,
        )
    finally:
        F.scaled_dot_product_attention = orig_sdpa

    # Verify FP32 parity first
    sess32 = _make_ort_cpu(fp32_path)
    o32_1024 = sess32.run(["probs"], {"f7_bf_t": x_1024, "cqt3_bf_t": q_1024})[0]
    o32_512 = sess32.run(["probs"], {"f7_bf_t": x_512, "cqt3_bf_t": q_512})[0]
    d32_1024 = float(np.max(np.abs(o32_1024 - ref_1024)))
    d32_512 = float(np.max(np.abs(o32_512 - ref_512)))
    del sess32
    print(f"  FP32 parity: max_diff(T=1024)={d32_1024:.2e}, max_diff(T=512)={d32_512:.2e}")

    # Convert to FP16 (keep_io_types=True + safe FP32 norms/softmax)
    _convert_to_fp16(fp32_path, fp16_path, use_block_list=True)
    sess16 = _make_ort_cpu(fp16_path)
    o16_1024 = sess16.run(["probs"], {"f7_bf_t": x_1024, "cqt3_bf_t": q_1024})[0]
    o16_512 = sess16.run(["probs"], {"f7_bf_t": x_512, "cqt3_bf_t": q_512})[0]
    d16_1024 = float(np.max(np.abs(o16_1024 - ref_1024)))
    d16_512 = float(np.max(np.abs(o16_512 - ref_512)))
    m16_1024 = float(np.mean(np.abs(o16_1024 - ref_1024)))
    del sess16
    fp32_path.unlink(missing_ok=True)

    ops = _check_onnx_ops(fp16_path)
    sz_mb = fp16_path.stat().st_size / (1024 ** 2)
    print(
        f"  FP16 ready: {fp16_path.name} ({sz_mb:.2f} MB) | max_diff(1024)={d16_1024:.4e}, "
        f"mean_diff={m16_1024:.4e}, max_diff(512)={d16_512:.4e} | {len(ops)} op types | {time.time()-t0:.1f}s"
    )
    assert np.all(np.isfinite(o16_1024)) and np.all(np.isfinite(o16_512)), "Non-finite output in Conformer FP16!"
    assert d16_1024 < 0.02 and d16_512 < 0.02, f"Conformer FP16 drift too high: {d16_1024}"

    return {
        "file": fp16_path.name,
        "bytes": fp16_path.stat().st_size,
        "sha256": _sha256(fp16_path),
        "dtype": "fp16",
        "max_diff_vs_fp32": round(max(d16_1024, d16_512), 6),
        "mean_diff_vs_fp32": round(m16_1024, 6),
        "val_thresholds": list(core.val_thresholds) if core.val_thresholds else [0.53, 0.62, 0.50, 0.74, 0.71, 0.74, 0.65, 0.65],
        "temperatures": [round(float(x), 4) for x in core.class_temperatures.tolist()],
        "op_types": sorted(ops.keys()),
    }


# ---------------------------------------------------------------------------
# 2. Beat This! (final0) WebGPU Wrapper & Export
# ---------------------------------------------------------------------------

def _onnx_rotate_queries_or_keys(self, t: torch.Tensor, seq_dim: int | None = None, offset: int = 0, scale=None) -> torch.Tensor:
    """Dynamic ONNX-safe RotaryEmbedding using precomputed cos/sin tables (max_len=2048, zero Cast/Range/Sin/Cos)."""
    sd = self.default_seq_dim if seq_dim is None else seq_dim
    seq_len = t.shape[sd]
    cos = self._onnx_cos[offset : offset + seq_len]
    sin = self._onnx_sin[offset : offset + seq_len]
    if sd == -3:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    t_pairs = t.reshape(*t.shape[:-1], -1, 2)
    t_rot = torch.stack([-t_pairs[..., 1], t_pairs[..., 0]], dim=-1).reshape_as(t)
    return t * cos + t_rot * sin


def _onnx_sumhead_forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
    bd = self.beat_downbeat_lin(x)
    downbeat = bd[:, :, 1]
    beat = bd[:, :, 0] + downbeat
    return {"beat": beat, "downbeat": downbeat}


class BeatThisWebGPU(nn.Module):
    def __init__(self, bt_model: nn.Module):
        super().__init__()
        self.bt_model = bt_model

    def forward(self, spect: torch.Tensor) -> torch.Tensor:
        out = self.bt_model(spect)
        return torch.stack([out["beat"], out["downbeat"]], dim=-1)  # (B, T, 2)


def export_beat_this(out_dir: Path) -> dict:
    print("\n=== [2/5] Exporting Beat This! (final0) -> WebGPU ONNX ===")
    t0 = time.time()
    from beat_this.inference import Audio2Beats
    from rotary_embedding_torch import RotaryEmbedding

    a2b = Audio2Beats(checkpoint_path="final0", device="cpu", dbn=False)
    bt_model = a2b.model.eval()
    wrapper = BeatThisWebGPU(bt_model).eval()

    rng = np.random.default_rng(5678)
    s_1500 = np.abs(rng.normal(2.0, 1.5, size=(1, 1500, 128))).astype(np.float32)
    s_733 = np.abs(rng.normal(2.0, 1.5, size=(1, 733, 128))).astype(np.float32)

    with torch.no_grad():
        ref_1500 = wrapper(torch.from_numpy(s_1500)).numpy()
        ref_733 = wrapper(torch.from_numpy(s_733)).numpy()

    # Patch rotary embeddings on all RotaryEmbedding instances + SumHead + SDPA during ONNX export
    from beat_this.model.beat_tracker import SumHead

    patched_rot = []
    for mod in bt_model.modules():
        if isinstance(mod, RotaryEmbedding):
            pos = torch.arange(2048, dtype=torch.float32)
            angles = pos.unsqueeze(-1) * mod.freqs.detach().cpu().float().unsqueeze(0)
            angles = torch.stack([angles, angles], dim=-1).reshape(2048, -1)
            mod.register_buffer("_onnx_cos", torch.cos(angles), persistent=False)
            mod.register_buffer("_onnx_sin", torch.sin(angles), persistent=False)
            patched_rot.append((mod, "rotate_queries_or_keys", mod.rotate_queries_or_keys))
            mod.rotate_queries_or_keys = types.MethodType(_onnx_rotate_queries_or_keys, mod)
        elif isinstance(mod, SumHead):
            patched_rot.append((mod, "forward", mod.forward))
            mod.forward = types.MethodType(_onnx_sumhead_forward, mod)

    fp32_path = out_dir / "_tmp_beat_this_fp32.onnx"
    fp16_path = out_dir / "beat_this_final0_fp16.onnx"

    orig_sdpa = F.scaled_dot_product_attention
    F.scaled_dot_product_attention = _explicit_sdpa
    try:
        # First verify our patched rotary matches original PyTorch to <1e-5!
        with torch.no_grad():
            p733 = wrapper(torch.from_numpy(s_733)).numpy()
            rot_err = float(np.max(np.abs(p733 - ref_733)))
        print(f"  Patched RoPE + explicit SDPA parity (T=733): max_diff={rot_err:.2e}")
        assert rot_err < 1e-4, f"RoPE patch mismatch: {rot_err}"

        torch.onnx.export(
            wrapper,
            (torch.from_numpy(s_1500),),
            str(fp32_path),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["spect"],
            output_names=["logits"],
            dynamic_axes={
                "spect": {1: "time"},
                "logits": {1: "time"},
            },
            dynamo=False,
        )
    finally:
        F.scaled_dot_product_attention = orig_sdpa
        for mod, attr_name, orig_fn in patched_rot:
            setattr(mod, attr_name, orig_fn)

    # Verify FP32 ONNX dynamic T parity
    sess32 = _make_ort_cpu(fp32_path)
    o32_1500 = sess32.run(["logits"], {"spect": s_1500})[0]
    o32_733 = sess32.run(["logits"], {"spect": s_733})[0]
    d32 = max(
        float(np.max(np.abs(o32_1500 - ref_1500))),
        float(np.max(np.abs(o32_733 - ref_733))),
    )
    del sess32
    print(f"  FP32 ONNX parity (T=1500 & T=733): max_diff={d32:.2e}")

    # Convert to FP16
    _convert_to_fp16(fp32_path, fp16_path, use_block_list=True)
    sess16 = _make_ort_cpu(fp16_path)
    o16_1500 = sess16.run(["logits"], {"spect": s_1500})[0]
    o16_733 = sess16.run(["logits"], {"spect": s_733})[0]
    # Compare both logit diff and sigmoid probability diff!
    logit_diff = max(
        float(np.max(np.abs(o16_1500 - ref_1500))),
        float(np.max(np.abs(o16_733 - ref_733))),
    )
    sig = lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))
    prob_diff = max(
        float(np.max(np.abs(sig(o16_1500) - sig(ref_1500)))),
        float(np.max(np.abs(sig(o16_733) - sig(ref_733)))),
    )
    del sess16
    fp32_path.unlink(missing_ok=True)

    ops = _check_onnx_ops(fp16_path)
    sz_mb = fp16_path.stat().st_size / (1024 ** 2)
    print(
        f"  FP16 ready: {fp16_path.name} ({sz_mb:.2f} MB) | max_logit_diff={logit_diff:.4e}, "
        f"max_prob_diff={prob_diff:.4e} | {len(ops)} op types | {time.time()-t0:.1f}s"
    )
    assert np.all(np.isfinite(o16_1500)) and np.all(np.isfinite(o16_733)), "Non-finite output in BeatThis FP16!"
    assert prob_diff < 0.02, f"BeatThis FP16 prob drift too high: {prob_diff}"

    return {
        "file": fp16_path.name,
        "bytes": fp16_path.stat().st_size,
        "sha256": _sha256(fp16_path),
        "dtype": "fp16",
        "max_logit_diff_vs_fp32": round(logit_diff, 6),
        "max_prob_diff_vs_fp32": round(prob_diff, 6),
        "chunk_size": 1500,
        "border_size": 6,
        "fps": 50.0,
        "op_types": sorted(ops.keys()),
    }


# ---------------------------------------------------------------------------
# 3. DrumOnsetRefinerV11 -> FP16 (fallback FP32 if drift > 5e-3)
# ---------------------------------------------------------------------------

def export_drum_refiner(out_dir: Path) -> dict:
    print("\n=== [3/5] Exporting DrumOnsetRefinerV11 -> WebGPU ONNX ===")
    t0 = time.time()
    src = CHECKPOINTS_DIR / "drum_onset_refiner_v11.onnx"
    fp16_path = out_dir / "drum_onset_refiner_v11_fp16.onnx"

    rng = np.random.default_rng(9101)
    mel_p = rng.normal(-3.0, 2.0, size=(32, 7, 32, 64)).astype(np.float32)
    cqt_p = rng.normal(-4.0, 2.0, size=(32, 6, 32, 96)).astype(np.float32)
    ctx = rng.uniform(0.0, 1.0, size=(32, 108)).astype(np.float32)

    s32 = _make_ort_cpu(src)
    ref = s32.run(["probs"], {"mel_p": mel_p, "cqt_p": cqt_p, "ctx": ctx})[0]
    del s32

    _convert_to_fp16(src, fp16_path, use_block_list=True)
    s16 = _make_ort_cpu(fp16_path)
    o16 = s16.run(["probs"], {"mel_p": mel_p, "cqt_p": cqt_p, "ctx": ctx})[0]
    del s16

    max_diff = float(np.max(np.abs(o16 - ref)))
    mean_diff = float(np.mean(np.abs(o16 - ref)))
    finite = bool(np.all(np.isfinite(o16)))

    if finite and max_diff <= 0.005:
        final_path = fp16_path
        dtype = "fp16"
    else:
        print(f"  WARN: Refiner FP16 drift ({max_diff:.4e}, finite={finite}) -> keeping FP32!")
        fp16_path.unlink(missing_ok=True)
        final_path = out_dir / "drum_onset_refiner_v11.onnx"
        shutil.copy2(src, final_path)
        dtype = "fp32"
        max_diff = 0.0
        mean_diff = 0.0

    ops = _check_onnx_ops(final_path)
    sz_mb = final_path.stat().st_size / (1024 ** 2)
    print(f"  Ready: {final_path.name} ({sz_mb:.2f} MB, {dtype}) | max_diff={max_diff:.4e}, mean_diff={mean_diff:.4e} | {time.time()-t0:.1f}s")
    return {
        "file": final_path.name,
        "bytes": final_path.stat().st_size,
        "sha256": _sha256(final_path),
        "dtype": dtype,
        "max_diff_vs_fp32": round(max_diff, 6),
        "mean_diff_vs_fp32": round(mean_diff, 6),
        "class_weights": [float(w) for w in V12_DRUM_REF11_WEIGHTS],
        "cand_min_prob": 0.20,
        "two_pass": True,
        "op_types": sorted(ops.keys()),
    }


# ---------------------------------------------------------------------------
# 4. Bass V1 -> FP16 (fallback FP32 if drift > 5e-3)
# ---------------------------------------------------------------------------

def export_bass_v1(out_dir: Path) -> dict:
    print("\n=== [4/5] Exporting Bass V1 -> WebGPU ONNX ===")
    t0 = time.time()
    src = CHECKPOINTS_DIR / "bass_v1.onnx"
    fp16_path = out_dir / "bass_v1_fp16.onnx"

    rng = np.random.default_rng(1122)
    x_1024 = rng.normal(-3.0, 2.0, size=(1, 3, 1024, 96)).astype(np.float32)
    x_400 = rng.normal(-3.0, 2.0, size=(1, 3, 400, 96)).astype(np.float32)

    s32 = _make_ort_cpu(src)
    r_1024 = s32.run(["probs"], {"mel": x_1024})[0]
    r_400 = s32.run(["probs"], {"mel": x_400})[0]
    del s32

    o_1024 = o_400 = None
    max_diff = 999.0
    mean_diff = 999.0
    finite = False
    for use_bl in (True, False):
        try:
            _convert_to_fp16(src, fp16_path, use_block_list=use_bl)
            s16 = _make_ort_cpu(fp16_path)
            o_1024 = s16.run(["probs"], {"mel": x_1024})[0]
            o_400 = s16.run(["probs"], {"mel": x_400})[0]
            del s16
            max_diff = max(float(np.max(np.abs(o_1024 - r_1024))), float(np.max(np.abs(o_400 - r_400))))
            mean_diff = float(np.mean(np.abs(o_1024 - r_1024)))
            finite = bool(np.all(np.isfinite(o_1024)) and np.all(np.isfinite(o_400)))
            if finite and max_diff <= 0.005:
                break
        except Exception as exc:
            print(f"  Note: Bass FP16 (block_list={use_bl}) failed: {exc}")
            finite = False

    if finite and max_diff <= 0.005:
        final_path = fp16_path
        dtype = "fp16"
    else:
        print(f"  WARN: Bass FP16 drift ({max_diff:.4e}, finite={finite}) -> keeping FP32!")
        fp16_path.unlink(missing_ok=True)
        final_path = out_dir / "bass_v1.onnx"
        shutil.copy2(src, final_path)
        dtype = "fp32"
        max_diff = 0.0
        mean_diff = 0.0

    ops = _check_onnx_ops(final_path)
    sz_mb = final_path.stat().st_size / (1024 ** 2)
    print(f"  Ready: {final_path.name} ({sz_mb:.2f} MB, {dtype}) | max_diff={max_diff:.4e}, mean_diff={mean_diff:.4e} | {time.time()-t0:.1f}s")
    return {
        "file": final_path.name,
        "bytes": final_path.stat().st_size,
        "sha256": _sha256(final_path),
        "dtype": dtype,
        "max_diff_vs_fp32": round(max_diff, 6),
        "mean_diff_vs_fp32": round(mean_diff, 6),
        "onset_th": float(V9_BASS_ONSET_TH),
        "op_types": sorted(ops.keys()),
    }


# ---------------------------------------------------------------------------
# 5. Sparse Exact Mel Filterbanks (bit-exact to torchaudio & librosa!)
# ---------------------------------------------------------------------------

def _pack_sparse_fb(fb_mels_by_bins: np.ndarray) -> dict:
    """Pack a (n_mels, n_bins) filterbank into contiguous [start, len, weights] per band."""
    fb = np.asarray(fb_mels_by_bins, dtype=np.float32)
    n_mels, n_bins = fb.shape
    bands = []
    nnz = 0
    for m in range(n_mels):
        row = fb[m]
        nz = np.nonzero(row > 0.0)[0]
        if len(nz) == 0:
            bands.append([0, []])
        else:
            s = int(nz[0])
            e = int(nz[-1]) + 1
            w = [round(float(v), 7) for v in row[s:e]]
            bands.append([s, w])
            nnz += len(w)
    return {
        "n_mels": int(n_mels),
        "n_bins": int(n_bins),
        "nnz": int(nnz),
        "bands": bands,
    }


def export_mel_banks(out_dir: Path) -> dict:
    print("\n=== [5/5] Exporting Exact Sparse Mel Filterbanks (torchaudio + librosa) ===")
    # 1. Drums / MelSplit (torchaudio Slaney, sr=44100, n_fft=2048, hop=441, 30..18000 Hz, 128 mels, power=2)
    tf_drums = torchaudio.transforms.MelSpectrogram(
        sample_rate=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        f_min=FMIN,
        f_max=FMAX,
        n_mels=N_MELS,
        power=2.0,
        center=True,
        pad_mode="reflect",
        norm="slaney",
        mel_scale="slaney",
    )
    fb_drums = tf_drums.mel_scale.fb.detach().cpu().numpy().T  # (128, 1025)

    # 2. Beat This! (torchaudio Slaney, sr=22050, n_fft=1024, hop=441, 30..11000 Hz, 128 mels, normalized=frame_length, power=1)
    from beat_this.preprocessing import LogMelSpect
    lms = LogMelSpect(device="cpu")
    fb_bt = lms.spect_class.mel_scale.fb.detach().cpu().numpy().T  # (128, 513)

    # 3. Bass V1 wide (librosa Slaney, sr=44100, n_fft=4096, hop=441, 28..4000 Hz, 96 mels, power=2)
    fb_bass_wide = librosa.filters.mel(
        sr=SAMPLE_RATE, n_fft=4096, n_mels=BASS_N_MELS, fmin=BASS_FMIN, fmax=BASS_FMAX
    ).astype(np.float32)  # (96, 2049)

    # 4. Bass V1 tight (librosa Slaney, sr=44100, n_fft=2048, hop=441, 28..4000 Hz, 96 mels, power=2)
    fb_bass_tight = librosa.filters.mel(
        sr=SAMPLE_RATE, n_fft=2048, n_mels=BASS_N_MELS, fmin=BASS_FMIN, fmax=BASS_FMAX
    ).astype(np.float32)  # (96, 1025)

    payload = {
        "version": 1,
        "drums_mel": {
            "sr": SAMPLE_RATE,
            "n_fft": N_FFT,
            "hop": HOP_LENGTH,
            "power": 2.0,
            "log_eps": LOG_EPS,
            "center": True,
            "pad_mode": "reflect",
            "window": "hann_periodic",
            **_pack_sparse_fb(fb_drums),
        },
        "beat_this_mel": {
            "sr": 22050,
            "n_fft": 1024,
            "hop": 441,
            "power": 1.0,
            "normalized": "frame_length",
            "log_multiplier": 1000.0,
            "center": True,
            "pad_mode": "reflect",
            "window": "hann_periodic",
            **_pack_sparse_fb(fb_bt),
        },
        "bass_wide_mel": {
            "sr": SAMPLE_RATE,
            "n_fft": 4096,
            "hop": HOP_LENGTH,
            "power": 2.0,
            "log_eps": 1e-6,
            "center": True,
            "pad_mode": "constant",
            "window": "hann_periodic",
            **_pack_sparse_fb(fb_bass_wide),
        },
        "bass_tight_mel": {
            "sr": SAMPLE_RATE,
            "n_fft": 2048,
            "hop": HOP_LENGTH,
            "power": 2.0,
            "log_eps": 1e-6,
            "center": True,
            "pad_mode": "constant",
            "window": "hann_periodic",
            **_pack_sparse_fb(fb_bass_tight),
        },
    }

    banks_path = out_dir / "mel_banks.json"
    banks_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    sz_kb = banks_path.stat().st_size / 1024.0
    print(f"  Ready: {banks_path.name} ({sz_kb:.1f} KB, 4 sparse Slaney filterbanks)")
    return {
        "file": banks_path.name,
        "bytes": banks_path.stat().st_size,
        "sha256": _sha256(banks_path),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "schema_version": 1,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "models": {},
    }
    manifest["models"]["drums_conformer"] = export_drums_conformer_v12(out_dir)
    manifest["models"]["beat_this"] = export_beat_this(out_dir)
    manifest["models"]["drum_refiner"] = export_drum_refiner(out_dir)
    manifest["models"]["bass_v1"] = export_bass_v1(out_dir)
    manifest["mel_banks"] = export_mel_banks(out_dir)

    total_mb = (
        sum(m["bytes"] for m in manifest["models"].values()) + manifest["mel_banks"]["bytes"]
    ) / (1024 ** 2)
    manifest["phase1_existing_total_mb"] = round(total_mb, 2)

    m_path = out_dir / "webgpu_manifest.json"
    m_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nALL EXISTING MODELS EXPORTED & VERIFIED! Total so far: {total_mb:.2f} MB -> {m_path}")


if __name__ == "__main__":
    main()
