"""Phase 5 (V12, Cloud -> RX 6600 8 GB ROCm): Blind Evaluation, RX 6600 Weight Export & `.tar.zst` Packaging.

Upon finishing Cloud GPU training:
  1. Sanitizes & verifies release weights ready for AMD RX 6600 8 GB ROCm inference:
       - `checkpoints/drums_conformer_v12_best.pt` (EMA fp32 CPU, uncompiled, embedded Temperature Scaling)
       - `checkpoints/drum_onset_refiner_v11.onnx` + `drum_onset_refiner_v11_best.pt` + `_meta.json` (ORT parity verified)
       - `checkpoints/guitar_transformer_v12_best.pt` (EMA fp32 CPU, uncompiled, exact `load_guitar_v12_model` schema)
  2. Runs V12 inference (`v12_clean` Pro Drums + `v12_gen` Guitar Best-of-8) over the frozen 60-song
     Blind Test (`blind_standard`, `blind_toms_rich`, `blind_fast_dense`) and evaluates via `eval_v12_suite.py`.
  3. Saves `reports/v12_blind_eval_report.json` and `reports/release_manifest.json` (SHA-256 checksums, sizes, VRAM check).
  4. Packages everything cleanly with relative paths into `v12_release_artifacts.tar.zst` and verifies archive integrity.
"""
from __future__ import annotations

import argparse
import gc
import io
import json
import logging
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any

import numpy as np
import onnxruntime as ort
import torch

# Ensure ml/ is importable when invoked as `python ml/cloud/export_for_rx6600.py`
_ML_DIR = Path(__file__).resolve().parent.parent
if str(_ML_DIR) not in sys.path:
    sys.path.insert(0, str(_ML_DIR))

from cloud.cloud_utils import (
    atomic_torch_save,
    atomic_write_json,
    configure_cuda_speed,
    format_duration,
    load_audio_stereo,
    resolve_song_files,
    sha256_file,
    strip_compiled_state_dict,
)
from cloud.train_drums_v12 import export_refiner_v11_onnx
from config import CHECKPOINTS_DIR, DATA_DIR, FPS, NUM_CLASSES, SAMPLE_RATE
from drum_onset_refiner_v11 import DrumOnsetRefinerV11, refine_drum_probs_with_v11_refiner
from drums_conformer_v11 import (
    DrumsConformerV11,
    infer_drums_conformer_v11_probs,
    load_drums_conformer_v11,
)
from drums_v4_model import compute_drums_v4_features
from eval_v12_suite import evaluate_v12_suite, format_suite_summary
from guitar_transformer_v12 import GuitarTransformerV12, load_guitar_v12_model, save_guitar_v12_checkpoint
from guitar_v12_dataset import _load_ymt3_notes_json, chart_beats_from_midi
from pipeline.drums_pipeline import (
    V12_DRUM_DECODER_CFG,
    V12_DRUM_REF11_WEIGHTS,
    V12_DRUM_THRESHOLDS,
    probs_to_hits,
)
from pipeline.guitar_pipeline import run_guitar_v12_gen
from v8_utils import compute_tom_cqt_3ch

log = logging.getLogger("export_for_rx6600")

BLIND_SLICES = ("blind_standard", "blind_toms_rich", "blind_fast_dense")
DS_TAGS = ("kick", "snare", "toms", "hh", "ride", "crash")


# ---------------------------------------------------------------------------
# 1. RX 6600 8 GB ROCm Weight Sanitization & Compatibility Verification
# ---------------------------------------------------------------------------

def _assert_no_rnn_modules(model: torch.nn.Module, name: str) -> None:
    """Guarantee zero LSTM/GRU/RNN modules (MIOpen/ROCm bottleneck)."""
    for mod_name, mod in model.named_modules():
        if isinstance(mod, (torch.nn.LSTM, torch.nn.GRU, torch.nn.RNN)):
            raise RuntimeError(f"Model {name} contains forbidden RNN layer {mod_name} (not ROCm-clean V12)")


def export_clean_drums_conformer(src_ckpt: Path, dst_ckpt: Path) -> dict[str, Any]:
    """Strip training-only state & torch.compile prefixes; verify RX 6600 ROCm load & Temperature Scaling."""
    ck = torch.load(src_ckpt, map_location="cpu", weights_only=False)
    model_cfg = dict(ck.get("model_cfg") or {"d_model": 512, "n_layers": 8, "n_heads": 8, "ffn_dim": 1536})
    raw_sd = ck.get("ema_state_dict") if (ck.get("ema_state_dict") is not None and ck.get("use_ema", True)) else ck["model_state_dict"]
    if isinstance(raw_sd, dict) and "module" in raw_sd and isinstance(raw_sd["module"], dict):
        raw_sd = raw_sd["module"]
    clean_sd = strip_compiled_state_dict(raw_sd)

    # Convert fp16/bf16 weights to fp32 CPU for universal ROCm/CPU loading (autocast handles fp16 at runtime)
    clean_sd = {
        k: (v.float() if isinstance(v, torch.Tensor) and v.is_floating_point() else v)
        for k, v in clean_sd.items()
    }

    temps = ck.get("class_temperatures")
    if "class_temperatures" not in clean_sd:
        t_vec = torch.as_tensor(temps if temps is not None else [1.0] * NUM_CLASSES, dtype=torch.float32).view(NUM_CLASSES).clamp(0.25, 5.0)
        clean_sd["class_temperatures"] = t_vec
    else:
        clean_sd["class_temperatures"] = clean_sd["class_temperatures"].float().view(NUM_CLASSES).clamp(0.25, 5.0)

    temps_list = [round(float(x), 4) for x in clean_sd["class_temperatures"].tolist()]
    val_thresholds = [round(float(x), 4) for x in (ck.get("val_thresholds") or V12_DRUM_THRESHOLDS)]

    export_payload = {
        "version": "v12_release_rx6600",
        "model_cfg": model_cfg,
        "model_state_dict": clean_sd,
        "ema_state_dict": clean_sd,
        "use_ema": True,
        "class_temperatures": temps_list,
        "val_thresholds": val_thresholds,
        "refiner_weights": list(V12_DRUM_REF11_WEIGHTS),
        "best_val_total": float(ck.get("best_val_total", 0.0)),
        "temperature_calibration": ck.get("temperature_calibration"),
        "exported_at": time.time(),
    }
    atomic_torch_save(export_payload, dst_ckpt)

    # Verify strict load + zero RNN ops + 1 CPU smoke forward
    model = load_drums_conformer_v11(dst_ckpt, device="cpu")
    _assert_no_rnn_modules(model, "DrumsConformerV11")
    n_params = sum(p.numel() for p in model.parameters())
    with torch.no_grad():
        out = model(torch.zeros(1, 7, 128, 32), torch.zeros(1, 3, 96, 32), apply_temperature=True)
        assert out["mc_onset_probs"].shape == (1, 32, NUM_CLASSES)
        assert torch.isfinite(out["mc_onset_probs"]).all()

    return {
        "path": str(dst_ckpt),
        "size_mb": round(dst_ckpt.stat().st_size / (1024 * 1024), 2),
        "n_params": int(n_params),
        "model_cfg": model_cfg,
        "class_temperatures": temps_list,
        "val_thresholds": val_thresholds,
    }


def export_clean_drum_refiner(
    src_pt: Path,
    dst_pt: Path,
    dst_onnx: Path,
    dst_meta: Path,
) -> dict[str, Any]:
    """Sanitize DrumOnsetRefinerV11 .pt, export verified ONNX opset 17, and verify ORT parity."""
    ck = torch.load(src_pt, map_location="cpu", weights_only=False)
    raw_sd = ck.get("ema_state_dict") if (ck.get("ema_state_dict") is not None and ck.get("use_ema", True)) else ck["model_state_dict"]
    if isinstance(raw_sd, dict) and "module" in raw_sd and isinstance(raw_sd["module"], dict):
        raw_sd = raw_sd["module"]
    clean_sd = {
        k: (v.float() if isinstance(v, torch.Tensor) and v.is_floating_point() else v)
        for k, v in strip_compiled_state_dict(raw_sd).items()
    }
    clean_pt = {
        "version": "v12_release_rx6600",
        "model_state_dict": clean_sd,
        "ema_state_dict": clean_sd,
        "use_ema": True,
        "mel_mean": np.asarray(ck["mel_mean"], dtype=np.float32),
        "mel_std": np.asarray(ck["mel_std"], dtype=np.float32),
        "cqt_mean": np.asarray(ck["cqt_mean"], dtype=np.float32),
        "cqt_std": np.asarray(ck["cqt_std"], dtype=np.float32),
        "best_score": float(ck.get("best_score", 0.0)),
        "val_macro": float(ck.get("val_macro", 0.0)),
        "val_micro": float(ck.get("val_micro", 0.0)),
        "val_tom_f1": float(ck.get("val_tom_f1", 0.0)),
        "val_thresholds": ck.get("val_thresholds"),
        "per_class": ck.get("per_class", {}),
        "epoch": int(ck.get("epoch", 0)),
        "exported_at": time.time(),
    }
    atomic_torch_save(clean_pt, dst_pt)

    m_chk = DrumOnsetRefinerV11(dropout=0.0).eval()
    m_chk.load_state_dict(clean_sd, strict=True)
    _assert_no_rnn_modules(m_chk, "DrumOnsetRefinerV11")
    n_params = sum(p.numel() for p in m_chk.parameters())

    onnx_diff = export_refiner_v11_onnx(dst_pt, dst_onnx, dst_meta)
    return {
        "pt_path": str(dst_pt),
        "onnx_path": str(dst_onnx),
        "meta_path": str(dst_meta),
        "pt_size_mb": round(dst_pt.stat().st_size / (1024 * 1024), 2),
        "onnx_size_mb": round(dst_onnx.stat().st_size / (1024 * 1024), 2),
        "n_params": int(n_params),
        "onnx_max_diff": onnx_diff,
    }


def export_clean_guitar_v12(src_ckpt: Path, dst_ckpt: Path) -> dict[str, Any]:
    """Sanitize GuitarTransformerV12 checkpoint for RX 6600 8 GB ROCm inference and verify load."""
    ck = torch.load(src_ckpt, map_location="cpu", weights_only=False)
    cfg_dict = dict(ck["config"])
    raw_sd = ck.get("model")
    if raw_sd is None:
        raw_sd = ck.get("ema_state_dict") or ck["model_state_dict"]
    if isinstance(raw_sd, dict) and "module" in raw_sd and isinstance(raw_sd["module"], dict):
        raw_sd = raw_sd["module"]
    clean_sd = {
        k: (v.float() if isinstance(v, torch.Tensor) and v.is_floating_point() else v)
        for k, v in strip_compiled_state_dict(raw_sd).items()
    }

    from guitar_transformer_v12 import GuitarV12Config

    model = GuitarTransformerV12(GuitarV12Config(**cfg_dict)).eval()
    model.load_state_dict(clean_sd, strict=True)
    _assert_no_rnn_modules(model, "GuitarTransformerV12")
    extra = dict(ck.get("extra") or {})
    extra["exported_at"] = time.time()
    extra["rx6600_rocm_ready"] = True
    save_guitar_v12_checkpoint(model, dst_ckpt, extra=extra)

    # Re-load via official production loader
    loaded = load_guitar_v12_model(dst_ckpt, device="cpu")
    pc = loaded.count_params()
    return {
        "path": str(dst_ckpt),
        "size_mb": round(dst_ckpt.stat().st_size / (1024 * 1024), 2),
        "params": pc,
        "config": cfg_dict,
    }


# ---------------------------------------------------------------------------
# 2. Blind Test Inference (60 frozen songs) -> eval_v12_suite.py
# ---------------------------------------------------------------------------

def run_blind_test_inference(
    *,
    catalog_path: Path,
    splits_path: Path,
    songs_root: Path,
    cache_dir: Path | None,
    pred_dir: Path,
    drums_ckpt: Path,
    refiner_onnx: Path,
    guitar_ckpt: Path,
    slices: list[str] | None = None,
    device: str = "cpu",
    n_candidates: int = 8,
    seg_frames: int = 1024,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run clean V12 Pro Drums + Guitar V12 Gen inference on all frozen Blind Test songs."""
    t0 = time.perf_counter()
    pred_dir = Path(pred_dir)
    pred_dir.mkdir(parents=True, exist_ok=True)

    catalog = json.loads(Path(catalog_path).read_text(encoding="utf-8"))
    splits = json.loads(Path(splits_path).read_text(encoding="utf-8"))["splits"]
    by_id = {s["id"]: s for s in catalog.get("songs", [])}
    target_slices = list(slices or BLIND_SLICES)

    blind_entries: list[dict[str, Any]] = []
    seen: set[str] = set()
    for sl in target_slices:
        for sid in splits.get(sl, []):
            if sid in by_id and sid not in seen:
                seen.add(sid)
                blind_entries.append(by_id[sid])

    # Load Drums models once
    ck_d = torch.load(drums_ckpt, map_location="cpu", weights_only=False)
    drum_ths = [float(x) for x in (ck_d.get("val_thresholds") or V12_DRUM_THRESHOLDS)]
    conf_model = load_drums_conformer_v11(drums_ckpt, device=device)
    ref_sess = ort.InferenceSession(str(refiner_onnx), providers=["CPUExecutionProvider"])
    guitar_model = load_guitar_v12_model(guitar_ckpt, device=device)

    n_done = 0
    n_skipped = 0
    n_failed = 0
    eff_cands = 2 if dry_run else int(n_candidates)
    eff_seg = 128 if dry_run else int(seg_frames)

    for entry in blind_entries:
        sid = entry["id"]
        out_json = pred_dir / f"{sid}.json"
        if out_json.is_file() and out_json.stat().st_size > 20:
            n_skipped += 1
            continue

        try:
            files = resolve_song_files(entry, songs_root)
            bpm = float(entry.get("bpm_median") or 120.0)
            drum_events: list[dict[str, Any]] = []
            guitar_events: list[dict[str, Any]] = []

            # --- Pro Drums v12_clean ---
            if entry.get("has_valid_drums"):
                cached_d = (cache_dir / "drums" / f"{sid}.npz") if cache_dir else None
                if cached_d is not None and cached_d.is_file():
                    with np.load(cached_d) as z:
                        f7 = z["feat"].astype(np.float32)
                        cqt = z["tom_cqt"].astype(np.float32) if "tom_cqt" in z.files else None
                        ds_envs_mat = z["ds_envs"].astype(np.float32) if "ds_envs" in z.files else None
                else:
                    d_paths = files["drum_paths"] or files["full_mix_paths"]
                    drums_st = load_audio_stereo(d_paths, target_sr=SAMPLE_RATE)
                    f7 = compute_drums_v4_features(drums_st, None, sr=SAMPLE_RATE)
                    cqt = compute_tom_cqt_3ch(None, int(f7.shape[1]), sr=SAMPLE_RATE)
                    ds_envs_mat = np.zeros((len(DS_TAGS), int(f7.shape[1])), dtype=np.float32)

                probs = infer_drums_conformer_v11_probs(
                    f7,
                    cqt,
                    model=conf_model,
                    device=device,
                    seg_frames=eff_seg,
                    overlap=0.5,
                    apply_temperature=True,
                )
                if cqt is not None and ds_envs_mat is not None and len(probs) >= 16:
                    probs = refine_drum_probs_with_v11_refiner(
                        probs,
                        f7,
                        cqt,
                        ds_envs_mat,
                        ref_sess,
                        class_weights=V12_DRUM_REF11_WEIGHTS,
                        two_pass=True,
                        fps=FPS,
                    )
                ds_env_dict = (
                    {tag: ds_envs_mat[i] for i, tag in enumerate(DS_TAGS)}
                    if (ds_envs_mat is not None and ds_envs_mat.shape[0] >= len(DS_TAGS))
                    else None
                )
                hits = probs_to_hits(
                    probs,
                    drum_ths,
                    sensitivity=2,
                    drumsep_envs=ds_env_dict,
                    bpm=bpm,
                    **V12_DRUM_DECODER_CFG,
                )
                drum_events = [
                    {"t": round(float(h["t"]), 5), "lane": int(h["lane"]), "cymbal": bool(h["cymbal"])}
                    for h in hits
                ]

            # --- Guitar v12_gen (Best-of-N deterministic verifier) ---
            if entry.get("has_valid_guitar"):
                g_sep_p = (cache_dir / "guitar_sep" / f"{sid}.ogg") if cache_dir else None
                if g_sep_p is not None and g_sep_p.is_file():
                    lead_mono = load_audio_stereo([g_sep_p], target_sr=SAMPLE_RATE).mean(axis=0)
                else:
                    g_paths = files["guitar_paths"] or files["full_mix_paths"]
                    lead_mono = load_audio_stereo(g_paths, target_sr=SAMPLE_RATE).mean(axis=0)

                chart_p = files["chart_path"]
                delay = float(entry.get("delay_sec") or 0.0)
                if chart_p is not None:
                    beats, downbeat_p, time_sig = chart_beats_from_midi(chart_p, delay_sec=delay)
                else:
                    dur = len(lead_mono) / float(SAMPLE_RATE)
                    dt = 60.0 / max(40.0, bpm)
                    beats = [k * dt for k in range(max(4, int(dur / dt) + 2))]
                    downbeat_p, time_sig = 0, 4

                ymt3_notes = None
                if cache_dir is not None:
                    yp = cache_dir / "ymt3_cache" / f"{sid}.json"
                    if yp.is_file():
                        ymt3_notes = _load_ymt3_notes_json(yp)

                g_notes, _ = run_guitar_v12_gen(
                    guitar_model,
                    lead_mono,
                    beats,
                    downbeat_p,
                    time_sig,
                    bpm,
                    ymt3_notes,
                    n_candidates=eff_cands,
                    block_bars=4 if dry_run else 8,
                    device=device,
                    seed=1234,
                )
                beat_sec = 60.0 / max(40.0, bpm)
                guitar_events = [
                    {
                        "t": round(float(n["t"]), 5),
                        "lanes": [int(x) for x in n["lanes"]],
                        "frets": [int(x) for x in n["lanes"]],
                        "len": int(n.get("len", 0)),
                        "dur": round(float(n.get("len", 0)) / 192.0 * beat_sec, 5),
                        "is_sustain": int(n.get("len", 0)) > 0,
                    }
                    for n in g_notes
                ]

            atomic_write_json({"id": sid, "drums": drum_events, "guitar": guitar_events}, out_json)
            n_done += 1
        except Exception as exc:
            log.warning("Blind inference failed for %s: %s", sid, exc)
            n_failed += 1

    conf_model.to("cpu")
    guitar_model.to("cpu")
    del conf_model, guitar_model, ref_sess
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "n_target_songs": len(blind_entries),
        "n_inferred": n_done,
        "n_skipped_cached": n_skipped,
        "n_failed": n_failed,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 3. `.tar.zst` Packaging & Integrity Verification
# ---------------------------------------------------------------------------

def create_tar_zst_archive(stage_dir: Path, out_archive: Path, level: int = 9) -> dict[str, Any]:
    """Pack all files under `stage_dir` with relative paths into `out_archive` (.tar.zst) and verify."""
    out_archive = Path(out_archive)
    out_archive.parent.mkdir(parents=True, exist_ok=True)
    tmp_archive = out_archive.with_name(out_archive.name + ".tmp")

    rel_files = sorted(
        (p.relative_to(stage_dir) for p in stage_dir.rglob("*") if p.is_file()),
        key=lambda r: r.as_posix(),
    )

    zstd_bin = shutil.which("zstd")
    tar_bin = shutil.which("tar")
    backend = "python_zstandard"

    if zstd_bin and tar_bin:
        backend = "cli_zstd"
        with tempfile.NamedTemporaryFile(suffix=".tar", delete=False) as tf_tmp:
            tmp_tar = Path(tf_tmp.name)
        try:
            with tarfile.open(tmp_tar, "w") as tf:
                for rel in rel_files:
                    tf.add(stage_dir / rel, arcname=rel.as_posix(), recursive=False)
            proc = subprocess.run(
                [zstd_bin, f"-{int(level)}", "-T0", "-f", str(tmp_tar), "-o", str(tmp_archive)],
                capture_output=True,
                check=False,
            )
            if proc.returncode != 0 or not tmp_archive.is_file():
                err = proc.stderr.decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"zstd compression failed: {err}")
            # Verify archive integrity via zstd -t
            chk = subprocess.run([zstd_bin, "-t", str(tmp_archive)], capture_output=True, check=False)
            if chk.returncode != 0:
                raise RuntimeError(f"zstd integrity test failed: {chk.stderr.decode('utf-8', errors='replace')}")
        finally:
            tmp_tar.unlink(missing_ok=True)
    else:
        import zstandard as zstd

        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tf:
            for rel in rel_files:
                tf.add(stage_dir / rel, arcname=rel.as_posix(), recursive=False)
        cctx = zstd.ZstdCompressor(level=int(level))
        tmp_archive.write_bytes(cctx.compress(buf.getvalue()))

        # Verify decompression stream cleanly
        dctx = zstd.ZstdDecompressor()
        dec = dctx.decompress(tmp_archive.read_bytes())
        with tarfile.open(fileobj=io.BytesIO(dec), mode="r") as tf_chk:
            names = {m.name for m in tf_chk.getmembers() if m.isfile()}
            expected = {r.as_posix() for r in rel_files}
            if names != expected:
                raise RuntimeError(f"Archive verification mismatch: {names ^ expected}")

    tmp_archive.replace(out_archive)
    return {
        "archive_path": str(out_archive),
        "backend": backend,
        "size_mb": round(out_archive.stat().st_size / (1024 * 1024), 2),
        "sha256": sha256_file(out_archive),
        "n_files": len(rel_files),
        "members": [r.as_posix() for r in rel_files],
    }


def extract_tar_zst_archive(archive_path: Path, dest_dir: Path) -> list[str]:
    """Decompress a `.tar.zst` archive into `dest_dir` (using zstd CLI or Python zstandard)."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    zstd_bin = shutil.which("zstd")
    if zstd_bin:
        with tempfile.NamedTemporaryFile(suffix=".tar", delete=False) as tf_tmp:
            tmp_tar = Path(tf_tmp.name)
        try:
            proc = subprocess.run(
                [zstd_bin, "-d", "-f", str(archive_path), "-o", str(tmp_tar)],
                capture_output=True,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"zstd decompress failed: {proc.stderr.decode('utf-8', errors='replace')}")
            with tarfile.open(tmp_tar, "r") as tf:
                names = [m.name for m in tf.getmembers() if m.isfile()]
                tf.extractall(dest_dir)
            return names
        finally:
            tmp_tar.unlink(missing_ok=True)
    else:
        import zstandard as zstd

        dctx = zstd.ZstdDecompressor()
        raw = dctx.decompress(Path(archive_path).read_bytes())
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r") as tf:
            names = [m.name for m in tf.getmembers() if m.isfile()]
            tf.extractall(dest_dir)
        return names


# ---------------------------------------------------------------------------
# 4. Main Export Orchestrator
# ---------------------------------------------------------------------------

def run_export_for_rx6600(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    device = "cpu" if args.dry_run else ("cuda" if torch.cuda.is_available() else "cpu")
    hw = configure_cuda_speed(device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stage_dir = out_dir / "v12_release_staging"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    ckpt_stage = stage_dir / "checkpoints"
    rep_stage = stage_dir / "reports"
    ckpt_stage.mkdir(parents=True, exist_ok=True)
    rep_stage.mkdir(parents=True, exist_ok=True)

    # 1. Export & verify RX 6600 ROCm checkpoints
    print("[Export RX 6600] Sanitizing & verifying release weights...", flush=True)
    dst_drums_pt = ckpt_stage / "drums_conformer_v12_best.pt"
    dst_ref_pt = ckpt_stage / "drum_onset_refiner_v11_best.pt"
    dst_ref_onnx = ckpt_stage / "drum_onset_refiner_v11.onnx"
    dst_ref_meta = ckpt_stage / "drum_onset_refiner_v11_meta.json"
    dst_guitar_pt = ckpt_stage / "guitar_transformer_v12_best.pt"

    drums_info = export_clean_drums_conformer(args.drums_ckpt, dst_drums_pt)
    refiner_info = export_clean_drum_refiner(args.refiner_pt, dst_ref_pt, dst_ref_onnx, dst_ref_meta)
    guitar_info = export_clean_guitar_v12(args.guitar_ckpt, dst_guitar_pt)

    total_weights_mb = round(
        drums_info["size_mb"] + refiner_info["onnx_size_mb"] + guitar_info["size_mb"], 2
    )
    print(
        f"  -> DrumsConformerV12: {drums_info['size_mb']} MB | "
        f"RefinerV11 ONNX: {refiner_info['onnx_size_mb']} MB (diff={refiner_info['onnx_max_diff']:.2e}) | "
        f"GuitarV12: {guitar_info['size_mb']} MB | Active inference weights: {total_weights_mb} MB",
        flush=True,
    )

    # 2. Blind Test Evaluation via eval_v12_suite.py
    pred_dir = Path(args.pred_dir or (out_dir / "blind_predictions"))
    infer_stats: dict[str, Any] | None = None
    if not args.oracle_self_check and not args.skip_inference:
        print("[Export RX 6600] Running V12 inference on frozen Blind Test...", flush=True)
        infer_stats = run_blind_test_inference(
            catalog_path=args.catalog,
            splits_path=args.splits,
            songs_root=args.songs_root,
            cache_dir=args.cache_dir,
            pred_dir=pred_dir,
            drums_ckpt=dst_drums_pt,
            refiner_onnx=dst_ref_onnx,
            guitar_ckpt=dst_guitar_pt,
            slices=args.slices,
            device=device,
            n_candidates=int(args.n_candidates),
            seg_frames=int(args.seg_frames),
            dry_run=args.dry_run,
        )
        print(f"  -> Blind inference stats: {infer_stats}", flush=True)

    print("[Export RX 6600] Running eval_v12_suite.py on frozen Blind Test...", flush=True)
    eval_report = evaluate_v12_suite(
        catalog_path=args.catalog,
        splits_path=args.splits,
        songs_root=args.songs_root,
        pred_dir=None if args.oracle_self_check else pred_dir,
        oracle_self_check=bool(args.oracle_self_check),
        slices=args.slices,
    )
    print(format_suite_summary(eval_report), flush=True)

    eval_report_path = rep_stage / "v12_blind_eval_report.json"
    atomic_write_json(eval_report, eval_report_path)
    atomic_write_json(eval_report, out_dir / "v12_blind_eval_report.json")

    # 3. Release manifest with SHA-256 checksums and RX 6600 8 GB compatibility checks
    artifact_files: dict[str, dict[str, Any]] = {}
    for rel_p in sorted((p.relative_to(stage_dir) for p in stage_dir.rglob("*") if p.is_file()), key=lambda r: r.as_posix()):
        fp = stage_dir / rel_p
        artifact_files[rel_p.as_posix()] = {
            "size_bytes": fp.stat().st_size,
            "size_mb": round(fp.stat().st_size / (1024 * 1024), 3),
            "sha256": sha256_file(fp),
        }

    manifest = {
        "version": "v12_release_rx6600",
        "created_at": time.time(),
        "export_device": hw,
        "target_hardware": "AMD Radeon RX 6600 8 GB (ROCm / HIP, HSA_OVERRIDE_GFX_VERSION=10.3.0)",
        "rx6600_vram_budget_ok": total_weights_mb < 1500.0,
        "active_inference_weights_mb": total_weights_mb,
        "models": {
            "drums_conformer_v12": drums_info,
            "drum_onset_refiner_v11": refiner_info,
            "guitar_transformer_v12": guitar_info,
        },
        "blind_inference": infer_stats,
        "blind_eval_overall": eval_report.get("overall", {}),
        "files": artifact_files,
    }
    atomic_write_json(manifest, rep_stage / "release_manifest.json")
    atomic_write_json(manifest, out_dir / "release_manifest.json")

    # 4. Pack & verify `v12_release_artifacts.tar.zst`
    archive_path = Path(args.archive_path or (out_dir / "v12_release_artifacts.tar.zst"))
    archive_info = create_tar_zst_archive(stage_dir, archive_path, level=int(args.zstd_level))
    print(
        f"\n[Export RX 6600 Done] Archive: {archive_info['archive_path']} "
        f"({archive_info['size_mb']} MB, {archive_info['n_files']} files, backend={archive_info['backend']}) "
        f"in {format_duration(time.perf_counter() - t0)}",
        flush=True,
    )

    return {
        "manifest": manifest,
        "eval_report": eval_report,
        "archive": archive_info,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Run Blind Test evaluation (eval_v12_suite.py), export RX 6600 ROCm weights, and pack v12_release_artifacts.tar.zst."
    )
    ap.add_argument("--drums-ckpt", type=Path, default=CHECKPOINTS_DIR / "drums_conformer_v12_best.pt")
    ap.add_argument("--refiner-pt", type=Path, default=CHECKPOINTS_DIR / "drum_onset_refiner_v11_best.pt")
    ap.add_argument("--guitar-ckpt", type=Path, default=CHECKPOINTS_DIR / "guitar_transformer_v12_best.pt")
    ap.add_argument("--songs-root", type=Path, required=True, help="Unpacked cloud shards dir or local songs root")
    ap.add_argument("--cache-dir", type=Path, default=None, help="Output dir from cloud_prepare_cache.py")
    ap.add_argument("--catalog", type=Path, default=DATA_DIR / "v12" / "v12_catalog.json")
    ap.add_argument("--splits", type=Path, default=DATA_DIR / "v12" / "v12_splits.json")
    ap.add_argument("--out-dir", type=Path, default=Path("/workspace/v12_release"))
    ap.add_argument("--archive-path", type=Path, default=None, help="Override path for v12_release_artifacts.tar.zst")
    ap.add_argument("--pred-dir", type=Path, default=None, help="Directory to save/read blind predictions")
    ap.add_argument("--slices", nargs="+", default=None, help="Blind slices to evaluate (default: all 3)")
    ap.add_argument("--n-candidates", type=int, default=8, help="Best-of-N candidates for Guitar V12 verifier")
    ap.add_argument("--seg-frames", type=int, default=1024)
    ap.add_argument("--zstd-level", type=int, default=9)
    ap.add_argument("--skip-inference", action="store_true", help="Reuse existing --pred-dir without running inference")
    ap.add_argument("--oracle-self-check", action="store_true", help="Run eval_v12_suite in oracle self-check mode")
    ap.add_argument("--dry-run", action="store_true", help="Fast CPU smoke test export + blind eval + tar.zst")
    return ap


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = build_arg_parser().parse_args()
    run_export_for_rx6600(args)


if __name__ == "__main__":
    main()
