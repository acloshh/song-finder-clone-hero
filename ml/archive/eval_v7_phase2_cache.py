"""Cache Phase 2 model inference (guitar_v7, drums_pro_v7, toms_centroid) for all 28 stratified benchmark songs."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time

from demucs.apply import apply_model
from demucs.pretrained import get_model
import numpy as np
import onnxruntime as ort
import torch

from chart_builder import normalize_loudness_stereo, predict_multichannel_onnx
from config import CHECKPOINTS_DIR, NUM_CLASSES, SAMPLE_RATE
from drums_v4_model import compute_drums_v4_features
from eval_v4_benchmark import _load_comm_mix, _load_rb_mix
from guitar_config import GUITAR_SAMPLE_RATE, MANIFEST_V5_PATH
from guitar_v4_features import compute_guitar_v4_features
from prepare_drums_v5_cache import _load_folder_mix
from pro_separator import separate_drum_parts_drumsep, separate_vocals_mdx_gpu

DEFAULT_V7_CACHE_DIR = Path(
    r"C:\Users\santi\.gemini\antigravity\brain\08ea58dc-1843-4431-89e6-af144cca4a8c\scratch\v7_bench_cache"
)
DEFAULT_P2_CACHE_DIR = Path(
    r"C:\Users\santi\.gemini\antigravity\brain\08ea58dc-1843-4431-89e6-af144cca4a8c\scratch\v7_bench_cache_p2"
)


def compute_toms_centroid_and_energy(f7: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract normalized low-to-mid spectral centroid & energy from f7[3] (DrumSep toms Log-Mel)."""
    if f7.ndim != 3 or f7.shape[0] < 4 or f7.shape[1] == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
    toms_log = np.clip(f7[3, :, :72].astype(np.float32, copy=False), -12.0, 12.0)
    floor = float(np.exp(-12.0))
    pwr = np.maximum(0.0, np.exp(toms_log) - floor)
    bins = np.linspace(0.0, 1.0, 72, dtype=np.float32)[None, :]
    energy = pwr.sum(axis=1).astype(np.float32)
    centroid = ((pwr * bins).sum(axis=1) / np.maximum(1e-7, energy)).astype(np.float32)
    return centroid, energy


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache Phase 2 benchmark predictions for all 28 stratified songs")
    parser.add_argument("--v7-cache-dir", type=Path, default=DEFAULT_V7_CACHE_DIR)
    parser.add_argument("--p2-cache-dir", type=Path, default=DEFAULT_P2_CACHE_DIR)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_V5_PATH)
    parser.add_argument("--skip-guitar", action="store_true")
    parser.add_argument("--skip-drums", action="store_true")
    args = parser.parse_args()

    args.p2_cache_dir.mkdir(parents=True, exist_ok=True)
    index = json.loads((args.v7_cache_dir / "index.json").read_text(encoding="utf-8"))
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    by_id = {s["id"]: s for s in manifest["songs"]}

    unique_ids: list[str] = []
    seen: set[str] = set()
    for sk in ("dev_rb", "dev_comm", "test_rb_legacy", "test_rb_extra", "test_comm_legacy", "test_comm_diverse"):
        for sid in index[sk]:
            if sid not in seen:
                seen.add(sid)
                unique_ids.append(sid)

    prov = [p for p in ("DmlExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
    print(f"[P2 Cache] Unique songs={len(unique_ids)} | providers={prov}", flush=True)

    g7_onnx = CHECKPOINTS_DIR / "guitar_v7.onnx"
    if not args.skip_guitar and g7_onnx.is_file():
        todo_g = [sid for sid in unique_ids if not (args.p2_cache_dir / f"{sid}_g7.npz").is_file()]
        if todo_g:
            g7_sess = ort.InferenceSession(str(g7_onnx), providers=prov)
            t0 = time.perf_counter()
            for idx, sid in enumerate(todo_g, 1):
                with np.load(args.v7_cache_dir / f"{sid}.npz") as z:
                    lead_m = z["lead_mono"].astype(np.float32)
                f5 = compute_guitar_v4_features(lead_m, sr=GUITAR_SAMPLE_RATE)
                p_g7 = predict_multichannel_onnx(f5, g7_sess, 29)
                tmp = args.p2_cache_dir / f"{sid}_g7.tmp.npz"
                np.savez(tmp, p_g7=p_g7.astype(np.float16))
                tmp.replace(args.p2_cache_dir / f"{sid}_g7.npz")
                print(f"  [G7 {idx}/{len(todo_g)}] {sid} ({time.perf_counter()-t0:.1f}s)", flush=True)
            del g7_sess
            gc.collect()

    d7_onnx = CHECKPOINTS_DIR / "drums_pro_v7.onnx"
    if not args.skip_drums and d7_onnx.is_file():
        todo_d = [sid for sid in unique_ids if not (args.p2_cache_dir / f"{sid}_d7.npz").is_file()]
        if todo_d:
            d7_sess = ort.InferenceSession(str(d7_onnx), providers=prov)
            demucs_6s = get_model("htdemucs_6s")
            demucs_6s.eval()
            t0 = time.perf_counter()
            for idx, sid in enumerate(todo_d, 1):
                t_s = time.perf_counter()
                s = by_id[sid]
                is_sng = bool(s.get("is_community") or s.get("chart_format") == "sng")
                if is_sng:
                    mix = _load_comm_mix(s)
                elif s.get("drum_stems") or s.get("accomp_stems"):
                    mix = _load_rb_mix(s)
                else:
                    mix = normalize_loudness_stereo(_load_folder_mix(Path(s["song_dir"]), target_sr=SAMPLE_RATE), sr=SAMPLE_RATE)

                vox = separate_vocals_mdx_gpu(mix, sr=SAMPLE_RATE)
                sep_in = vox["instrumental"] if vox is not None else mix
                wav_t = torch.from_numpy(np.ascontiguousarray(sep_in, dtype=np.float32)).unsqueeze(0)
                with torch.no_grad():
                    src = apply_model(demucs_6s, wav_t, device="cpu", shifts=1, split=True, overlap=0.20, progress=False)
                drums_st = src[0, demucs_6s.sources.index("drums")].cpu().numpy().astype(np.float32)
                del src, wav_t, vox, sep_in, mix

                ds_parts = separate_drum_parts_drumsep(drums_st, sr=SAMPLE_RATE, overlap=2)
                f7 = compute_drums_v4_features(drums_st, ds_parts, sr=SAMPLE_RATE)
                p_d7 = predict_multichannel_onnx(f7, d7_sess, NUM_CLASSES)
                toms_centroid, toms_energy = compute_toms_centroid_and_energy(f7)

                tmp = args.p2_cache_dir / f"{sid}_d7.tmp.npz"
                np.savez(
                    tmp,
                    p_d7=p_d7.astype(np.float16),
                    toms_centroid=toms_centroid.astype(np.float16),
                    toms_energy=toms_energy.astype(np.float16),
                )
                tmp.replace(args.p2_cache_dir / f"{sid}_d7.npz")
                del drums_st, ds_parts, f7
                gc.collect()
                print(
                    f"  [D7 {idx}/{len(todo_d)}] {s['artist']} - {s['name']} in {time.perf_counter()-t_s:.1f}s "
                    f"(total {time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )


if __name__ == "__main__":
    main()
