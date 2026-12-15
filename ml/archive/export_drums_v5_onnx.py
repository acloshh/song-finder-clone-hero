"""Export trained DrumTransformerV5 checkpoint to ONNX and verify DirectML numerical parity."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from config import CHECKPOINTS_DIR, DRUM_CLASSES, FMAX, FMIN, HOP_LENGTH, LOG_EPS, N_FFT, N_MELS, SAMPLE_RATE
from drums_v4_model import DRUMS_V4_IN_CH
from drums_v5_model import DrumTransformerV5, DrumTransformerV5Inference
from guitar_config import DRUMS_V5_NORM_STATS_PATH


def main() -> None:
    parser = argparse.ArgumentParser(description="Export DrumTransformerV5 to ONNX with DirectML check")
    parser.add_argument("--ckpt", type=Path, default=CHECKPOINTS_DIR / "drums_pro_v5_best.pt")
    parser.add_argument("--norm-stats", type=Path, default=DRUMS_V5_NORM_STATS_PATH)
    parser.add_argument("--out", type=Path, default=CHECKPOINTS_DIR / "drums_pro_v5.onnx")
    args = parser.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    stats = np.load(args.norm_stats)
    mean = torch.from_numpy(stats["mean"].astype(np.float32))
    std = torch.from_numpy(stats["std"].astype(np.float32))

    base = DrumTransformerV5()
    base.load_state_dict(ckpt["model_state"])
    base.eval()

    wrapper = DrumTransformerV5Inference(base, mean, std).eval()
    dummy = torch.randn(1, DRUMS_V4_IN_CH, 400, N_MELS, dtype=torch.float32)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        dummy,
        str(args.out),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["mel"],
        output_names=["probs"],
        dynamic_axes={"mel": {0: "batch", 2: "frames"}, "probs": {0: "batch", 1: "frames"}},
    )

    with torch.no_grad():
        ref = wrapper(dummy).numpy()
    prov = [p for p in ("DmlExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
    sess = ort.InferenceSession(str(args.out), providers=prov)
    out = sess.run(["probs"], {"mel": dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(ref - out)))

    meta = {
        "name": args.out.stem,
        "version": 5,
        "in_ch": DRUMS_V4_IN_CH,
        "checkpoint": args.ckpt.name,
        "epoch": int(ckpt["epoch"]),
        "classes": DRUM_CLASSES,
        "thresholds": [float(x) for x in ckpt["thresholds"]],
        "sample_rate": SAMPLE_RATE,
        "hop_length": HOP_LENGTH,
        "n_fft": N_FFT,
        "n_mels": N_MELS,
        "fmin": FMIN,
        "fmax": FMAX,
        "log_eps": LOG_EPS,
        "val_metrics": ckpt["val_metrics"],
        "onnx_parity_max_diff": max_diff,
    }
    meta_path = args.out.with_name(f"{args.out.stem}_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    size_mb = args.out.stat().st_size / (1024 * 1024)
    print(f"Exported {args.out} ({size_mb:.2f} MB) | providers={sess.get_providers()} | max_abs_diff={max_diff:.6e}")
    assert max_diff < 1e-4, f"ONNX parity mismatch: {max_diff}"


if __name__ == "__main__":
    main()
