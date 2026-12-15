"""Export trained GuitarConformerV6 checkpoint to ONNX and verify DmlExecutionProvider parity."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from guitar_config import (
    CHECKPOINTS_DIR,
    GUITAR_FMAX,
    GUITAR_FMIN,
    GUITAR_HOP_LENGTH,
    GUITAR_LOG_EPS,
    GUITAR_N_FFT_FAST,
    GUITAR_N_MELS,
    GUITAR_SAMPLE_RATE,
)
from guitar_v2_features import V2_CQ_BINS_PER_OCT, V2_CQ_N_FFT
from guitar_v4_features import V4_IN_CH
from guitar_v4_model import GUITAR_V4_NUM_OUTPUTS
from guitar_v6_model import GuitarConformerV6, GuitarConformerV6Inference
from train import DEFAULT_STATUS_PATH, write_status


def main() -> None:
    parser = argparse.ArgumentParser(description="Export GuitarConformerV6 to ONNX and verify DirectML parity")
    parser.add_argument("--name", type=str, default="guitar_v6")
    parser.add_argument("--status-file", type=Path, default=DEFAULT_STATUS_PATH)
    args = parser.parse_args()

    ckpt_path = CHECKPOINTS_DIR / f"{args.name}_best.pt"
    if not ckpt_path.is_file():
        ckpt_path = CHECKPOINTS_DIR / f"{args.name}_last.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"No checkpoint found for {args.name}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    base_model = GuitarConformerV6(in_ch=V4_IN_CH, n_outputs=GUITAR_V4_NUM_OUTPUTS)
    base_model.load_state_dict(ckpt["model_state"])
    base_model.eval()

    mean_t = torch.from_numpy(np.asarray(ckpt["norm_mean"], dtype=np.float32))
    std_t = torch.from_numpy(np.asarray(ckpt["norm_std"], dtype=np.float32))
    wrapper = GuitarConformerV6Inference(base_model, mean_t, std_t).eval()

    onnx_path = CHECKPOINTS_DIR / f"{args.name}.onnx"
    dummy500 = torch.randn(1, V4_IN_CH, 500, GUITAR_N_MELS, dtype=torch.float32)
    torch.onnx.export(
        wrapper,
        dummy500,
        str(onnx_path),
        input_names=["mel"],
        output_names=["probs"],
        dynamic_axes={"mel": {0: "batch", 2: "time"}, "probs": {0: "batch", 1: "time"}},
        opset_version=17,
        do_constant_folding=True,
    )

    dummy513 = torch.randn(1, V4_IN_CH, 513, GUITAR_N_MELS, dtype=torch.float32)
    with torch.no_grad():
        pt500 = wrapper(dummy500).numpy()
        pt513 = wrapper(dummy513).numpy()

    providers = [p for p in ("DmlExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    ort500 = sess.run(["probs"], {"mel": dummy500.numpy()})[0]
    ort513 = sess.run(["probs"], {"mel": dummy513.numpy()})[0]
    diff500 = float(np.max(np.abs(pt500 - ort500)))
    diff513 = float(np.max(np.abs(pt513 - ort513)))
    max_diff = max(diff500, diff513)

    meta = {
        "name": args.name,
        "version": 6,
        "checkpoint": ckpt_path.name,
        "epoch": ckpt.get("epoch"),
        "in_ch": V4_IN_CH,
        "n_outputs": GUITAR_V4_NUM_OUTPUTS,
        "onset_th": float(ckpt.get("onset_th", 0.45)),
        "sample_rate": GUITAR_SAMPLE_RATE,
        "hop_length": GUITAR_HOP_LENGTH,
        "n_fft_fast": GUITAR_N_FFT_FAST,
        "n_fft_cq": V2_CQ_N_FFT,
        "cq_bins_per_oct": V2_CQ_BINS_PER_OCT,
        "n_mels": GUITAR_N_MELS,
        "fmin": GUITAR_FMIN,
        "fmax": GUITAR_FMAX,
        "log_eps": GUITAR_LOG_EPS,
        "val_metrics": ckpt.get("metrics"),
        "onnx_parity_max_diff": max_diff,
        "onnx_parity_500": diff500,
        "onnx_parity_513": diff513,
    }
    meta_path = CHECKPOINTS_DIR / f"{args.name}_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(
        f"Exported {onnx_path} ({onnx_path.stat().st_size / (1024*1024):.2f} MB) | "
        f"providers={sess.get_providers()} | diff500={diff500:.3e} | diff513={diff513:.3e}",
        flush=True,
    )
    if max_diff >= 1e-4:
        raise RuntimeError(f"ONNX parity diff {max_diff} exceeded 1e-4!")

    try:
        if args.status_file.is_file():
            st = json.loads(args.status_file.read_text(encoding="utf-8"))
            st.update({
                "phase": "done",
                "phase_badge": "Guitar Conformer v6 exportado",
                "overall_pct": 100.0,
                "phase_pct": 100.0,
                "phase_label": f"ONNX listo ({onnx_path.stat().st_size / (1024*1024):.2f} MB, diff={max_diff:.2e})",
            })
            write_status(args.status_file, st)
    except Exception:
        pass


if __name__ == "__main__":
    main()
