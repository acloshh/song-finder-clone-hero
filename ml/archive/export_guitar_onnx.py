"""Export trained GuitarTCN checkpoint to ONNX and verify DmlExecutionProvider parity."""
import argparse
import json
from pathlib import Path
import numpy as np
import onnxruntime as ort
import torch

from export_onnx import _update_status
from guitar_config import (
    CHECKPOINTS_DIR,
    GUITAR_FMAX,
    GUITAR_FMIN,
    GUITAR_HOP_LENGTH,
    GUITAR_LOG_EPS,
    GUITAR_N_FFT_FAST,
    GUITAR_N_FFT_PITCH,
    GUITAR_N_MELS,
    GUITAR_NUM_TARGETS,
    GUITAR_SAMPLE_RATE,
    GUITAR_TARGETS,
)
from guitar_model import GuitarTCN, GuitarTCNInference
from train import DEFAULT_STATUS_PATH


def main() -> None:
    parser = argparse.ArgumentParser(description="Export GuitarTCN to ONNX and verify parity")
    parser.add_argument("--name", type=str, default="guitar_v1")
    parser.add_argument("--status-file", type=Path, default=DEFAULT_STATUS_PATH)
    args = parser.parse_args()

    _update_status(
        args.status_file,
        {
            "mode": "guitar",
            "phase": "exporting_onnx",
            "phase_badge": "Exportando Guitar ONNX",
            "overall_pct": 95.0,
            "phase_pct": 25.0,
            "phase_label": f"Exportando {args.name}.onnx y verificando DirectML...",
        },
    )

    ckpt_path = CHECKPOINTS_DIR / f"{args.name}_best.pt"
    if not ckpt_path.is_file():
        ckpt_path = CHECKPOINTS_DIR / f"{args.name}_last.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"No checkpoint found for {args.name}")

    ckpt = torch.load(ckpt_path, map_location="cpu")
    base_model = GuitarTCN(in_ch=2, n_targets=GUITAR_NUM_TARGETS)
    base_model.load_state_dict(ckpt["model_state"])
    base_model.eval()

    mean_t = torch.from_numpy(np.asarray(ckpt["norm_mean"], dtype=np.float32))
    std_t = torch.from_numpy(np.asarray(ckpt["norm_std"], dtype=np.float32))
    wrapper = GuitarTCNInference(base_model, mean_t, std_t).eval()

    onnx_path = CHECKPOINTS_DIR / f"{args.name}.onnx"
    dummy = torch.randn(1, 2, 500, GUITAR_N_MELS, dtype=torch.float32)
    torch.onnx.export(
        wrapper,
        dummy,
        str(onnx_path),
        input_names=["mel"],
        output_names=["probs"],
        dynamic_axes={"mel": {0: "batch", 2: "time"}, "probs": {0: "batch", 1: "time"}},
        opset_version=17,
        do_constant_folding=True,
    )

    with torch.no_grad():
        pt_out = wrapper(dummy).numpy()

    providers = [p for p in ("DmlExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    ort_out = sess.run(["probs"], {"mel": dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))

    meta = {
        "name": args.name,
        "checkpoint": ckpt_path.name,
        "epoch": ckpt.get("epoch"),
        "targets": GUITAR_TARGETS,
        "onset_th": float(ckpt.get("onset_th", 0.48)),
        "sample_rate": GUITAR_SAMPLE_RATE,
        "hop_length": GUITAR_HOP_LENGTH,
        "n_fft_fast": GUITAR_N_FFT_FAST,
        "n_fft_pitch": GUITAR_N_FFT_PITCH,
        "n_mels": GUITAR_N_MELS,
        "fmin": GUITAR_FMIN,
        "fmax": GUITAR_FMAX,
        "log_eps": GUITAR_LOG_EPS,
        "val_metrics": ckpt.get("metrics"),
        "onnx_parity_max_diff": max_diff,
    }
    meta_path = CHECKPOINTS_DIR / f"{args.name}_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"Exported ONNX: {onnx_path} ({onnx_path.stat().st_size / (1024*1024):.2f} MB)")
    print(f"Metadata saved: {meta_path}")
    print(f"Providers used: {sess.get_providers()} | max_abs_diff={max_diff:.6e}")
    if max_diff >= 1e-4:
        raise RuntimeError(f"ONNX parity diff {max_diff} exceeded 1e-4!")

    _update_status(
        args.status_file,
        {
            "mode": "guitar",
            "phase": "exporting_onnx",
            "phase_badge": "Guitar ONNX verificado",
            "overall_pct": 96.0,
            "phase_pct": 100.0,
            "phase_label": f"ONNX guitarra exportado (max_diff={max_diff:.2e})",
        },
    )


if __name__ == "__main__":
    main()
