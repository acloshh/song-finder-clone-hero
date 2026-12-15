"""Export trained GuitarNetV4 checkpoint to ONNX and verify DmlExecutionProvider parity."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from guitar_config import CHECKPOINTS_DIR, GUITAR_FMAX, GUITAR_FMIN, GUITAR_HOP_LENGTH, GUITAR_LOG_EPS, GUITAR_N_FFT_FAST, GUITAR_N_MELS, GUITAR_SAMPLE_RATE
from guitar_v2_features import V2_CQ_BINS_PER_OCT, V2_CQ_N_FFT
from guitar_v4_features import V4_IN_CH
from guitar_v4_model import GUITAR_V4_NUM_OUTPUTS, GuitarNetV4, GuitarNetV4Inference
from train import DEFAULT_STATUS_PATH, write_status


def main() -> None:
    parser = argparse.ArgumentParser(description="Export GuitarNetV4 to ONNX and verify parity")
    parser.add_argument("--name", type=str, default="guitar_v4")
    parser.add_argument("--status-file", type=Path, default=DEFAULT_STATUS_PATH)
    args = parser.parse_args()

    ckpt_path = CHECKPOINTS_DIR / f"{args.name}_best.pt"
    if not ckpt_path.is_file():
        ckpt_path = CHECKPOINTS_DIR / f"{args.name}_last.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"No checkpoint found for {args.name}")

    ckpt = torch.load(ckpt_path, map_location="cpu")
    base_model = GuitarNetV4(in_ch=V4_IN_CH, n_outputs=GUITAR_V4_NUM_OUTPUTS)
    base_model.load_state_dict(ckpt["model_state"])
    base_model.eval()

    mean_t = torch.from_numpy(np.asarray(ckpt["norm_mean"], dtype=np.float32))
    std_t = torch.from_numpy(np.asarray(ckpt["norm_std"], dtype=np.float32))
    wrapper = GuitarNetV4Inference(base_model, mean_t, std_t).eval()

    onnx_path = CHECKPOINTS_DIR / f"{args.name}.onnx"
    dummy = torch.randn(1, V4_IN_CH, 500, GUITAR_N_MELS, dtype=torch.float32)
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
        "version": 4,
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
    }
    meta_path = CHECKPOINTS_DIR / f"{args.name}_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(
        f"Exported {onnx_path} ({onnx_path.stat().st_size / (1024*1024):.2f} MB) | "
        f"providers={sess.get_providers()} | max_abs_diff={max_diff:.6e}",
        flush=True,
    )
    if max_diff >= 1e-4:
        raise RuntimeError(f"ONNX parity diff {max_diff} exceeded 1e-4!")

    try:
        if args.status_file.is_file():
            st = json.loads(args.status_file.read_text(encoding="utf-8"))
            st.update({
                "phase": "done",
                "phase_badge": "Guitar v4 exportado",
                "overall_pct": 100.0,
                "phase_pct": 100.0,
                "phase_label": f"ONNX listo ({onnx_path.stat().st_size / (1024*1024):.2f} MB, diff={max_diff:.2e})",
            })
            write_status(args.status_file, st)
    except Exception:
        pass


if __name__ == "__main__":
    main()
