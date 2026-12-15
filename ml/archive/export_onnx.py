"""Export trained DrumTCN checkpoint to ONNX and verify DmlExecutionProvider parity."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import time
import numpy as np
import onnxruntime as ort
import torch

from config import CHECKPOINTS_DIR, DRUM_CLASSES, FMAX, FMIN, HOP_LENGTH, LOG_EPS, N_FFT, N_MELS, NUM_CLASSES, SAMPLE_RATE
from model import DrumTCN, DrumTCNInference

DEFAULT_STATUS_PATH = CHECKPOINTS_DIR / "train_status.json"


def _update_status(status_path: Path, patch: dict) -> None:
    if not status_path.is_file():
        return
    try:
        cur = json.loads(status_path.read_text(encoding="utf-8"))
    except Exception:
        cur = {}
    cur.update(patch)
    cur["updated_at"] = datetime.now().strftime("%H:%M:%S")
    tmp = status_path.with_name(status_path.stem + ".tmp.json")
    tmp.write_text(json.dumps(cur, indent=2), encoding="utf-8")
    for _ in range(5):
        try:
            os.replace(tmp, status_path)
            return
        except PermissionError:
            time.sleep(0.02)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export DrumTCN to ONNX and verify parity")
    parser.add_argument("--name", type=str, default="drums_pro_v1")
    parser.add_argument("--status-file", type=Path, default=DEFAULT_STATUS_PATH)
    args = parser.parse_args()

    _update_status(
        args.status_file,
        {
            "phase": "exporting_onnx",
            "phase_badge": "Exportando ONNX",
            "overall_pct": 95.0,
            "phase_pct": 25.0,
            "phase_label": f"Exportando {args.name}.onnx y verificando DmlExecutionProvider...",
        },
    )

    ckpt_path = CHECKPOINTS_DIR / f"{args.name}_best.pt"
    if not ckpt_path.is_file():
        ckpt_path = CHECKPOINTS_DIR / f"{args.name}_last.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"No checkpoint found for {args.name} in {CHECKPOINTS_DIR}")

    ckpt = torch.load(ckpt_path, map_location="cpu")
    base_model = DrumTCN(n_classes=NUM_CLASSES)
    base_model.load_state_dict(ckpt["model_state"])
    base_model.eval()

    mean_t = torch.from_numpy(np.asarray(ckpt["norm_mean"], dtype=np.float32))
    std_t = torch.from_numpy(np.asarray(ckpt["norm_std"], dtype=np.float32))
    wrapper = DrumTCNInference(base_model, mean_t, std_t).eval()

    onnx_path = CHECKPOINTS_DIR / f"{args.name}.onnx"
    dummy = torch.randn(1, 500, N_MELS, dtype=torch.float32)
    torch.onnx.export(
        wrapper,
        dummy,
        str(onnx_path),
        input_names=["mel"],
        output_names=["probs"],
        dynamic_axes={"mel": {0: "batch", 1: "time"}, "probs": {0: "batch", 1: "time"}},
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
        "classes": DRUM_CLASSES,
        "thresholds": ckpt.get("thresholds", [0.45] * NUM_CLASSES),
        "sample_rate": SAMPLE_RATE,
        "hop_length": HOP_LENGTH,
        "n_fft": N_FFT,
        "n_mels": N_MELS,
        "fmin": FMIN,
        "fmax": FMAX,
        "log_eps": LOG_EPS,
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
            "phase": "exporting_onnx",
            "phase_badge": "ONNX verificado",
            "overall_pct": 96.0,
            "phase_pct": 100.0,
            "phase_label": f"ONNX exportado (max_diff={max_diff:.2e})",
        },
    )


if __name__ == "__main__":
    main()
