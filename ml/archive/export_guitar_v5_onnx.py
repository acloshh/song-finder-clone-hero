"""Export GuitarTransformerV5 split ONNX models (Encoder + Causal Decoder) and verify DirectML/CPU parity."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from beat_grid_utils import NUM_STYLES, STYLE_TO_ID, VOCAB_SIZE
from config import CHECKPOINTS_DIR
from guitar_config import GUITAR_N_MELS, GUITAR_V5_NORM_STATS_PATH
from guitar_v4_features import V4_IN_CH
from guitar_v5_model import GuitarTransformerV5, GuitarV5DecoderInference, GuitarV5EncoderInference


def main() -> None:
    parser = argparse.ArgumentParser(description="Export GuitarTransformerV5 Encoder & Decoder to ONNX")
    parser.add_argument("--ckpt", type=Path, default=CHECKPOINTS_DIR / "guitar_v5_best.pt")
    parser.add_argument("--norm-stats", type=Path, default=GUITAR_V5_NORM_STATS_PATH)
    parser.add_argument("--out-enc", type=Path, default=CHECKPOINTS_DIR / "guitar_v5_enc.onnx")
    parser.add_argument("--out-dec", type=Path, default=CHECKPOINTS_DIR / "guitar_v5_dec.onnx")
    args = parser.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    stats = np.load(args.norm_stats)
    mean = torch.from_numpy(stats["mean"].astype(np.float32))
    std = torch.from_numpy(stats["std"].astype(np.float32))

    base = GuitarTransformerV5()
    base.load_state_dict(ckpt["model_state"])
    base.eval()

    enc_w = GuitarV5EncoderInference(base.encoder, mean, std).eval()
    dec_w = GuitarV5DecoderInference(base.decoder).eval()

    S_EX = 256
    e_in = (
        torch.randn(1, V4_IN_CH, S_EX, GUITAR_N_MELS, dtype=torch.float32),
        torch.randint(0, 16, (1, S_EX), dtype=torch.long),
        torch.randint(0, 4, (1, S_EX), dtype=torch.long),
        torch.randn(1, S_EX, dtype=torch.float32),
        torch.zeros(1, dtype=torch.long),
    )
    args.out_enc.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        enc_w,
        e_in,
        str(args.out_enc),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["feat", "pos_in_bar", "bar_mod4", "bpm_norm", "style_id"],
        output_names=["audio_enc"],
        dynamic_axes={
            "feat": {0: "batch", 2: "steps"},
            "pos_in_bar": {0: "batch", 1: "steps"},
            "bar_mod4": {0: "batch", 1: "steps"},
            "bpm_norm": {0: "batch", 1: "steps"},
            "style_id": {0: "batch"},
            "audio_enc": {0: "batch", 1: "steps"},
        },
    )

    d_in = (
        torch.randn(1, S_EX, base.encoder.d_model, dtype=torch.float32),
        torch.randint(0, VOCAB_SIZE, (1, S_EX), dtype=torch.long),
        torch.randint(0, 16, (1, S_EX), dtype=torch.long),
        torch.randint(0, 32, (1, S_EX), dtype=torch.long),
    )
    torch.onnx.export(
        dec_w,
        d_in,
        str(args.out_dec),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["audio_enc", "prev_tok", "prev_fret", "gap_idx"],
        output_names=["probs", "hopo", "tap"],
        dynamic_axes={
            "audio_enc": {0: "batch", 1: "steps"},
            "prev_tok": {0: "batch", 1: "steps"},
            "prev_fret": {0: "batch", 1: "steps"},
            "gap_idx": {0: "batch", 1: "steps"},
            "probs": {0: "batch", 1: "steps"},
            "hopo": {0: "batch", 1: "steps"},
            "tap": {0: "batch", 1: "steps"},
        },
    )

    with torch.no_grad():
        e_ref = enc_w(*e_in).numpy()
        d_ref = dec_w(*d_in)[0].numpy()

    prov_dml = [p for p in ("DmlExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
    s_enc = ort.InferenceSession(str(args.out_enc), providers=prov_dml)
    s_dec = ort.InferenceSession(str(args.out_dec), providers=prov_dml)
    e_out = s_enc.run(["audio_enc"], {k: v.numpy() for k, v in zip(["feat", "pos_in_bar", "bar_mod4", "bpm_norm", "style_id"], e_in)})[0]
    d_out = s_dec.run(["probs", "hopo", "tap"], {k: v.numpy() for k, v in zip(["audio_enc", "prev_tok", "prev_fret", "gap_idx"], d_in)})[0]
    enc_diff = float(np.max(np.abs(e_ref - e_out)))
    dec_diff = float(np.max(np.abs(d_ref - d_out)))

    # Also check CPU parity for Enc
    s_enc_cpu = ort.InferenceSession(str(args.out_enc), providers=["CPUExecutionProvider"])
    e_out_cpu = s_enc_cpu.run(["audio_enc"], {k: v.numpy() for k, v in zip(["feat", "pos_in_bar", "bar_mod4", "bpm_norm", "style_id"], e_in)})[0]
    enc_diff_cpu = float(np.max(np.abs(e_ref - e_out_cpu)))

    meta = {
        "name": "guitar_v5",
        "version": 5,
        "checkpoint": args.ckpt.name,
        "epoch": int(ckpt["epoch"]),
        "vocab_size": VOCAB_SIZE,
        "styles": STYLE_TO_ID,
        "num_styles": NUM_STYLES,
        "val_metrics": ckpt["val_metrics"],
        "enc_parity_dml_diff": enc_diff,
        "enc_parity_cpu_diff": enc_diff_cpu,
        "dec_parity_dml_diff": dec_diff,
    }
    meta_path = CHECKPOINTS_DIR / "guitar_v5_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    enc_mb = args.out_enc.stat().st_size / (1024 * 1024)
    dec_mb = args.out_dec.stat().st_size / (1024 * 1024)
    print(f"Exported {args.out_enc.name} ({enc_mb:.2f} MB, DML diff={enc_diff:.3e}, CPU diff={enc_diff_cpu:.3e})")
    print(f"Exported {args.out_dec.name} ({dec_mb:.2f} MB, DML diff={dec_diff:.3e})")
    assert enc_diff_cpu < 1e-4 and dec_diff < 1e-4, f"ONNX parity error: {enc_diff_cpu}, {dec_diff}"


if __name__ == "__main__":
    main()
