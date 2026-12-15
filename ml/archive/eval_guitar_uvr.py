"""End-to-end evaluation of guitar_v1.onnx: official guitar.ogg vs full mix separated with htdemucs_6s."""
import argparse
import json
from pathlib import Path
import random
import time
import numpy as np
import onnxruntime as ort
import torch
from demucs.apply import apply_model
from demucs.pretrained import get_model

from eval_uvr import _update_status, load_stereo_mix
from features import load_and_mix_drums
from guitar_config import CHECKPOINTS_DIR, GUITAR_FPS, GUITAR_SAMPLE_RATE, MANIFEST_PATH
from guitar_decoder import evaluate_guitar_predictions
from guitar_features import compute_guitar_mel
from guitar_midi_parser import parse_rock_band_guitar
from train import DEFAULT_STATUS_PATH


def run_guitar_onnx(sess: ort.InferenceSession, mel: np.ndarray, chunk_frames: int = 2000, overlap: int = 128) -> np.ndarray:
    total_t = mel.shape[1]
    if total_t == 0:
        return np.zeros((0, 11), dtype=np.float32)
    out = np.zeros((total_t, 11), dtype=np.float32)
    stride = max(1, chunk_frames - 2 * overlap)
    start = 0
    while start < total_t:
        end = min(total_t, start + chunk_frames)
        win = mel[:, start:end, :]
        pad_t = 0
        if win.shape[1] < 64:
            pad_t = 64 - win.shape[1]
            win = np.pad(win, ((0, 0), (0, pad_t), (0, 0)), mode="edge")
        probs = sess.run(["probs"], {"mel": win[None, :, :, :].astype(np.float32, copy=False)})[0][0]
        if pad_t:
            probs = probs[:-pad_t]
        keep_lo = 0 if start == 0 else overlap
        keep_hi = probs.shape[0] if end == total_t else probs.shape[0] - overlap
        out[start + keep_lo : start + keep_hi] = probs[keep_lo:keep_hi]
        if end == total_t:
            break
        start += stride
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate GuitarTCN ONNX against htdemucs_6s separation")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--name", type=str, default="guitar_v1")
    parser.add_argument("--num-songs", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--demucs-device", type=str, default="cpu")
    parser.add_argument("--status-file", type=Path, default=DEFAULT_STATUS_PATH)
    args = parser.parse_args()

    onnx_path = CHECKPOINTS_DIR / f"{args.name}.onnx"
    meta_path = CHECKPOINTS_DIR / f"{args.name}_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    onset_th = float(meta["onset_th"])

    providers = [p for p in ("DmlExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    demucs_6s = get_model("htdemucs_6s")
    demucs_6s.eval()
    gtr_idx = demucs_6s.sources.index("guitar")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    test_pool = [
        s for s in manifest["songs"]
        if s["split"] == "test" and (Path(s["song_dir"]) / "guitar.ogg").is_file() and s.get("accomp_stems")
    ]
    rng = random.Random(args.seed)
    rng.shuffle(test_pool)
    test_songs = test_pool[: args.num_songs]

    rb_probs_all, uvr_probs_all, refs_all = [], [], []
    _update_status(
        args.status_file,
        {
            "mode": "guitar",
            "phase": "eval_uvr",
            "phase_badge": "Evaluando Guitarra UVR",
            "overall_pct": 96.5,
            "phase_pct": 0.0,
            "phase_label": f"Evaluando 0/{len(test_songs)} canciones con htdemucs_6s...",
        },
    )

    for idx, s in enumerate(test_songs, 1):
        t0 = time.perf_counter()
        gtr_path = Path(s["song_dir"]) / "guitar.ogg"
        parsed = parse_rock_band_guitar(Path(s["midi_path"]), delay_sec=s["delay_sec"])
        if not parsed["events"]:
            continue

        rb_mono = load_and_mix_drums([gtr_path], target_sr=GUITAR_SAMPLE_RATE)
        rb_mel = compute_guitar_mel(rb_mono, sr=GUITAR_SAMPLE_RATE)
        rb_probs = run_guitar_onnx(sess, rb_mel)

        mix_paths = [Path(p) for p in s["drum_stems"]] + [
            Path(p) for p in s["accomp_stems"] if Path(p).name.lower() != "song.ogg"
        ]
        full_stereo = load_stereo_mix(mix_paths, target_sr=GUITAR_SAMPLE_RATE)
        wav_t = torch.from_numpy(full_stereo).unsqueeze(0)
        with torch.no_grad():
            sources = apply_model(demucs_6s, wav_t, device=args.demucs_device, shifts=1, split=True, overlap=0.25, progress=False)
        uvr_gtr = sources[0, gtr_idx].cpu().numpy().mean(axis=0).astype(np.float32)
        pk = float(np.max(np.abs(uvr_gtr)))
        if pk > 1e-6:
            uvr_gtr *= 0.95 / pk
        uvr_mel = compute_guitar_mel(uvr_gtr, sr=GUITAR_SAMPLE_RATE)
        uvr_probs = run_guitar_onnx(sess, uvr_mel)

        rb_probs_all.append(rb_probs)
        uvr_probs_all.append(uvr_probs)
        refs_all.append(parsed["events"])
        print(f"  [{idx}/{len(test_songs)}] {s['artist']} - {s['name']} ({time.perf_counter()-t0:.1f}s)", flush=True)
        _update_status(
            args.status_file,
            {
                "mode": "guitar",
                "phase": "eval_uvr",
                "phase_badge": f"Evaluando Guitarra UVR ({idx}/{len(test_songs)})",
                "overall_pct": 96.5 + 3.5 * (idx / max(1, len(test_songs))),
                "phase_pct": 100.0 * idx / max(1, len(test_songs)),
                "phase_label": f"htdemucs_6s: {idx}/{len(test_songs)} · {s['artist']} - {s['name']}",
            },
        )

    rb_res = evaluate_guitar_predictions(rb_probs_all, refs_all, onset_th=onset_th, fps=GUITAR_FPS)
    uvr_res = evaluate_guitar_predictions(uvr_probs_all, refs_all, onset_th=onset_th, fps=GUITAR_FPS)

    _update_status(
        args.status_file,
        {
            "mode": "guitar",
            "phase": "done",
            "phase_badge": "Completado",
            "overall_pct": 100.0,
            "overall_label": "Entrenamiento Guitarra completado",
            "phase_pct": 100.0,
            "phase_label": f"Completado · htdemucs_6s OnsetF1={uvr_res['onset_f1']:.4f} | ChordF1={uvr_res['chord_f1']:.4f}",
            "eta_sec": 0.0,
            "guitar_uvr_comparison": {"rb": rb_res, "uvr": uvr_res},
        },
    )

    print("\n=== Guitar Test Set: Official guitar.ogg vs Full-Mix + htdemucs_6s ===")
    for k in ("onset_f1", "onset_precision", "onset_recall", "chord_f1", "sustain_f1", "dir_acc", "fret_exact", "fret_jaccard"):
        print(f"  {k:16s} | RB={rb_res[k]:.4f} | UVR_6s={uvr_res[k]:.4f}")


if __name__ == "__main__":
    main()
