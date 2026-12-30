"""End-to-end evaluation on unseen test songs: official RB stems vs full mix separated with UVR HTDemucs."""
import argparse
from datetime import datetime
import json
from math import gcd
import os
from pathlib import Path
import random
import time
import numpy as np
import onnxruntime as ort
from scipy.signal import resample_poly
import soundfile as sf
import torch
from demucs.apply import apply_model
from demucs.pretrained import get_model

from config import CHECKPOINTS_DIR, DRUM_CLASSES, FPS, MANIFEST_PATH, SAMPLE_RATE, UVR_HTDEMUCS_REPO
from features import compute_log_mel, load_and_mix_drums
from metrics import evaluate_predictions
from midi_parser import parse_rock_band_drums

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


def load_stereo_mix(paths: list[Path], target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Load and sum multiple stems into a stereo (2, N) float32 array for HTDemucs."""
    stems = []
    for p in paths:
        audio, sr = sf.read(str(p), dtype="float32", always_2d=True)
        if audio.shape[1] == 1:
            audio = np.repeat(audio, 2, axis=1)
        elif audio.shape[1] > 2:
            audio = audio[:, :2]
        if sr != target_sr and len(audio) > 0:
            g = gcd(sr, target_sr)
            audio = resample_poly(audio, target_sr // g, sr // g, axis=0).astype(np.float32, copy=False)
        stems.append(audio)

    max_len = max((len(s) for s in stems), default=0)
    mix = np.zeros((max_len, 2), dtype=np.float32)
    for s in stems:
        if len(s) > 0:
            mix[: len(s)] += s
    peak = float(np.max(np.abs(mix)))
    if peak > 1e-6:
        mix *= 0.95 / peak
    return mix.T  # (2, N)


def run_onnx_on_mel(sess: ort.InferenceSession, mel: np.ndarray) -> np.ndarray:
    inp = mel[None, :, :].astype(np.float32, copy=False)
    return sess.run(["probs"], {"mel": inp})[0][0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ONNX Pro Drums model against UVR HTDemucs")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--name", type=str, default="drums_pro_v1")
    parser.add_argument("--num-songs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--demucs-device", type=str, default="cpu")
    parser.add_argument("--status-file", type=Path, default=DEFAULT_STATUS_PATH)
    args = parser.parse_args()

    onnx_path = CHECKPOINTS_DIR / f"{args.name}.onnx"
    meta_path = CHECKPOINTS_DIR / f"{args.name}_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    thresholds = meta["thresholds"]

    providers = [p for p in ("DmlExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    print(f"ONNX providers: {sess.get_providers()}", flush=True)

    print(f"Loading HTDemucs from UVR repo: {UVR_HTDEMUCS_REPO}", flush=True)
    demucs_model = get_model("htdemucs", repo=UVR_HTDEMUCS_REPO)
    demucs_model.eval()
    drums_idx = demucs_model.sources.index("drums")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    test_pool = [s for s in manifest["songs"] if s["split"] == "test" and s.get("accomp_stems")]
    rng = random.Random(args.seed)
    rng.shuffle(test_pool)
    test_songs = test_pool[: args.num_songs]

    rb_probs_all, uvr_probs_all, refs_all = [], [], []
    _update_status(
        args.status_file,
        {
            "phase": "eval_uvr",
            "phase_badge": "Evaluando UVR",
            "overall_pct": 96.5,
            "phase_pct": 0.0,
            "phase_label": f"Evaluando 0/{len(test_songs)} canciones con HTDemucs...",
        },
    )

    for idx, s in enumerate(test_songs, 1):
        t0 = time.perf_counter()
        drum_paths = [Path(p) for p in s["drum_stems"]]
        accomp_paths = [Path(p) for p in s["accomp_stems"] if Path(p).name.lower() != "song.ogg"]
        if not accomp_paths:
            accomp_paths = [Path(p) for p in s["accomp_stems"]]

        parsed = parse_rock_band_drums(Path(s["midi_path"]), delay_sec=s["delay_sec"])
        refs = [np.asarray([t for t, c in parsed["events"] if c == ci], dtype=np.float64) for ci in range(len(DRUM_CLASSES))]

        # 1. Official Rock Band stems
        rb_mono = load_and_mix_drums(drum_paths, target_sr=SAMPLE_RATE)
        rb_mel = compute_log_mel(rb_mono, sr=SAMPLE_RATE)
        rb_probs = run_onnx_on_mel(sess, rb_mel)

        # 2. Full song mix -> HTDemucs separation -> ONNX Pro Drums
        full_stereo = load_stereo_mix(drum_paths + accomp_paths, target_sr=SAMPLE_RATE)
        wav_t = torch.from_numpy(full_stereo).unsqueeze(0)
        with torch.no_grad():
            sources = apply_model(
                demucs_model,
                wav_t,
                device=args.demucs_device,
                shifts=1,
                split=True,
                overlap=0.25,
                progress=False,
            )
        uvr_drums_mono = sources[0, drums_idx].cpu().numpy().mean(axis=0).astype(np.float32)
        pk = float(np.max(np.abs(uvr_drums_mono)))
        if pk > 1e-6:
            uvr_drums_mono *= 0.95 / pk
        uvr_mel = compute_log_mel(uvr_drums_mono, sr=SAMPLE_RATE)
        uvr_probs = run_onnx_on_mel(sess, uvr_mel)

        rb_probs_all.append(rb_probs)
        uvr_probs_all.append(uvr_probs)
        refs_all.append(refs)
        print(f"  [{idx}/{len(test_songs)}] {s['artist']} - {s['name']} ({time.perf_counter() - t0:.1f}s)", flush=True)
        _update_status(
            args.status_file,
            {
                "phase": "eval_uvr",
                "phase_badge": f"Evaluando UVR ({idx}/{len(test_songs)})",
                "overall_pct": 96.5 + 3.5 * (idx / max(1, len(test_songs))),
                "phase_pct": 100.0 * idx / max(1, len(test_songs)),
                "phase_label": f"UVR HTDemucs: {idx}/{len(test_songs)} · {s['artist']} - {s['name']}",
            },
        )

    rb_res = evaluate_predictions(rb_probs_all, refs_all, thresholds, fps=FPS)
    uvr_res = evaluate_predictions(uvr_probs_all, refs_all, thresholds, fps=FPS)

    _update_status(
        args.status_file,
        {
            "phase": "done",
            "phase_badge": "Completado",
            "overall_pct": 100.0,
            "overall_label": "Pipeline completo finalizado",
            "phase_pct": 100.0,
            "phase_label": f"Completado · UVR Macro-F1={uvr_res['macro_f1']:.4f} | Micro-F1={uvr_res['micro_f1']:.4f}",
            "eta_sec": 0.0,
            "uvr_comparison": {"rb": rb_res, "uvr": uvr_res},
        },
    )

    print("\n=== Test Set Comparison: Official RB Stems vs Full-Mix + UVR HTDemucs ===")
    print(f"{'Class':12s} | {'RB Stems F1':>11s} | {'UVR HTDemucs F1':>15s} | {'UVR Prec':>8s} | {'UVR Rec':>8s}")
    print("-" * 66)
    for c in DRUM_CLASSES:
        r = rb_res["per_class"][c]
        u = uvr_res["per_class"][c]
        print(f"{c:12s} | {r['f1']:11.4f} | {u['f1']:15.4f} | {u['precision']:8.4f} | {u['recall']:8.4f}")
    print("-" * 66)
    print(f"{'MACRO F1':12s} | {rb_res['macro_f1']:11.4f} | {uvr_res['macro_f1']:15.4f} |")
    print(f"{'MICRO F1':12s} | {rb_res['micro_f1']:11.4f} | {uvr_res['micro_f1']:15.4f} | {uvr_res['micro_precision']:8.4f} | {uvr_res['micro_recall']:8.4f}")


if __name__ == "__main__":
    main()
