"""Active-learning fine-tuner for user-corrected Moonscraper charts (.sng or folder with notes.chart/notes.mid + audio) supporting Guitar & Pro Drums."""
from __future__ import annotations

import argparse
from math import gcd
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch

ML_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ML_ROOT))

from config import CHECKPOINTS_DIR, DATA_DIR, FPS, NUM_CLASSES, SAMPLE_RATE
from features import compute_log_mel
from guitar_config import GUITAR_FPS
from guitar_midi_parser import parse_chart_guitar, parse_rock_band_guitar
from guitar_v2_features import compute_guitar_v2_features
from guitar_v3_model import GuitarNetV3
from midi_parser import events_to_frame_targets, parse_chart_drums, parse_rock_band_drums
from model import DrumTCN, gpu_bce_with_logits
from prepare_v2_cache import encode_guitar_v2_events
from sng_format import read_sng
from train_guitar_v2 import build_guitar_v2_chunk_targets

FEEDBACK_DIR = DATA_DIR / "human_feedback"
RES = 192


def _load_audio_mono(path: Path, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = audio.mean(axis=1).astype(np.float32)
    if sr != target_sr and len(mono) > 0:
        g = gcd(int(sr), int(target_sr))
        mono = resample_poly(mono, target_sr // g, sr // g).astype(np.float32)
    pk = float(np.max(np.abs(mono))) if len(mono) else 0.0
    if pk > 1e-6:
        mono *= 0.95 / pk
    return mono


def _load_audio_stereo(path: Path, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    elif audio.shape[1] > 2:
        audio = audio[:, :2]
    if sr != target_sr and len(audio) > 0:
        g = gcd(int(sr), int(target_sr))
        audio = resample_poly(audio, target_sr // g, sr // g, axis=0).astype(np.float32)
    return audio.T.astype(np.float32)


def collect_feedback_pairs(root: Path = FEEDBACK_DIR) -> list[dict]:
    """Scan human_feedback/ for .sng packages or folders containing notes.chart / notes.mid + audio stems."""
    root.mkdir(parents=True, exist_ok=True)
    items: list[dict] = []

    for sub in sorted(root.iterdir()):
        if sub.is_dir():
            ch = sub / "notes.chart"
            md = sub / "notes.mid"
            chart_path = ch if ch.is_file() else (md if md.is_file() else None)
            if chart_path is None:
                continue
            guitar_ogg = next((sub / f for f in ("guitar.ogg", "guitar.opus", "guitar.wav") if (sub / f).is_file()), None)
            drums_ogg = next((sub / f for f in ("drums.ogg", "drums.opus", "drums.wav") if (sub / f).is_file()), None)
            song_ogg = next((sub / f for f in ("song.ogg", "song.opus", "song.wav", "song.mp3") if (sub / f).is_file()), None)
            items.append({
                "name": sub.name,
                "chart_path": chart_path,
                "guitar_audio": guitar_ogg or song_ogg,
                "drums_audio": drums_ogg or song_ogg,
            })
        elif sub.suffix.lower() == ".sng" and sub.is_file():
            try:
                sng = read_sng(sub.read_bytes())
                by_name = {f["name"].lower(): f["data"] for f in sng["files"]}
                cname = "notes.chart" if "notes.chart" in by_name else ("notes.mid" if "notes.mid" in by_name else None)
                if cname is None:
                    continue
                tmp_dir = Path(tempfile.mkdtemp(prefix="chb_fb_"))
                (tmp_dir / cname).write_bytes(by_name[cname])
                for audio_name in ("guitar.ogg", "drums.ogg", "song.ogg", "song.opus", "song.mp3", "song.wav"):
                    if audio_name in by_name:
                        (tmp_dir / audio_name).write_bytes(by_name[audio_name])
                items.append({
                    "name": sub.stem,
                    "chart_path": tmp_dir / cname,
                    "guitar_audio": next((tmp_dir / a for a in ("guitar.ogg", "song.ogg", "song.opus", "song.mp3", "song.wav") if (tmp_dir / a).is_file()), None),
                    "drums_audio": next((tmp_dir / a for a in ("drums.ogg", "song.ogg", "song.opus", "song.mp3", "song.wav") if (tmp_dir / a).is_file()), None),
                })
            except Exception as exc:
                print(f"[WARN] Skipping {sub.name}: {exc}")
    return items


def _parse_guitar_any(chart_path: Path) -> dict:
    if chart_path.suffix.lower() == ".mid":
        return parse_rock_band_guitar(chart_path)
    return parse_chart_guitar(chart_path)


def _parse_drums_any(chart_path: Path) -> dict:
    if chart_path.suffix.lower() == ".mid":
        return parse_rock_band_drums(chart_path)
    return parse_chart_drums(chart_path)


def finetune_guitar(items: list[dict], epochs: int = 4, lr: float = 1.2e-4, allow_v4: bool = True) -> None:
    """Fine-tune guitar_v4 (if deployed) or guitar_v3 with automatic pre-feedback checkpoint backup."""
    v4_ckpt = CHECKPOINTS_DIR / "guitar_v4_best.pt"
    v3_ckpt = CHECKPOINTS_DIR / "guitar_v3_best.pt"
    use_v4 = allow_v4 and v4_ckpt.is_file() and (ML_ROOT / "guitar_v4_model.py").is_file()
    ckpt_path = v4_ckpt if use_v4 else v3_ckpt
    if not ckpt_path.is_file():
        print("[SKIP] No guitar checkpoint found.")
        return

    import torch_directml

    samples = []
    for it in items:
        ga = it["guitar_audio"]
        if not ga:
            continue
        parsed = _parse_guitar_any(it["chart_path"])
        if len(parsed["events"]) < 10:
            continue
        mono = _load_audio_mono(ga, target_sr=SAMPLE_RATE)
        if use_v4:
            from guitar_v4_features import compute_guitar_v4_features

            feat = compute_guitar_v4_features(mono, sr=SAMPLE_RATE)
        else:
            feat = compute_guitar_v2_features(mono, sr=SAMPLE_RATE)
        samples.append((it["name"], feat, parsed["events"]))

    if not samples:
        print("[Guitar] No valid Moonscraper feedback songs found.")
        return

    bak_path = ckpt_path.with_name(ckpt_path.stem + "_pre_fb.pt")
    shutil.copy2(ckpt_path, bak_path)

    device = torch_directml.device() if torch_directml.is_available() else torch.device("cpu")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    mean = np.asarray(ckpt["norm_mean"], dtype=np.float32)
    std = np.asarray(ckpt["norm_std"], dtype=np.float32)

    if use_v4:
        from guitar_v4_model import GuitarNetV4
        from guitar_v4_features import V4_IN_CH

        model = GuitarNetV4(in_ch=V4_IN_CH)
    else:
        model = GuitarNetV3()
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.train()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, foreach=False)
    print(f"[Guitar Fine-Tune {'v4' if use_v4 else 'v3'}] {len(samples)} songs | epochs={epochs} | lr={lr}", flush=True)

    rng = np.random.default_rng(42)
    for ep in range(1, epochs + 1):
        tot_loss = 0.0
        for _, feat, events in samples:
            T = feat.shape[1]
            ev_f, ev_d, ev_s15, ev_ct, ev_d7 = encode_guitar_v2_events(events, fps=GUITAR_FPS, t_start_sec=0.0, num_frames=T)
            if len(ev_f) == 0:
                continue
            x_norm = ((feat - mean[:, None, :]) / (std[:, None, :] + 1e-5)).astype(np.float32)
            for _ in range(4):
                s0 = 0 if T <= 600 else int(rng.integers(0, T - 600))
                s1 = min(T, s0 + 600)
                y_on, y_su, y_mask, y_ch, y_st, y_d7 = build_guitar_v2_chunk_targets(
                    ev_f, ev_d, ev_s15, ev_ct, ev_d7, start=s0, length=(s1 - s0)
                )
                xb = torch.from_numpy(x_norm[:, s0:s1, :][None]).to(device)
                yon = torch.from_numpy(y_on[s0:s1][None]).to(device)
                ysu = torch.from_numpy(y_su[s0:s1][None]).to(device)
                ym = torch.from_numpy(y_mask[s0:s1][None]).to(device)
                ych = torch.from_numpy(y_ch[s0:s1][None]).to(device)
                yst = torch.from_numpy(y_st[s0:s1][None]).to(device)
                yd7 = torch.from_numpy(y_d7[s0:s1][None]).to(device)

                opt.zero_grad(set_to_none=True)
                outs = model(xb)
                lo, ls, lc, lsi, ld = outs[:5]
                loss_on = gpu_bce_with_logits(lo, yon)
                loss_su = gpu_bce_with_logits(ls, ysu)
                ce = lambda logits, tgt: (-(tgt * torch.log_softmax(logits, dim=-1)).sum(dim=-1) * ym).sum() / (ym.sum() + 1.0)
                loss = 1.5 * loss_on + 0.6 * loss_su + 1.0 * ce(lc, ych) + 1.2 * ce(lsi, yst) + 1.2 * ce(ld, yd7)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 4.0)
                opt.step()
                tot_loss += float(loss.detach().cpu())
        print(f"  Epoch {ep}/{epochs}: loss={tot_loss / (len(samples) * 4):.4f}", flush=True)

    ckpt["model_state"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(ckpt, ckpt_path)
    export_script = ML_ROOT / ("export_guitar_v4_onnx.py" if use_v4 else "export_guitar_v3_onnx.py")
    model_tag = "guitar_v4" if use_v4 else "guitar_v3"
    subprocess.run([sys.executable, str(export_script), "--name", model_tag], check=True)
    print(f"[Guitar] Updated & exported {model_tag}.onnx (backup at {bak_path.name}).")


def finetune_drums(items: list[dict], epochs: int = 4, lr: float = 1.0e-4, allow_v4: bool = True) -> None:
    """Fine-tune drums_pro_v4 (if deployed) or drums_pro_v1 on corrected Moonscraper Pro Drums charts."""
    v4_ckpt = CHECKPOINTS_DIR / "drums_pro_v4_best.pt"
    v1_ckpt = CHECKPOINTS_DIR / "drums_pro_v1_best.pt"
    use_v4 = allow_v4 and v4_ckpt.is_file() and (ML_ROOT / "drums_v4_model.py").is_file()
    ckpt_path = v4_ckpt if use_v4 else v1_ckpt
    if not ckpt_path.is_file():
        print("[SKIP] No Pro Drums checkpoint found.")
        return

    import torch_directml

    samples = []
    for it in items:
        da = it["drums_audio"]
        if not da:
            continue
        parsed = _parse_drums_any(it["chart_path"])
        if len(parsed["events"]) < 15:
            continue
        if use_v4:
            from pro_separator import separate_drum_parts_drumsep
            from drums_v4_model import compute_drums_v4_features

            st = _load_audio_stereo(da, target_sr=SAMPLE_RATE)
            parts = separate_drum_parts_drumsep(st, sr=SAMPLE_RATE, overlap=1)
            feat = compute_drums_v4_features(st, parts, sr=SAMPLE_RATE)
            samples.append((it["name"], feat, parsed["events"]))
        else:
            mono = _load_audio_mono(da, target_sr=SAMPLE_RATE)
            mel = compute_log_mel(mono, sr=SAMPLE_RATE).astype(np.float32)
            samples.append((it["name"], mel, parsed["events"]))

    if not samples:
        print("[Drums] No valid Pro Drums feedback songs found.")
        return

    bak_path = ckpt_path.with_name(ckpt_path.stem + "_pre_fb.pt")
    shutil.copy2(ckpt_path, bak_path)

    device = torch_directml.device() if torch_directml.is_available() else torch.device("cpu")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    mean = np.asarray(ckpt["norm_mean"], dtype=np.float32)
    std = np.asarray(ckpt["norm_std"], dtype=np.float32)

    if use_v4:
        from drums_v4_model import DrumNetV4

        model = DrumNetV4(n_classes=NUM_CLASSES)
    else:
        model = DrumTCN(n_classes=NUM_CLASSES)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.train()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, foreach=False)
    print(f"[Drums Fine-Tune {'v4' if use_v4 else 'v1'}] {len(samples)} songs | epochs={epochs} | lr={lr}", flush=True)

    rng = np.random.default_rng(77)
    win = 400
    for ep in range(1, epochs + 1):
        tot_loss = 0.0
        for _, feat, events in samples:
            T = feat.shape[1] if use_v4 else feat.shape[0]
            y_all = events_to_frame_targets(events, num_frames=T, fps=FPS, spread_sigma_frames=0.75)
            x_norm = (
                ((feat - mean[:, None, :]) / (std[:, None, :] + 1e-5)).astype(np.float32)
                if use_v4
                else ((feat - mean[None, :]) / (std[None, :] + 1e-5)).astype(np.float32)
            )
            for _ in range(4):
                s0 = 0 if T <= win else int(rng.integers(0, T - win))
                s1 = min(T, s0 + win)
                xb_np = x_norm[:, s0:s1, :][None] if use_v4 else x_norm[s0:s1, :][None, None, :, :]
                xb = torch.from_numpy(xb_np).to(device)
                yb = torch.from_numpy(y_all[s0:s1][None]).to(device)

                opt.zero_grad(set_to_none=True)
                logits = model(xb)
                loss = gpu_bce_with_logits(logits, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 4.0)
                opt.step()
                tot_loss += float(loss.detach().cpu())
        print(f"  Epoch {ep}/{epochs}: loss={tot_loss / (len(samples) * 4):.4f}", flush=True)

    ckpt["model_state"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(ckpt, ckpt_path)
    export_script = ML_ROOT / ("export_drums_v4_onnx.py" if use_v4 else "export_onnx.py")
    model_tag = "drums_pro_v4" if use_v4 else "drums_pro_v1"
    subprocess.run([sys.executable, str(export_script), "--name", model_tag], check=True)
    print(f"[Drums] Updated & exported {model_tag}.onnx (backup at {bak_path.name}).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Active-learning fine-tuner for Moonscraper-corrected songs (Guitar & Pro Drums)")
    parser.add_argument("--feedback-dir", type=Path, default=FEEDBACK_DIR)
    parser.add_argument("--target", choices=["all", "guitar", "drums"], default="all")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.2e-4)
    args = parser.parse_args()

    items = collect_feedback_pairs(args.feedback_dir)
    if not items:
        print(f"Coloca archivos .sng o carpetas con notes.chart/notes.mid + audio corregidos en: {args.feedback_dir}")
        return
    print(f"Found {len(items)} corrected chart(s): {[x['name'] for x in items]}")
    if args.target in ("all", "guitar"):
        finetune_guitar(items, epochs=args.epochs, lr=args.lr)
    if args.target in ("all", "drums"):
        finetune_drums(items, epochs=args.epochs, lr=args.lr * 0.85)


if __name__ == "__main__":
    main()
