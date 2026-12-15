"""Phase 4 (V9): Train Neural Bass v1 (BassConformerV1) on BS-Roformer-SW bass stems + PART BASS."""
from __future__ import annotations

import argparse
from collections import OrderedDict
import gc
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from bass_v1_model import (
    BASS_IN_CH,
    BASS_N_MELS,
    BASS_NUM_OUTPUTS,
    BassConformerV1,
    BassConformerV1Inference,
    heads_to_probs_bass,
)
from config import CHECKPOINTS_DIR, FPS, ML_ROOT
from device_utils import get_ort_providers, get_torch_device
from guitar_decoder import GUITAR_STATES, evaluate_guitar_v2_predictions, tune_guitar_onset_threshold
from model import gpu_bce_with_logits
from train_guitar_v2 import _masked_ce
from train_guitar_v7 import build_guitar_v7_chunk_targets
from v8_limits import apply_resource_limits, gpu_cooldown, make_safe_ort_session
import v9_progress as vp

DEFAULT_V9_DIR = ML_ROOT / "data" / "v9_real_cache"


class BassV1Dataset(Dataset):
    """Real BS-Roformer-SW bass stem dataset with event-anchored chunks and spectral aug."""

    def __init__(self, paths: list[Path], mean: np.ndarray, std: np.ndarray, chunk_frames: int = 800, chunks_per_epoch: int = 1600):
        self.paths = list(paths)
        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)
        self.chunk_frames = int(chunk_frames)
        self.chunks_per_epoch = int(chunks_per_epoch)
        self._ram: OrderedDict[Path, tuple] = OrderedDict()
        self._rng = np.random.default_rng(9094)

    def _load(self, p: Path):
        if p in self._ram:
            self._ram.move_to_end(p)
            return self._ram[p]
        with np.load(p) as d:
            ev_f = d["ev_frames"].astype(np.int32)
            zeros = np.zeros(len(ev_f), dtype=np.uint8)
            item = (
                d["feat"].astype(np.float16),
                ev_f,
                d["ev_dur_frames"].astype(np.int32),
                d["ev_state15"].astype(np.uint8),
                d["ev_chord_type"].astype(np.uint8),
                d["ev_dir7"].astype(np.uint8),
                zeros,
                zeros,
            )
        self._ram[p] = item
        if len(self._ram) > 24:
            self._ram.popitem(last=False)
        return item

    def __len__(self) -> int:
        return self.chunks_per_epoch

    def __getitem__(self, idx: int):
        rng = self._rng
        p = self.paths[int(rng.integers(0, len(self.paths)))]
        feat_full, ev_f, ev_d, ev_s15, ev_ct, ev_d7, ev_hp, ev_tp = self._load(p)
        T = feat_full.shape[1]
        if T <= self.chunk_frames:
            start = 0
            feat = np.pad(feat_full.astype(np.float32), ((0, 0), (0, self.chunk_frames - T), (0, 0)), mode="edge")
        elif len(ev_f) > 0 and rng.random() < 0.85:
            anc = int(ev_f[int(rng.integers(0, len(ev_f)))])
            start = max(0, min(T - self.chunk_frames, anc + int(rng.integers(-self.chunk_frames + 32, -16))))
            feat = feat_full[:, start : start + self.chunk_frames, :].astype(np.float32)
        else:
            start = int(rng.integers(0, T - self.chunk_frames + 1))
            feat = feat_full[:, start : start + self.chunk_frames, :].astype(np.float32)

        if rng.random() < 0.60:
            feat[:2] = feat[:2] + float(rng.uniform(-0.85, 0.85))
        if rng.random() < 0.45:
            axis = np.linspace(-1.0, 1.0, BASS_N_MELS, dtype=np.float32)
            feat[:2] = feat[:2] + (float(rng.uniform(-0.55, 0.55)) * axis)[None, None, :]

        feat = (feat - self.mean[:, None, :]) / (self.std[:, None, :] + 1e-5)
        y_on, y_su, y_m, y_ch, y_st, y_d7, _, _ = build_guitar_v7_chunk_targets(
            ev_f, ev_d, ev_s15, ev_ct, ev_d7, ev_hp, ev_tp, start, self.chunk_frames
        )
        return (
            torch.from_numpy(feat.astype(np.float32, copy=False)),
            torch.from_numpy(y_on),
            torch.from_numpy(y_su),
            torch.from_numpy(y_m),
            torch.from_numpy(y_ch),
            torch.from_numpy(y_st),
            torch.from_numpy(y_d7),
        )


def predict_bass_v1_probs(model: BassConformerV1, x_norm: np.ndarray, device, chunk: int = 800, hop: int = 600) -> np.ndarray:
    """Overlap-add inference returning (T, 27) float32 probabilities."""
    T = x_norm.shape[1]
    out = np.zeros((T, BASS_NUM_OUTPUTS), dtype=np.float32)
    w = np.zeros(T, dtype=np.float32)
    with torch.no_grad():
        for st in range(0, max(1, T), hop):
            en = min(T, st + chunk)
            sl = x_norm[:, st:en, :]
            pad = max(0, 16 - sl.shape[1])
            if pad:
                sl = np.pad(sl, ((0, 0), (0, pad), (0, 0)), mode="edge")
            xb = torch.from_numpy(sl[None]).to(device)
            pr = heads_to_probs_bass(model(xb))[0, : en - st].cpu().numpy()
            out[st:en] += pr
            w[st:en] += 1.0
            if en >= T:
                break
    return out / np.maximum(1.0, w[:, None])


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Neural Bass v1 on BS-Roformer-SW bass stems")
    parser.add_argument("--v9-dir", type=Path, default=DEFAULT_V9_DIR)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--chunk-frames", type=int, default=800)
    parser.add_argument("--chunks-per-epoch", type=int, default=1600)
    parser.add_argument("--lr", type=float, default=6.0e-4)
    args = parser.parse_args()
    apply_resource_limits(cpu_threads=4, vram_fraction=0.72, nice_delta=15)

    bass_dir = args.v9_dir / "bass_v9"
    stats = np.load(args.v9_dir / "bass_v9_norm_stats.npz")
    mean, std = stats["mean"].astype(np.float32), stats["std"].astype(np.float32)

    train_paths, val_paths = [], []
    for p in sorted(bass_dir.glob("*.npz")):
        with np.load(p) as z:
            sp = str(z["split"])
        if sp == "val":
            val_paths.append(p)
        else:
            train_paths.append(p)

    print(f"[Train Bass v1] Real BS-Roformer Bass Stems | Train={len(train_paths)} | Val={len(val_paths)}", flush=True)
    vp.update_phase(
        4,
        status="running",
        pct=2.0,
        detail=f"Entrenando Bass v1 neuronal ({len(train_paths)} train / {len(val_paths)} val reales)",
        substep="Entrenando BassConformerV1 en GPU ROCm...",
        item_cur=0,
        item_total=args.epochs,
        log_msg=f"Iniciando Fase 4: Bass v1 neuronal ({len(train_paths)} train + {len(val_paths)} val sobre stems BS-Roformer)",
    )

    val_eval = val_paths[:30] if len(val_paths) > 30 else val_paths
    val_items = []
    for vp_f in val_eval:
        with np.load(vp_f) as d:
            feat = d["feat"].astype(np.float32)
            ev_f = d["ev_frames"].astype(np.int32)
            ev_d = d["ev_dur_frames"].astype(np.int32)
            ev_s15 = d["ev_state15"].astype(np.uint8)
            fps = float(d["fps"]) if "fps" in d.files else FPS
        evs = []
        for f, df, s15 in zip(ev_f, ev_d, ev_s15):
            frets = GUITAR_STATES[int(s15)]
            evs.append({"t": float(f) / fps, "dur": float(df) / fps, "frets": frets, "is_chord": len(frets) >= 2, "is_sustain": df > 0})
        x_norm = ((feat - mean[:, None, :]) / (std[:, None, :] + 1e-5)).astype(np.float16)
        val_items.append((x_norm, evs))

    train_ds = BassV1Dataset(train_paths, mean, std, chunk_frames=args.chunk_frames, chunks_per_epoch=args.chunks_per_epoch)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)

    device, _ = get_torch_device()
    model = BassConformerV1().to(device)
    print(f"[BassConformerV1] params={sum(p.numel() for p in model.parameters()):,}", flush=True)

    pw_on = torch.tensor(6.0, device=device)
    pw_su = torch.tensor(2.2, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=2e-5)

    best_path = CHECKPOINTS_DIR / "bass_v1_best.pt"
    best_score = -1.0
    t_start = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        tot_loss, n_b = 0.0, 0
        for x, y_on, y_su, y_m, y_ch, y_st, y_d7 in train_loader:
            x = x.to(device)
            y_on, y_su, y_m = y_on.to(device), y_su.to(device), y_m.to(device)
            y_ch, y_st, y_d7 = y_ch.to(device), y_st.to(device), y_d7.to(device)
            y_st_s = y_st * 0.98 + (0.02 / 15.0)

            opt.zero_grad(set_to_none=True)
            l_on, l_su, l_ch, l_st, l_d7 = model(x)
            loss = (
                1.60 * gpu_bce_with_logits(l_on, y_on, pos_weight=pw_on)
                + 1.30 * gpu_bce_with_logits(l_su, y_su, pos_weight=pw_su)
                + 1.00 * _masked_ce(l_ch, y_ch, y_m)
                + 2.00 * _masked_ce(l_st, y_st_s, y_m)
                + 2.20 * _masked_ce(l_d7, y_d7, y_m)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            tot_loss += float(loss.detach().cpu())
            n_b += 1
        sched.step()
        avg_loss = tot_loss / max(1, n_b)

        model.eval()
        song_probs, song_refs = [], []
        for x_norm16, evs in val_items:
            song_probs.append(predict_bass_v1_probs(model, x_norm16.astype(np.float32), device))
            song_refs.append(evs)
        onset_th = tune_guitar_onset_threshold(song_probs, song_refs, fps=FPS)
        metrics = evaluate_guitar_v2_predictions(song_probs, song_refs, onset_th=onset_th, fps=FPS)
        del song_probs, song_refs
        # Bass is mostly single-note: weight Onset 38%, Dir 24%, FretJacc 20%, Sustain 18%
        score = round(
            0.38 * metrics["onset_f1"]
            + 0.24 * metrics["dir_acc"]
            + 0.20 * metrics["fret_jaccard"]
            + 0.18 * metrics["sustain_f1"],
            4,
        )
        ep_sec = time.perf_counter() - ep_t0
        print(
            f"  [BassV1 Ep {ep:02d}/{args.epochs}] {ep_sec:.1f}s loss={avg_loss:.4f} score={score:.4f} | "
            f"On={metrics['onset_f1']:.4f} Dir={metrics['dir_acc']:.4f} Su={metrics['sustain_f1']:.4f} Jacc={metrics['fret_jaccard']:.4f}",
            flush=True,
        )
        if score > best_score:
            best_score = score
            torch.save(
                {"epoch": ep, "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "onset_th": onset_th, "metrics": metrics, "best_score": best_score, "norm_mean": mean, "norm_std": std},
                best_path,
            )

        elapsed = time.perf_counter() - t_start
        vp.update_phase(
            4,
            pct=2.0 + 96.0 * (ep / args.epochs),
            detail=f"Bass v1 Ep {ep}/{args.epochs} (best={best_score:.4f})",
            substep=f"Bass v1 Val: Score={score:.4f} On={metrics['onset_f1']:.3f} Dir={metrics['dir_acc']:.3f} Jacc={metrics['fret_jaccard']:.3f}",
            item_cur=ep,
            item_total=args.epochs,
            eta_sec=(elapsed / ep) * (args.epochs - ep),
            write_md=(ep % 3 == 0 or ep == args.epochs),
        )
        gpu_cooldown(0.3)

    ck = torch.load(best_path, map_location="cpu", weights_only=False)
    m_cpu = BassConformerV1()
    m_cpu.load_state_dict(ck["model_state"])
    wrap = BassConformerV1Inference(m_cpu.eval(), torch.from_numpy(mean), torch.from_numpy(std)).eval()

    onnx_path = CHECKPOINTS_DIR / "bass_v1.onnx"
    dummy = torch.randn(1, BASS_IN_CH, 500, BASS_N_MELS)
    torch.onnx.export(
        wrap, dummy, str(onnx_path),
        input_names=["mel"], output_names=["probs"],
        dynamic_axes={"mel": {0: "batch", 2: "time"}, "probs": {0: "batch", 1: "time"}},
        opset_version=17, dynamo=False,
    )
    sess = make_safe_ort_session(onnx_path, get_ort_providers())
    with torch.no_grad():
        ref = wrap(dummy).numpy()
    got = sess.run(["probs"], {"mel": dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(ref - got)))
    print(f"[BassV1] Exported {onnx_path.name} (max_diff={max_diff:.2e}) | best_score={best_score:.4f}", flush=True)

    meta = {
        "name": "bass_v1",
        "version": 1,
        "in_ch": BASS_IN_CH,
        "n_mels": BASS_N_MELS,
        "n_outputs": BASS_NUM_OUTPUTS,
        "checkpoint": best_path.name,
        "epoch": ck["epoch"],
        "onset_th": ck["onset_th"],
        "val_metrics": ck["metrics"],
        "onnx_parity_max_diff": max_diff,
    }
    (CHECKPOINTS_DIR / "bass_v1_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    vp.update_phase(
        4,
        status="done",
        pct=100.0,
        detail=f"Completa · Bass v1 neuronal (best={best_score:.4f}, On={ck['metrics']['onset_f1']:.3f})",
        substep="Fase 4 completa · pasando a Fase 5 (calibración Dev + Blind 4-slices V9)",
        log_msg=f"Fase 4 COMPLETA: Bass v1 Val Score={best_score:.4f} (On={ck['metrics']['onset_f1']:.3f}, Dir={ck['metrics']['dir_acc']:.3f}, Jacc={ck['metrics']['fret_jaccard']:.3f})",
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
