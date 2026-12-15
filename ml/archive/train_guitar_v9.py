"""Phase 3 (V9): Train Guitar V9 (GuitarConformerV6) on Mixed TRUE Mel-Band Real (70%) + Studio (30%)."""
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

from config import CHECKPOINTS_DIR, ML_ROOT
from device_utils import get_ort_providers, get_torch_device
from guitar_config import GUITAR_FPS, GUITAR_N_MELS
from guitar_decoder import GUITAR_STATES, evaluate_guitar_v2_predictions, tune_guitar_onset_threshold
from guitar_v4_features import V4_IN_CH
from guitar_v4_model import GUITAR_V4_NUM_OUTPUTS
from guitar_v6_model import GuitarConformerV6, GuitarConformerV6Inference
from model import gpu_bce_with_logits
from train_guitar_v2 import _masked_ce
from train_guitar_v4 import _masked_bce, predict_guitar_v4_probs
from train_guitar_v7 import build_guitar_v7_chunk_targets
from v8_limits import apply_resource_limits, gpu_cooldown, make_safe_ort_session
import v9_progress as vp

DEFAULT_V9_DIR = ML_ROOT / "data" / "v9_real_cache"
DEFAULT_STUDIO_DIR = ML_ROOT / "data" / "guitar_v4_cache"
DEFAULT_BENCH_INDEX = ML_ROOT / "data_v8_ext4" / "v8_bench_cache" / "index.json"


class MixedGuitarV9Dataset(Dataset):
    """Mixed Real (TRUE Mel-Band RoFormer + YourMT3+, 70%) + Studio (guitar_v4_cache, 30%) dataset."""

    def __init__(
        self,
        real_paths: list[Path],
        studio_paths: list[Path],
        mean: np.ndarray,
        std: np.ndarray,
        chunk_frames: int = 800,
        chunks_per_epoch: int = 2200,
        real_prob: float = 0.70,
    ):
        self.real_paths = list(real_paths)
        self.studio_paths = list(studio_paths)
        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)
        self.chunk_frames = int(chunk_frames)
        self.chunks_per_epoch = int(chunks_per_epoch)
        self.real_prob = float(real_prob) if studio_paths else 1.0
        self._ram: OrderedDict[Path, tuple] = OrderedDict()
        self._rng = np.random.default_rng(9093)

    def _load(self, p: Path):
        if p in self._ram:
            self._ram.move_to_end(p)
            return self._ram[p]
        with np.load(p) as d:
            ev_d7 = d["ev_dir7"] if "ev_dir7" in d.files else d["ev_delta7"]
            ev_hp = d["ev_hopo"] if "ev_hopo" in d.files else np.zeros(len(d["ev_frames"]), dtype=np.uint8)
            ev_tp = d["ev_tap"] if "ev_tap" in d.files else np.zeros(len(d["ev_frames"]), dtype=np.uint8)
            item = (
                d["feat"].astype(np.float16),
                d["ev_frames"].astype(np.int32),
                d["ev_dur_frames"].astype(np.int32),
                d["ev_state15"].astype(np.uint8),
                d["ev_chord_type"].astype(np.uint8),
                ev_d7.astype(np.uint8),
                ev_hp.astype(np.uint8),
                ev_tp.astype(np.uint8),
            )
        self._ram[p] = item
        if len(self._ram) > 20:
            self._ram.popitem(last=False)
        return item

    def __len__(self) -> int:
        return self.chunks_per_epoch

    def __getitem__(self, idx: int):
        rng = self._rng
        use_real = (rng.random() < self.real_prob) or (not self.studio_paths)
        pool = self.real_paths if use_real else self.studio_paths
        p = pool[int(rng.integers(0, len(pool)))]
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
            axis = np.linspace(-1.0, 1.0, GUITAR_N_MELS, dtype=np.float32)
            amp = 0.50 if use_real else 0.80
            feat[:2] = feat[:2] + (float(rng.uniform(-amp, amp)) * axis)[None, None, :]
        if rng.random() < 0.12:
            feat[3:] = 0.0

        feat = (feat - self.mean[:, None, :]) / (self.std[:, None, :] + 1e-5)
        targs = build_guitar_v7_chunk_targets(ev_f, ev_d, ev_s15, ev_ct, ev_d7, ev_hp, ev_tp, start, self.chunk_frames)
        return (torch.from_numpy(feat.astype(np.float32, copy=False)), *[torch.from_numpy(t) for t in targs])


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Guitar V9 on Mixed TRUE Mel-Band Real + Studio corpus")
    parser.add_argument("--v9-dir", type=Path, default=DEFAULT_V9_DIR)
    parser.add_argument("--studio-dir", type=Path, default=DEFAULT_STUDIO_DIR)
    parser.add_argument("--bench-index", type=Path, default=DEFAULT_BENCH_INDEX)
    parser.add_argument("--init-ckpt", type=Path, default=CHECKPOINTS_DIR / "guitar_v7_best.pt")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--chunk-frames", type=int, default=800)
    parser.add_argument("--chunks-per-epoch", type=int, default=2200)
    parser.add_argument("--lr", type=float, default=1.2e-4)
    args = parser.parse_args()
    apply_resource_limits(cpu_threads=4, vram_fraction=0.72, nice_delta=15)

    guitar_dir = args.v9_dir / "guitar_v9"
    stats = np.load(args.v9_dir / "guitar_v9_norm_stats.npz")
    mean, std = stats["mean"].astype(np.float32), stats["std"].astype(np.float32)

    bench_idx = json.loads(args.bench_index.read_text(encoding="utf-8"))
    excluded: set[str] = set()
    for v in bench_idx.values():
        excluded.update(v)

    real_train, real_val = [], []
    val_ids: set[str] = set()
    for p in sorted(guitar_dir.glob("*.npz")):
        with np.load(p) as z:
            sp = str(z["split"])
        if sp == "val":
            real_val.append(p)
            val_ids.add(p.stem)
        else:
            real_train.append(p)

    studio_train = []
    if args.studio_dir.is_dir():
        for p in sorted(args.studio_dir.glob("*.npz")):
            sid = p.stem[:-7] if p.stem.endswith("_demucs") else p.stem
            if sid in excluded or sid in val_ids:
                continue
            studio_train.append(p)

    print(
        f"[Train Guitar V9 Mixed] RealMelTrain={len(real_train)} | StudioTrain={len(studio_train)} | RealMelVal={len(real_val)}",
        flush=True,
    )
    vp.update_phase(
        3,
        status="running",
        pct=2.0,
        detail=f"Entrenando Guitar V9 mixto ({len(real_train)} Mel-Band + {len(studio_train)} studio)",
        substep="Entrenando GuitarConformerV6 V9 mixto (cerrando brecha de acordes Mel-Band)...",
        item_cur=0,
        item_total=args.epochs,
        log_msg=f"Iniciando Fase 3: Guitar V9 mixto ({len(real_train)} reales TRUE Mel-Band + {len(studio_train)} studio, val={len(real_val)})",
    )

    val_eval_paths = real_val[:30] if len(real_val) > 30 else real_val
    val_items = []
    for vp_f in val_eval_paths:
        with np.load(vp_f) as d:
            feat = d["feat"].astype(np.float32)
            ev_f = d["ev_frames"].astype(np.int32)
            ev_d = d["ev_dur_frames"].astype(np.int32)
            ev_s15 = d["ev_state15"].astype(np.uint8)
            fps = float(d["fps"]) if "fps" in d.files else GUITAR_FPS
        evs = []
        for f, df, s15 in zip(ev_f, ev_d, ev_s15):
            frets = GUITAR_STATES[int(s15)]
            evs.append({"t": float(f) / fps, "dur": float(df) / fps, "frets": frets, "is_chord": len(frets) >= 2, "is_sustain": df > 0})
        x_norm = ((feat - mean[:, None, :]) / (std[:, None, :] + 1e-5)).astype(np.float16)
        val_items.append((x_norm, evs))

    train_ds = MixedGuitarV9Dataset(
        real_train, studio_train, mean, std,
        chunk_frames=args.chunk_frames, chunks_per_epoch=args.chunks_per_epoch, real_prob=0.70,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)

    device, _ = get_torch_device()
    model = GuitarConformerV6()
    if args.init_ckpt.is_file():
        ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state"])
        print(f"Warm-started from {args.init_ckpt.name}", flush=True)
    model = model.to(device)

    pw_on = torch.tensor(6.0, device=device)
    pw_su = torch.tensor(2.2, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2.5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1.0e-5)

    best_path = CHECKPOINTS_DIR / "guitar_v9_best.pt"
    hist_path = CHECKPOINTS_DIR / "guitar_v9_history.json"
    best_score = -1.0
    history = []
    t_start = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        tot_loss, n_b = 0.0, 0
        opt.zero_grad(set_to_none=True)
        accum = max(1, int(args.grad_accum))
        for step_i, (x, y_on, y_su, y_m, y_ch, y_st, y_d7, y_hp, y_tp) in enumerate(train_loader, 1):
            x = x.to(device)
            y_on, y_su, y_m = y_on.to(device), y_su.to(device), y_m.to(device)
            y_ch, y_st, y_d7 = y_ch.to(device), y_st.to(device), y_d7.to(device)
            y_hp, y_tp = y_hp.to(device), y_tp.to(device)

            y_st_smooth = y_st * 0.98 + (0.02 / 15.0)
            l_on, l_su, l_ch, l_st, l_d7, l_hp, l_tp = model(x)
            # Boosted chord head weight (2.20) to directly erase Mel-Band dry-stem chord domain gap!
            loss = (
                1.55 * gpu_bce_with_logits(l_on, y_on, pos_weight=pw_on)
                + 1.35 * gpu_bce_with_logits(l_su, y_su, pos_weight=pw_su)
                + 2.20 * _masked_ce(l_ch, y_ch, y_m)
                + 2.00 * _masked_ce(l_st, y_st_smooth, y_m)
                + 2.20 * _masked_ce(l_d7, y_d7, y_m)
                + 0.45 * _masked_bce(l_hp, y_hp, y_m)
                + 0.25 * _masked_bce(l_tp, y_tp, y_m)
            )
            (loss / accum).backward()
            if step_i % accum == 0 or step_i == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 4.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            tot_loss += float(loss.detach().cpu())
            n_b += 1
        sched.step()
        avg_loss = tot_loss / max(1, n_b)

        model.eval()
        song_probs, song_refs = [], []
        for x_norm16, evs in val_items:
            p29 = predict_guitar_v4_probs(model, x_norm16.astype(np.float32), device)
            song_probs.append(p29[:, :27])
            song_refs.append(evs)
        onset_th = tune_guitar_onset_threshold(song_probs, song_refs, fps=GUITAR_FPS)
        metrics = evaluate_guitar_v2_predictions(song_probs, song_refs, onset_th=onset_th, fps=GUITAR_FPS)
        del song_probs, song_refs
        score = round(
            0.30 * metrics["onset_f1"]
            + 0.25 * metrics["chord_f1"]
            + 0.20 * metrics["dir_acc"]
            + 0.15 * metrics["fret_jaccard"]
            + 0.10 * metrics["sustain_f1"],
            4,
        )
        ep_sec = time.perf_counter() - ep_t0
        print(
            f"  [GtrV9 Ep {ep:02d}/{args.epochs}] {ep_sec:.1f}s loss={avg_loss:.4f} score={score:.4f} | "
            f"On={metrics['onset_f1']:.4f} Ch={metrics['chord_f1']:.4f} Dir={metrics['dir_acc']:.4f} "
            f"Su={metrics['sustain_f1']:.4f} Jacc={metrics['fret_jaccard']:.4f}",
            flush=True,
        )
        history.append({"epoch": ep, "time_sec": round(ep_sec, 1), "train_loss": round(avg_loss, 5), "score": score, "onset_th": onset_th, "metrics": metrics})
        hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

        if score > best_score:
            best_score = score
            torch.save(
                {"epoch": ep, "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "onset_th": onset_th, "metrics": metrics, "best_score": best_score, "norm_mean": mean, "norm_std": std},
                best_path,
            )

        elapsed = time.perf_counter() - t_start
        vp.update_phase(
            3,
            pct=2.0 + 96.0 * (ep / args.epochs),
            detail=f"Guitar V9 Ep {ep}/{args.epochs} (best={best_score:.4f})",
            substep=f"Guitar V9 RealMelVal: Score={score:.4f} On={metrics['onset_f1']:.3f} Ch={metrics['chord_f1']:.3f} Dir={metrics['dir_acc']:.3f}",
            item_cur=ep,
            item_total=args.epochs,
            eta_sec=(elapsed / ep) * (args.epochs - ep),
            write_md=(ep % 2 == 0 or ep == args.epochs),
        )
        gpu_cooldown(0.5)

    ck = torch.load(best_path, map_location="cpu", weights_only=False)
    m_cpu = GuitarConformerV6()
    m_cpu.load_state_dict(ck["model_state"])
    wrap = GuitarConformerV6Inference(m_cpu.eval(), torch.from_numpy(mean), torch.from_numpy(std)).eval()

    onnx_path = CHECKPOINTS_DIR / "guitar_v9.onnx"
    dummy = torch.randn(1, V4_IN_CH, 500, GUITAR_N_MELS)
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
    print(f"[GuitarV9] Exported {onnx_path.name} (max_diff={max_diff:.2e}) | best_score={best_score:.4f}", flush=True)

    meta = {
        "name": "guitar_v9",
        "version": 9,
        "in_ch": V4_IN_CH,
        "n_outputs": GUITAR_V4_NUM_OUTPUTS,
        "checkpoint": best_path.name,
        "epoch": ck["epoch"],
        "onset_th": ck["onset_th"],
        "val_metrics": ck["metrics"],
        "onnx_parity_max_diff": max_diff,
    }
    (CHECKPOINTS_DIR / "guitar_v9_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    vp.update_phase(
        3,
        status="done",
        pct=100.0,
        detail=f"Completa · Guitar V9 mixto (best={best_score:.4f}, Ch={ck['metrics']['chord_f1']:.3f})",
        substep="Fase 3 completa · pasando a Fase 4 (Bass v1 neuronal)",
        log_msg=f"Fase 3 COMPLETA: Guitar V9 RealMelVal Score={best_score:.4f} (On={ck['metrics']['onset_f1']:.3f}, Ch={ck['metrics']['chord_f1']:.3f}, Dir={ck['metrics']['dir_acc']:.3f})",
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
