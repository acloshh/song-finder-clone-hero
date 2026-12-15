"""Fine-tune GuitarConformerV6 -> guitar_v7 with domain-matched Demucs oversampling and +-1 frame soft supervision."""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
try:
    import torch_directml
except ImportError:
    torch_directml = None
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import WindowedSongBatchSampler
from guitar_config import (
    CHECKPOINTS_DIR,
    GUITAR_FPS,
    GUITAR_N_MELS,
    GUITAR_V2_BLEED_DIR,
    GUITAR_V4_CACHE_DIR,
    MANIFEST_V5_PATH,
)
from guitar_decoder import GUITAR_STATES, evaluate_guitar_v2_predictions, tune_guitar_onset_threshold
from guitar_v4_features import V4_IN_CH
from guitar_v4_model import GUITAR_V4_NUM_OUTPUTS
from guitar_v6_model import GuitarConformerV6
from model import gpu_bce_with_logits
from train import DEFAULT_STATUS_PATH, write_status
from train_drums_v7 import DEFAULT_BENCH_INDEX_PATH, load_blind_ids
from train_guitar_v2 import _masked_ce
from train_guitar_v4 import _masked_bce, build_guitar_v4_chunk_targets, predict_guitar_v4_probs
from train_guitar_v6 import SafeGuitarV6Dataset


def build_guitar_v7_chunk_targets(
    ev_f: np.ndarray,
    ev_d: np.ndarray,
    ev_s15: np.ndarray,
    ev_ct: np.ndarray,
    ev_d7: np.ndarray,
    ev_hopo: np.ndarray,
    ev_tap: np.ndarray,
    start: int,
    length: int,
    spread_sigma: float = 0.75,
) -> tuple[np.ndarray, ...]:
    """Build v4 targets + 0.30 weight +-1 frame soft neighborhood supervision without overwriting adjacent onsets."""
    y_on, y_su, y_mask, y_ch, y_st, y_d7, y_hopo, y_tap = build_guitar_v4_chunk_targets(
        ev_f, ev_d, ev_s15, ev_ct, ev_d7, ev_hopo, ev_tap, start, length, spread_sigma=spread_sigma
    )
    end_f = start + length
    sel = (ev_f >= start) & (ev_f < end_f)
    for f_abs in ev_f[sel]:
        fc = int(f_abs) - start
        if not (0 <= fc < length):
            continue
        for nb in (fc - 1, fc + 1):
            if 0 <= nb < length and y_mask[nb] == 0.0:
                y_mask[nb] = 0.30
                y_ch[nb] = y_ch[fc]
                y_st[nb] = y_st[fc]
                y_d7[nb] = y_d7[fc]
                y_hopo[nb] = y_hopo[fc]
                y_tap[nb] = y_tap[fc]
    return y_on, y_su, y_mask, y_ch, y_st, y_d7, y_hopo, y_tap


class GuitarV7Dataset(SafeGuitarV6Dataset):
    """SafeGuitarV6Dataset with stronger studio bleed simulation and +-1 frame soft targets."""

    def _augment(self, feat: np.ndarray, is_demucs: bool, rng: np.random.Generator) -> np.ndarray:
        if not is_demucs and self.bleed_paths and rng.random() < 0.75:
            bp = self.bleed_paths[int(rng.integers(0, len(self.bleed_paths)))]
            b = self._load_bleed(bp)
            s = int(rng.integers(0, max(1, b.shape[1] - feat.shape[1] + 1))) if b.shape[1] >= feat.shape[1] else 0
            sl = (
                b[:, s : s + feat.shape[1], :].astype(np.float32)
                if b.shape[1] >= feat.shape[1]
                else np.resize(b.astype(np.float32), (3, feat.shape[1], GUITAR_N_MELS))
            )
            db = float(rng.uniform(-22.0, -8.0))
            gain_log = np.float32(np.log(10.0 ** (db / 10.0)))
            feat[:2] = np.logaddexp(feat[:2], sl[:2] + gain_log)
            feat[2] = np.maximum(0.0, np.diff(feat[1], axis=0, prepend=feat[1, :1]))
        if rng.random() < (0.45 if is_demucs else 0.70):
            axis = np.linspace(-1.0, 1.0, GUITAR_N_MELS, dtype=np.float32)
            tilt = (float(rng.uniform(-0.9, 0.9)) if not is_demucs else float(rng.uniform(-0.5, 0.5))) * axis
            feat[:2] = feat[:2] + tilt[None, None, :]
        if rng.random() < (0.60 if is_demucs else 0.75):
            feat[:2] = feat[:2] + float(rng.uniform(-1.1, 1.1))
        if rng.random() < 0.14:
            feat[3:] = 0.0
        return feat

    def __getitem__(self, idx: int):
        path, is_demucs = self.entries[idx // self.chunks_per_song]
        feat_full, ev_f, ev_d, ev_s15, ev_ct, ev_d7, ev_hp, ev_tp = self._load(path)
        T = feat_full.shape[1]
        rng = self._get_rng()
        if T <= self.chunk_frames:
            start = 0
            feat = np.pad(feat_full.astype(np.float32), ((0, 0), (0, self.chunk_frames - T), (0, 0)), mode="edge")
        elif len(ev_f) > 0 and rng.random() < 0.85:
            anchor = int(ev_f[int(rng.integers(0, len(ev_f)))])
            jitter = int(rng.integers(-self.chunk_frames + 32, -16))
            start = max(0, min(T - self.chunk_frames, anchor + jitter))
            feat = feat_full[:, start : start + self.chunk_frames, :].astype(np.float32)
        else:
            start = int(rng.integers(0, T - self.chunk_frames + 1))
            feat = feat_full[:, start : start + self.chunk_frames, :].astype(np.float32)

        feat = self._augment(feat, is_demucs=is_demucs, rng=rng)
        feat = (feat - self.mean[:, None, :]) / (self.std[:, None, :] + 1e-5)

        targs = build_guitar_v7_chunk_targets(ev_f, ev_d, ev_s15, ev_ct, ev_d7, ev_hp, ev_tp, start, self.chunk_frames)
        return (torch.from_numpy(feat.astype(np.float32, copy=False)), *[torch.from_numpy(t) for t in targs])


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune GuitarConformerV6 -> guitar_v7")
    parser.add_argument("--cache-dir", type=Path, default=GUITAR_V4_CACHE_DIR)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_V5_PATH)
    parser.add_argument("--bench-index", type=Path, default=DEFAULT_BENCH_INDEX_PATH)
    parser.add_argument("--init-ckpt", type=Path, default=CHECKPOINTS_DIR / "guitar_v6_best.pt")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--chunk-frames", type=int, default=1000)
    parser.add_argument("--chunks-per-song", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--save-name", type=str, default="guitar_v7")
    parser.add_argument("--status-file", type=Path, default=DEFAULT_STATUS_PATH)
    args = parser.parse_args()

    if not args.init_ckpt.is_file():
        raise FileNotFoundError(f"Missing warm-start checkpoint {args.init_ckpt}")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    by_id = {s["id"]: s for s in manifest["songs"]}
    blind_ids = load_blind_ids(args.bench_index)

    train_stu, train_sep, train_csc_comm = [], [], []
    val_rb_gh, val_csc_comm = [], []
    excluded_blind = 0
    for p in sorted(args.cache_dir.glob("*.npz")):
        base_id = p.stem[:-7] if p.stem.endswith("_demucs") else p.stem
        if base_id in blind_ids:
            excluded_blind += 1
            continue
        meta = by_id.get(base_id)
        if not meta or meta.get("split") == "test":
            continue
        sp = meta.get("split")
        is_csc_comm = meta.get("style") in ("csc", "comm")
        is_dem = p.stem.endswith("_demucs")
        if sp == "val":
            if is_csc_comm:
                val_csc_comm.append(p)
            else:
                val_rb_gh.append(p)
        elif sp == "train":
            if is_csc_comm:
                train_csc_comm.append((p, True))
            elif is_dem:
                train_sep.append((p, True))
            else:
                train_stu.append((p, False))

    rng = random.Random(707)
    rng.shuffle(val_rb_gh)
    rng.shuffle(val_csc_comm)
    val_paths = val_rb_gh[:40] + val_csc_comm[:40]

    init_ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    mean = np.asarray(init_ckpt["norm_mean"], dtype=np.float32)
    std = np.asarray(init_ckpt["norm_std"], dtype=np.float32)
    bleed_paths = sorted(GUITAR_V2_BLEED_DIR.glob("*.npz")) if GUITAR_V2_BLEED_DIR.is_dir() else []

    stu_sample_n = min(500, len(train_stu))
    print(
        f"[Guitar v7] Studio={len(train_stu)} (sample {stu_sample_n}/ep) | OfficialSep={len(train_sep)} (x3={len(train_sep)*3}) "
        f"| CSC/Comm={len(train_csc_comm)} | Val={len(val_paths)} | ExcludedBlind={excluded_blind}",
        flush=True,
    )

    device = torch_directml.device()
    dev_name = torch_directml.device_name(0).strip().replace("\x00", "")
    model = GuitarConformerV6(in_ch=V4_IN_CH, n_outputs=GUITAR_V4_NUM_OUTPUTS)
    model.load_state_dict(init_ckpt["model_state"])
    model = model.to(device)
    print(f"Warm-started GuitarConformerV6 from {args.init_ckpt.name} (epoch={init_ckpt.get('epoch')}) on {dev_name}", flush=True)

    pw_on = torch.tensor(4.0, dtype=torch.float32, device=device)
    pw_su = torch.tensor(2.4, dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4, foreach=False)

    min_ratio = 1.5e-5 / max(1e-8, args.lr)

    def _lr_lambda(ep_idx: int) -> float:
        if ep_idx == 0:
            return 0.5
        tot = max(1, args.epochs - 1)
        prog = min(1.0, ep_idx / tot)
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    last_ckpt = CHECKPOINTS_DIR / f"{args.save_name}_last.pt"
    best_ckpt = CHECKPOINTS_DIR / f"{args.save_name}_best.pt"
    hist_path = CHECKPOINTS_DIR / f"{args.save_name}_history.json"
    best_score = -1.0
    history = []

    val_items = []
    for vp in val_paths:
        with np.load(vp) as d:
            feat = d["feat"].astype(np.float32)
            ev_f = d["ev_frames"].astype(np.int32)
            ev_d = d["ev_dur_frames"].astype(np.int32)
            ev_s15 = d["ev_state15"].astype(np.uint8)
            fps = float(d["fps"]) if "fps" in d.files else GUITAR_FPS
        evs = []
        for f, df, s15 in zip(ev_f, ev_d, ev_s15):
            frets = GUITAR_STATES[int(s15)]
            dur_s = float(df) / fps
            evs.append({"t": float(f) / fps, "dur": dur_s, "frets": frets, "is_chord": len(frets) >= 2, "is_sustain": df > 0})
        x_norm = (feat - mean[:, None, :]) / (std[:, None, :] + 1e-5)
        val_items.append((x_norm, evs))

    train_ds = GuitarV7Dataset(
        [],
        norm_mean=mean,
        norm_std=std,
        bleed_paths=bleed_paths,
        chunk_frames=args.chunk_frames,
        chunks_per_song=args.chunks_per_song,
        max_ram_cache=64,
    )

    run_start = time.perf_counter()
    avg_ep_sec = None

    for epoch in range(1, args.epochs + 1):
        ep_rng = random.Random(707 + epoch)
        stu_pool = list(train_stu)
        ep_rng.shuffle(stu_pool)
        # Rotate studio slices deterministically so all studio songs are covered across epochs
        offset = ((epoch - 1) * stu_sample_n) % max(1, len(stu_pool))
        stu_double = stu_pool + stu_pool
        stu_ep = stu_double[offset : offset + stu_sample_n]
        ep_entries = list(train_sep) * 3 + list(train_csc_comm) + stu_ep
        ep_rng.shuffle(ep_entries)
        train_ds.entries = ep_entries

        train_sampler = WindowedSongBatchSampler(
            num_songs=len(ep_entries),
            chunks_per_song=args.chunks_per_song,
            batch_size=args.batch_size,
            window_songs=32,
            seed=707 + epoch,
        )
        train_loader = DataLoader(train_ds, batch_sampler=train_sampler, num_workers=0, pin_memory=False)
        batches_per_epoch = len(train_loader)

        t0 = time.perf_counter()
        last_st = t0
        model.train()
        running_loss = 0.0
        steps = 0

        for x, y_on, y_su, y_m, y_ch, y_st, y_d7, y_hp, y_tp in tqdm(train_loader, desc=f"Guitar v7 Ep {epoch}/{args.epochs}"):
            x = x.to(device)
            y_on, y_su, y_m = y_on.to(device), y_su.to(device), y_m.to(device)
            y_ch, y_st, y_d7 = y_ch.to(device), y_st.to(device), y_d7.to(device)
            y_hp, y_tp = y_hp.to(device), y_tp.to(device)

            y_st_smooth = y_st * 0.98 + (0.02 / 15.0)
            optimizer.zero_grad(set_to_none=True)
            l_on, l_su, l_ch, l_st, l_d7, l_hp, l_tp = model(x)
            loss = (
                1.50 * gpu_bce_with_logits(l_on, y_on, pos_weight=pw_on)
                + 1.35 * gpu_bce_with_logits(l_su, y_su, pos_weight=pw_su)
                + 1.70 * _masked_ce(l_ch, y_ch, y_m)
                + 2.00 * _masked_ce(l_st, y_st_smooth, y_m)
                + 2.20 * _masked_ce(l_d7, y_d7, y_m)
                + 0.45 * _masked_bce(l_hp, y_hp, y_m)
                + 0.25 * _masked_bce(l_tp, y_tp, y_m)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 4.0)
            optimizer.step()
            running_loss += float(loss.detach().cpu())
            steps += 1

            now = time.perf_counter()
            if now - last_st >= 3.0 or steps == batches_per_epoch:
                last_st = now
                ep_frac = steps / max(1, batches_per_epoch)
                ov_frac = ((epoch - 1) + 0.90 * ep_frac) / max(1, args.epochs)
                sps = steps / max(1e-3, now - t0)
                eta = ((args.epochs - epoch) + (1.0 - 0.90 * ep_frac)) * avg_ep_sec if avg_ep_sec else None
                write_status(
                    args.status_file,
                    {
                        "mode": "guitar_v7",
                        "run_name": args.save_name,
                        "device": dev_name,
                        "phase": "training",
                        "phase_badge": f"Guitar Conformer v7 ({epoch}/{args.epochs})",
                        "overall_pct": ov_frac * 100.0,
                        "overall_label": f"Entrenando Guitar v7 (HTDemucs Domain Match) · Época {epoch}/{args.epochs}",
                        "phase_pct": ep_frac * 100.0,
                        "phase_label": f"Época {epoch}/{args.epochs} · Batch {steps}/{batches_per_epoch}",
                        "epoch": epoch,
                        "total_epochs": args.epochs,
                        "elapsed_sec": now - run_start,
                        "eta_sec": eta,
                        "steps_per_sec": sps,
                        "train_loss": running_loss / steps,
                        "best_score": max(0.0, best_score),
                        "history": history,
                    },
                )

        scheduler.step()
        train_loss = running_loss / max(1, steps)

        model.eval()
        song_probs, song_refs = [], []
        for x_norm, evs in val_items:
            p29 = predict_guitar_v4_probs(model, x_norm, device)
            song_probs.append(p29[:, :27])
            song_refs.append(evs)

        onset_th = tune_guitar_onset_threshold(song_probs, song_refs, fps=GUITAR_FPS)
        metrics = evaluate_guitar_v2_predictions(song_probs, song_refs, onset_th=onset_th, fps=GUITAR_FPS)
        del song_probs, song_refs
        gc.collect()

        score = (
            0.30 * metrics["onset_f1"]
            + 0.25 * metrics["chord_f1"]
            + 0.20 * metrics["dir_acc"]
            + 0.15 * metrics["fret_jaccard"]
            + 0.10 * metrics["sustain_f1"]
        )
        dt = time.perf_counter() - t0
        avg_ep_sec = dt if avg_ep_sec is None else 0.7 * avg_ep_sec + 0.3 * dt
        print(
            f"[GtrV7 Ep {epoch:02d}/{args.epochs}] {dt:.1f}s | loss={train_loss:.4f} | score={score:.4f} | "
            f"OnsetF1={metrics['onset_f1']:.4f} | ChordF1={metrics['chord_f1']:.4f} | "
            f"SustF1={metrics['sustain_f1']:.4f} | DirAcc={metrics['dir_acc']:.4f} | "
            f"FretExact={metrics['fret_exact']:.4f} | FretJacc={metrics['fret_jaccard']:.4f}",
            flush=True,
        )

        rec = {
            "epoch": epoch,
            "time_sec": round(dt, 1),
            "train_loss": round(train_loss, 5),
            "score": round(score, 4),
            "onset_th": onset_th,
            "metrics": metrics,
        }
        history.append(rec)
        hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

        state = {
            "epoch": epoch,
            "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "best_score": max(best_score, score),
            "onset_th": onset_th,
            "metrics": metrics,
            "norm_mean": mean,
            "norm_std": std,
            "history": history,
        }
        torch.save(state, last_ckpt)
        if score > best_score:
            best_score = score
            torch.save(state, best_ckpt)
            print(f"  -> New best Guitar v7 saved: {best_ckpt.name} (score={best_score:.4f})", flush=True)

    print(f"[Guitar v7] Training complete! Best score={best_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
