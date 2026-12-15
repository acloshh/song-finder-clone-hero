"""Train GuitarNetV4 (5-ch Audio + Basic Pitch Piano-Roll + Dual-Scale Context Gate + HOPO/Tap heads)."""
from __future__ import annotations

import argparse
from collections import OrderedDict
import gc
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
try:
    import torch_directml
except ImportError:
    torch_directml = None
from tqdm import tqdm

from dataset import WindowedSongBatchSampler
from guitar_config import (
    CHECKPOINTS_DIR,
    GUITAR_FPS,
    GUITAR_N_MELS,
    GUITAR_V2_BLEED_DIR,
    GUITAR_V4_CACHE_DIR,
    GUITAR_V4_NORM_STATS_PATH,
    MANIFEST_V4_PATH,
)
from guitar_decoder import evaluate_guitar_v2_predictions, tune_guitar_onset_threshold
from guitar_v4_features import V4_IN_CH
from guitar_v4_model import GUITAR_V4_NUM_OUTPUTS, GuitarNetV4, heads_to_probs_v4
from model import gpu_bce_with_logits
from train import DEFAULT_STATUS_PATH, write_status
from train_guitar_v2 import _masked_ce


def compute_guitar_v4_norm_stats(paths: list[Path], sample_songs: int = 200, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = random.Random(seed)
    sel = rng.sample(paths, min(sample_songs, len(paths)))
    total_frames = 0
    s1 = np.zeros((V4_IN_CH, GUITAR_N_MELS), dtype=np.float64)
    s2 = np.zeros((V4_IN_CH, GUITAR_N_MELS), dtype=np.float64)
    for p in sel:
        with np.load(p) as d:
            feat = d["feat"].astype(np.float64)
        total_frames += feat.shape[1]
        s1 += feat.sum(axis=1)
        s2 += (feat * feat).sum(axis=1)
    mean = (s1 / max(1, total_frames)).astype(np.float32)
    var = np.maximum(s2 / max(1, total_frames) - mean.astype(np.float64) ** 2, 1e-6)
    std = np.sqrt(var).astype(np.float32)
    # Keep Basic Pitch channels unshifted (mean=0, std=1) so zero-probability stays clean 0.0
    mean[3:] = 0.0
    std[3:] = 1.0
    GUITAR_V4_NORM_STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(GUITAR_V4_NORM_STATS_PATH, mean=mean, std=std)
    return mean, std


def build_guitar_v4_chunk_targets(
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
    y_on = np.zeros(length, dtype=np.float32)
    y_su = np.zeros(length, dtype=np.float32)
    y_mask = np.zeros(length, dtype=np.float32)
    y_ch = np.zeros((length, 3), dtype=np.float32)
    y_st = np.zeros((length, 15), dtype=np.float32)
    y_d7 = np.zeros((length, 7), dtype=np.float32)
    y_hopo = np.zeros(length, dtype=np.float32)
    y_tap = np.zeros(length, dtype=np.float32)

    radius = max(1, int(round(2.0 * spread_sigma)))
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    weights = np.exp(-0.5 * (offsets / spread_sigma) ** 2).astype(np.float32)

    end_f = start + length
    sel = ((ev_f >= start - radius) & (ev_f < end_f + radius)) | ((ev_f < start) & ((ev_f + ev_d) > start))
    for f_abs, df, s15, ct, d7, hp, tp in zip(
        ev_f[sel], ev_d[sel], ev_s15[sel], ev_ct[sel], ev_d7[sel], ev_hopo[sel], ev_tap[sel]
    ):
        fc = int(f_abs) - start
        for off, w in zip(offsets, weights):
            fi = fc + int(off)
            if 0 <= fi < length and w > y_on[fi]:
                y_on[fi] = w
        if 0 <= fc < length:
            y_mask[fc] = 1.0
            y_ch[fc, int(ct)] = 1.0
            y_st[fc, int(s15)] = 1.0
            y_d7[fc, int(d7)] = 1.0
            if hp:
                y_hopo[fc] = 1.0
            if tp:
                y_tap[fc] = 1.0
        if df > 0:
            s0 = max(0, fc + 3)
            s1 = min(length, fc + int(df) - 2)
            if s1 > s0:
                y_su[s0:s1] = 1.0

    return y_on, y_su, y_mask, y_ch, y_st, y_d7, y_hopo, y_tap


class GuitarV4Dataset(Dataset):
    def __init__(
        self,
        entries: list[tuple[Path, bool]],
        norm_mean: np.ndarray,
        norm_std: np.ndarray,
        bleed_paths: list[Path],
        chunk_frames: int = 600,
        chunks_per_song: int = 8,
        max_ram_cache: int = 16,
    ):
        self.entries = list(entries)
        self.mean = norm_mean.astype(np.float32)
        self.std = norm_std.astype(np.float32)
        self.bleed_paths = [Path(p) for p in bleed_paths]
        self.chunk_frames = int(chunk_frames)
        self.chunks_per_song = int(chunks_per_song)
        self.max_ram_cache = int(max_ram_cache)
        self._ram: OrderedDict[Path, tuple[np.ndarray, ...]] = OrderedDict()
        self._bleed_ram: OrderedDict[Path, np.ndarray] = OrderedDict()
        self._rng = None

    def _get_rng(self) -> np.random.Generator:
        if self._rng is None:
            self._rng = np.random.default_rng(2404)
        return self._rng

    def _load(self, path: Path):
        if path in self._ram:
            self._ram.move_to_end(path)
            return self._ram[path]
        with np.load(path) as d:
            item = (
                d["feat"].astype(np.float16),
                d["ev_frames"].astype(np.int32),
                d["ev_dur_frames"].astype(np.int32),
                d["ev_state15"].astype(np.uint8),
                d["ev_chord_type"].astype(np.uint8),
                d["ev_delta7"].astype(np.uint8),
                d["ev_hopo"].astype(np.uint8),
                d["ev_tap"].astype(np.uint8),
            )
        if self.max_ram_cache > 0:
            self._ram[path] = item
            if len(self._ram) > self.max_ram_cache:
                self._ram.popitem(last=False)
        return item

    def _load_bleed(self, path: Path) -> np.ndarray:
        if path in self._bleed_ram:
            self._bleed_ram.move_to_end(path)
            return self._bleed_ram[path]
        with np.load(path) as d:
            feat = d["feat"].astype(np.float16)
        if feat.shape[1] > 2400:
            mid = (feat.shape[1] - 2400) // 2
            feat = feat[:, mid : mid + 2400, :].copy()
        self._bleed_ram[path] = feat
        if len(self._bleed_ram) > 64:
            self._bleed_ram.popitem(last=False)
        return feat

    def __len__(self) -> int:
        return len(self.entries) * self.chunks_per_song

    def _augment(self, feat: np.ndarray, is_demucs: bool, rng: np.random.Generator) -> np.ndarray:
        # Augment Ch 0..2 cleanly without shifting CQ pitch centers; occasionally drop Basic Pitch Ch 3..4
        if not is_demucs and self.bleed_paths and rng.random() < 0.50:
            bp = self.bleed_paths[int(rng.integers(0, len(self.bleed_paths)))]
            b = self._load_bleed(bp)
            s = int(rng.integers(0, max(1, b.shape[1] - feat.shape[1] + 1))) if b.shape[1] >= feat.shape[1] else 0
            sl = b[:, s : s + feat.shape[1], :].astype(np.float32) if b.shape[1] >= feat.shape[1] else np.resize(b.astype(np.float32), (3, feat.shape[1], GUITAR_N_MELS))
            db = float(rng.uniform(-24.0, -10.0))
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

        targs = build_guitar_v4_chunk_targets(ev_f, ev_d, ev_s15, ev_ct, ev_d7, ev_hp, ev_tp, start, self.chunk_frames)
        return (torch.from_numpy(feat.astype(np.float32, copy=False)), *[torch.from_numpy(t) for t in targs])


@torch.no_grad()
def predict_guitar_v4_probs(model: GuitarNetV4, x_norm: np.ndarray, device: torch.device, chunk_frames: int = 1600, overlap: int = 128) -> np.ndarray:
    total_t = x_norm.shape[1]
    if total_t == 0:
        return np.zeros((0, GUITAR_V4_NUM_OUTPUTS), dtype=np.float32)
    out = np.zeros((total_t, GUITAR_V4_NUM_OUTPUTS), dtype=np.float32)
    stride = max(1, chunk_frames - 2 * overlap)
    start = 0
    while start < total_t:
        end = min(total_t, start + chunk_frames)
        win = x_norm[:, start:end, :]
        pad_t = 0
        if win.shape[1] < 64:
            pad_t = 64 - win.shape[1]
            win = np.pad(win, ((0, 0), (0, pad_t), (0, 0)), mode="edge")
        xt = torch.from_numpy(win).unsqueeze(0).to(device)
        probs = heads_to_probs_v4(model(xt)).squeeze(0).cpu().numpy()
        if pad_t:
            probs = probs[:-pad_t]
        k0 = 0 if start == 0 else overlap
        k1 = probs.shape[0] if end == total_t else probs.shape[0] - overlap
        out[start + k0 : start + k1] = probs[k0:k1]
        if end == total_t:
            break
        start += stride
    return out


def _masked_bce(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    loss = torch.clamp(logits, min=0) - logits * target + torch.log1p(torch.exp(-logits.abs()))
    return (loss * mask).sum() / (mask.sum() + 1.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train GuitarNetV4 Multimodal on RB + GH + Community Packs")
    parser.add_argument("--cache-dir", type=Path, default=GUITAR_V4_CACHE_DIR)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_V4_PATH)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--chunk-frames", type=int, default=600)
    parser.add_argument("--chunks-per-song", type=int, default=8)
    parser.add_argument("--lr", type=float, default=7e-4)
    parser.add_argument("--save-name", type=str, default="guitar_v4")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--status-file", type=Path, default=DEFAULT_STATUS_PATH)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    split_by_id = {s["id"]: s["split"] for s in manifest["songs"]}

    train_studio, train_sep, val_paths = [], [], []
    for p in sorted(args.cache_dir.glob("*.npz")):
        base_id = p.stem[:-7] if p.stem.endswith("_demucs") else p.stem
        sp = split_by_id.get(base_id)
        if sp not in ("train", "val"):
            with np.load(p) as d:
                sp = str(d["split"]) if "split" in d.files else "train"
        if sp == "val":
            val_paths.append(p)
        elif sp == "train":
            with np.load(p) as d:
                is_dem = bool(d["is_demucs"]) if "is_demucs" in d.files else False
                is_comm = bool(d["is_community"]) if "is_community" in d.files else False
            if is_dem or is_comm:
                train_sep.append((p, is_dem))
            else:
                train_studio.append((p, False))

    if not (train_studio or train_sep):
        raise RuntimeError(f"No cached v4 songs found in {args.cache_dir}")

    all_train = list(train_studio)
    if train_sep:
        rep = max(1, int(round(0.45 * max(1, len(train_studio)) / len(train_sep))))
        for _ in range(rep):
            all_train.extend(train_sep)
    random.Random(42).shuffle(all_train)

    mean, std = compute_guitar_v4_norm_stats([p for p, _ in (train_studio + train_sep)], sample_songs=200)
    bleed_paths = sorted(GUITAR_V2_BLEED_DIR.glob("*.npz")) if GUITAR_V2_BLEED_DIR.is_dir() else []

    print(
        f"[Guitar v4] Studio={len(train_studio)} | RealSep/Comm={len(train_sep)} (entries={len(all_train)-len(train_studio)}) | Val={len(val_paths)}",
        flush=True,
    )

    train_ds = GuitarV4Dataset(all_train, norm_mean=mean, norm_std=std, bleed_paths=bleed_paths, chunk_frames=args.chunk_frames, chunks_per_song=args.chunks_per_song, max_ram_cache=16)
    train_sampler = WindowedSongBatchSampler(num_songs=len(all_train), chunks_per_song=args.chunks_per_song, batch_size=args.batch_size, window_songs=16)
    train_loader = DataLoader(train_ds, batch_sampler=train_sampler, num_workers=0, pin_memory=False)

    device = torch_directml.device()
    dev_name = torch_directml.device_name(0).strip().replace("\x00", "")
    model = GuitarNetV4(in_ch=V4_IN_CH, n_outputs=GUITAR_V4_NUM_OUTPUTS).to(device)
    pw_on = torch.tensor(4.0, dtype=torch.float32, device=device)
    pw_su = torch.tensor(2.0, dtype=torch.float32, device=device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4, foreach=False)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=1e-5)

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    last_ckpt = CHECKPOINTS_DIR / f"{args.save_name}_last.pt"
    best_ckpt = CHECKPOINTS_DIR / f"{args.save_name}_best.pt"
    hist_path = CHECKPOINTS_DIR / f"{args.save_name}_history.json"
    start_epoch = 1
    best_score = -1.0
    history = []

    if args.resume and last_ckpt.is_file():
        ckpt = torch.load(last_ckpt, map_location="cpu")
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch = ckpt["epoch"] + 1
        best_score = ckpt.get("best_score", -1.0)
        history = ckpt.get("history", [])

    # Build fast eval items directly from cached ground-truth arrays (avoid re-parsing 150 .sng/.mid per epoch)
    from guitar_decoder import GUITAR_STATES

    val_items = []
    for vp in val_paths[:160]:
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

    batches_per_epoch = len(train_loader)
    run_start = time.perf_counter()
    avg_ep_sec = None

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.perf_counter()
        last_st = t0
        model.train()
        running_loss = 0.0
        steps = 0

        for x, y_on, y_su, y_m, y_ch, y_st, y_d7, y_hp, y_tp in tqdm(train_loader, desc=f"Guitar v4 Ep {epoch}/{args.epochs}"):
            x = x.to(device)
            y_on, y_su, y_m = y_on.to(device), y_su.to(device), y_m.to(device)
            y_ch, y_st, y_d7 = y_ch.to(device), y_st.to(device), y_d7.to(device)
            y_hp, y_tp = y_hp.to(device), y_tp.to(device)

            optimizer.zero_grad(set_to_none=True)
            l_on, l_su, l_ch, l_st, l_d7, l_hp, l_tp = model(x)
            loss = (
                1.5 * gpu_bce_with_logits(l_on, y_on, pos_weight=pw_on)
                + 0.6 * gpu_bce_with_logits(l_su, y_su, pos_weight=pw_su)
                + 1.0 * _masked_ce(l_ch, y_ch, y_m)
                + 1.2 * _masked_ce(l_st, y_st, y_m)
                + 1.2 * _masked_ce(l_d7, y_d7, y_m)
                + 0.45 * _masked_bce(l_hp, y_hp, y_m)
                + 0.25 * _masked_bce(l_tp, y_tp, y_m)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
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
                write_status(args.status_file, {
                    "mode": "guitar_v4", "run_name": args.save_name, "device": dev_name,
                    "phase": "training", "phase_badge": f"Guitar v4 ({epoch}/{args.epochs})",
                    "overall_pct": ov_frac * 100.0,
                    "overall_label": f"Entrenando Guitarra v4 Multimodal (Audio + Basic Pitch + HOPO/Tap) · Época {epoch}/{args.epochs}",
                    "phase_pct": ep_frac * 100.0,
                    "phase_label": f"Época {epoch}/{args.epochs} · Batch {steps}/{batches_per_epoch}",
                    "epoch": epoch, "total_epochs": args.epochs, "elapsed_sec": now - run_start,
                    "eta_sec": eta, "steps_per_sec": sps, "train_loss": running_loss / steps,
                    "best_score": max(0.0, best_score), "history": history,
                })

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
            f"[GtrV4 Ep {epoch:02d}] {dt:.1f}s | loss={train_loss:.4f} | score={score:.4f} | "
            f"OnsetF1={metrics['onset_f1']:.4f} | ChordF1={metrics['chord_f1']:.4f} | "
            f"SustF1={metrics['sustain_f1']:.4f} | DirAcc={metrics['dir_acc']:.4f} | "
            f"FretExact={metrics['fret_exact']:.4f} | FretJacc={metrics['fret_jaccard']:.4f}",
            flush=True,
        )

        rec = {"epoch": epoch, "time_sec": round(dt, 1), "train_loss": round(train_loss, 5), "score": round(score, 4), "onset_th": onset_th, "metrics": metrics}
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
            print(f"  -> New best Guitar v4 saved: {best_ckpt} (score={best_score:.4f})", flush=True)

    print(f"[Guitar v4] Training complete! Best score={best_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
