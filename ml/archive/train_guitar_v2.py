"""Train GuitarNetV2 on 3-ch features (studio + Real HTDemucs 6s) with DML-native masked multi-head loss."""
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
    DEMUCS_ADAPT_GUITAR_DIR,
    GUITAR_FPS,
    GUITAR_N_MELS,
    GUITAR_V2_BLEED_DIR,
    GUITAR_V2_CACHE_DIR,
    GUITAR_V2_NORM_STATS_PATH,
    MANIFEST_V2_PATH,
)
from guitar_decoder import GUITAR_STATES, evaluate_guitar_v2_predictions, tune_guitar_onset_threshold
from guitar_midi_parser import parse_rock_band_guitar
from guitar_v2_features import V2_IN_CH
from guitar_v2_model import GUITAR_V2_NUM_OUTPUTS, GuitarNetV2, heads_to_probs_v2
from model import gpu_bce_with_logits
from train import DEFAULT_STATUS_PATH, write_status


def compute_guitar_v2_norm_stats(cache_paths: list[Path], sample_songs: int = 180, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = random.Random(seed)
    paths = rng.sample(cache_paths, min(sample_songs, len(cache_paths)))
    total_frames = 0
    sum_vec = np.zeros((V2_IN_CH, GUITAR_N_MELS), dtype=np.float64)
    sum_sq = np.zeros((V2_IN_CH, GUITAR_N_MELS), dtype=np.float64)
    for p in paths:
        with np.load(p) as d:
            feat = d["feat"].astype(np.float64)
        total_frames += feat.shape[1]
        sum_vec += feat.sum(axis=1)
        sum_sq += (feat * feat).sum(axis=1)
    mean = (sum_vec / max(1, total_frames)).astype(np.float32)
    var = np.maximum(sum_sq / max(1, total_frames) - mean.astype(np.float64) ** 2, 1e-6)
    std = np.sqrt(var).astype(np.float32)
    GUITAR_V2_NORM_STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(GUITAR_V2_NORM_STATS_PATH, mean=mean, std=std)
    return mean, std


def build_guitar_v2_chunk_targets(
    ev_frames: np.ndarray,
    ev_dur: np.ndarray,
    ev_s15: np.ndarray,
    ev_ct: np.ndarray,
    ev_d7: np.ndarray,
    start: int,
    length: int,
    spread_sigma: float = 0.75,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build chunk targets: onset(T), sustain(T), mask(T), chord_oh(T,3), state_oh(T,15), delta_oh(T,7)."""
    y_on = np.zeros(length, dtype=np.float32)
    y_su = np.zeros(length, dtype=np.float32)
    y_mask = np.zeros(length, dtype=np.float32)
    y_ch = np.zeros((length, 3), dtype=np.float32)
    y_st = np.zeros((length, 15), dtype=np.float32)
    y_d7 = np.zeros((length, 7), dtype=np.float32)

    radius = max(1, int(round(2.0 * spread_sigma)))
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    weights = np.exp(-0.5 * (offsets / spread_sigma) ** 2).astype(np.float32)

    end_f = start + length
    sel = ((ev_frames >= start - radius) & (ev_frames < end_f + radius)) | (
        (ev_frames < start) & ((ev_frames + ev_dur) > start)
    )
    for f_abs, df, s15, ct, d7 in zip(ev_frames[sel], ev_dur[sel], ev_s15[sel], ev_ct[sel], ev_d7[sel]):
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
        if df > 0:
            s0 = max(0, fc + 3)
            s1 = min(length, fc + int(df) - 2)
            if s1 > s0:
                y_su[s0:s1] = 1.0

    return y_on, y_su, y_mask, y_ch, y_st, y_d7


class MixedGuitarV2Dataset(Dataset):
    """Low-RAM dataset mixing 3-ch studio guitar + Real HTDemucs 6s guitar slices."""

    def __init__(
        self,
        entries: list[tuple[Path, bool]],
        norm_mean: np.ndarray,
        norm_std: np.ndarray,
        bleed_paths: list[Path],
        chunk_frames: int = 400,
        chunks_per_song: int = 14,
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
            self._rng = np.random.default_rng(2026)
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
        # Preserve CQ bin centers strictly (NO frequency shift!)
        if not is_demucs and self.bleed_paths and rng.random() < 0.55:
            bp = self.bleed_paths[int(rng.integers(0, len(self.bleed_paths)))]
            b = self._load_bleed(bp)
            s = int(rng.integers(0, max(1, b.shape[1] - feat.shape[1] + 1))) if b.shape[1] >= feat.shape[1] else 0
            sl = b[:, s : s + feat.shape[1], :].astype(np.float32) if b.shape[1] >= feat.shape[1] else np.resize(b.astype(np.float32), feat.shape)
            db = float(rng.uniform(-24.0, -10.0))
            gain_log = np.float32(np.log(10.0 ** (db / 10.0)))
            feat[:2] = np.logaddexp(feat[:2], sl[:2] + gain_log)
            feat[2] = np.maximum(0.0, np.diff(feat[1], axis=0, prepend=feat[1, :1]))

        if rng.random() < (0.45 if is_demucs else 0.70):
            axis = np.linspace(-1.0, 1.0, GUITAR_N_MELS, dtype=np.float32)
            tilt = (float(rng.uniform(-1.0, 1.0)) if not is_demucs else float(rng.uniform(-0.6, 0.6))) * axis
            feat[:2] = feat[:2] + tilt[None, None, :]

        if rng.random() < (0.60 if is_demucs else 0.80):
            feat[:2] = feat[:2] + float(rng.uniform(-1.2, 1.2))

        if not is_demucs and rng.random() < 0.30:
            w = int(rng.integers(2, 5))
            f0 = int(rng.integers(0, GUITAR_N_MELS - w))
            feat[:2, :, f0 : f0 + w] = float(feat[:2].mean())
        return feat

    def __getitem__(self, idx: int):
        path, is_demucs = self.entries[idx // self.chunks_per_song]
        feat_full, ev_f, ev_d, ev_s15, ev_ct, ev_d7 = self._load(path)
        total_t = feat_full.shape[1]
        rng = self._get_rng()

        if total_t <= self.chunk_frames:
            start = 0
            feat = np.pad(feat_full.astype(np.float32), ((0, 0), (0, self.chunk_frames - total_t), (0, 0)), mode="edge")
        elif len(ev_f) > 0 and rng.random() < 0.85:
            anchor = int(ev_f[int(rng.integers(0, len(ev_f)))])
            jitter = int(rng.integers(-self.chunk_frames + 32, -16))
            start = max(0, min(total_t - self.chunk_frames, anchor + jitter))
            feat = feat_full[:, start : start + self.chunk_frames, :].astype(np.float32)
        else:
            start = int(rng.integers(0, total_t - self.chunk_frames + 1))
            feat = feat_full[:, start : start + self.chunk_frames, :].astype(np.float32)

        feat = self._augment(feat, is_demucs=is_demucs, rng=rng)
        feat = (feat - self.mean[:, None, :]) / (self.std[:, None, :] + 1e-5)

        y_on, y_su, y_mask, y_ch, y_st, y_d7 = build_guitar_v2_chunk_targets(
            ev_f, ev_d, ev_s15, ev_ct, ev_d7, start, self.chunk_frames, spread_sigma=0.75
        )
        return (
            torch.from_numpy(feat.astype(np.float32, copy=False)),
            torch.from_numpy(y_on),
            torch.from_numpy(y_su),
            torch.from_numpy(y_mask),
            torch.from_numpy(y_ch),
            torch.from_numpy(y_st),
            torch.from_numpy(y_d7),
        )


def _masked_ce(logits_k: torch.Tensor, target_oh_k: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """DML-native masked cross-entropy using log_softmax (avoids slice-scatter & nll_loss)."""
    log_p = torch.log_softmax(logits_k, dim=-1)
    ce = -(target_oh_k * log_p).sum(dim=-1)
    return (ce * mask).sum() / (mask.sum() + 1.0)


@torch.no_grad()
def predict_guitar_v2_probs(model: GuitarNetV2, x_norm: np.ndarray, device: torch.device, chunk_frames: int = 1600, overlap: int = 128) -> np.ndarray:
    total_t = x_norm.shape[1]
    if total_t == 0:
        return np.zeros((0, GUITAR_V2_NUM_OUTPUTS), dtype=np.float32)
    out = np.zeros((total_t, GUITAR_V2_NUM_OUTPUTS), dtype=np.float32)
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
        probs = heads_to_probs_v2(model(xt)).squeeze(0).cpu().numpy()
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
    parser = argparse.ArgumentParser(description="Train GuitarNetV2 with Real-Demucs + Masked Multi-Head Loss")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_V2_PATH)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--chunk-frames", type=int, default=400)
    parser.add_argument("--chunks-per-song", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--max-val-songs", type=int, default=130)
    parser.add_argument("--save-name", type=str, default="guitar_v2")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--status-file", type=Path, default=DEFAULT_STATUS_PATH)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    songs = manifest["songs"]
    train_songs = [s for s in songs if s["split"] == "train" and (GUITAR_V2_CACHE_DIR / f"{s['id']}.npz").is_file()]
    val_songs = [s for s in songs if s["split"] == "val" and (GUITAR_V2_CACHE_DIR / f"{s['id']}.npz").is_file()]
    if args.max_val_songs > 0:
        val_songs = val_songs[: args.max_val_songs]
    if not train_songs:
        raise RuntimeError(f"No cached v2 guitar songs in {GUITAR_V2_CACHE_DIR}")

    train_paths = [GUITAR_V2_CACHE_DIR / f"{s['id']}.npz" for s in train_songs]
    if GUITAR_V2_NORM_STATS_PATH.is_file():
        with np.load(GUITAR_V2_NORM_STATS_PATH) as d:
            norm_mean, norm_std = d["mean"], d["std"]
    else:
        print("Computing Guitar v2 3-ch normalization stats...", flush=True)
        norm_mean, norm_std = compute_guitar_v2_norm_stats(train_paths)

    studio_entries = [(p, False) for p in train_paths]
    demucs_paths = sorted(DEMUCS_ADAPT_GUITAR_DIR.glob("*.npz")) if DEMUCS_ADAPT_GUITAR_DIR.is_dir() else []
    demucs_entries: list[tuple[Path, bool]] = []
    if demucs_paths:
        rep = max(1, int(round(0.53 * len(studio_entries) / len(demucs_paths))))
        for _ in range(rep):
            for dp in demucs_paths:
                demucs_entries.append((dp, True))
    all_entries = studio_entries + demucs_entries
    random.Random(42).shuffle(all_entries)

    bleed_paths = sorted(GUITAR_V2_BLEED_DIR.glob("*.npz")) if GUITAR_V2_BLEED_DIR.is_dir() else []
    print(
        f"[Guitar v2] Studio={len(studio_entries)} | Demucs={len(demucs_entries)} "
        f"({100*len(demucs_entries)/max(1,len(all_entries)):.1f}%) | Val={len(val_songs)}",
        flush=True,
    )

    train_ds = MixedGuitarV2Dataset(
        entries=all_entries,
        norm_mean=norm_mean,
        norm_std=norm_std,
        bleed_paths=bleed_paths,
        chunk_frames=args.chunk_frames,
        chunks_per_song=args.chunks_per_song,
        max_ram_cache=16,
    )
    train_sampler = WindowedSongBatchSampler(
        num_songs=len(all_entries),
        chunks_per_song=args.chunks_per_song,
        batch_size=args.batch_size,
        window_songs=16,
    )
    train_loader = DataLoader(train_ds, batch_sampler=train_sampler, num_workers=0, pin_memory=False)

    device = torch_directml.device()
    dev_name = torch_directml.device_name(0).strip().replace("\x00", "")
    model = GuitarNetV2(in_ch=V2_IN_CH, n_outputs=GUITAR_V2_NUM_OUTPUTS).to(device)
    pw_onset = torch.tensor(4.0, dtype=torch.float32, device=device)
    pw_sust = torch.tensor(2.0, dtype=torch.float32, device=device)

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

    # Pre-parse val MIDI references once
    val_items = []
    for s in val_songs:
        vp = GUITAR_V2_CACHE_DIR / f"{s['id']}.npz"
        evs = parse_rock_band_guitar(Path(s["midi_path"]), delay_sec=s["delay_sec"])["events"]
        if evs:
            val_items.append((vp, evs))

    batches_per_epoch = len(train_loader)
    run_start = time.perf_counter()
    avg_ep_sec = None

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.perf_counter()
        last_st = t0
        model.train()
        running_loss = 0.0
        steps = 0

        for x, y_on, y_su, y_mask, y_ch, y_st, y_d7 in tqdm(train_loader, desc=f"Guitar v2 Ep {epoch}/{args.epochs}"):
            x = x.to(device)
            y_on = y_on.to(device)
            y_su = y_su.to(device)
            y_mask = y_mask.to(device)
            y_ch = y_ch.to(device)
            y_st = y_st.to(device)
            y_d7 = y_d7.to(device)

            optimizer.zero_grad(set_to_none=True)
            l_on_h, l_su_h, l_ch_h, l_st_h, l_d7_h = model(x)
            l_on = gpu_bce_with_logits(l_on_h, y_on, pos_weight=pw_onset)
            l_su = gpu_bce_with_logits(l_su_h, y_su, pos_weight=pw_sust)
            ce_ch = _masked_ce(l_ch_h, y_ch, y_mask)
            ce_st = _masked_ce(l_st_h, y_st, y_mask)
            ce_d7 = _masked_ce(l_d7_h, y_d7, y_mask)
            loss = 1.5 * l_on + 0.6 * l_su + 1.0 * ce_ch + 1.2 * ce_st + 1.2 * ce_d7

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
                    "mode": "guitar", "run_name": args.save_name, "device": dev_name,
                    "phase": "training", "phase_badge": f"Guitar v2 ({epoch}/{args.epochs})",
                    "overall_pct": ov_frac * 100.0,
                    "overall_label": f"Entrenando Guitarra v2 (3 canales) · Época {epoch}/{args.epochs}",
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
        for vp, evs in val_items:
            with np.load(vp) as d:
                feat = d["feat"].astype(np.float32)
            x_norm = (feat - norm_mean[:, None, :]) / (norm_std[:, None, :] + 1e-5)
            song_probs.append(predict_guitar_v2_probs(model, x_norm, device))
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
            f"[GtrV2 Ep {epoch:02d}] {dt:.1f}s | loss={train_loss:.4f} | score={score:.4f} | "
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
            "norm_mean": norm_mean,
            "norm_std": norm_std,
            "history": history,
        }
        torch.save(state, last_ckpt)
        if score > best_score:
            best_score = score
            torch.save(state, best_ckpt)
            print(f"  -> Saved new best Guitar v2 checkpoint: {best_ckpt} (score={best_score:.4f})", flush=True)

    print(f"[Guitar v2] Training complete! Best score={best_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
