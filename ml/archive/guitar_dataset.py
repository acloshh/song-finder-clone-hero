"""Low-RAM PyTorch Dataset, normalization stats, and UVR-resilient augmentations for GuitarTCN."""
from collections import OrderedDict
from pathlib import Path
import random
import numpy as np
import torch
from torch.utils.data import Dataset

from guitar_config import GUITAR_FPS, GUITAR_N_MELS, GUITAR_NORM_STATS_PATH, GUITAR_NUM_TARGETS
from guitar_midi_parser import guitar_events_to_targets


def compute_guitar_norm_stats(
    cache_paths: list[Path],
    sample_songs: int = 180,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-channel, per-mel-bin mean and std of shape (2, 128)."""
    rng = random.Random(seed)
    paths = list(cache_paths)
    if len(paths) > sample_songs:
        paths = rng.sample(paths, sample_songs)

    total_frames = 0
    sum_vec = np.zeros((2, GUITAR_N_MELS), dtype=np.float64)
    sum_sq = np.zeros((2, GUITAR_N_MELS), dtype=np.float64)

    for p in paths:
        with np.load(p) as d:
            mel = d["mel"].astype(np.float64)  # (2, T, 128)
        total_frames += mel.shape[1]
        sum_vec += mel.sum(axis=1)
        sum_sq += (mel * mel).sum(axis=1)

    mean = (sum_vec / max(1, total_frames)).astype(np.float32)
    var = np.maximum(sum_sq / max(1, total_frames) - mean.astype(np.float64) ** 2, 1e-6)
    std = np.sqrt(var).astype(np.float32)
    GUITAR_NORM_STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(GUITAR_NORM_STATS_PATH, mean=mean, std=std)
    return mean, std


def compute_guitar_pos_weights(
    cache_paths: list[Path],
    sample_songs: int = 300,
    seed: int = 42,
) -> np.ndarray:
    """Estimate square-root damped positive weights across the 11 guitar output channels."""
    rng = random.Random(seed)
    paths = list(cache_paths)
    if len(paths) > sample_songs:
        paths = rng.sample(paths, sample_songs)

    total_frames = 0.0
    pos = np.zeros(GUITAR_NUM_TARGETS, dtype=np.float64)
    eff = 2.5

    for p in paths:
        with np.load(p) as d:
            dur = float(d["duration_sec"])
            fps = float(d["fps"])
            masks = d["ev_fret_mask"]
            durs = d["ev_dur_frames"]
            dirs = d["ev_dir"]
        total_frames += max(1.0, dur * fps)
        pos[0] += len(masks) * eff
        for m, df, dr in zip(masks, durs, dirs):
            cnt = bin(int(m)).count("1")
            if cnt >= 2:
                pos[1] += eff
            if df > 0:
                pos[2] += float(df)
            for fr in range(5):
                if (int(m) >> fr) & 1:
                    pos[3 + fr] += eff
            pos[8 + (int(dr) + 1)] += eff

    weights = np.ones(GUITAR_NUM_TARGETS, dtype=np.float32)
    for c in range(GUITAR_NUM_TARGETS):
        p_c = max(1.0, pos[c])
        n_c = max(1.0, total_frames - p_c)
        weights[c] = float(np.clip(np.sqrt(n_c / p_c), 2.0, 8.0))
    return weights


def _random_slice_2ch(arr: np.ndarray, length: int, rng: np.random.Generator) -> np.ndarray:
    n = arr.shape[1]
    if n >= length:
        s = int(rng.integers(0, n - length + 1))
        return arr[:, s : s + length, :].astype(np.float32)
    reps = (length + n - 1) // max(1, n)
    tiled = np.tile(arr, (1, reps, 1)) if n > 0 else np.zeros((2, length, arr.shape[2]), dtype=arr.dtype)
    return tiled[:, :length, :].astype(np.float32)


def _decode_events_slice(
    ev_frames: np.ndarray,
    ev_dur_frames: np.ndarray,
    ev_fret_mask: np.ndarray,
    ev_dir: np.ndarray,
    start: int,
    length: int,
    fps: float,
) -> list[dict]:
    pad = 6
    end_f = start + length
    # Include onsets near window AND sustains that started before `start` and extend into window
    mask = ((ev_frames >= start - pad) & (ev_frames < end_f + pad)) | (
        (ev_frames < start) & ((ev_frames + ev_dur_frames) > start)
    )
    events = []
    for f, df, fm, dr in zip(ev_frames[mask], ev_dur_frames[mask], ev_fret_mask[mask], ev_dir[mask]):
        frets = tuple(fr for fr in range(5) if (int(fm) >> fr) & 1)
        if not frets:
            continue
        events.append(
            {
                "t": (int(f) - start) / fps,
                "dur": int(df) / fps,
                "frets": frets,
                "is_chord": len(frets) >= 2,
                "is_sustain": int(df) > 0,
                "dir": int(dr),
            }
        )
    return events


class RockBandGuitarDataset(Dataset):
    """Low-RAM dual-channel guitar Log-Mel dataset with UVR-resilient augmentations."""

    def __init__(
        self,
        cache_paths: list[Path],
        norm_mean: np.ndarray,
        norm_std: np.ndarray,
        chunk_frames: int = 400,
        chunks_per_song: int = 14,
        spread_sigma: float = 0.75,
        augment: bool = True,
        bleed_paths: list[Path] | None = None,
        fps: float = GUITAR_FPS,
        max_ram_cache: int = 16,
    ):
        self.cache_paths = [Path(p) for p in cache_paths]
        self.mean = norm_mean.astype(np.float32)  # (2, 128)
        self.std = norm_std.astype(np.float32)
        self.chunk_frames = int(chunk_frames)
        self.chunks_per_song = int(chunks_per_song)
        self.spread_sigma = float(spread_sigma)
        self.augment = bool(augment)
        self.bleed_paths = [Path(p) for p in (bleed_paths or [])]
        self.fps = float(fps)
        self.max_ram_cache = int(max_ram_cache)
        self._ram: OrderedDict[Path, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = OrderedDict()
        self._bleed_ram: OrderedDict[Path, np.ndarray] = OrderedDict()
        self._rng = None

    def _get_rng(self) -> np.random.Generator:
        if self._rng is None:
            info = torch.utils.data.get_worker_info()
            seed = (101 + info.id * 1009) if info is not None else 101
            self._rng = np.random.default_rng(seed)
        return self._rng

    def _load_song(self, path: Path):
        if path in self._ram:
            self._ram.move_to_end(path)
            return self._ram[path]
        with np.load(path) as d:
            item = (
                d["mel"].astype(np.float16),
                d["ev_frames"].astype(np.int32),
                d["ev_dur_frames"].astype(np.int32),
                d["ev_fret_mask"].astype(np.uint8),
                d["ev_dir"].astype(np.int8),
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
            mel = d["mel"].astype(np.float16)  # (2, T, 128)
        if mel.shape[1] > 2400:
            mid = (mel.shape[1] - 2400) // 2
            mel = mel[:, mid : mid + 2400, :].copy()
        self._bleed_ram[path] = mel
        if len(self._bleed_ram) > 64:
            self._bleed_ram.popitem(last=False)
        return mel

    def __len__(self) -> int:
        return len(self.cache_paths) * self.chunks_per_song

    def _apply_augmentations(self, mel: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        # 1. Bleed from drums/bass/keys/vocals (-24 dB to -10 dB) simulating htdemucs_6s artifacts
        if self.bleed_paths and rng.random() < 0.55:
            bp = self.bleed_paths[int(rng.integers(0, len(self.bleed_paths)))]
            bleed = _random_slice_2ch(self._load_bleed(bp), mel.shape[1], rng)
            db = float(rng.uniform(-24.0, -10.0))
            gain_log = np.float32(np.log(10.0 ** (db / 10.0)))
            mel = np.logaddexp(mel, bleed + gain_log)

        # 2. Spectral tilt + EQ across 128 mel bins
        if rng.random() < 0.70:
            axis = np.linspace(-1.0, 1.0, GUITAR_N_MELS, dtype=np.float32)
            tilt = float(rng.uniform(-1.5, 1.5)) * axis + float(rng.uniform(-0.9, 0.9)) * (axis ** 2)
            mel = mel + tilt[None, None, :]

        # 3. Very mild +/- 1 mel bin shift (kept conservative for pitch fidelity)
        if rng.random() < 0.20:
            shift = -1 if rng.random() < 0.5 else 1
            shifted = mel.copy()
            if shift == 1:
                shifted[:, :, 1:] = mel[:, :, :-1]
            else:
                shifted[:, :, :-1] = mel[:, :, 1:]
            mel = shifted

        # 4. Mild temporal smearing
        if rng.random() < 0.25:
            smeared = mel.copy()
            smeared[:, 1:, :] = 0.85 * mel[:, 1:, :] + 0.15 * mel[:, :-1, :]
            mel = smeared

        # 5. Narrow SpecAugment frequency masking
        if rng.random() < 0.35:
            width = int(rng.integers(2, 6))
            f0 = int(rng.integers(0, GUITAR_N_MELS - width))
            mel[:, :, f0 : f0 + width] = float(mel.mean())

        # 6. Global log-gain shift
        if rng.random() < 0.80:
            mel = mel + float(rng.uniform(-1.5, 1.5))

        return mel

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        song_idx = idx // self.chunks_per_song
        sub_idx = idx % self.chunks_per_song
        mel_full, ev_frames, ev_dur, ev_mask, ev_dir = self._load_song(self.cache_paths[song_idx])
        total_t = mel_full.shape[1]
        rng = self._get_rng()

        if total_t <= self.chunk_frames:
            start = 0
            mel = np.pad(mel_full.astype(np.float32), ((0, 0), (0, self.chunk_frames - total_t), (0, 0)), mode="edge")
        elif self.augment:
            if len(ev_frames) > 0 and rng.random() < 0.85:
                anchor = int(ev_frames[int(rng.integers(0, len(ev_frames)))])
                jitter = int(rng.integers(-self.chunk_frames + 32, -16))
                start = max(0, min(total_t - self.chunk_frames, anchor + jitter))
            else:
                start = int(rng.integers(0, total_t - self.chunk_frames + 1))
            mel = mel_full[:, start : start + self.chunk_frames, :].astype(np.float32)
        else:
            stride = max(1, (total_t - self.chunk_frames) // max(1, self.chunks_per_song - 1))
            start = min(total_t - self.chunk_frames, sub_idx * stride)
            mel = mel_full[:, start : start + self.chunk_frames, :].astype(np.float32)

        if self.augment:
            mel = self._apply_augmentations(mel, rng)

        mel = (mel - self.mean[:, None, :]) / (self.std[:, None, :] + 1e-5)
        events = _decode_events_slice(ev_frames, ev_dur, ev_mask, ev_dir, start, self.chunk_frames, self.fps)
        target = guitar_events_to_targets(events, self.chunk_frames, fps=self.fps, spread_sigma=self.spread_sigma)
        return torch.from_numpy(mel.astype(np.float32, copy=False)), torch.from_numpy(target)


def load_full_guitar_for_eval(
    npz_path: Path,
    norm_mean: np.ndarray,
    norm_std: np.ndarray,
) -> tuple[np.ndarray, list[dict]]:
    """Load full normalized (2, T, 128) Log-Mel and ground-truth guitar events for evaluation."""
    with np.load(npz_path) as d:
        mel = d["mel"].astype(np.float32)
        ev_frames = d["ev_frames"].astype(np.int32)
        ev_dur = d["ev_dur_frames"].astype(np.int32)
        ev_mask = d["ev_fret_mask"].astype(np.uint8)
        ev_dir = d["ev_dir"].astype(np.int8)
        fps = float(d["fps"])

    x_norm = (mel - norm_mean[:, None, :]) / (norm_std[:, None, :] + 1e-5)
    events = _decode_events_slice(ev_frames, ev_dur, ev_mask, ev_dir, 0, mel.shape[1], fps)
    return x_norm, events
