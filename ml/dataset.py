"""PyTorch Dataset, normalization statistics, class weights, and UVR-resilient augmentations."""
from collections import OrderedDict
from pathlib import Path
import random
import numpy as np
import torch
from torch.utils.data import Dataset

from config import DATA_DIR, DRUM_CLASSES, FPS, N_MELS, NUM_CLASSES
from midi_parser import events_to_frame_targets

NORM_STATS_PATH = DATA_DIR / "norm_stats.npz"


def compute_norm_stats(cache_paths: list[Path], sample_songs: int = 200, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-mel-bin mean and std across a sample of cached training songs."""
    rng = random.Random(seed)
    paths = list(cache_paths)
    if len(paths) > sample_songs:
        paths = rng.sample(paths, sample_songs)

    total_frames = 0
    sum_vec = np.zeros(N_MELS, dtype=np.float64)
    sum_sq = np.zeros(N_MELS, dtype=np.float64)

    for p in paths:
        with np.load(p) as d:
            mel = d["mel"].astype(np.float64)
        total_frames += mel.shape[0]
        sum_vec += mel.sum(axis=0)
        sum_sq += (mel * mel).sum(axis=0)

    mean = (sum_vec / max(1, total_frames)).astype(np.float32)
    var = np.maximum(sum_sq / max(1, total_frames) - mean.astype(np.float64) ** 2, 1e-6)
    std = np.sqrt(var).astype(np.float32)
    NORM_STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(NORM_STATS_PATH, mean=mean, std=std)
    return mean, std


def compute_pos_weights(songs: list[dict], fps: float = FPS, spread_sigma: float = 0.75) -> np.ndarray:
    """Compute square-root damped positive weights per class for BCE loss."""
    total_frames = sum(max(1.0, float(s.get("duration_midi", 180.0))) * fps for s in songs)
    effective_frames_per_hit = 1.0 + (1.5 if spread_sigma > 0 else 0.0)
    weights = np.ones(NUM_CLASSES, dtype=np.float32)
    for i, name in enumerate(DRUM_CLASSES):
        pos = sum(int(s["counts"].get(name, 0)) for s in songs) * effective_frames_per_hit
        neg = max(1.0, total_frames - pos)
        ratio = neg / max(1.0, pos)
        weights[i] = float(np.clip(np.sqrt(ratio), 2.0, 10.0))
    return weights


def _random_slice(arr: np.ndarray, length: int, rng: np.random.Generator) -> np.ndarray:
    n = arr.shape[0]
    if n >= length:
        s = int(rng.integers(0, n - length + 1))
        return arr[s : s + length].astype(np.float32)
    out = np.empty((length, arr.shape[1]), dtype=np.float32)
    reps = (length + n - 1) // max(1, n)
    tiled = np.tile(arr, (reps, 1)) if n > 0 else np.zeros((length, arr.shape[1]), dtype=arr.dtype)
    out[:] = tiled[:length].astype(np.float32)
    return out


class RockBandDrumDataset(Dataset):
    """Chunked Log-Mel dataset with UVR-bleed and EQ/spectral augmentations."""

    def __init__(
        self,
        cache_paths: list[Path],
        norm_mean: np.ndarray,
        norm_std: np.ndarray,
        chunk_frames: int = 400,
        chunks_per_song: int = 16,
        spread_sigma: float = 0.75,
        augment: bool = True,
        bleed_paths: list[Path] | None = None,
        fps: float = FPS,
        max_ram_cache: int = 32,
    ):
        self.cache_paths = [Path(p) for p in cache_paths]
        self.mean = norm_mean.astype(np.float32)
        self.std = norm_std.astype(np.float32)
        self.chunk_frames = int(chunk_frames)
        self.chunks_per_song = int(chunks_per_song)
        self.spread_sigma = float(spread_sigma)
        self.augment = bool(augment)
        self.bleed_paths = [Path(p) for p in (bleed_paths or [])]
        self.fps = float(fps)
        self.max_ram_cache = int(max_ram_cache)
        self._ram: OrderedDict[Path, tuple[np.ndarray, np.ndarray, np.ndarray]] = OrderedDict()
        self._bleed_ram: OrderedDict[Path, np.ndarray] = OrderedDict()
        self._rng = None

    def _get_rng(self) -> np.random.Generator:
        if self._rng is None:
            info = torch.utils.data.get_worker_info()
            seed = (42 + info.id * 1009) if info is not None else 42
            self._rng = np.random.default_rng(seed)
        return self._rng

    def _load_song(self, path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if path in self._ram:
            self._ram.move_to_end(path)
            return self._ram[path]
        with np.load(path) as d:
            item = (
                d["mel"].astype(np.float16),
                d["event_frames"].astype(np.int32),
                d["event_classes"].astype(np.uint8),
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
            mel = d["mel"].astype(np.float16)
        # Keep up to 3000 central frames (30s) so all 50 bleed tracks stay resident in ~38 MB RAM
        if mel.shape[0] > 3000:
            mid = (mel.shape[0] - 3000) // 2
            mel = mel[mid : mid + 3000].copy()
        self._bleed_ram[path] = mel
        if len(self._bleed_ram) > 64:
            self._bleed_ram.popitem(last=False)
        return mel

    def __len__(self) -> int:
        return len(self.cache_paths) * self.chunks_per_song

    def _apply_augmentations(self, mel: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        # 1. Simulated UVR accompaniment bleed (-24 dB to -10 dB in log-power mel space)
        if self.bleed_paths and rng.random() < 0.55:
            bp = self.bleed_paths[int(rng.integers(0, len(self.bleed_paths)))]
            bleed = _random_slice(self._load_bleed(bp), mel.shape[0], rng)
            db = float(rng.uniform(-24.0, -10.0))
            gain_log = np.float32(np.log(10.0 ** (db / 10.0)))
            mel = np.logaddexp(mel, bleed + gain_log)

        # 2. Smooth spectral tilt + quadratic EQ curve across 128 mel bins
        if rng.random() < 0.70:
            axis = np.linspace(-1.0, 1.0, N_MELS, dtype=np.float32)
            tilt = float(rng.uniform(-1.5, 1.5)) * axis + float(rng.uniform(-1.0, 1.0)) * (axis ** 2)
            mel = mel + tilt[None, :]

        # 3. Slight pitch shift (+/- 1 mel bin above bin 20 for tom/snare tuning variation)
        if rng.random() < 0.30:
            shift = -1 if rng.random() < 0.5 else 1
            shifted = mel.copy()
            if shift == 1:
                shifted[:, 21:] = mel[:, 20:-1]
            else:
                shifted[:, 20:-1] = mel[:, 21:]
            mel = shifted

        # 4. Mild temporal smearing (simulating transient softening after UVR separation)
        if rng.random() < 0.25:
            smeared = mel.copy()
            smeared[1:] = 0.85 * mel[1:] + 0.15 * mel[:-1]
            mel = smeared

        # 5. Light SpecAugment frequency masking (1 narrow band of 2..6 bins)
        if rng.random() < 0.40:
            width = int(rng.integers(2, 7))
            f0 = int(rng.integers(0, N_MELS - width))
            mel[:, f0 : f0 + width] = float(mel.mean())

        # 6. Global log-gain shift
        if rng.random() < 0.80:
            mel = mel + float(rng.uniform(-1.5, 1.5))

        return mel

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        song_idx = idx // self.chunks_per_song
        sub_idx = idx % self.chunks_per_song
        mel_full, ev_frames, ev_classes = self._load_song(self.cache_paths[song_idx])
        total_t = mel_full.shape[0]
        rng = self._get_rng()

        if total_t <= self.chunk_frames:
            start = 0
            mel = np.pad(mel_full.astype(np.float32), ((0, self.chunk_frames - total_t), (0, 0)), mode="edge")
        elif self.augment:
            # Prefer regions containing hits 85% of the time to avoid empty silence-only batches
            if len(ev_frames) > 0 and rng.random() < 0.85:
                anchor = int(ev_frames[int(rng.integers(0, len(ev_frames)))])
                jitter = int(rng.integers(-self.chunk_frames + 32, -16))
                start = max(0, min(total_t - self.chunk_frames, anchor + jitter))
            else:
                start = int(rng.integers(0, total_t - self.chunk_frames + 1))
            mel = mel_full[start : start + self.chunk_frames].astype(np.float32)
        else:
            stride = max(1, (total_t - self.chunk_frames) // max(1, self.chunks_per_song - 1))
            start = min(total_t - self.chunk_frames, sub_idx * stride)
            mel = mel_full[start : start + self.chunk_frames].astype(np.float32)

        if self.augment:
            mel = self._apply_augmentations(mel, rng)

        mel = (mel - self.mean[None, :]) / (self.std[None, :] + 1e-5)

        # Slice nearby events and generate local target matrix
        pad_ev = 4
        mask = (ev_frames >= start - pad_ev) & (ev_frames < start + self.chunk_frames + pad_ev)
        local_ev = [
            ((int(f) - start) / self.fps, int(c))
            for f, c in zip(ev_frames[mask], ev_classes[mask])
        ]
        target = events_to_frame_targets(
            local_ev,
            num_frames=self.chunk_frames,
            fps=self.fps,
            spread_sigma_frames=self.spread_sigma,
        )

        x = torch.from_numpy(mel.astype(np.float32, copy=False)).unsqueeze(0)  # (1, T, 128)
        y = torch.from_numpy(target)  # (T, 8)
        return x, y


class WindowedSongBatchSampler:
    """Yields shuffled batches from sliding song windows to keep disk I/O at 1 read/song/epoch."""

    def __init__(
        self,
        num_songs: int,
        chunks_per_song: int,
        batch_size: int,
        window_songs: int = 24,
        seed: int = 42,
    ):
        self.num_songs = int(num_songs)
        self.chunks_per_song = int(chunks_per_song)
        self.batch_size = int(batch_size)
        self.window_songs = max(1, int(window_songs))
        self.seed = int(seed)
        self.epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        song_order = list(range(self.num_songs))
        rng.shuffle(song_order)
        for w0 in range(0, self.num_songs, self.window_songs):
            win_songs = song_order[w0 : w0 + self.window_songs]
            indices = [
                s_idx * self.chunks_per_song + c_idx
                for s_idx in win_songs
                for c_idx in range(self.chunks_per_song)
            ]
            rng.shuffle(indices)
            for b0 in range(0, len(indices), self.batch_size):
                yield indices[b0 : b0 + self.batch_size]

    def __len__(self) -> int:
        total_batches = 0
        for w0 in range(0, self.num_songs, self.window_songs):
            n = min(self.window_songs, self.num_songs - w0) * self.chunks_per_song
            total_batches += (n + self.batch_size - 1) // self.batch_size
        return total_batches


def load_full_song_for_eval(npz_path: Path, norm_mean: np.ndarray, norm_std: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """Load full normalized Log-Mel (T, 128) and ground-truth onset times (sec) per class."""
    with np.load(npz_path) as d:
        mel = d["mel"].astype(np.float32)
        ev_frames = d["event_frames"].astype(np.int32)
        ev_classes = d["event_classes"].astype(np.uint8)
        fps = float(d["fps"])

    x_norm = (mel - norm_mean[None, :]) / (norm_std[None, :] + 1e-5)
    refs = []
    for c in range(NUM_CLASSES):
        times = ev_frames[ev_classes == c].astype(np.float64) / fps
        times.sort()
        refs.append(times)
    return x_norm, refs
