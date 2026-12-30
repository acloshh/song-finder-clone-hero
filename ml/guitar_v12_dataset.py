"""Guitar V12 dataset: RB-official / RBN weighted sampling + on-the-fly synthetic bleed over clean guitar stems.

* Records come from the frozen V12 catalog/splits (``data/v12/v12_catalog.json`` / ``v12_splits.json``): no leakage.
* Balancing: ~70% of the sampled mass is Rock Band official, ~30% RBN, and inside RBN fast (>= 150 BPM) or dense
  (>= 4 notes/s) songs are up-weighted.
* Targets are the symbolic Clone Hero tokens of one 4-8 bar block aligned to the chart's own beat grid.
* The clean guitar stem receives 5-18% of randomly-EQ'd bleed (drums / vocals / rhythm / full-mix stems of the same
  song) so the model learns from RoFormer-like imperfect stems. Reuses ``drums_v12_core.inject_synthetic_bleed_waveform``.
* YourMT3+ rolls are optional: if ``ymt3_cache_dir/<song_id>.json`` exists it is used, otherwise the example is
  emitted with ``ymt3_present=False`` (the model has a learned absent-embedding and modality dropout).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from guitar_transformer_v12 import (
    MAX_BLOCK_BARS,
    MIN_BLOCK_BARS,
    build_block_grid,
    collate_features,
    compute_stem_features,
    events_to_slot_notes,
    make_feature_dict,
    pad_token_batch,
    segment_beats_into_blocks,
    slot_acoustic_features,
    slot_notes_to_tokens,
    slot_ymt3_features,
)

RB_SHARE = 0.70
FAST_BPM = 150.0
DENSE_NPS = 4.0
RBN_HARD_BOOST = 3.0
SAMPLE_RATE = 44100
HOP = 441


# =================================================================================================
# Catalog / splits / balancing
# =================================================================================================
def load_split_records(catalog_path: Path, splits_path: Path, split: str = "train") -> list[dict[str, Any]]:
    cat = json.loads(Path(catalog_path).read_text(encoding="utf-8"))
    ids = set(json.loads(Path(splits_path).read_text(encoding="utf-8"))["splits"][split])
    return [
        s for s in cat["songs"]
        if s["id"] in ids and s.get("has_valid_guitar") and (s.get("rel_guitar_stems") or s.get("rel_full_mix_stems"))
    ]


def compute_guitar_sampling_weights(
    records: Sequence[dict[str, Any]],
    rb_share: float = RB_SHARE,
    fast_bpm: float = FAST_BPM,
    dense_nps: float = DENSE_NPS,
    hard_boost: float = RBN_HARD_BOOST,
) -> np.ndarray:
    """Per-record weights summing to 1: ``rb_share`` for RB official, the rest for RBN (fast/dense up-weighted)."""
    w = np.zeros(len(records), dtype=np.float64)
    is_rb = np.array([r.get("source") == "rb_official" for r in records], dtype=bool)
    for i, r in enumerate(records):
        if is_rb[i]:
            w[i] = 1.0
        else:
            hard = float(r.get("bpm_median") or 0.0) >= fast_bpm or float(r.get("guitar_nps") or 0.0) >= dense_nps
            w[i] = hard_boost if hard else 1.0
    n_rb, n_rbn = int(is_rb.sum()), int((~is_rb).sum())
    if n_rb == 0 or n_rbn == 0:
        return w / max(w.sum(), 1e-9)
    w[is_rb] *= rb_share / w[is_rb].sum()
    w[~is_rb] *= (1.0 - rb_share) / w[~is_rb].sum()
    return w


def build_guitar_v12_sampler(records: Sequence[dict[str, Any]], num_samples: int | None = None, seed: int = 0, **kw) -> WeightedRandomSampler:
    w = compute_guitar_sampling_weights(records, **kw)
    gen = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples or len(records), replacement=True, generator=gen)


# =================================================================================================
# Chart-side ground truth
# =================================================================================================
def chart_beats_from_midi(midi_path: Path, delay_sec: float = 0.0) -> tuple[list[float], int, int]:
    """Quarter-note beat times (sec) from MIDI (or .chart) tempo map; returns ``(beats, downbeat_p=0, time_sig)``."""
    p = Path(midi_path)
    if p.suffix.lower() == ".chart":
        from guitar_midi_parser import parse_chart_guitar

        pg = parse_chart_guitar(p, delay_sec=delay_sec)
        bpm = float(pg.get("bpm_median") or 120.0)
        evs = pg.get("events") or []
        dur = max((float(e["t"]) for e in evs), default=120.0) + 4.0
        dt = 60.0 / max(40.0, bpm)
        n_b = max(8, int(dur / dt) + 2)
        return [float(delay_sec) + k * dt for k in range(n_b)], 0, 4

    import mido

    from midi_parser import _build_tempo_segments, _make_tick_to_sec

    mid = mido.MidiFile(str(p), clip=True)
    tpb = mid.ticks_per_beat or 480
    segments, _ = _build_tempo_segments(mid)
    to_sec = _make_tick_to_sec(segments, tpb)
    last_tick = max((sum(m.time for m in tr) for tr in mid.tracks), default=0)
    ts = 4
    for tr in mid.tracks:
        for m in tr:
            if m.type == "time_signature":
                ts = int(m.numerator)
                break
        else:
            continue
        break
    beats = [float(to_sec(k * tpb)) + delay_sec for k in range(int(last_tick // tpb) + 2)]
    return beats, 0, ts


# =================================================================================================
# Pure example builder (CPU-testable with synthetic arrays)
# =================================================================================================
def choose_block(
    n_beat_points: int, downbeat_p: int, time_sig: int, events: Sequence[dict], beats: Sequence[float], rng: np.random.Generator,
    tries: int = 6,
) -> tuple[int, int] | None:
    bars = int(rng.integers(MIN_BLOCK_BARS, MAX_BLOCK_BARS + 1))
    blocks = [b for b in segment_beats_into_blocks(n_beat_points, downbeat_p, time_sig, bars) if b[1] >= MIN_BLOCK_BARS * max(1, time_sig) // 2]
    if not blocks:
        return None
    ev_t = np.array([e["t"] for e in events], dtype=np.float64) if events else np.zeros(0)
    pick = blocks[int(rng.integers(len(blocks)))]
    for _ in range(tries):  # prefer blocks that actually contain chart notes
        cand = blocks[int(rng.integers(len(blocks)))]
        t0, t1 = beats[cand[0]], beats[cand[0] + cand[1]]
        if ((ev_t >= t0) & (ev_t < t1)).any():
            return cand
    return pick


def build_training_example(
    stem_mono: np.ndarray,
    events: Sequence[dict],
    beats: Sequence[float],
    downbeat_p: int,
    time_sig: int,
    rng: np.random.Generator,
    *,
    sr: int = SAMPLE_RATE,
    ymt3_notes: Sequence[dict] | None = None,
    bleed_audio: np.ndarray | None = None,
    bleed_prob: float = 0.8,
    block: tuple[int, int] | None = None,
    ref_tokens: Sequence[int] | None = None,
) -> dict[str, Any] | None:
    """One (features, tokens) example. ``bleed_audio`` is mixed into the clean stem 5-18% before feature extraction."""
    block = block or choose_block(len(beats), downbeat_p, time_sig, events, beats, rng)
    if block is None:
        return None
    lo, nb = block
    grid = build_block_grid(beats, lo, nb, time_sig, downbeat_p)
    audio = np.asarray(stem_mono, dtype=np.float32)
    bleed_applied = False
    if bleed_audio is not None and rng.random() < bleed_prob:
        from drums_v12_core import inject_synthetic_bleed_waveform

        audio, info = inject_synthetic_bleed_waveform(audio, np.asarray(bleed_audio, dtype=np.float32), sr=sr, rng=rng, return_info=True)
        bleed_applied = bool(info.get("applied", 0.0))
    stem = compute_stem_features(audio, sr=sr, hop=HOP)
    a, _ = slot_acoustic_features(stem, grid)
    roll, present, _ = slot_ymt3_features(ymt3_notes, grid)
    slot_notes = events_to_slot_notes(events, grid.slot_times, grid.end_time)
    tokens = slot_notes_to_tokens(slot_notes, grid.n_slots)
    return {
        "feats": make_feature_dict(grid, a, roll, present, ref_tokens=ref_tokens),
        "tokens": tokens,
        "n_notes": len(slot_notes),
        "bleed": bleed_applied,
        "n_slots": grid.n_slots,
    }


def collate_guitar_v12(items: Sequence[dict[str, Any] | None], max_tokens: int = 1536) -> tuple[dict[str, torch.Tensor], torch.Tensor] | None:
    valid = [it for it in items if it is not None]
    if not valid:
        return None
    feats = collate_features([it["feats"] for it in valid])
    if "raw_audio_i16" in valid[0]:
        B = len(valid)
        S_max = int(feats["enc_mask"].shape[1])
        lens = [int(it["raw_audio_i16"].shape[0]) for it in valid]
        L_max = max(max(lens), 2048)
        a_pad = torch.zeros((B, L_max), dtype=torch.int16)
        b_pad = torch.zeros((B, L_max), dtype=torch.int16)
        eq_p = torch.zeros((B, 11), dtype=torch.float32)
        edges = torch.zeros((B, S_max + 1), dtype=torch.float64)
        for i, it in enumerate(valid):
            li = lens[i]
            if li > 0:
                a_pad[i, :li] = torch.from_numpy(it["raw_audio_i16"])
            bi = it["raw_bleed_i16"]
            if bi is not None and bi.shape[0] > 0:
                bl = min(int(bi.shape[0]), li)
                b_pad[i, :bl] = torch.from_numpy(bi[:bl])
            eq_p[i] = torch.from_numpy(it["raw_bleed_eq"])
            ei = it["raw_slot_edges"]
            edges[i, : ei.shape[0]] = torch.from_numpy(ei)
        feats["raw_audio_i16"] = a_pad
        feats["raw_bleed_i16"] = b_pad
        feats["raw_audio_len"] = torch.tensor(lens, dtype=torch.long)
        feats["raw_bleed_eq"] = eq_p
        feats["raw_slot_edges"] = edges
    return feats, pad_token_batch([it["tokens"] for it in valid], max_len=max_tokens)


# =================================================================================================
# Dataset over real RB / RBN songs (supports both local catalog & unpacked cloud shard layouts)
# =================================================================================================
_AUDIO_EXTS = (".pcm", ".ogg", ".opus", ".flac", ".wav", ".mp3")


def _read_window(path: Path, t0: float, t1: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    if path.suffix.lower() != ".pcm":
        pcm_alt = path.with_suffix(".pcm")
        if pcm_alt.is_file():
            path = pcm_alt
    if path.suffix.lower() == ".pcm":
        # Raw 44.1 kHz mono int16 PCM written by predecode_guitar_cache_to_pcm (~0.5ms seek+read vs ~46ms OGG)
        total_samples = path.stat().st_size // 2
        if total_samples <= 0:
            return np.zeros(1, dtype=np.float32)
        start_idx = min(max(0, int(t0 * SAMPLE_RATE)), max(0, total_samples - 1))
        count = max(1, min(int((t1 - t0) * SAMPLE_RATE), total_samples - start_idx))
        with open(path, "rb") as f:
            f.seek(start_idx * 2)
            raw = np.fromfile(f, dtype=np.int16, count=count)
        x = raw.astype(np.float32) * (1.0 / 16384.0)
        if sr != SAMPLE_RATE:
            import librosa

            x = librosa.resample(x, orig_sr=SAMPLE_RATE, target_sr=sr)
        return x.astype(np.float32, copy=False)

    import soundfile as sf

    with sf.SoundFile(str(path)) as f:
        fsr = f.samplerate
        f.seek(max(0, int(t0 * fsr)))
        x = f.read(max(1, int((t1 - t0) * fsr)), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if fsr != sr:
        import librosa

        x = librosa.resample(x, orig_sr=fsr, target_sr=sr)
    return x.astype(np.float32)


def _read_window_i16(path: Path, t0: float, t1: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Fast zero-float-cast int16 (+6 dB headroom, scale=16384) audio window reader for GPU feature pipeline."""
    if path.suffix.lower() != ".pcm":
        pcm_alt = path.with_suffix(".pcm")
        if pcm_alt.is_file():
            path = pcm_alt
    if path.suffix.lower() == ".pcm" and sr == SAMPLE_RATE:
        total_samples = path.stat().st_size // 2
        if total_samples <= 0:
            return np.zeros(1, dtype=np.int16)
        start_idx = min(max(0, int(t0 * SAMPLE_RATE)), max(0, total_samples - 1))
        count = max(1, min(int((t1 - t0) * SAMPLE_RATE), total_samples - start_idx))
        with open(path, "rb") as f:
            f.seek(start_idx * 2)
            return np.fromfile(f, dtype=np.int16, count=count)
    x = _read_window(path, t0, t1, sr=sr)
    return np.rint(np.clip(x, -1.9999, 1.9999) * 16384.0).astype(np.int16)


def _align_bleed_i16(bleed: np.ndarray, target_len: int, rng: np.random.Generator) -> np.ndarray:
    """Match `inject_synthetic_bleed_waveform` slice/tile alignment directly on int16 array (~0.05 ms)."""
    bl = int(bleed.shape[0])
    if bl == 0 or target_len <= 0:
        return np.zeros(max(0, target_len), dtype=np.int16)
    if bl >= target_len:
        start = int(rng.integers(0, bl - target_len + 1))
        return np.ascontiguousarray(bleed[start : start + target_len])
    reps = (target_len + bl - 1) // max(1, bl)
    return np.ascontiguousarray(np.tile(bleed, reps)[:target_len])


def _load_ymt3_notes_json(path: Path) -> list[dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        raw = raw.get("notes", [])
    return list(raw) if isinstance(raw, list) else []


def _resolve_guitar_song_paths(
    rec: dict[str, Any],
    songs_root: Path,
    *,
    guitar_sep_dir: Path | None = None,
    residuals_dir: Path | None = None,
) -> tuple[Path | None, Path | None, list[Path], bool]:
    """Return ``(chart_path, guitar_audio_path, bleed_candidates, is_separated_stem)``."""
    sid = rec["id"]
    shard_dir = songs_root / sid

    def _find_stem(base: Path, stem_name: str) -> Path | None:
        for ext in _AUDIO_EXTS:
            cand = base / f"{stem_name}{ext}"
            if cand.is_file():
                return cand
        return None

    # 1. Chart path (cloud shard first, then relative catalog path)
    chart_path: Path | None = None
    if shard_dir.is_dir():
        for cname in ("notes.mid", "notes.chart"):
            cp = shard_dir / cname
            if cp.is_file():
                chart_path = cp
                break
    if chart_path is None and rec.get("rel_chart_path"):
        cp = songs_root / rec["rel_chart_path"]
        if cp.is_file():
            chart_path = cp

    # 2. Guitar stem (prefer pre-separated RoFormer/Mel-Guitar stem when cached)
    guitar_path: Path | None = None
    is_sep = False
    if guitar_sep_dir is not None:
        sep_p = _find_stem(guitar_sep_dir, sid)
        if sep_p is not None:
            guitar_path = sep_p
            is_sep = True
    if guitar_path is None and shard_dir.is_dir():
        guitar_path = _find_stem(shard_dir, "guitar")
    if guitar_path is None:
        for rel in rec.get("rel_guitar_stems", []):
            cand = songs_root / rel
            if cand.is_file():
                guitar_path = cand
                break

    # 3. Bleed audio sources (prefer cached non-guitar residual from cloud_prepare_cache.py)
    bleed_cands: list[Path] = []
    if residuals_dir is not None:
        res_ng = _find_stem(residuals_dir, f"{sid}_non_guitar")
        if res_ng is not None:
            bleed_cands.append(res_ng)
    if shard_dir.is_dir():
        for stem_name in ("drums", "full_mix"):
            cand = _find_stem(shard_dir, stem_name)
            if cand is not None:
                bleed_cands.append(cand)
    if not bleed_cands:
        guitar_set = set(rec.get("rel_guitar_stems", []))
        for rel in rec.get("rel_full_mix_stems", []):
            if rel not in guitar_set:
                cand = songs_root / rel
                if cand.is_file():
                    bleed_cands.append(cand)

    return chart_path, guitar_path, bleed_cands, is_sep


def _preload_one_song_meta(
    arg: tuple[dict[str, Any], Path, Path | None, Path | None, Path | None],
) -> tuple[str, tuple[Path | None, Path | None, list[Path], bool], tuple | None, list[dict[str, Any]] | None]:
    rec, root, guitar_sep_dir, residuals_dir, ymt3_cache_dir = arg
    sid = rec["id"]
    paths = _resolve_guitar_song_paths(
        rec,
        root,
        guitar_sep_dir=guitar_sep_dir,
        residuals_dir=residuals_dir,
    )
    chart_data = None
    chart_p, g_p, _, _ = paths
    if chart_p is not None and g_p is not None:
        try:
            from guitar_midi_parser import parse_chart_guitar, parse_rock_band_guitar

            delay = float(rec.get("delay_sec") or 0.0)
            if chart_p.suffix.lower() == ".chart":
                events = parse_chart_guitar(chart_p, delay_sec=delay)["events"]
            else:
                events = parse_rock_band_guitar(chart_p, delay_sec=delay)["events"]
            beats, db, ts = chart_beats_from_midi(chart_p, delay)
            chart_data = (events, beats, db, ts)
        except Exception:
            chart_data = None
    ymt3_data = None
    if ymt3_cache_dir is not None:
        yp = ymt3_cache_dir / f"{sid}.json"
        if yp.is_file():
            try:
                ymt3_data = _load_ymt3_notes_json(yp)
            except Exception:
                ymt3_data = None
    return sid, paths, chart_data, ymt3_data


class GuitarV12Dataset(Dataset):
    """Samples one 4-8 bar block per item from the song at ``records[idx]`` (use with the RB/RBN weighted sampler)."""

    def __init__(
        self,
        records: Sequence[dict[str, Any]],
        songs_root: Path,
        *,
        ymt3_cache_dir: Path | None = None,
        cache_dir: Path | None = None,
        bleed_prob: float = 0.8,
        sep_bleed_prob: float = 0.2,
        ref_prob: float = 0.35,
        seed: int = 1234,
        epoch_len: int | None = None,
        raw_audio_for_gpu: bool = False,
    ):
        self.records = list(records)
        self.root = Path(songs_root)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if ymt3_cache_dir is not None:
            self.ymt3_cache_dir: Path | None = Path(ymt3_cache_dir)
        elif self.cache_dir is not None and (self.cache_dir / "ymt3_cache").is_dir():
            self.ymt3_cache_dir = self.cache_dir / "ymt3_cache"
        else:
            self.ymt3_cache_dir = None
        self.guitar_sep_dir = (self.cache_dir / "guitar_sep") if (self.cache_dir and (self.cache_dir / "guitar_sep").is_dir()) else None
        self.residuals_dir = (self.cache_dir / "residuals") if (self.cache_dir and (self.cache_dir / "residuals").is_dir()) else None
        self.bleed_prob = float(bleed_prob)
        self.sep_bleed_prob = float(sep_bleed_prob)
        self.ref_prob = float(ref_prob)
        self.seed = int(seed)
        self.epoch_len = epoch_len or len(self.records)
        self.raw_audio_for_gpu = bool(raw_audio_for_gpu)
        # Full-catalog lossless in-RAM caches (~300 MB total for 3,800 songs; shared via Linux fork CoW)
        self._paths_cache: dict[str, tuple[Path | None, Path | None, list[Path], bool]] = {}
        self._cache: dict[str, tuple] = {}
        self._ymt3_cache: dict[str, list[dict[str, Any]] | None] = {}
        self._rng: np.random.Generator | None = None

    def preload_metadata(self, workers: int = 8) -> dict[str, int]:
        """Parse all unique MIDI/charts and YourMT3+ JSONs ONCE in parallel before DataLoader forks."""
        import time
        from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

        t0 = time.perf_counter()
        uniq: dict[str, dict[str, Any]] = {}
        for r in self.records:
            uniq.setdefault(r["id"], r)

        tasks = [
            (r, self.root, self.guitar_sep_dir, self.residuals_dir, self.ymt3_cache_dir)
            for r in uniq.values()
        ]
        n_ok = 0
        n_ymt3 = 0
        n_w = max(1, int(workers))

        def _collect(results_iter):
            nonlocal n_ok, n_ymt3
            for sid, paths, chart_data, ymt3_data in results_iter:
                self._paths_cache[sid] = paths
                if chart_data is not None:
                    self._cache[sid] = chart_data
                    n_ok += 1
                self._ymt3_cache[sid] = ymt3_data
                if ymt3_data is not None:
                    n_ymt3 += 1

        if n_w > 1 and len(tasks) >= 16:
            try:
                with ProcessPoolExecutor(max_workers=n_w) as ex:
                    _collect(ex.map(_preload_one_song_meta, tasks, chunksize=8))
            except Exception:
                with ThreadPoolExecutor(max_workers=n_w) as ex:
                    _collect(ex.map(_preload_one_song_meta, tasks))
        else:
            with ThreadPoolExecutor(max_workers=n_w) as ex:
                _collect(ex.map(_preload_one_song_meta, tasks))

        dt = time.perf_counter() - t0
        print(
            f"[Guitar V12 Preload] Cached {n_ok}/{len(uniq)} MIDI/charts + {n_ymt3} YourMT3+ JSONs in {dt:.1f}s "
            f"(shared across workers via CoW).",
            flush=True,
        )
        return {"songs": len(uniq), "charts": n_ok, "ymt3": n_ymt3}

    def _get_rng(self) -> np.random.Generator:
        if self._rng is None:
            info = torch.utils.data.get_worker_info()
            offset = (info.id * 10007) if info is not None else 0
            self._rng = np.random.default_rng((self.seed + offset + int(torch.initial_seed())) % (2**32))
        return self._rng

    def __len__(self) -> int:
        return self.epoch_len

    def _paths(self, rec: dict[str, Any]) -> tuple[Path | None, Path | None, list[Path], bool]:
        sid = rec["id"]
        cached = self._paths_cache.get(sid)
        if cached is None:
            cached = _resolve_guitar_song_paths(
                rec,
                self.root,
                guitar_sep_dir=self.guitar_sep_dir,
                residuals_dir=self.residuals_dir,
            )
            self._paths_cache[sid] = cached
        return cached

    def _chart(self, rec: dict[str, Any], chart_path: Path):
        sid = rec["id"]
        cached = self._cache.get(sid)
        if cached is None:
            from guitar_midi_parser import parse_chart_guitar, parse_rock_band_guitar

            delay = float(rec.get("delay_sec") or 0.0)
            if chart_path.suffix.lower() == ".chart":
                events = parse_chart_guitar(chart_path, delay_sec=delay)["events"]
            else:
                events = parse_rock_band_guitar(chart_path, delay_sec=delay)["events"]
            beats, db, ts = chart_beats_from_midi(chart_path, delay)
            cached = (events, beats, db, ts)
            self._cache[sid] = cached
        return cached

    def _ymt3(self, sid: str) -> list[dict[str, Any]] | None:
        if self.ymt3_cache_dir is None:
            return None
        if sid not in self._ymt3_cache:
            yp = self.ymt3_cache_dir / f"{sid}.json"
            self._ymt3_cache[sid] = _load_ymt3_notes_json(yp) if yp.is_file() else None
        return self._ymt3_cache[sid]

    def _load_one(self, rec: dict[str, Any], rng: np.random.Generator) -> dict[str, Any] | None:
        chart_path, g_path, bleed_cands, is_sep = self._paths(rec)
        if chart_path is None or g_path is None:
            return None

        events, beats, db, ts = self._chart(rec, chart_path)
        block = choose_block(len(beats), db, ts, events, beats, rng)
        if block is None:
            return None
        lo, nb = block
        t0, t1 = beats[lo], beats[lo + nb]
        pad = 0.5
        off = max(0.0, t0 - pad)
        win_end = t1 + pad

        # Roll bleed probability BEFORE reading bleed audio from disk (bit-exact distribution, zero wasted I/O)
        eff_bleed_prob = self.sep_bleed_prob if is_sep else self.bleed_prob
        apply_bleed = bool(bleed_cands and eff_bleed_prob > 0.0 and rng.random() < eff_bleed_prob)
        b_path = None
        if apply_bleed:
            b_path = bleed_cands[0] if len(bleed_cands) == 1 else bleed_cands[int(rng.integers(len(bleed_cands)))]

        shifted_beats = [b - off for b in beats]
        shifted_events = [
            dict(e, t=e["t"] - off)
            for e in events
            if (off - 1.0) <= e["t"] <= (win_end + 0.5)
        ]

        raw_ymt3 = self._ymt3(rec["id"])
        ymt3 = None
        if raw_ymt3 is not None:
            win_ymt3 = [
                dict(n, start=float(n["start"]) - off, end=float(n["end"]) - off)
                for n in raw_ymt3
                if float(n["end"]) >= off and float(n["start"]) <= win_end
            ]
            # Preserve exact ymt3_present=True semantics during silent guitar breaks when raw_ymt3 was non-empty
            ymt3 = win_ymt3 if (win_ymt3 or not raw_ymt3) else [{"start": -99.0, "end": -99.0, "pitch": 0, "amp": 0.0}]

        # Optional riff-reference context from an earlier block in the same song
        ref_tokens: list[int] | None = None
        if self.ref_prob > 0.0 and lo >= nb and rng.random() < self.ref_prob:
            prev_lo = max(0, lo - nb)
            if prev_lo + nb < len(beats):
                prev_grid = build_block_grid(beats, prev_lo, nb, ts, db)
                prev_notes = events_to_slot_notes(events, prev_grid.slot_times, prev_grid.end_time)
                if prev_notes:
                    ref_tokens = slot_notes_to_tokens(prev_notes, prev_grid.n_slots)

        if self.raw_audio_for_gpu:
            from guitar_v12_gpu_feats import sample_bleed_eq_params

            seg_i16 = _read_window_i16(g_path, off, win_end)
            bleed_i16 = None
            do_bleed = False
            if b_path is not None and seg_i16.shape[0] >= 16:
                raw_b = _read_window_i16(b_path, off, win_end)
                if raw_b.shape[0] > 0:
                    bleed_i16 = _align_bleed_i16(raw_b, int(seg_i16.shape[0]), rng)
                    do_bleed = True
            eq_params = sample_bleed_eq_params(rng, apply=do_bleed)

            grid = build_block_grid(shifted_beats, lo, nb, ts, db)
            roll, present, _ = slot_ymt3_features(ymt3, grid)
            slot_notes = events_to_slot_notes(shifted_events, grid.slot_times, grid.end_time)
            tokens = slot_notes_to_tokens(slot_notes, grid.n_slots)
            slot_edges = np.concatenate([grid.slot_times, [grid.end_time]]).astype(np.float64)
            # Placeholder `audio=None` is populated on GPU via GuitarAudioFeatureExtractorGPU
            fdict = make_feature_dict(grid, np.zeros((0, 0), dtype=np.float32), roll, present, ref_tokens=ref_tokens)
            fdict["audio"] = None
            return {
                "feats": fdict,
                "tokens": tokens,
                "n_notes": len(slot_notes),
                "bleed": do_bleed,
                "n_slots": grid.n_slots,
                "raw_audio_i16": seg_i16,
                "raw_bleed_i16": bleed_i16,
                "raw_bleed_eq": eq_params,
                "raw_slot_edges": slot_edges,
            }

        seg = _read_window(g_path, off, win_end)
        bleed = _read_window(b_path, off, win_end) if b_path is not None else None
        return build_training_example(
            seg,
            shifted_events,
            shifted_beats,
            db,
            ts,
            rng,
            ymt3_notes=ymt3,
            bleed_audio=bleed,
            bleed_prob=1.0 if apply_bleed else 0.0,
            block=block,
            ref_tokens=ref_tokens,
        )

    def __getitem__(self, idx: int) -> dict[str, Any] | None:
        rng = self._get_rng()
        n_recs = len(self.records)
        if n_recs == 0:
            return None
        for attempt in range(4):
            rec = self.records[(idx + attempt) % n_recs]
            try:
                ex = self._load_one(rec, rng)
                if ex is not None:
                    return ex
            except (OSError, RuntimeError, ValueError, KeyError) as exc:
                import logging

                logging.getLogger("guitar_v12_dataset").warning("skip %s: %s", rec.get("id"), exc)
        return None


def predecode_guitar_cache_to_pcm(
    data_root: Path,
    *,
    splits_path: Path | None = None,
    delete_ogg: bool = True,
    min_free_gb: float = 25.0,
    workers: int | None = None,
) -> dict[str, Any]:
    """One-time parallel decode of OGG stems to 44.1 kHz mono int16 `.pcm` on local NVMe SSD.

    Eliminates ~90 ms/sample of repeated OGG Vorbis decoding (~97x faster audio reads, 0% quality loss)
    while enforcing a strict free-disk floor (`min_free_gb`) so Colab `/content` can never fill up.
    """
    import os
    import shutil
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import soundfile as sf

    root = Path(data_root)
    t0 = time.perf_counter()

    # Optional: skip residuals for val/blind splits (val uses bleed_prob=0.0 -> saves ~7.5 GB)
    non_train_ids: set[str] = set()
    if splits_path is not None and Path(splits_path).is_file():
        sp_doc = json.loads(Path(splits_path).read_text(encoding="utf-8")).get("splits", {})
        train_ids = set(sp_doc.get("train", []))
        for k, v in sp_doc.items():
            if k != "train":
                non_train_ids.update(sid for sid in v if sid not in train_ids)

    # Priority order: 1) guitar stems (used 100% of steps), 2) train non_guitar residuals (~80% of steps)
    guitar_oggs: list[Path] = []
    if (root / "cache" / "guitar_sep").is_dir():
        guitar_oggs.extend(sorted((root / "cache" / "guitar_sep").glob("*.ogg")))
    if (root / "raw_songs").is_dir():
        guitar_oggs.extend(sorted((root / "raw_songs").glob("*/guitar.ogg")))

    bleed_oggs: list[Path] = []
    if (root / "cache" / "residuals").is_dir():
        for p in sorted((root / "cache" / "residuals").glob("*_non_guitar.ogg")):
            sid = p.stem.removesuffix("_non_guitar")
            if sid not in non_train_ids:
                bleed_oggs.append(p)

    all_targets = guitar_oggs + bleed_oggs
    min_free_bytes = int(min_free_gb * (1024 ** 3))
    stop_flag = threading.Event()
    disk_lock = threading.Lock()
    stats = {"converted": 0, "skipped_existing": 0, "skipped_disk": 0, "failed": 0, "bytes_written": 0}

    def _convert_one(ogg_p: Path) -> str:
        pcm_p = ogg_p.with_suffix(".pcm")
        if pcm_p.is_file() and pcm_p.stat().st_size > 0:
            if delete_ogg and ogg_p.is_file():
                ogg_p.unlink(missing_ok=True)
            return "existing"
        if stop_flag.is_set():
            return "disk"
        with disk_lock:
            if shutil.disk_usage(root).free < min_free_bytes:
                stop_flag.set()
                return "disk"
        tmp_p = ogg_p.with_suffix(".pcm.tmp")
        try:
            x, fsr = sf.read(str(ogg_p), dtype="float32", always_2d=True)
            mono = x.mean(axis=1)
            if fsr != SAMPLE_RATE:
                import librosa

                mono = librosa.resample(mono, orig_sr=fsr, target_sr=SAMPLE_RATE)
            i16 = np.rint(np.clip(mono, -1.9999, 1.9999) * 16384.0).astype(np.int16)
            i16.tofile(str(tmp_p))
            os.replace(tmp_p, pcm_p)
            n_bytes = pcm_p.stat().st_size
            if delete_ogg:
                ogg_p.unlink(missing_ok=True)
            return f"ok:{n_bytes}"
        except Exception:
            tmp_p.unlink(missing_ok=True)
            return "fail"

    n_workers = workers or min(12, max(2, os.cpu_count() or 4))
    print(
        f"[PCM Pre-Decode] Decoding up to {len(all_targets)} OGGs ({len(guitar_oggs)} guitar + {len(bleed_oggs)} bleed) "
        f"with {n_workers} threads (min_free={min_free_gb:.0f} GB)...",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_convert_one, p) for p in all_targets]
        for idx, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            if res.startswith("ok:"):
                stats["converted"] += 1
                stats["bytes_written"] += int(res.split(":", 1)[1])
            elif res == "existing":
                stats["skipped_existing"] += 1
            elif res == "disk":
                stats["skipped_disk"] += 1
            else:
                stats["failed"] += 1
            if idx % 1000 == 0 or idx == len(all_targets):
                free_gb = shutil.disk_usage(root).free / (1024 ** 3)
                print(
                    f"  [PCM] {idx}/{len(all_targets)} | conv={stats['converted']} exist={stats['skipped_existing']} "
                    f"disk_skip={stats['skipped_disk']} fail={stats['failed']} | "
                    f"written={stats['bytes_written']/(1024**3):.1f} GB | free={free_gb:.1f} GB ({time.perf_counter()-t0:.0f}s)",
                    flush=True,
                )
    stats["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    return stats


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Pre-decode Guitar V12 OGG cache to 44.1 kHz int16 .pcm for fast training.")
    ap.add_argument("--predecode-root", type=Path, required=True)
    ap.add_argument("--splits", type=Path, default=None)
    ap.add_argument("--keep-ogg", action="store_true")
    ap.add_argument("--min-free-gb", type=float, default=25.0)
    ap.add_argument("--workers", type=int, default=None)
    ns = ap.parse_args()
    summary = predecode_guitar_cache_to_pcm(
        ns.predecode_root,
        splits_path=ns.splits,
        delete_ogg=not ns.keep_ogg,
        min_free_gb=ns.min_free_gb,
        workers=ns.workers,
    )
    print(json.dumps(summary, indent=2), flush=True)
