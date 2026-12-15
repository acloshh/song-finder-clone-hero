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
    return [s for s in cat["songs"] if s["id"] in ids and s.get("has_valid_guitar") and s.get("rel_guitar_stems")]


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
    """Quarter-note beat times (sec) from the MIDI tempo map; returns ``(beats, downbeat_p=0, time_sig)``."""
    import mido

    from midi_parser import _build_tempo_segments, _make_tick_to_sec

    mid = mido.MidiFile(str(midi_path), clip=True)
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
        "feats": make_feature_dict(grid, a, roll, present),
        "tokens": tokens,
        "n_notes": len(slot_notes),
        "bleed": bleed_applied,
        "n_slots": grid.n_slots,
    }


def collate_guitar_v12(items: Sequence[dict[str, Any]], max_tokens: int = 1536) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    items = [it for it in items if it is not None]
    feats = collate_features([it["feats"] for it in items])
    return feats, pad_token_batch([it["tokens"] for it in items], max_len=max_tokens)


# =================================================================================================
# Dataset over real RB / RBN songs
# =================================================================================================
def _read_window(path: Path, t0: float, t1: float, sr: int = SAMPLE_RATE) -> np.ndarray:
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


class GuitarV12Dataset(Dataset):
    """Samples one 4-8 bar block per item from the song at ``records[idx]`` (use with the RB/RBN weighted sampler)."""

    def __init__(
        self,
        records: Sequence[dict[str, Any]],
        songs_root: Path,
        *,
        ymt3_cache_dir: Path | None = None,
        bleed_prob: float = 0.8,
        seed: int = 1234,
        epoch_len: int | None = None,
    ):
        self.records = list(records)
        self.root = Path(songs_root)
        self.ymt3_cache_dir = Path(ymt3_cache_dir) if ymt3_cache_dir else None
        self.bleed_prob = bleed_prob
        self.seed = seed
        self.epoch_len = epoch_len or len(self.records)
        self._cache: dict[str, tuple] = {}

    def __len__(self) -> int:
        return self.epoch_len

    def _chart(self, rec: dict[str, Any]):
        if rec["id"] not in self._cache:
            from guitar_midi_parser import parse_rock_band_guitar

            chart = self.root / rec["rel_chart_path"]
            delay = float(rec.get("delay_sec") or 0.0)
            events = parse_rock_band_guitar(chart, delay_sec=delay)["events"]
            beats, db, ts = chart_beats_from_midi(chart, delay)
            self._cache = {rec["id"]: (events, beats, db, ts)}  # keep only the latest song (workers stay small)
        return self._cache[rec["id"]]

    def __getitem__(self, idx: int) -> dict[str, Any] | None:
        rng = np.random.default_rng((self.seed * 1_000_003 + idx + int(torch.initial_seed())) % (2**32))
        rec = self.records[idx % len(self.records)]
        try:
            events, beats, db, ts = self._chart(rec)
            block = choose_block(len(beats), db, ts, events, beats, rng)
            if block is None:
                return None
            lo, nb = block
            t0, t1 = beats[lo], beats[lo + nb]
            pad = 0.5
            g_path = self.root / rec["rel_guitar_stems"][0]
            seg = _read_window(g_path, max(0.0, t0 - pad), t1 + pad)
            off = max(0.0, t0 - pad)
            bleed = None
            others = [p for p in rec.get("rel_full_mix_stems", []) if p not in rec["rel_guitar_stems"]]
            if others:
                bleed = _read_window(self.root / others[int(rng.integers(len(others)))], max(0.0, t0 - pad), t1 + pad)
            shifted_beats = [b - off for b in beats]
            shifted_events = [dict(e, t=e["t"] - off) for e in events]
            ymt3 = None
            if self.ymt3_cache_dir and (self.ymt3_cache_dir / f"{rec['id']}.json").is_file():
                ymt3 = [dict(n, start=n["start"] - off, end=n["end"] - off) for n in json.loads((self.ymt3_cache_dir / f"{rec['id']}.json").read_text())]
            return build_training_example(
                seg, shifted_events, shifted_beats, db, ts, rng,
                ymt3_notes=ymt3, bleed_audio=bleed, bleed_prob=self.bleed_prob, block=block,
            )
        except (OSError, RuntimeError, ValueError, KeyError) as exc:  # corrupt/missing stem -> skip example
            import logging

            logging.getLogger("guitar_v12_dataset").warning("skip %s: %s", rec.get("id"), exc)
            return None
