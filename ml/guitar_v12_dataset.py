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
    return feats, pad_token_batch([it["tokens"] for it in valid], max_len=max_tokens)


# =================================================================================================
# Dataset over real RB / RBN songs (supports both local catalog & unpacked cloud shard layouts)
# =================================================================================================
_AUDIO_EXTS = (".ogg", ".opus", ".flac", ".wav", ".mp3")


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
        self._cache: dict[str, tuple] = {}
        self._rng: np.random.Generator | None = None

    def _get_rng(self) -> np.random.Generator:
        if self._rng is None:
            info = torch.utils.data.get_worker_info()
            offset = (info.id * 10007) if info is not None else 0
            self._rng = np.random.default_rng((self.seed + offset + int(torch.initial_seed())) % (2**32))
        return self._rng

    def __len__(self) -> int:
        return self.epoch_len

    def _chart(self, rec: dict[str, Any], chart_path: Path):
        if rec["id"] not in self._cache:
            from guitar_midi_parser import parse_chart_guitar, parse_rock_band_guitar

            delay = float(rec.get("delay_sec") or 0.0)
            if chart_path.suffix.lower() == ".chart":
                events = parse_chart_guitar(chart_path, delay_sec=delay)["events"]
            else:
                events = parse_rock_band_guitar(chart_path, delay_sec=delay)["events"]
            beats, db, ts = chart_beats_from_midi(chart_path, delay)
            self._cache = {rec["id"]: (events, beats, db, ts)}  # keep only the latest song (workers stay small)
        return self._cache[rec["id"]]

    def _load_one(self, rec: dict[str, Any], rng: np.random.Generator) -> dict[str, Any] | None:
        chart_path, g_path, bleed_cands, is_sep = _resolve_guitar_song_paths(
            rec,
            self.root,
            guitar_sep_dir=self.guitar_sep_dir,
            residuals_dir=self.residuals_dir,
        )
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
        seg = _read_window(g_path, off, t1 + pad)

        eff_bleed_prob = self.sep_bleed_prob if is_sep else self.bleed_prob
        bleed = None
        if bleed_cands and eff_bleed_prob > 0.0:
            b_path = bleed_cands[0] if len(bleed_cands) == 1 else bleed_cands[int(rng.integers(len(bleed_cands)))]
            bleed = _read_window(b_path, off, t1 + pad)

        shifted_beats = [b - off for b in beats]
        shifted_events = [dict(e, t=e["t"] - off) for e in events]

        ymt3 = None
        if self.ymt3_cache_dir is not None:
            yp = self.ymt3_cache_dir / f"{rec['id']}.json"
            if yp.is_file():
                ymt3 = [dict(n, start=float(n["start"]) - off, end=float(n["end"]) - off) for n in _load_ymt3_notes_json(yp)]

        # Optional riff-reference context from an earlier block in the same song
        ref_tokens: list[int] | None = None
        if self.ref_prob > 0.0 and lo >= nb and rng.random() < self.ref_prob:
            prev_lo = max(0, lo - nb)
            if prev_lo + nb < len(beats):
                prev_grid = build_block_grid(beats, prev_lo, nb, ts, db)
                prev_notes = events_to_slot_notes(events, prev_grid.slot_times, prev_grid.end_time)
                if prev_notes:
                    ref_tokens = slot_notes_to_tokens(prev_notes, prev_grid.n_slots)

        return build_training_example(
            seg,
            shifted_events,
            shifted_beats,
            db,
            ts,
            rng,
            ymt3_notes=ymt3,
            bleed_audio=bleed,
            bleed_prob=eff_bleed_prob,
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
