"""Guitar V12: Seq2Seq Transformer generating Clone Hero symbols over a Beat-This! rhythmic grid.

Pipeline contract (FASE 4, replaces guitar_v1..v7 frame-level decoding + CQT clustering / riff-lock heuristics):

* Grid: every beat is split into ``SLOTS_PER_BEAT = 12`` slots (LCM of 16th notes = 3 slots and
  8th-note triplets = 4 slots), so both straight semiquavers and triplets land exactly on the grid.
* Encoder: 4-8 bar windows aligned to Beat This! beats. Per slot it fuses acoustic features of the
  Mel-Band RoFormer guitar stem (log-mel + onset + rms), YourMT3+ polyphonic MIDI rolls (optional:
  a learned "absent" embedding + modality dropout cover the no-YourMT3+ case), grid position
  (slot-in-beat / beat-in-bar / bar) and BPM. Optionally a previous winning block (symbolic tokens) is
  appended to the memory as riff reference.
* Decoder: autoregressive, pure ``F.scaled_dot_product_attention`` (FlashAttention / mem-efficient on
  CUDA & ROCm), RMSNorm + SwiGLU, **no LSTM**, per-layer KV-cache for fast Best-of-N batching.
* Vocabulary: ``STEP_k``, ``FRET_STATE_15``, ``SUSTAIN_LEN``, ``HOPO``, ``TAP`` (+ PAD/BOS/EOS), decoded
  under a hard grammar mask so every sampled candidate is a syntactically valid chart.

This module is intentionally independent from ``guitar_decoder`` / ``guitar_v*`` legacy code.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SLOTS_PER_BEAT = 12
MIN_BLOCK_BARS = 4
MAX_BLOCK_BARS = 8

# --- Clone Hero 5-fret chord shapes (15 legal states; same set the Expert charts use) ---------------
FRET_STATES: list[tuple[int, ...]] = [
    (0,), (1,), (2,), (3,), (4,),
    (0, 2), (1, 3), (2, 4), (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 2, 4), (0, 1, 2), (2, 3, 4),
]
NUM_FRET_STATES = len(FRET_STATES)
_STATE_INDEX = {s: i for i, s in enumerate(FRET_STATES)}
_STATE_IS_SINGLE = np.array([len(s) == 1 for s in FRET_STATES], dtype=bool)

# --- Vocabulary ------------------------------------------------------------------------------------
PAD, BOS, EOS, HOPO, TAP = 0, 1, 2, 3, 4
SUSTAIN_BINS_SLOTS: tuple[int, ...] = (3, 4, 6, 8, 12, 18, 24, 36, 48, 72, 96, 144)
SUSTAIN_BASE = 5
FRET_BASE = SUSTAIN_BASE + len(SUSTAIN_BINS_SLOTS)
MAX_STEP = 96
STEP_BASE = FRET_BASE + NUM_FRET_STATES
VOCAB_SIZE = STEP_BASE + MAX_STEP + 1

K_START, K_STEP, K_FRET, K_SUS, K_FLAG = range(5)

AUDIO_DIM = 66  # 64 log-mel + onset + rms
YMT3_MIN_MIDI, YMT3_MAX_MIDI = 38, 88
YMT3_PITCHES = YMT3_MAX_MIDI - YMT3_MIN_MIDI + 1
YMT3_DIM = 2 * YMT3_PITCHES  # onset roll + active roll


def token_name(tok: int) -> str:
    if tok == PAD:
        return "PAD"
    if tok == BOS:
        return "BOS"
    if tok == EOS:
        return "EOS"
    if tok == HOPO:
        return "HOPO"
    if tok == TAP:
        return "TAP"
    if SUSTAIN_BASE <= tok < FRET_BASE:
        return f"SUSTAIN_LEN_{SUSTAIN_BINS_SLOTS[tok - SUSTAIN_BASE]}"
    if FRET_BASE <= tok < STEP_BASE:
        return f"FRET_STATE_{tok - FRET_BASE}"
    if STEP_BASE <= tok < VOCAB_SIZE:
        return f"STEP_{tok - STEP_BASE}"
    return f"UNK_{tok}"


# =================================================================================================
# Symbolic notes <-> tokens
# =================================================================================================
@dataclass
class SlotNote:
    slot: int
    state: int
    sus_slots: int = 0
    hopo: bool = False
    tap: bool = False

    @property
    def frets(self) -> tuple[int, ...]:
        return FRET_STATES[self.state]


def frets_to_state(frets: Iterable[int]) -> int:
    """Map any fret set onto the closest of the 15 legal states."""
    fs = tuple(sorted({int(f) for f in frets if 0 <= int(f) <= 4}))
    if not fs:
        return 0
    if fs in _STATE_INDEX:
        return _STATE_INDEX[fs]
    best, best_key = 0, (-1.0, 0.0)
    fset = set(fs)
    for i, st in enumerate(FRET_STATES):
        inter = len(fset & set(st))
        union = len(fset | set(st))
        key = (inter / union, -abs(sum(fs) / len(fs) - sum(st) / len(st)))
        if key > best_key:
            best, best_key = i, key
    return best


def quantize_sustain_slots(slots: float) -> int:
    """Return the nearest SUSTAIN_BINS_SLOTS value (log scale) or 0 when too short to be a sustain."""
    if slots < SUSTAIN_BINS_SLOTS[0]:
        return 0
    lg = math.log(max(slots, 1e-6))
    return int(min(SUSTAIN_BINS_SLOTS, key=lambda b: abs(math.log(b) - lg)))


def slot_notes_to_tokens(notes: Sequence[SlotNote], n_slots: int, *, bos: bool = True, eos: bool = True) -> list[int]:
    """Canonical serialization: ``STEP_k FRET_STATE [SUSTAIN_LEN] [HOPO|TAP]`` per note."""
    toks: list[int] = [BOS] if bos else []
    cur = 0
    first = True
    last_slot = -1
    for n in sorted(notes, key=lambda x: x.slot):
        slot = int(min(max(n.slot, 0), max(0, n_slots - 1)))
        if slot <= last_slot:  # one note-event per slot
            continue
        gap = slot - cur
        while gap > MAX_STEP:
            toks.append(STEP_BASE + MAX_STEP)
            gap -= MAX_STEP
        if gap == 0 and not first:  # cannot happen after dedupe, kept for safety
            continue
        toks.append(STEP_BASE + gap)
        toks.append(FRET_BASE + int(n.state))
        sus = quantize_sustain_slots(n.sus_slots) if n.sus_slots else 0
        if sus:
            toks.append(SUSTAIN_BASE + SUSTAIN_BINS_SLOTS.index(sus))
        single = bool(_STATE_IS_SINGLE[int(n.state)])
        if n.tap and single:
            toks.append(TAP)
        elif n.hopo and single:
            toks.append(HOPO)
        cur = slot
        last_slot = slot
        first = False
    if eos:
        toks.append(EOS)
    return toks


def tokens_to_slot_notes(tokens: Iterable[int], n_slots: int | None = None) -> list[SlotNote]:
    """Tolerant parser (ignores malformed fragments) used for model outputs and round-trip tests."""
    notes: list[SlotNote] = []
    cur = 0
    pending_step = False
    for t in tokens:
        t = int(t)
        if t == EOS:
            break
        if t in (PAD, BOS):
            continue
        if STEP_BASE <= t < VOCAB_SIZE:
            cur += t - STEP_BASE
            pending_step = True
        elif FRET_BASE <= t < STEP_BASE and pending_step:
            if n_slots is not None and cur >= n_slots:
                break
            notes.append(SlotNote(slot=cur, state=t - FRET_BASE))
            pending_step = False
        elif SUSTAIN_BASE <= t < FRET_BASE and notes and not pending_step:
            notes[-1].sus_slots = SUSTAIN_BINS_SLOTS[t - SUSTAIN_BASE]
        elif t == HOPO and notes and not pending_step and _STATE_IS_SINGLE[notes[-1].state]:
            notes[-1].hopo = True
        elif t == TAP and notes and not pending_step and _STATE_IS_SINGLE[notes[-1].state]:
            notes[-1].tap = True
    return notes


def events_to_slot_notes(events: Sequence[dict], slot_times: np.ndarray, end_time: float) -> list[SlotNote]:
    """Quantize parsed Expert chart events (``t, dur, frets, is_sustain, is_hopo, is_tap``) onto a block grid."""
    edges = np.concatenate([np.asarray(slot_times, dtype=np.float64), [float(end_time)]])
    n_slots = len(slot_times)
    out: dict[int, SlotNote] = {}
    for ev in events:
        t = float(ev["t"])
        if t < edges[0] - 1e-6 or t >= edges[-1]:
            continue
        # nearest slot by distance to slot starts
        s = int(np.argmin(np.abs(edges[:-1] - t)))
        s = min(max(s, 0), n_slots - 1)
        if s in out:
            continue
        sus = 0
        if ev.get("is_sustain"):
            e_slot = int(np.argmin(np.abs(edges - (t + float(ev.get("dur", 0.0))))))
            sus = quantize_sustain_slots(e_slot - s)
        out[s] = SlotNote(
            slot=s,
            state=frets_to_state(ev["frets"]),
            sus_slots=sus,
            hopo=bool(ev.get("is_hopo")) and not ev.get("is_tap"),
            tap=bool(ev.get("is_tap")),
        )
    return [out[k] for k in sorted(out)]


# =================================================================================================
# Beat This! grid and block segmentation
# =================================================================================================
@dataclass
class BlockGrid:
    beat_lo: int
    n_beats: int
    time_sig: int
    downbeat_p: int
    slot_times: np.ndarray  # (S,) seconds at the start of every slot
    end_time: float
    bpm: float

    @property
    def n_slots(self) -> int:
        return self.n_beats * SLOTS_PER_BEAT

    @property
    def n_bars(self) -> float:
        return self.n_beats / max(1, self.time_sig)

    def slot_tick(self, slot: int, res: int) -> int:
        b, j = divmod(int(slot), SLOTS_PER_BEAT)
        return int(round((self.beat_lo + b) * res + j * res / SLOTS_PER_BEAT))

    def slot_to_sec(self, slot: int) -> float:
        return float(self.slot_times[min(max(int(slot), 0), self.n_slots - 1)])


def segment_beats_into_blocks(
    n_beat_points: int, downbeat_p: int, time_sig: int, block_bars: int = MAX_BLOCK_BARS
) -> list[tuple[int, int]]:
    """Bar-aligned ``(beat_lo, n_beats)`` windows. A pickup before the first downbeat forms a short block."""
    ts = max(1, int(time_sig))
    n_int = max(0, int(n_beat_points) - 1)  # beat intervals that have a following beat
    if n_int <= 0:
        return []
    block_bars = int(min(max(block_bars, 1), MAX_BLOCK_BARS))
    while block_bars > 1 and block_bars * ts > 64:
        block_bars -= 1
    start = int(downbeat_p) % ts
    blocks: list[tuple[int, int]] = []
    if start > 0:
        blocks.append((0, min(start, n_int)))
    lo = start
    step = ts * block_bars
    while lo < n_int:
        blocks.append((lo, min(step, n_int - lo)))
        lo += step
    return [b for b in blocks if b[1] >= 1]


def build_block_grid(
    beats: Sequence[float], beat_lo: int, n_beats: int, time_sig: int, downbeat_p: int, bpm: float | None = None
) -> BlockGrid:
    b = np.asarray(beats, dtype=np.float64)
    seg = b[beat_lo : beat_lo + n_beats + 1]
    if len(seg) < n_beats + 1:
        raise ValueError("beat window exceeds beat array")
    times = []
    for i in range(n_beats):
        dt = seg[i + 1] - seg[i]
        times.extend(seg[i] + dt * np.arange(SLOTS_PER_BEAT) / SLOTS_PER_BEAT)
    if bpm is None:
        bpm = 60.0 / max(1e-3, float(np.median(np.diff(seg)))) if len(seg) > 1 else 120.0
    return BlockGrid(
        beat_lo=int(beat_lo),
        n_beats=int(n_beats),
        time_sig=int(time_sig),
        downbeat_p=int(downbeat_p),
        slot_times=np.asarray(times, dtype=np.float64),
        end_time=float(seg[-1]),
        bpm=float(bpm),
    )


def grid_index_arrays(grid: BlockGrid) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    s = np.arange(grid.n_slots)
    beat_global = grid.beat_lo + s // SLOTS_PER_BEAT
    slot_in_beat = (s % SLOTS_PER_BEAT).astype(np.int64)
    ts = max(1, grid.time_sig)
    beat_in_bar = np.minimum(((beat_global - grid.downbeat_p) % ts), 7).astype(np.int64)
    bar_global = (beat_global - grid.downbeat_p) // ts
    bar_lo = (grid.beat_lo - grid.downbeat_p) // ts
    bar_idx = np.clip(bar_global - bar_lo, 0, 7).astype(np.int64)
    return slot_in_beat, beat_in_bar, bar_idx


# =================================================================================================
# Features (acoustic stem + YourMT3+ rolls)
# =================================================================================================
@dataclass
class StemFeatures:
    mel: np.ndarray  # (T, 64)
    onset: np.ndarray  # (T,) normalized ~[0, 1]
    rms: np.ndarray  # (T,)
    fps: float

    @property
    def n_frames(self) -> int:
        return int(self.onset.shape[0])


_STEM_MEL_FB_CACHE: dict[tuple[int, int], np.ndarray] = {}
_STEM_HANN_2048: np.ndarray | None = None


def compute_stem_features(mono: np.ndarray, sr: int = 44100, hop: int = 441) -> StemFeatures:
    """Bit-exact fast Mel(64)+onset+RMS extractor (~1.6x faster than calling librosa per-clip, max_diff <= 2e-6)."""
    global _STEM_HANN_2048
    from scipy.fft import rfft
    from scipy.signal.windows import hann

    n_fft = 2048
    half_fft = n_fft // 2
    key = (int(sr), n_fft)
    mel_fb = _STEM_MEL_FB_CACHE.get(key)
    if mel_fb is None:
        import librosa

        mel_fb = librosa.filters.mel(
            sr=sr, n_fft=n_fft, n_mels=64, fmin=65.0, fmax=8000.0
        ).astype(np.float32)
        _STEM_MEL_FB_CACHE[key] = mel_fb
    if _STEM_HANN_2048 is None:
        _STEM_HANN_2048 = hann(n_fft, sym=False).astype(np.float32)

    y = np.asarray(mono, dtype=np.float32)
    if y.size < n_fft:
        y = np.pad(y, (0, n_fft - y.size))
    pk = float(np.max(np.abs(y)))
    if pk > 1e-6:
        y = y * (0.95 / pk)

    # Exact librosa >=0.10 center=True, pad_mode='constant'
    padded = np.pad(y, (half_fft, half_fft), mode="constant")
    n_frames = 1 + (padded.shape[0] - n_fft) // hop
    stride = padded.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        padded, shape=(n_frames, n_fft), strides=(stride * hop, stride)
    )
    rms = np.sqrt(np.mean(frames * frames, axis=1, dtype=np.float64)).astype(np.float32)
    spec = rfft(frames * _STEM_HANN_2048[None, :], axis=1, workers=1)
    power = spec.real * spec.real + spec.imag * spec.imag
    mel = power @ mel_fb.T
    logm = np.log(mel + 1e-6).astype(np.float32)
    mu, sd = float(logm.mean()), float(logm.std() + 1e-6)
    logm_n = np.clip((logm - mu) / sd, -5.0, 5.0)

    # Exact librosa.onset.onset_strength(S=logm.T, sr=sr, hop_length=hop, center=True)
    pad_l = 1 + (n_fft // (2 * max(1, hop)))
    onset = np.zeros(n_frames, dtype=np.float32)
    if n_frames > pad_l:
        diff = np.maximum(0.0, logm[1:] - logm[:-1]).mean(axis=1)
        n_copy = min(diff.shape[0], n_frames - pad_l)
        onset[pad_l : pad_l + n_copy] = diff[:n_copy]
    onset = onset / (float(np.percentile(onset, 99)) + 1e-6) if onset.size else onset
    rms = rms / (float(np.percentile(rms, 99)) + 1e-6) if rms.size else rms
    return StemFeatures(
        mel=logm_n,
        onset=np.clip(onset, 0.0, 2.0),
        rms=np.clip(rms, 0.0, 2.0),
        fps=sr / hop,
    )


def _slot_frame_ranges(grid: BlockGrid, fps: float, n_frames: int) -> tuple[np.ndarray, np.ndarray]:
    edges = np.concatenate([grid.slot_times, [grid.end_time]])
    lo = np.floor(edges[:-1] * fps - 0.5 * 1).astype(np.int64)
    hi = np.ceil(edges[1:] * fps + 0.5).astype(np.int64)
    lo = np.clip(lo, 0, max(0, n_frames - 1))
    hi = np.clip(np.maximum(hi, lo + 1), 1, max(1, n_frames))
    return lo, hi


def slot_acoustic_features(stem: StemFeatures, grid: BlockGrid) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(S, AUDIO_DIM)`` encoder features and ``(S,)`` max-onset envelope per slot."""
    S = grid.n_slots
    feats = np.zeros((S, AUDIO_DIM), dtype=np.float32)
    onset_slot = np.zeros(S, dtype=np.float32)
    if stem.n_frames == 0:
        return feats, onset_slot
    lo, hi = _slot_frame_ranges(grid, stem.fps, stem.n_frames)
    csum = np.concatenate([np.zeros((1, 64), np.float32), np.cumsum(stem.mel, axis=0, dtype=np.float64).astype(np.float32)], axis=0)
    cnt = (hi - lo).astype(np.float32)[:, None]
    feats[:, :64] = (csum[hi] - csum[lo]) / np.maximum(cnt, 1.0)
    for s in range(S):
        a, b = int(lo[s]), int(hi[s])
        onset_slot[s] = float(stem.onset[a:b].max()) if b > a else 0.0
        feats[s, 65] = float(stem.rms[a:b].mean()) if b > a else 0.0
    feats[:, 64] = onset_slot
    return feats, onset_slot


def slot_ymt3_features(ymt3_notes: Sequence[dict] | None, grid: BlockGrid) -> tuple[np.ndarray, bool, np.ndarray]:
    """YourMT3+ notes -> ``(S, YMT3_DIM)`` onset/active rolls, presence flag and per-slot mean onset pitch (NaN if none)."""
    S = grid.n_slots
    roll = np.zeros((S, YMT3_DIM), dtype=np.float32)
    pitch_slot = np.full(S, np.nan, dtype=np.float32)
    if not ymt3_notes:
        return roll, False, pitch_slot
    edges = np.concatenate([grid.slot_times, [grid.end_time]])
    t0, t1 = float(edges[0]), float(edges[-1])
    psum = np.zeros(S, dtype=np.float64)
    pcnt = np.zeros(S, dtype=np.float64)
    for n in ymt3_notes:
        st, en = float(n["start"]), float(n["end"])
        if en < t0 or st >= t1:
            continue
        p = int(n["pitch"])
        if not (YMT3_MIN_MIDI <= p <= YMT3_MAX_MIDI):
            continue
        amp = float(n.get("amp", 0.8))
        pi = p - YMT3_MIN_MIDI
        s_on = int(np.searchsorted(edges, st, side="right") - 1)
        s_off = int(np.searchsorted(edges, en, side="left"))
        s_on_c = min(max(s_on, 0), S - 1)
        if st >= t0:
            roll[s_on_c, pi] = max(roll[s_on_c, pi], amp)
            psum[s_on_c] += p
            pcnt[s_on_c] += 1
        a = max(s_on, 0)
        b = min(max(s_off, a + 1), S)
        roll[a:b, YMT3_PITCHES + pi] = np.maximum(roll[a:b, YMT3_PITCHES + pi], amp)
    m = pcnt > 0
    pitch_slot[m] = (psum[m] / pcnt[m]).astype(np.float32)
    return roll, True, pitch_slot


def make_feature_dict(
    grid: BlockGrid,
    audio: np.ndarray,
    ymt3: np.ndarray,
    ymt3_present: bool,
    ref_tokens: Sequence[int] | None = None,
) -> dict[str, Any]:
    sib, bib, bar = grid_index_arrays(grid)
    d: dict[str, Any] = {
        "audio": audio.astype(np.float32),
        "ymt3": ymt3.astype(np.float32),
        "ymt3_present": bool(ymt3_present),
        "slot_in_beat": sib,
        "beat_in_bar": bib,
        "bar_idx": bar,
        "bpm": float(grid.bpm),
        "n_slots": int(grid.n_slots),
        "ref_tokens": list(ref_tokens) if ref_tokens else [],
    }
    return d


def collate_features(items: Sequence[dict[str, Any]], max_ref: int = 512, device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
    """Pad a list of feature dicts into an encoder batch."""
    B = len(items)
    S = max(int(it["n_slots"]) for it in items)
    R = min(max_ref, max((len(it["ref_tokens"]) for it in items), default=0))
    audio = torch.zeros(B, S, AUDIO_DIM)
    ymt3 = torch.zeros(B, S, YMT3_DIM)
    present = torch.zeros(B, dtype=torch.bool)
    sib = torch.zeros(B, S, dtype=torch.long)
    bib = torch.zeros(B, S, dtype=torch.long)
    bar = torch.zeros(B, S, dtype=torch.long)
    bpm = torch.zeros(B)
    mask = torch.zeros(B, S, dtype=torch.bool)
    ref = torch.zeros(B, R, dtype=torch.long)
    ref_mask = torch.zeros(B, R, dtype=torch.bool)
    n_slots = torch.zeros(B, dtype=torch.long)
    for i, it in enumerate(items):
        n = int(it["n_slots"])
        if it.get("audio") is not None:
            audio[i, :n] = torch.from_numpy(it["audio"][:n])
        ymt3[i, :n] = torch.from_numpy(it["ymt3"][:n])
        present[i] = bool(it["ymt3_present"])
        sib[i, :n] = torch.from_numpy(it["slot_in_beat"][:n])
        bib[i, :n] = torch.from_numpy(it["beat_in_bar"][:n])
        bar[i, :n] = torch.from_numpy(it["bar_idx"][:n])
        bpm[i] = float(it["bpm"])
        mask[i, :n] = True
        n_slots[i] = n
        r = list(it["ref_tokens"])[:R]
        if r:
            ref[i, : len(r)] = torch.tensor(r, dtype=torch.long)
            ref_mask[i, : len(r)] = True
    out = {
        "audio": audio, "ymt3": ymt3, "ymt3_present": present, "slot_in_beat": sib, "beat_in_bar": bib,
        "bar_idx": bar, "bpm": bpm, "enc_mask": mask, "ref_tokens": ref, "ref_mask": ref_mask, "n_slots": n_slots,
    }
    return {k: v.to(device) for k, v in out.items()}


def slot_notes_to_chart_notes(
    notes: Sequence[SlotNote], grid: BlockGrid, res: int = 192
) -> list[dict]:
    """SlotNotes -> renderer note dicts (``tick, t, lanes, len, hopo, tap``).

    ``hopo`` follows the existing renderer convention (emits ``N 5`` = *force flip*), therefore it is set only when
    the desired HOPO state differs from the Clone Hero natural state (single note, different fret, <= 0.36 beat).
    """
    out: list[dict] = []
    ordered = sorted(notes, key=lambda n: n.slot)
    prev_frets: tuple[int, ...] | None = None
    prev_tick: int | None = None
    for i, n in enumerate(ordered):
        tick = grid.slot_tick(n.slot, res)
        nxt_tick = grid.slot_tick(ordered[i + 1].slot, res) if i + 1 < len(ordered) else None
        length = 0
        if n.sus_slots:
            length = int(round(n.sus_slots * res / SLOTS_PER_BEAT))
            if nxt_tick is not None:
                length = min(length, max(0, nxt_tick - tick - res // 12 * 2))
            if length < res // 4:
                length = 0
        frets = list(n.frets)
        natural = (
            len(frets) == 1 and prev_frets is not None and len(prev_frets) == 1 and prev_frets != tuple(frets)
            and prev_tick is not None and (tick - prev_tick) <= int(round(0.36 * res))
        )
        flip = (bool(n.hopo) != natural) and not n.tap and len(frets) == 1
        out.append(
            {
                "tick": tick,
                "t": grid.slot_to_sec(n.slot),
                "lanes": frets,
                "len": length,
                "hopo": bool(flip),
                "tap": bool(n.tap) and len(frets) == 1,
                "hopo_effective": bool(n.hopo) and not n.tap,
                "v12_state": int(n.state),
            }
        )
        prev_frets, prev_tick = tuple(frets), tick
    return out


# =================================================================================================
# Model
# =================================================================================================
@dataclass
class GuitarV12Config:
    d_model: int = 512
    n_heads: int = 8
    enc_layers: int = 3
    dec_layers: int = 8
    ffn_dim: int = 1536
    dropout: float = 0.1
    max_slots: int = 768
    max_tokens: int = 1536
    max_ref_tokens: int = 512
    ymt3_dropout: float = 0.25
    vocab_size: int = VOCAB_SIZE

    def to_dict(self) -> dict:
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (out * self.weight.float()).to(x.dtype)


class SwiGLU(nn.Module):
    def __init__(self, d: int, hidden: int, dropout: float):
        super().__init__()
        self.w12 = nn.Linear(d, 2 * hidden, bias=False)
        self.w3 = nn.Linear(hidden, d, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.drop(self.w3(F.silu(a) * b))


def _split_heads(x: torch.Tensor, h: int) -> torch.Tensor:
    B, T, D = x.shape
    return x.view(B, T, h, D // h).transpose(1, 2)


class SDPAAttention(nn.Module):
    """Multi-head attention built exclusively on ``F.scaled_dot_product_attention`` (+ optional KV-cache)."""

    def __init__(self, d: int, h: int, dropout: float, cross: bool = False):
        super().__init__()
        self.h, self.cross, self.p = h, cross, dropout
        if cross:
            self.q = nn.Linear(d, d, bias=False)
            self.kv = nn.Linear(d, 2 * d, bias=False)
        else:
            self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)

    def kv_from(self, memory: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        k, v = self.kv(memory).chunk(2, dim=-1)
        return _split_heads(k, self.h), _split_heads(v, self.h)

    def forward(
        self,
        x: torch.Tensor,
        *,
        memory: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        causal: bool = False,
        cache: dict | None = None,
        cross_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        p = self.p if self.training else 0.0
        if self.cross:
            q = _split_heads(self.q(x), self.h)
            k, v = cross_kv if cross_kv is not None else self.kv_from(memory)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=p)
        else:
            q, k, v = (_split_heads(t, self.h) for t in self.qkv(x).chunk(3, dim=-1))
            if cache is not None:  # incremental decoding: append to KV cache, attend to all past (no mask needed)
                if "k" in cache:
                    k = torch.cat([cache["k"], k], dim=2)
                    v = torch.cat([cache["v"], v], dim=2)
                cache["k"], cache["v"] = k, v
                y = F.scaled_dot_product_attention(q, k, v)
            else:
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=causal and attn_mask is None, dropout_p=p)
        B, H, T, dh = y.shape
        return self.o(y.transpose(1, 2).reshape(B, T, H * dh))


class EncoderLayer(nn.Module):
    def __init__(self, cfg: GuitarV12Config):
        super().__init__()
        self.n1, self.n2 = RMSNorm(cfg.d_model), RMSNorm(cfg.d_model)
        self.attn = SDPAAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.ffn = SwiGLU(cfg.d_model, cfg.ffn_dim, cfg.dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.n1(x), attn_mask=mask)
        return x + self.ffn(self.n2(x))


class DecoderLayer(nn.Module):
    def __init__(self, cfg: GuitarV12Config):
        super().__init__()
        d = cfg.d_model
        self.n1, self.n2, self.n3 = RMSNorm(d), RMSNorm(d), RMSNorm(d)
        self.self_attn = SDPAAttention(d, cfg.n_heads, cfg.dropout)
        self.cross_attn = SDPAAttention(d, cfg.n_heads, cfg.dropout, cross=True)
        self.ffn = SwiGLU(d, cfg.ffn_dim, cfg.dropout)

    def forward(self, x, memory, mem_mask, cache=None, cross_kv=None):
        x = x + self.self_attn(self.n1(x), causal=cache is None, cache=cache)
        x = x + self.cross_attn(self.n2(x), memory=memory, attn_mask=mem_mask, cross_kv=cross_kv)
        return x + self.ffn(self.n3(x))


def token_slot_positions(tokens: torch.Tensor, max_slots: int) -> torch.Tensor:
    """Cumulative grid slot reached after consuming every token (STEP tokens advance the clock)."""
    is_step = (tokens >= STEP_BASE) & (tokens < VOCAB_SIZE)
    inc = torch.where(is_step, tokens - STEP_BASE, torch.zeros_like(tokens))
    return inc.cumsum(dim=1).clamp(max=max_slots - 1)


class GuitarTransformerV12(nn.Module):
    def __init__(self, cfg: GuitarV12Config | None = None):
        super().__init__()
        self.cfg = cfg or GuitarV12Config()
        c = self.cfg
        d = c.d_model
        self.audio_proj = nn.Linear(AUDIO_DIM, d)
        self.ymt3_proj = nn.Linear(YMT3_DIM, d)
        self.ymt3_absent = nn.Parameter(torch.zeros(d))
        self.slot_pos = nn.Embedding(c.max_slots, d)  # shared by encoder slots and decoder clock
        self.sib_emb = nn.Embedding(12, d)
        self.bib_emb = nn.Embedding(8, d)
        self.bar_emb = nn.Embedding(8, d)
        self.bpm_proj = nn.Linear(1, d)
        self.type_emb = nn.Embedding(2, d)  # 0 = audio slot, 1 = reference token
        self.tok_emb = nn.Embedding(c.vocab_size, d, padding_idx=PAD)
        self.ref_pos = nn.Embedding(c.max_ref_tokens, d)
        self.tok_pos = nn.Embedding(c.max_tokens, d)
        self.enc = nn.ModuleList([EncoderLayer(c) for _ in range(c.enc_layers)])
        self.dec = nn.ModuleList([DecoderLayer(c) for _ in range(c.dec_layers)])
        self.enc_norm, self.dec_norm = RMSNorm(d), RMSNorm(d)
        self.drop = nn.Dropout(c.dropout)
        self.head = nn.Linear(d, c.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # tied
        self.apply(self._init)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def count_params(self) -> dict[str, int]:
        dec = sum(p.numel() for p in self.dec.parameters())
        enc = sum(p.numel() for p in self.enc.parameters())
        return {"decoder": dec, "encoder": enc, "total": sum(p.numel() for p in self.parameters())}

    # ------------------------------------------------------------------ encoder
    def encode(self, f: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.cfg
        audio, ymt3 = f["audio"], f["ymt3"]
        B, S, _ = audio.shape
        present = f["ymt3_present"].clone()
        if self.training and c.ymt3_dropout > 0:  # modality dropout trains the "YourMT3+ missing" path
            present &= torch.rand(B, device=audio.device) >= c.ymt3_dropout
        pf = present.view(B, 1, 1).to(audio.dtype)
        x = self.audio_proj(audio) + pf * self.ymt3_proj(ymt3) + (1 - pf) * self.ymt3_absent
        pos = torch.arange(S, device=audio.device).clamp(max=c.max_slots - 1)
        x = x + self.slot_pos(pos)[None] + self.sib_emb(f["slot_in_beat"]) + self.bib_emb(f["beat_in_bar"]) + self.bar_emb(f["bar_idx"])
        x = x + self.bpm_proj(torch.log2(f["bpm"].clamp(min=20.0) / 120.0).unsqueeze(-1)).unsqueeze(1)
        x = x + self.type_emb.weight[0]
        mask = f["enc_mask"]
        ref = f.get("ref_tokens")
        if ref is not None and ref.shape[1] > 0:
            R = min(ref.shape[1], c.max_ref_tokens)
            r = self.tok_emb(ref[:, :R]) + self.ref_pos(torch.arange(R, device=ref.device))[None] + self.type_emb.weight[1]
            x = torch.cat([x, r], dim=1)
            mask = torch.cat([mask, f["ref_mask"][:, :R]], dim=1)
        am = mask[:, None, None, :]
        x = self.drop(x)
        for layer in self.enc:
            x = layer(x, am)
        return self.enc_norm(x), am

    # ------------------------------------------------------------------ decoder
    def _embed_tokens(self, tokens: torch.Tensor, slots: torch.Tensor, offset: int = 0) -> torch.Tensor:
        T = tokens.shape[1]
        pos = torch.arange(offset, offset + T, device=tokens.device)
        return self.drop(self.tok_emb(tokens) + self.tok_pos(pos)[None] + self.slot_pos(slots))

    def decode(self, tokens: torch.Tensor, memory: torch.Tensor, mem_mask: torch.Tensor) -> torch.Tensor:
        x = self._embed_tokens(tokens, token_slot_positions(tokens, self.cfg.max_slots))
        for layer in self.dec:
            x = layer(x, memory, mem_mask)
        return self.head(self.dec_norm(x))

    def forward(self, feats: dict[str, torch.Tensor], tokens_in: torch.Tensor) -> torch.Tensor:
        memory, am = self.encode(feats)
        return self.decode(tokens_in, memory, am)

    # ------------------------------------------------------------------ incremental decoding
    def init_decode_state(self, memory: torch.Tensor) -> dict[str, Any]:
        return {
            "caches": [dict() for _ in self.dec],
            "cross_kv": [layer.cross_attn.kv_from(memory) for layer in self.dec],
            "pos": 0,
        }

    def decode_step(self, tok: torch.Tensor, slot: torch.Tensor, memory: torch.Tensor, mem_mask: torch.Tensor, state: dict) -> torch.Tensor:
        """One KV-cached step. ``tok`` (N,1), ``slot`` (N,1) -> logits (N, V)."""
        x = self._embed_tokens(tok, slot.clamp(max=self.cfg.max_slots - 1), offset=state["pos"])
        for layer, cache, ckv in zip(self.dec, state["caches"], state["cross_kv"]):
            x = layer(x, memory, mem_mask, cache=cache, cross_kv=ckv)
        state["pos"] += 1
        return self.head(self.dec_norm(x))[:, -1]


def sequence_loss(model: GuitarTransformerV12, feats: dict[str, torch.Tensor], tokens: torch.Tensor, label_smoothing: float = 0.05) -> torch.Tensor:
    """Teacher-forced next-token cross-entropy (PAD ignored)."""
    logits = model(feats, tokens[:, :-1])
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tokens[:, 1:].reshape(-1), ignore_index=PAD, label_smoothing=label_smoothing)


def pad_token_batch(seqs: Sequence[Sequence[int]], max_len: int | None = None) -> torch.Tensor:
    L = max(len(s) for s in seqs)
    if max_len:
        L = min(L, max_len)
    out = torch.zeros(len(seqs), L, dtype=torch.long)
    for i, s in enumerate(seqs):
        full = list(s)
        s = full[:L]
        if len(full) > L:
            s[-1] = EOS
        out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return out


# =================================================================================================
# Grammar-constrained, top-p, KV-cached Best-of-N generation
# =================================================================================================
_SINGLE_TABLE = torch.tensor(_STATE_IS_SINGLE.tolist(), dtype=torch.bool)


def grammar_mask(kind: torch.Tensor, slot: torch.Tensor, n_slots: torch.Tensor, last_single: torch.Tensor) -> torch.Tensor:
    """``(N, V)`` bool mask of legal next tokens given the grammar state."""
    N = kind.shape[0]
    dev = kind.device
    m = torch.zeros(N, VOCAB_SIZE, dtype=torch.bool, device=dev)
    m[:, EOS] = kind != K_STEP
    ks = torch.arange(MAX_STEP + 1, device=dev)
    room = (slot[:, None] + ks[None, :]) <= (n_slots[:, None] - 1)
    step_ok = room & (ks[None, :] >= 1)
    step_ok[:, 0] = kind == K_START
    m[:, STEP_BASE : STEP_BASE + MAX_STEP + 1] = step_ok
    m[:, FRET_BASE : FRET_BASE + NUM_FRET_STATES] = (kind == K_STEP)[:, None]
    m[:, SUSTAIN_BASE:FRET_BASE] = (kind == K_FRET)[:, None]
    flag_ok = ((kind == K_FRET) | (kind == K_SUS)) & last_single
    m[:, HOPO] = flag_ok
    m[:, TAP] = flag_ok
    return m


def _advance_grammar(kind, slot, last_single, tok):
    is_step = (tok >= STEP_BASE) & (tok < VOCAB_SIZE)
    is_fret = (tok >= FRET_BASE) & (tok < STEP_BASE)
    is_sus = (tok >= SUSTAIN_BASE) & (tok < FRET_BASE)
    is_flag = (tok == HOPO) | (tok == TAP)
    slot = slot + torch.where(is_step, tok - STEP_BASE, torch.zeros_like(tok))
    new_kind = kind.clone()
    new_kind[is_step] = K_STEP
    new_kind[is_fret] = K_FRET
    new_kind[is_sus] = K_SUS
    new_kind[is_flag] = K_FLAG
    table = _SINGLE_TABLE.to(tok.device)
    fidx = (tok - FRET_BASE).clamp(0, NUM_FRET_STATES - 1)
    last_single = torch.where(is_fret, table[fidx], last_single)
    return new_kind, slot, last_single


def _top_p_sample(logits: torch.Tensor, top_p: float, temperature: float, generator: torch.Generator | None) -> torch.Tensor:
    probs = F.softmax(logits / max(temperature, 1e-4), dim=-1)
    sp, si = probs.sort(dim=-1, descending=True)
    cum = sp.cumsum(-1)
    drop = (cum - sp) > top_p
    sp = sp.masked_fill(drop, 0.0)
    sp = sp / sp.sum(-1, keepdim=True).clamp(min=1e-12)
    choice = torch.multinomial(sp, 1, generator=generator)
    return si.gather(-1, choice).squeeze(-1)


@torch.no_grad()
def generate_candidates(
    model: GuitarTransformerV12,
    feats: dict[str, torch.Tensor],
    n_candidates: int = 8,
    *,
    top_p: float = 0.92,
    temperature: float = 0.9,
    greedy_first: bool = True,
    max_new_tokens: int | None = None,
    generator: torch.Generator | None = None,
) -> list[list[int]]:
    """Generate N candidates for ONE block (batch size 1) in parallel in a single batched KV-cached decode.

    The encoder runs once; memory and cross-attention K/V are expanded N times. Candidate 0 is greedy when
    ``greedy_first`` (a deterministic anchor), the rest are nucleus (top-p) samples.
    """
    was_training = model.training
    model.eval()
    dev = feats["audio"].device
    assert feats["audio"].shape[0] == 1, "generate_candidates expects one block at a time"
    N = int(n_candidates)
    memory, am = model.encode(feats)
    memory = memory.expand(N, -1, -1).contiguous()
    am = am.expand(N, -1, -1, -1).contiguous()
    n_slots = feats["n_slots"].expand(N).clone().to(dev)
    n_max = int(n_slots.max())
    cap = int(min(model.cfg.max_tokens - 1, max_new_tokens if max_new_tokens is not None else 4 * n_max + 2))
    state = model.init_decode_state(memory)
    tok = torch.full((N, 1), BOS, dtype=torch.long, device=dev)
    kind = torch.full((N,), K_START, dtype=torch.long, device=dev)
    slot = torch.zeros(N, dtype=torch.long, device=dev)
    last_single = torch.zeros(N, dtype=torch.bool, device=dev)
    done = torch.zeros(N, dtype=torch.bool, device=dev)
    out = torch.zeros(N, cap, dtype=torch.long, device=dev)
    for i in range(cap):
        logits = model.decode_step(tok, slot[:, None], memory, am, state).float()
        mask = grammar_mask(kind, slot, n_slots, last_single)
        if i == cap - 1:  # force termination
            mask = torch.zeros_like(mask)
            mask[:, EOS] = kind != K_STEP
            mask[:, FRET_BASE] |= kind == K_STEP
        logits = logits.masked_fill(~mask, float("-inf"))
        nxt = _top_p_sample(logits, top_p, temperature, generator)
        if greedy_first:
            nxt[0] = logits[0].argmax()
        nxt = torch.where(done, torch.full_like(nxt, PAD), nxt)
        out[:, i] = nxt
        done = done | (nxt == EOS)
        kind, slot, last_single = _advance_grammar(kind, slot, last_single, nxt.clamp(min=0))
        tok = torch.where(done, torch.full_like(nxt, PAD), nxt)[:, None]
        if bool(done.all()):
            break
    model.train(was_training)
    res = []
    for row in out.tolist():
        seq = []
        for t in row:
            if t == PAD:
                break
            seq.append(t)
            if t == EOS:
                break
        res.append(seq)
    return res


# =================================================================================================
# Checkpoints
# =================================================================================================
def save_guitar_v12_checkpoint(model: GuitarTransformerV12, path: str | Path, extra: dict | None = None) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": model.cfg.to_dict(), "model": model.state_dict(), "extra": extra or {}}, str(path))


def load_guitar_v12_model(path: str | Path, device: str | torch.device = "cpu") -> GuitarTransformerV12:
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    model = GuitarTransformerV12(GuitarV12Config(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()
