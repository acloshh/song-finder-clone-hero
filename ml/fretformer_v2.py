"""Fretformer 2 (ONNX) autoregressive 5-fret Guitar transcriber (faithful Python port of dvar0/autochart)."""
from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Optional

import librosa
import numpy as np
import onnxruntime as ort

from config import ML_ROOT, SAMPLE_RATE
from device_utils import get_ort_providers
from v8_limits import make_safe_ort_session

FRETFORMER_DIR = ML_ROOT / "models" / "fretformer_v2"

FF_SR = 22050
FF_HOP = 512
FF_FRAME_DUR = FF_HOP / float(FF_SR)
FF_FRAMES_PER_BEAT = 32
FF_CHANNEL_ORDER = ("full", "drums", "bass", "vocals", "guitar", "other")

# Event-stream vocabulary (exact parity with fretformer-v2/manifest.json)
TICKS_PER_BEAT = 48
SUSTAIN_BUCKET_TICKS = (12, 24, 36, 48, 72, 96, 144, 192, 288, 384, 576, 768)
DIFFICULTY_NAMES = ("expert", "hard", "medium", "easy")

PAD_TOKEN = 0
BOS_TOKEN = 1
EOS_TOKEN = 2
BEAT_TOKEN = 3
DIFF_BASE = 4         # 4..7
POS_BASE = 8          # 8..55 (48 positions/beat)
NOTE_BASE = 56        # 56..86 (5-fret bitmap 1..31)
OPEN_TOKEN = 87
MOD_HOPO_TOKEN = 88
MOD_TAP_TOKEN = 89
SUS_BASE = 90         # 90..101
INTENSITY_BASE = 102  # 102..109
DESC_BASE = 110       # 110..149 (5 knobs x 8 bins)
N_DESCRIPTORS = 5
DESC_BIN_COUNT = 8
DESC_AUTO_BIN = 7

SOLO_FLAG_OFF = 150
SOLO_FLAG_ON = 151
SOLO_START_TOKEN = 152
SOLO_END_TOKEN = 153
SECTION_FLAG_OFF = 154
SECTION_FLAG_ON = 155
SECTION_BASE = 156
SECTION_TYPES = (
    "intro", "verse", "build", "chorus", "bridge",
    "solo", "breakdown", "drop", "instrumental", "outro", "other",
)


def is_fretformer_available(model_dir: Path = FRETFORMER_DIR) -> bool:
    req = (
        "transcriber_mel_fp32.onnx",
        "encoder_fp32.onnx",
        "decoder_step_fp32.onnx",
        "prefix_tables.npz",
    )
    return all((model_dir / f).is_file() for f in req)


def _to_mono_22k(audio: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2:
        mono = 0.5 * (arr[0] + arr[1]) if arr.shape[0] == 2 else arr.mean(axis=1)
    else:
        mono = arr
    if sr != FF_SR:
        mono = librosa.resample(mono, orig_sr=sr, target_sr=FF_SR, res_type="soxr_hq")
    return np.ascontiguousarray(mono, dtype=np.float32)


def _beat_mel_windows_vectorized(mel_80_t: np.ndarray, beat_times: np.ndarray) -> np.ndarray:
    """Exact parity with buildBeatMel.mjs::beatMelWindowsForChannel -> (n_beats, 80, 32) float32."""
    n_mels, n_frames = mel_80_t.shape
    n_beats = len(beat_times) - 1
    offsets = (np.arange(FF_FRAMES_PER_BEAT, dtype=np.float64) + 0.5) / FF_FRAMES_PER_BEAT  # (32,)
    starts = beat_times[:-1, None]  # (n_beats, 1)
    spans = (beat_times[1:] - beat_times[:-1])[:, None]  # (n_beats, 1)
    f = (starts + spans * offsets[None, :]) / FF_FRAME_DUR  # (n_beats, 32)
    idx0_raw = np.floor(f).astype(np.int64)
    idx0 = np.clip(idx0_raw, 0, n_frames - 1)
    idx1 = np.clip(idx0 + 1, 0, n_frames - 1)
    frac = (f - idx0_raw).astype(np.float32)  # (n_beats, 32)
    w0 = (1.0 - frac)[:, None, :]  # (n_beats, 1, 32)
    w1 = frac[:, None, :]
    # mel_80_t[:, idx0] -> (80, n_beats, 32) -> transpose to (n_beats, 80, 32)
    v0 = np.transpose(mel_80_t[:, idx0], (1, 0, 2))
    v1 = np.transpose(mel_80_t[:, idx1], (1, 0, 2))
    return (v0 * w0 + v1 * w1).astype(np.float32, copy=False)


class FretformerV2:
    """Self-contained ONNX runner for Fretformer 2 (6-stem beat-aligned autoregressive Guitar Transformer)."""

    def __init__(self, model_dir: Path = FRETFORMER_DIR, providers: Optional[list[str]] = None):
        self.model_dir = Path(model_dir)
        prov = providers or get_ort_providers()
        self.mel_sess = make_safe_ort_session(self.model_dir / "transcriber_mel_fp32.onnx", prov)
        self.enc_sess = make_safe_ort_session(self.model_dir / "encoder_fp32.onnx", prov)
        self.dec_sess = make_safe_ort_session(self.model_dir / "decoder_step_fp32.onnx", prov)
        with np.load(self.model_dir / "prefix_tables.npz") as z:
            self.desc_tables = [z[f"descriptor_embedding_{k}"].astype(np.float32) for k in range(N_DESCRIPTORS)]
        self.n_layers = 10
        self.n_head = 8
        self.head_dim = 64
        self.d_model = 512
        self.max_beats = 1280
        self.max_tokens = 8192

    def _compute_prefix_bias(self, bins: list[int]) -> np.ndarray:
        bias = np.zeros((1, self.d_model), dtype=np.float32)
        for k in range(N_DESCRIPTORS):
            b = int(bins[k]) if k < len(bins) else DESC_AUTO_BIN
            b = max(0, min(DESC_BIN_COUNT - 1, b))
            bias[0] += self.desc_tables[k][b]
        return bias

    def build_beat_mel(
        self,
        stems_mono_22k: dict[str, np.ndarray],
        beat_times: np.ndarray,
        audio_duration: Optional[float] = None,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Compute normalized (1, n_beats, 6, 80, 32) beat_mel and (1, n_beats) bool beat_mask."""
        common_len = max(len(stems_mono_22k[c]) for c in FF_CHANNEL_ORDER)
        mels: dict[str, np.ndarray] = {}
        ref_db = -1e9
        min_frames = 10**9
        for name in FF_CHANNEL_ORDER:
            wav = stems_mono_22k[name]
            if len(wav) < common_len:
                wav = np.pad(wav, (0, common_len - len(wav)), mode="constant")
            mel_db = self.mel_sess.run(["mel_db"], {"wav": wav.astype(np.float32, copy=False)})[0]
            mels[name] = mel_db
            mx = float(np.max(mel_db))
            if mx > ref_db:
                ref_db = mx
            if mel_db.shape[1] < min_frames:
                min_frames = mel_db.shape[1]

        bt = np.asarray(beat_times, dtype=np.float64)
        n_beats = len(bt) - 1
        if audio_duration is not None and np.isfinite(audio_duration):
            capped = int(np.sum(bt[1:] <= float(audio_duration)))
            if capped < n_beats:
                n_beats = capped
        n_beats = min(n_beats, self.max_beats)
        if n_beats < 1:
            raise ValueError(f"FretformerV2: n_beats < 1 (beats={len(bt)}, dur={audio_duration})")
        bt_clip = bt[: n_beats + 1]

        beat_mel = np.empty((1, n_beats, len(FF_CHANNEL_ORDER), 80, FF_FRAMES_PER_BEAT), dtype=np.float32)
        for ci, name in enumerate(FF_CHANNEL_ORDER):
            m = mels[name][:, :min_frames] - ref_db
            m = (np.clip(m, -80.0, 0.0) + 40.0) / 40.0
            beat_mel[0, :, ci, :, :] = _beat_mel_windows_vectorized(m.astype(np.float32, copy=False), bt_clip)
        beat_mask = np.ones((1, n_beats), dtype=bool)
        return beat_mel, beat_mask, n_beats

    def encode(self, beat_mel: np.ndarray, beat_mask: np.ndarray) -> dict[str, np.ndarray]:
        aligned_memory, cross_k, cross_v, mem_invalid = self.enc_sess.run(
            ["aligned_memory", "cross_k", "cross_v", "mem_invalid"],
            {"beat_mel": beat_mel, "beat_mask": beat_mask},
        )
        return {
            "aligned_memory": aligned_memory,
            "cross_k": cross_k,
            "cross_v": cross_v,
            "mem_invalid": mem_invalid,
        }

    def generate_tokens(
        self,
        enc_ctx: dict[str, np.ndarray],
        n_beats: int,
        difficulty: str = "expert",
        knob_bins: Optional[list[int]] = None,
        solos: bool = True,
        guidance_scale: float = 1.0,
        temperature: float = 0.0,
        top_p: float = 0.9,
        seed: int = 42,
        max_tokens: Optional[int] = None,
    ) -> list[int]:
        """Autoregressive decoding matching transcribe.mjs (greedy when temperature <= 0)."""
        diff_idx = DIFFICULTY_NAMES.index(difficulty.lower())
        bins = list(knob_bins) if knob_bins is not None else [DESC_AUTO_BIN] * N_DESCRIPTORS
        while len(bins) < N_DESCRIPTORS:
            bins.append(DESC_AUTO_BIN)

        solo_flag = SOLO_FLAG_ON if solos else SOLO_FLAG_OFF
        cond_prefix = (
            [BOS_TOKEN, DIFF_BASE + diff_idx]
            + [DESC_BASE + k * DESC_BIN_COUNT + bins[k] for k in range(N_DESCRIPTORS)]
            + [solo_flag, SECTION_FLAG_ON]
        )
        cond_bias = self._compute_prefix_bias(bins)

        any_knob_set = any(b != DESC_AUTO_BIN for b in bins)
        use_cfg = bool(any_knob_set and guidance_scale != 1.0)
        if use_cfg:
            uncond_bins = [DESC_AUTO_BIN] * N_DESCRIPTORS
            uncond_prefix = (
                [BOS_TOKEN, DIFF_BASE + diff_idx]
                + [DESC_BASE + k * DESC_BIN_COUNT + DESC_AUTO_BIN for k in range(N_DESCRIPTORS)]
                + [solo_flag, SECTION_FLAG_ON]
            )
            uncond_bias = self._compute_prefix_bias(uncond_bins)
            batch_bias = np.concatenate([cond_bias, uncond_bias], axis=0)  # (2, 512)
            past_k = np.zeros((self.n_layers, 2, self.n_head, 0, self.head_dim), dtype=np.float32)
            past_v = np.zeros((self.n_layers, 2, self.n_head, 0, self.head_dim), dtype=np.float32)
        else:
            past_k = np.zeros((self.n_layers, 1, self.n_head, 0, self.head_dim), dtype=np.float32)
            past_v = np.zeros((self.n_layers, 1, self.n_head, 0, self.head_dim), dtype=np.float32)

        rng = np.random.default_rng(seed) if temperature > 0.0 else None
        tokens = list(cond_prefix)
        prefix_len = len(cond_prefix)
        limit = min(self.max_tokens, max_tokens or self.max_tokens)
        beats_emitted = 0
        next_tok = 0

        aligned_mem = enc_ctx["aligned_memory"]
        cross_k = enc_ctx["cross_k"]
        cross_v = enc_ctx["cross_v"]
        mem_invalid = enc_ctx["mem_invalid"]

        for step in range(limit):
            beat_idx = min(max(beats_emitted - 1, 0), max(n_beats - 1, 0))
            if use_cfg:
                c_tok = cond_prefix[step] if step < prefix_len else next_tok
                u_tok = uncond_prefix[step] if step < prefix_len else next_tok
                feeds = {
                    "token_id": np.array([c_tok, u_tok], dtype=np.int64),
                    "step_id": np.array([step, step], dtype=np.int64),
                    "beat_idx": np.array([beat_idx, beat_idx], dtype=np.int64),
                    "aligned_memory": aligned_mem,
                    "prefix_bias": batch_bias,
                    "cross_k": cross_k,
                    "cross_v": cross_v,
                    "mem_invalid": mem_invalid,
                    "past_self_k": past_k,
                    "past_self_v": past_v,
                }
                logits, past_k, past_v = self.dec_sess.run(
                    ["logits", "present_self_k", "present_self_v"], feeds
                )
                if step < prefix_len - 1:
                    continue
                lg = logits[1] + float(guidance_scale) * (logits[0] - logits[1])
            else:
                tok = cond_prefix[step] if step < prefix_len else next_tok
                feeds = {
                    "token_id": np.array([tok], dtype=np.int64),
                    "step_id": np.array([step], dtype=np.int64),
                    "beat_idx": np.array([beat_idx], dtype=np.int64),
                    "aligned_memory": aligned_mem,
                    "prefix_bias": cond_bias,
                    "cross_k": cross_k,
                    "cross_v": cross_v,
                    "mem_invalid": mem_invalid,
                    "past_self_k": past_k,
                    "past_self_v": past_v,
                }
                logits, past_k, past_v = self.dec_sess.run(
                    ["logits", "present_self_k", "present_self_v"], feeds
                )
                if step < prefix_len - 1:
                    continue
                lg = logits[0].copy()

            lg[PAD_TOKEN] = -np.inf
            lg[BOS_TOKEN] = -np.inf
            if beats_emitted >= n_beats:
                lg[BEAT_TOKEN] = -np.inf
            else:
                lg[EOS_TOKEN] = -np.inf

            if temperature <= 0.0:
                sampled = int(np.argmax(lg))
            else:
                scaled = lg / max(float(temperature), 1e-6)
                scaled -= np.max(scaled[np.isfinite(scaled)])
                probs = np.where(np.isfinite(scaled), np.exp(scaled), 0.0).astype(np.float64)
                s_p = probs.sum()
                if s_p <= 0:
                    sampled = int(np.argmax(lg))
                else:
                    probs /= s_p
                    if 0.0 < top_p < 1.0:
                        order = np.argsort(-probs)
                        csum = np.cumsum(probs[order])
                        keep = np.concatenate([[True], csum[:-1] < top_p])
                        idx_k = order[keep]
                        p_k = probs[idx_k]
                        p_k /= p_k.sum()
                        sampled = int(rng.choice(idx_k, p=p_k))
                    else:
                        sampled = int(rng.choice(len(probs), p=probs))

            tokens.append(sampled)
            next_tok = sampled
            if sampled == BEAT_TOKEN:
                beats_emitted += 1
            elif sampled == EOS_TOKEN:
                break

        return tokens

    def transcribe_stems(
        self,
        stems_44k: dict[str, np.ndarray],
        full_44k: np.ndarray,
        beat_times: list[float] | np.ndarray,
        audio_duration: Optional[float] = None,
        difficulties: tuple[str, ...] = ("expert",),
        knob_bins: Optional[list[int]] = None,
        guidance_scale: float = 1.0,
        temperature: float = 0.0,
        top_p: float = 0.9,
        sr: int = SAMPLE_RATE,
        res: int = 192,
    ) -> dict[str, dict]:
        """Run full Fretformer 2 encoding ONCE and decode requested difficulties into CH note dicts + solos + sections."""
        bt = np.asarray(beat_times, dtype=np.float64)
        # Ensure beat grid covers the song with at least 2 beats
        if len(bt) < 2:
            raise ValueError("FretformerV2 requires at least 2 beats")

        # Fold piano into other at waveform level (exact parity with manifest.json::stemFold)
        other_wav = stems_44k.get("other")
        piano_wav = stems_44k.get("piano")
        if other_wav is not None and piano_wav is not None:
            n_m = min(other_wav.shape[-1], piano_wav.shape[-1])
            other_folded = other_wav[..., :n_m] + piano_wav[..., :n_m]
        else:
            other_folded = other_wav if other_wav is not None else (piano_wav if piano_wav is not None else np.zeros_like(full_44k))

        guitar_wav = stems_44k.get("guitar")
        if guitar_wav is None:
            guitar_wav = other_folded

        stems_22k = {
            "full": _to_mono_22k(full_44k, sr=sr),
            "drums": _to_mono_22k(stems_44k["drums"], sr=sr),
            "bass": _to_mono_22k(stems_44k["bass"], sr=sr),
            "vocals": _to_mono_22k(stems_44k["vocals"], sr=sr),
            "guitar": _to_mono_22k(guitar_wav, sr=sr),
            "other": _to_mono_22k(other_folded, sr=sr),
        }
        beat_mel, beat_mask, n_beats = self.build_beat_mel(stems_22k, bt, audio_duration=audio_duration)
        enc_ctx = self.encode(beat_mel, beat_mask)

        results: dict[str, dict] = {}
        for diff in difficulties:
            t0 = time.perf_counter()
            toks = self.generate_tokens(
                enc_ctx,
                n_beats=n_beats,
                difficulty=diff,
                knob_bins=knob_bins,
                solos=True,
                guidance_scale=guidance_scale,
                temperature=temperature,
                top_p=top_p,
            )
            events = decode_fretformer_tokens(toks)
            solos, sections = decode_fretformer_structure(toks)
            notes = events_to_ch_notes(events, bt[: n_beats + 1], res=res)
            results[diff] = {
                "notes": notes,
                "solos": solos,
                "sections": sections,
                "tokens": toks,
                "n_beats": n_beats,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }
        return results


def decode_fretformer_tokens(tokens: list[int]) -> list[dict]:
    """Exact port of chartEventStream.mjs::decodeTokens."""
    events: list[dict] = []
    beat = -1
    pending_pos: Optional[int] = None
    pending_hopo = False
    pending_tap = False

    for raw in tokens:
        tok = int(raw)
        if tok == PAD_TOKEN or tok == BOS_TOKEN or (DIFF_BASE <= tok < POS_BASE) or tok >= INTENSITY_BASE:
            continue
        if tok == EOS_TOKEN:
            break
        if tok == BEAT_TOKEN:
            pending_pos = None
            pending_hopo = False
            pending_tap = False
            beat += 1
            continue
        if POS_BASE <= tok < NOTE_BASE:
            pending_pos = tok - POS_BASE
            continue
        if tok == MOD_HOPO_TOKEN:
            pending_hopo = True
            continue
        if tok == MOD_TAP_TOKEN:
            pending_tap = True
            continue
        if NOTE_BASE <= tok <= OPEN_TOKEN:
            if pending_pos is None:
                continue
            is_open = tok == OPEN_TOKEN
            events.append({
                "beat": max(beat, 0),
                "tick": pending_pos,
                "bitmap": 0 if is_open else (tok - NOTE_BASE + 1),
                "is_open": is_open,
                "is_hopo": pending_hopo,
                "is_tap": pending_tap,
                "sustain_ticks": 0,
            })
            pending_pos = None
            pending_hopo = False
            pending_tap = False
            continue
        if SUS_BASE <= tok < INTENSITY_BASE:
            if events and events[-1]["sustain_ticks"] == 0:
                events[-1]["sustain_ticks"] = SUSTAIN_BUCKET_TICKS[tok - SUS_BASE]
            continue
    return events


def decode_fretformer_structure(tokens: list[int]) -> tuple[list[tuple[int, Optional[int]]], list[tuple[int, str]]]:
    """Exact port of chartEventStream.mjs::decodeStructure."""
    solos: list[tuple[int, Optional[int]]] = []
    sections: list[tuple[int, str]] = []
    beat = -1
    open_start: Optional[int] = None
    n_sec = len(SECTION_TYPES)
    for raw in tokens:
        tok = int(raw)
        if tok == EOS_TOKEN:
            break
        if tok == BEAT_TOKEN:
            beat += 1
        elif tok == SOLO_START_TOKEN and open_start is None:
            open_start = max(beat, 0)
        elif tok == SOLO_END_TOKEN and open_start is not None:
            solos.append((open_start, max(beat, open_start + 1)))
            open_start = None
        elif SECTION_BASE <= tok < SECTION_BASE + n_sec:
            sections.append((max(beat, 0), SECTION_TYPES[tok - SECTION_BASE]))
    if open_start is not None:
        solos.append((open_start, None))
    return solos, sections


def _beat_pos_to_sec(beat_pos: float, beat_times: np.ndarray) -> float:
    last = len(beat_times) - 1
    if beat_pos <= 0.0:
        return float(beat_times[0])
    if beat_pos >= last:
        if last >= 1:
            step = float(beat_times[last] - beat_times[last - 1])
            return float(beat_times[last] + (beat_pos - last) * step)
        return float(beat_times[last])
    i = int(beat_pos)
    frac = beat_pos - i
    return float(beat_times[i] + frac * (beat_times[i + 1] - beat_times[i]))


def events_to_ch_notes(events: list[dict], beat_times: np.ndarray, res: int = 192) -> list[dict]:
    """Convert Fretformer stream events to CH Buscador note dicts ({tick, t, frets, dur, sustain, hopo, tap})."""
    ordered = sorted(events, key=lambda e: (e["beat"], e["tick"]))
    scale = res / float(TICKS_PER_BEAT)
    notes: list[dict] = []
    for ev in ordered:
        g_tick = ev["beat"] * TICKS_PER_BEAT + ev["tick"]
        abs_tick = int(round(g_tick * scale))
        sus_ticks = int(round(ev["sustain_ticks"] * scale))
        beat_pos = g_tick / float(TICKS_PER_BEAT)
        t_sec = _beat_pos_to_sec(beat_pos, beat_times)
        if sus_ticks > 0:
            end_pos = (g_tick + ev["sustain_ticks"]) / float(TICKS_PER_BEAT)
            dur_sec = max(0.0, _beat_pos_to_sec(end_pos, beat_times) - t_sec)
        else:
            dur_sec = 0.0
        if ev["is_open"]:
            frets = (7,)
        else:
            frets = tuple(f for f in range(5) if ev["bitmap"] & (1 << f))
        if not frets:
            continue
        notes.append({
            "tick": abs_tick,
            "t": t_sec,
            "lanes": list(frets),
            "frets": frets,
            "len": sus_ticks,
            "sustain": sus_ticks,
            "dur": dur_sec,
            "is_chord": len(frets) >= 2,
            "is_sustain": sus_ticks > 0,
            "hopo": bool(ev["is_hopo"]),
            "tap": bool(ev["is_tap"]),
        })
    return notes
