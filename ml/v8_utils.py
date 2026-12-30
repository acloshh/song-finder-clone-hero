"""Shared Linux-safe loaders, CQT tom feature extractor, and V8 evaluation helpers."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import librosa
import numpy as np

from chart_builder import decode_audio_bytes_ffmpeg, decode_audio_ffmpeg, normalize_loudness_stereo
from config import FPS, HOP_LENGTH, NUM_CLASSES, SAMPLE_RATE, resolve_manifest_path
from guitar_midi_parser import parse_chart_guitar, parse_guitar_from_sng_bytes, parse_rock_band_guitar
from midi_parser import parse_chart_drums, parse_drums_from_sng_bytes, parse_rock_band_drums
from sng_format import read_sng

AUDIO_ANY_RE = re.compile(r"\.(ogg|opus|mp3|wav|flac)$", re.IGNORECASE)
IGNORED_AUDIO_RE = re.compile(r"^(preview|crowd)\.", re.IGNORECASE)

TOM_CQT_FMIN = 36.70809598967594  # D1 (~36.7 Hz)
TOM_CQT_BPO = 24
TOM_CQT_N_BINS = 96  # 4 octaves: 36.7 Hz -> 1174.7 Hz
TOM_CQT_CHANNELS = ("toms", "kick", "snare")


def load_stereo_mix(paths: list[Path], target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Decode and sum multiple audio stem files into a single (2, N) float32 stereo mix."""
    stems = [decode_audio_ffmpeg(p, target_sr=target_sr) for p in paths if Path(p).is_file()]
    if not stems:
        return np.zeros((2, 0), dtype=np.float32)
    n_max = max(x.shape[1] for x in stems)
    mix = np.zeros((2, n_max), dtype=np.float32)
    for x in stems:
        mix[:, : x.shape[1]] += x
    return mix


def load_folder_mix_linux(song_dir: Path, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    files = sorted(
        [f for f in song_dir.iterdir() if f.is_file() and AUDIO_ANY_RE.search(f.name) and not IGNORED_AUDIO_RE.match(f.name)],
        key=lambda p: p.name.lower(),
    )
    non_song = [f for f in files if f.name.lower() != "song.ogg"]
    chosen = non_song if len(non_song) >= 2 else files
    return load_stereo_mix(chosen, target_sr=target_sr)


def load_song_mix_linux(s: dict[str, Any], target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Load full-song stereo mix normalized to -13.5 LUFS, translating Windows manifest paths on Linux."""
    is_sng = bool(s.get("is_community") or s.get("chart_format") == "sng")
    if is_sng and s.get("sng_path"):
        sng_p = resolve_manifest_path(s["sng_path"])
        sng = read_sng(sng_p.read_bytes())
        by_low = {f["name"].lower(): f for f in sng.get("files", []) if AUDIO_ANY_RE.search(f["name"])}
        all_f = [v for k, v in by_low.items() if not IGNORED_AUDIO_RE.match(k)]
        non_song = [f for f in all_f if f["name"].lower() != "song.ogg"]
        chosen = non_song if len(non_song) >= 2 else all_f
        stems = [
            decode_audio_bytes_ffmpeg(f["data"], ext=Path(f["name"]).suffix or ".ogg", target_sr=target_sr)
            for f in chosen
        ]
        n_max = max((x.shape[1] for x in stems), default=0)
        mix = np.zeros((2, n_max), dtype=np.float32)
        for x in stems:
            mix[:, : x.shape[1]] += x
        return normalize_loudness_stereo(mix, sr=target_sr)

    if s.get("drum_stems") or s.get("accomp_stems"):
        mix_paths = [resolve_manifest_path(p) for p in s.get("drum_stems", [])] + [
            resolve_manifest_path(p)
            for p in s.get("accomp_stems", [])
            if resolve_manifest_path(p).name.lower() != "song.ogg"
        ]
        mix_paths = [p for p in mix_paths if p.is_file()]
        if mix_paths:
            return normalize_loudness_stereo(load_stereo_mix(mix_paths, target_sr=target_sr), sr=target_sr)

    return normalize_loudness_stereo(
        load_folder_mix_linux(resolve_manifest_path(s["song_dir"]), target_sr=target_sr),
        sr=target_sr,
    )


def parse_song_refs_linux(s: dict[str, Any]) -> tuple[list[list[float]] | None, list[dict] | None, dict | None, dict | None]:
    """Parse Pro Drums and Guitar ground-truth references using Linux-resolved manifest paths."""
    delay = float(s.get("delay_sec", 0.0))
    is_sng = bool(s.get("is_community") or s.get("chart_format") == "sng")
    pd = None
    pg = None
    if is_sng and s.get("sng_path"):
        sng = read_sng(resolve_manifest_path(s["sng_path"]).read_bytes())
        try:
            pd = parse_drums_from_sng_bytes(sng, delay_sec=delay)
        except Exception:
            pd = None
        try:
            pg = parse_guitar_from_sng_bytes(sng, delay_sec=delay)
        except Exception:
            pg = None
    elif s.get("chart_format") == "chart" and s.get("chart_path"):
        cp = resolve_manifest_path(s["chart_path"])
        try:
            pd = parse_chart_drums(cp, delay_sec=delay)
        except Exception:
            pd = None
        try:
            pg = parse_chart_guitar(cp, delay_sec=delay)
        except Exception:
            pg = None
    elif s.get("midi_path"):
        mp = resolve_manifest_path(s["midi_path"])
        try:
            pd = parse_rock_band_drums(mp, delay_sec=delay)
        except Exception:
            pd = None
        try:
            pg = parse_rock_band_guitar(mp, delay_sec=delay)
        except Exception:
            pg = None

    drum_refs = None
    if pd is not None and pd.get("events"):
        drum_refs = [[round(float(t), 5) for t, c in pd["events"] if c == ci] for ci in range(NUM_CLASSES)]

    guitar_refs = None
    if pg is not None and pg.get("events"):
        guitar_refs = [
            {
                "t": round(float(ev["t"]), 5),
                "dur": round(float(ev.get("dur", 0.0)), 5),
                "frets": [int(f) for f in ev["frets"]],
                "is_chord": bool(ev.get("is_chord")),
                "is_sustain": bool(ev.get("is_sustain")),
            }
            for ev in pg["events"]
        ]
    return drum_refs, guitar_refs, pd, pg


_TOM_CQ_FB_CACHE: dict[tuple[int, int], np.ndarray] = {}


def _get_tom_cq_filterbank(n_fft: int = 4096, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Cached (n_fft//2+1, 96) triangular log-frequency CQ filterbank (36.7 Hz -> 1174.7 Hz, 24 bins/oct)."""
    key = (int(n_fft), int(sr))
    fb = _TOM_CQ_FB_CACHE.get(key)
    if fb is not None:
        return fb
    freqs = np.fft.rfftfreq(n_fft, 1.0 / float(sr))
    centers = TOM_CQT_FMIN * (2.0 ** (np.arange(TOM_CQT_N_BINS, dtype=np.float64) / float(TOM_CQT_BPO)))
    fb = np.zeros((len(freqs), TOM_CQT_N_BINS), dtype=np.float32)
    step = 2.0 ** (1.0 / float(TOM_CQT_BPO))
    min_bw = (float(sr) / float(n_fft)) * 1.4
    for k, fc in enumerate(centers):
        bw = max(fc * (step - 1.0 / step), min_bw)
        w = np.maximum(0.0, 1.0 - np.abs(freqs - fc) / (0.65 * bw))
        s = float(w.sum())
        if s > 0.0:
            fb[:, k] = (w / s).astype(np.float32)
    _TOM_CQ_FB_CACHE[key] = fb
    return fb


def compute_tom_cqt_3ch(
    ds_parts: dict[str, np.ndarray] | None,
    target_frames: int,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Fast low-RAM 3-ch Log-CQ (toms, kick, snare) at exact 100 fps -> (3, target_frames, 96) float32."""
    out = np.zeros((3, target_frames, TOM_CQT_N_BINS), dtype=np.float32)
    if not ds_parts or target_frames <= 0:
        return out

    ref_peak = 1e-4
    monos = []
    for tag in TOM_CQT_CHANNELS:
        arr = ds_parts.get(tag)
        if arr is None:
            monos.append(None)
            continue
        m = arr.mean(axis=0).astype(np.float32)
        pk = float(np.max(np.abs(m))) if len(m) else 0.0
        if pk > ref_peak:
            ref_peak = pk
        monos.append(m)

    scale = 0.95 / max(1e-4, ref_peak)
    n_fft = 4096
    fb = _get_tom_cq_filterbank(n_fft=n_fft, sr=sr)
    for ci, m in enumerate(monos):
        if m is None or len(m) < HOP_LENGTH * 2:
            continue
        y = np.ascontiguousarray(m * scale, dtype=np.float32)
        mag = np.abs(librosa.stft(y=y, n_fft=n_fft, hop_length=HOP_LENGTH, win_length=n_fft, center=True))  # (2049, T)
        cq = (mag.T @ fb).astype(np.float32)  # (T, 96)
        log_c = np.log1p(cq * 0.35).astype(np.float32)
        n = min(target_frames, log_c.shape[0])
        out[ci, :n, :] = log_c[:n, :]
        del y, mag, cq, log_c
    return out


def normalize_mono_peak(mono: np.ndarray) -> np.ndarray:
    m = np.asarray(mono, dtype=np.float32)
    pk = float(np.max(np.abs(m))) if len(m) else 0.0
    if pk > 1e-6:
        m = m * (0.95 / pk)
    return m.astype(np.float32, copy=False)


def blend_guitar_stems(ro_lead_mono: np.ndarray, mel_gtr_mono: np.ndarray, mel_weight: float = 0.55) -> np.ndarray:
    """RMS-balanced blend of Mel-Band RoFormer Guitar and BS-Roformer-SW smart lead."""
    n = min(len(ro_lead_mono), len(mel_gtr_mono))
    a = np.asarray(ro_lead_mono[:n], dtype=np.float32)
    b = np.asarray(mel_gtr_mono[:n], dtype=np.float32)
    rms_a = float(np.sqrt(np.mean(a * a))) + 1e-6
    rms_b = float(np.sqrt(np.mean(b * b))) + 1e-6
    b_eq = b * (rms_a / rms_b)
    blended = (1.0 - mel_weight) * a + mel_weight * b_eq
    return normalize_mono_peak(blended)
