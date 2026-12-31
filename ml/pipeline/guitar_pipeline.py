"""Guitar pipelines.

FASE 4 (V12): ``v12_gen`` is the clean, default flow: Seq2Seq Transformer over the Beat This! grid +
Best-of-N verifier (``run_guitar_v12_gen``). It never touches ``guitar_v1..v7`` (frame-level ONNX heads) nor the
CQT-clustering / riff-lock heuristics of ``guitar_decoder``.

DEPRECATED (kept only as legacy fallback when no V12 checkpoint exists): split-head blending, ONNX inference
wrappers (``predict_guitar_onnx`` / ``predict_guitar_v2_onnx``), ``blend_guitar_v7_split_heads`` and the
``v1234 / v7_ens / v8_ens / v10_ens`` modes.
"""
from __future__ import annotations

import logging
from typing import Callable

import librosa
import numpy as np
import onnxruntime as ort

from config import FPS, HOP_LENGTH, SAMPLE_RATE
from guitar_config import GUITAR_NUM_TARGETS
from guitar_features import compute_guitar_mel
from guitar_v2_features import compute_guitar_v2_features
from guitar_v2_model import GUITAR_V2_NUM_OUTPUTS
from pipeline.audio_io import RES

log = logging.getLogger("pipeline.guitar")


V7_GUITAR_HEAD_WEIGHTS = {
    "onset": (0.25, 0.25, 0.50, 0.00),
    "sustain": (0.00, 0.25, 0.35, 0.40),
    "chord": (0.25, 0.25, 0.50, 0.00),
    "state": (0.00, 0.00, 1.00, 0.00),
    "delta": (0.00, 0.15, 0.35, 0.50),
}
V7_GUITAR_DECODER_CFG = {
    "onset_th": 0.35,
    "sustain_th": 0.48,
    "onset_v1_weight": 0.50,
    "dir1_weight": 0.55,
    "w_pitch_dir": 0.65,
    "w_pitch_anchor": 0.22,
    "th_clust": 0.85,
    "chord_bp_boost": 0.05,
    "use_bp_primary_pitch": True,
    "use_v7_sustain": True,
    "sustain_off_delta": 0.08,
    "local_pitch_blend": 0.12,
    "use_mag_pitch_dir": True,
}

GUITAR_MODE_FF2_DIRECT = "ff2_direct"
GUITAR_MODE_CONFORMER_V1 = "conformer_v1"
GUITAR_MODE_V12_GEN = "v12_gen"
LEGACY_GUITAR_MODES = ("v1234", "v1_v4", "v12346", "v146", "v12346_v5on", "v7_ens", "v8_ens", "v10_ens")
V12_GEN_N_CANDIDATES = 8
V12_GEN_BLOCK_BARS = 6
V12_GEN_TOP_P = 0.85
V12_GEN_TEMPERATURE = 0.45

V8_YOURMT3_FUSE_WEIGHTS = (1.0, 0.35)
# V9 Neural Bass v1 (verified +29.47 pts over DSP on 4-slice Blind: 75.74% vs 46.27%, onset_th calibrated on Dev)
V9_BASS_ONSET_TH = 0.40
# V10 Pro Drums Surgical Fusion + DrumOnsetRefinerV10 (verified Blind record: 78.46% Div / 87.45% Micro / 78.01% Leg / Pleymo=21)

V10_FF2_ADD_V8_MIN = 0.15
V10_FF2_TEMPERATURE = 0.95
V10_FF2_TOP_P = 0.98
# V11 Pro Drums Super-Ensemble (DrumsConformerV11 46M 10-ch + STRUM 42M + V8 + TomCQT + RefinerV10/V11)
# Verified Frozen 4-Slice Blind: Micro 87.59% RECORD (+2.66 pts vs V7), Legacy 78.11% RECORD, Pleymo=19 RECORD, Tom1 64.5%, Ride 73.6%


def blend_guitar_v7_split_heads(
    p23: np.ndarray,
    p4: np.ndarray,
    p6: np.ndarray,
    p7: np.ndarray | None = None,
) -> np.ndarray:
    """Blend 27-col Guitar split heads (v23, v4, v6, v7) using V7 Dev/Blind-verified per-head weights."""
    n_all = min(len(p23), len(p4), len(p6))
    if p7 is not None:
        n_all = min(n_all, len(p7))
    out27 = np.empty((n_all, 27), dtype=np.float32)

    def _blend(w_tuple: tuple[float, float, float, float], sl: slice) -> np.ndarray:
        w23, w4, w6 = float(w_tuple[0]), float(w_tuple[1]), float(w_tuple[2])
        w7 = float(w_tuple[3]) if (p7 is not None) else 0.0
        s = w23 + w4 + w6 + w7
        if s <= 1e-6:
            return p6[:n_all, sl].astype(np.float32)
        acc = w23 * p23[:n_all, sl] + w4 * p4[:n_all, sl] + w6 * p6[:n_all, sl]
        if p7 is not None and w7 != 0.0:
            acc = acc + w7 * p7[:n_all, sl]
        return (acc / s).astype(np.float32)

    out27[:, 0:1] = _blend(V7_GUITAR_HEAD_WEIGHTS["onset"], slice(0, 1))
    out27[:, 1:2] = _blend(V7_GUITAR_HEAD_WEIGHTS["sustain"], slice(1, 2))
    out27[:, 2:5] = _blend(V7_GUITAR_HEAD_WEIGHTS["chord"], slice(2, 5))
    out27[:, 5:20] = _blend(V7_GUITAR_HEAD_WEIGHTS["state"], slice(5, 20))
    out27[:, 20:27] = _blend(V7_GUITAR_HEAD_WEIGHTS["delta"], slice(20, 27))
    return out27




def build_guitar_from_other_stem(
    other_mono: np.ndarray,
    to_tick: Callable[[float], float],
    duration: float,
    sensitivity: int = 2,
    res: int = RES,
) -> list[dict]:
    """Generate Expert guitar notes from isolated HTDemucs 'other' stem (no drums/bass/vocals)."""
    mono = np.asarray(other_mono, dtype=np.float32)
    if len(mono) < SAMPLE_RATE:
        return []

    peak = float(np.max(np.abs(mono)))
    if peak < 1e-4:
        return []
    mono = mono * (0.95 / peak)

    onset_env = librosa.onset.onset_strength(
        y=mono, sr=SAMPLE_RATE, hop_length=HOP_LENGTH, fmin=80.0, fmax=6000.0
    )
    if len(onset_env) < 10:
        return []

    delta = [0.28, 0.20, 0.14, 0.08][max(0, min(3, int(sensitivity)))]
    onset_frames = librosa.onset.onset_detect(
        onset_envelope=onset_env,
        sr=SAMPLE_RATE,
        hop_length=HOP_LENGTH,
        backtrack=False,
        pre_max=3,
        post_max=3,
        pre_avg=15,
        post_avg=15,
        delta=delta,
        wait=7,
    )
    if len(onset_frames) == 0:
        return []

    # Quantize to 16ths or 8th triplets, keeping strongest per tick
    step16 = res / 4.0
    step3 = res / 3.0
    by_tick: dict[int, dict] = {}
    for f in onset_frames:
        t = float(f) / FPS
        if t >= duration:
            continue
        rt = max(0.0, float(to_tick(t)))
        q16 = int(round(rt / step16) * step16)
        q3 = int(round(rt / step3) * step3)
        qt = q3 if (abs(rt - q3) < abs(rt - q16) - 6 and abs(rt - q16) > 10) else q16
        strength = float(onset_env[min(len(onset_env) - 1, int(f))])
        prev = by_tick.get(qt)
        if prev is None or strength > prev["s"]:
            by_tick[qt] = {"tick": qt, "t": t, "s": strength, "f": int(f)}

    notes = [by_tick[k] for k in sorted(by_tick.keys())]
    if not notes:
        return []

    # Cap density in 2-second windows while preferring on-beat accents
    max_per_sec = [2.2, 3.0, 4.0, 5.5][max(0, min(3, int(sensitivity)))]
    keep_win = max(1, int(round(max_per_sec * 2.0)))

    def note_weight(n: dict) -> float:
        beat_bonus = 1.0 if (n["tick"] % res == 0) else (0.5 if n["tick"] % (res // 2) == 0 else 0.0)
        return n["s"] + beat_bonus

    filtered = []
    win_start = 0.0
    bucket: list[dict] = []
    for n in notes:
        while n["t"] >= win_start + 2.0:
            if len(bucket) > keep_win:
                bucket.sort(key=note_weight, reverse=True)
                bucket = sorted(bucket[:keep_win], key=lambda x: x["tick"])
            filtered.extend(bucket)
            bucket = []
            win_start += 2.0
        bucket.append(n)
    if bucket:
        if len(bucket) > keep_win:
            bucket.sort(key=note_weight, reverse=True)
            bucket = sorted(bucket[:keep_win], key=lambda x: x["tick"])
        filtered.extend(bucket)
    notes = filtered

    # Pitch contour via YIN on isolated 'other' stem
    f0 = librosa.yin(mono, fmin=75.0, fmax=1100.0, sr=SAMPLE_RATE, hop_length=HOP_LENGTH)
    rms = librosa.feature.rms(y=mono, frame_length=2048, hop_length=HOP_LENGTH)[0]

    strong_thresh = float(np.percentile([n["s"] for n in notes], 88)) if len(notes) > 8 else float("inf")
    lane = 2
    last_semi = None
    edge_run = 0

    for n in notes:
        fi = min(len(f0) - 1, max(0, n["f"] + 2))
        hz = float(f0[fi])
        semi = 12.0 * np.log2(hz / 440.0) if 75.0 < hz < 1050.0 else None
        if semi is None or last_semi is None:
            if semi is None:
                lane = (lane + 1) % 5
        else:
            ds = semi - last_semi
            if abs(ds) >= 0.5:
                step = min(2, max(1, int(round(abs(ds) / 2.5))))
                lane += (1 if ds > 0 else -1) * step
        if lane < 0 or lane > 4:
            lane = max(0, min(4, lane))
            edge_run += 1
        else:
            edge_run = 0
        if edge_run > 3:
            lane = 2
            edge_run = 0
        lanes = [lane]
        if n["s"] >= strong_thresh and n["tick"] % res == 0:
            lanes.append(lane + 2 if lane <= 2 else lane - 2)
        n["lanes"] = sorted(lanes)
        if semi is not None:
            last_semi = semi

    # Sustains where isolated 'other' RMS holds before a gap >= 1 beat
    for i, n in enumerate(notes):
        nxt = notes[i + 1] if i + 1 < len(notes) else None
        gap = (nxt["tick"] if nxt else n["tick"] + 4 * res) - n["tick"]
        n["len"] = 0
        if gap < res:
            continue
        f0_idx = min(len(rms) - 1, n["f"])
        f1_idx = min(len(rms) - 1, n["f"] + int(round(FPS * 0.35)))
        e0 = float(rms[f0_idx])
        e1 = float(rms[f1_idx])
        if e0 > 1e-4 and e1 > 0.40 * e0:
            n["len"] = max(0, int(((gap - 48) // 48) * 48))

    return notes




def predict_guitar_onnx(
    guitar_mono: np.ndarray,
    guitar_sess: ort.InferenceSession,
    chunk_frames: int = 2000,
    overlap: int = 128,
) -> np.ndarray:
    """Compute dual-channel Log-Mel and run overlap-windowed ONNX guitar inference -> (T, 11)."""
    mono = np.asarray(guitar_mono, dtype=np.float32)
    peak = float(np.max(np.abs(mono))) if len(mono) else 0.0
    if peak > 1e-6:
        mono = mono * (0.95 / peak)

    mel = compute_guitar_mel(mono, sr=SAMPLE_RATE)
    total_t = mel.shape[1]
    if total_t == 0:
        return np.zeros((0, GUITAR_NUM_TARGETS), dtype=np.float32)

    out = np.zeros((total_t, GUITAR_NUM_TARGETS), dtype=np.float32)
    stride = max(1, chunk_frames - 2 * overlap)
    start = 0
    while start < total_t:
        end = min(total_t, start + chunk_frames)
        win = mel[:, start:end, :]
        pad_t = 0
        if win.shape[1] < 64:
            pad_t = 64 - win.shape[1]
            win = np.pad(win, ((0, 0), (0, pad_t), (0, 0)), mode="edge")
        probs = guitar_sess.run(["probs"], {"mel": win[None, :, :, :].astype(np.float32, copy=False)})[0][0]
        if pad_t:
            probs = probs[:-pad_t]

        keep_lo = 0 if start == 0 else overlap
        keep_hi = probs.shape[0] if end == total_t else probs.shape[0] - overlap
        out[start + keep_lo : start + keep_hi] = probs[keep_lo:keep_hi]
        if end == total_t:
            break
        start += stride
    return out


def predict_guitar_v2_onnx(
    guitar_mono: np.ndarray,
    guitar_sess: ort.InferenceSession,
    chunk_frames: int = 2000,
    overlap: int = 128,
) -> np.ndarray:
    """Compute 3-ch Guitar v2 features and run overlap-windowed ONNX inference -> (T, 27)."""
    mono = np.asarray(guitar_mono, dtype=np.float32)
    peak = float(np.max(np.abs(mono))) if len(mono) else 0.0
    if peak > 1e-6:
        mono = mono * (0.95 / peak)

    feat = compute_guitar_v2_features(mono, sr=SAMPLE_RATE)
    total_t = feat.shape[1]
    if total_t == 0:
        return np.zeros((0, GUITAR_V2_NUM_OUTPUTS), dtype=np.float32)

    out = np.zeros((total_t, GUITAR_V2_NUM_OUTPUTS), dtype=np.float32)
    stride = max(1, chunk_frames - 2 * overlap)
    start = 0
    while start < total_t:
        end = min(total_t, start + chunk_frames)
        win = feat[:, start:end, :]
        pad_t = 0
        if win.shape[1] < 64:
            pad_t = 64 - win.shape[1]
            win = np.pad(win, ((0, 0), (0, pad_t), (0, 0)), mode="edge")
        probs = guitar_sess.run(["probs"], {"mel": win[None, :, :, :].astype(np.float32, copy=False)})[0][0]
        if pad_t:
            probs = probs[:-pad_t]

        keep_lo = 0 if start == 0 else overlap
        keep_hi = probs.shape[0] if end == total_t else probs.shape[0] - overlap
        out[start + keep_lo : start + keep_hi] = probs[keep_lo:keep_hi]
        if end == total_t:
            break
        start += stride
    return out


def resolve_guitar_mode(
    requested: str,
    v12_model_available: bool,
    conformer_v1_available: bool = False,
    ff2_available: bool = False,
) -> str:
    """Resolve active guitar inference mode: prefer ``ff2_direct``, else ``conformer_v1``, else ``v12_gen``, else legacy."""
    if requested == GUITAR_MODE_FF2_DIRECT:
        if ff2_available:
            return GUITAR_MODE_FF2_DIRECT
        if conformer_v1_available:
            log.warning("guitar ff2_direct requested but Fretformer 2 unavailable; falling back to conformer_v1")
            return GUITAR_MODE_CONFORMER_V1
        if v12_model_available:
            log.warning("guitar ff2_direct requested but Fretformer 2 unavailable; falling back to v12_gen")
            return GUITAR_MODE_V12_GEN
        return "v10_ens"
    if requested == GUITAR_MODE_CONFORMER_V1:
        if conformer_v1_available:
            return GUITAR_MODE_CONFORMER_V1
        if v12_model_available:
            log.warning("guitar conformer_v1 requested but checkpoint unavailable; falling back to v12_gen")
            return GUITAR_MODE_V12_GEN
        log.warning("guitar conformer_v1 requested but no checkpoint loaded; using deprecated v10_ens")
        return "v10_ens"
    if requested == GUITAR_MODE_V12_GEN:
        if v12_model_available:
            return GUITAR_MODE_V12_GEN
        log.warning("guitar v12_gen requested but no guitar_transformer_v12 checkpoint is loaded; using deprecated v10_ens")
        return "v10_ens"
    if requested in LEGACY_GUITAR_MODES:
        log.info("guitar mode %r is DEPRECATED (default uses %r)", requested, GUITAR_MODE_FF2_DIRECT)
    return requested


def run_guitar_ff2_direct(
    ff2_runner,
    stems: dict[str, np.ndarray],
    full_stereo: np.ndarray,
    beats: list[float],
    duration: float,
    *,
    temperature: float = 0.0,
    top_p: float = 0.96,
    res: int = RES,
) -> tuple[list[dict], list[tuple[int, int | None]], list[tuple[int, str]], dict]:
    """Direct Fretformer 2 autoregressive 5-fret transcription over all real separated stems (full, drums, bass, vocals, guitar, other)."""
    if ff2_runner is None or len(beats) < 2:
        return [], [], [], {"mode": GUITAR_MODE_FF2_DIRECT, "notes": 0}

    ff_out = ff2_runner.transcribe_stems(
        stems,
        full_stereo,
        beats,
        audio_duration=duration,
        difficulties=("expert",),
        temperature=float(temperature),
        top_p=float(top_p),
        sr=SAMPLE_RATE,
        res=res,
    )
    ff_exp = ff_out.get("expert") or {}
    raw_notes = list(ff_exp.get("notes") or [])
    notes: list[dict] = []
    for n in raw_notes:
        t_s = float(n.get("t", 0.0))
        if t_s < 0.0 or t_s >= duration - 0.04:
            continue
        lanes = sorted({int(l) for l in (n.get("lanes") or []) if 0 <= int(l) <= 4 or int(l) == 7})
        if not lanes:
            continue
        notes.append({
            "tick": int(n["tick"]),
            "t": t_s,
            "lanes": lanes,
            "len": int(n.get("len", 0)),
            "hopo": bool(n.get("hopo", False)),
            "tap": bool(n.get("tap", False)),
        })
    notes.sort(key=lambda x: x["tick"])
    # Guard against runaway tap-mode sampling (e.g. >35% of notes marked tap): turn fast single-note runs into natural HOPOs
    if notes and sum(1 for n in notes if n.get("tap")) > max(20, int(0.35 * len(notes))):
        for i, n in enumerate(notes):
            if n.get("tap"):
                fast_prev = i > 0 and (n["tick"] - notes[i - 1]["tick"]) <= (res // 4 + 4) and notes[i - 1]["lanes"] != n["lanes"]
                n["tap"] = False
                if fast_prev and len(n["lanes"]) == 1:
                    n["hopo"] = True
    # Trim any sustains that collide with the following note
    gap_margin = max(16, res // 6)
    min_sus = max(32, res // 4)
    for i, n in enumerate(notes):
        if n["len"] > 0 and i + 1 < len(notes):
            max_len = notes[i + 1]["tick"] - n["tick"] - gap_margin
            if n["len"] > max_len:
                n["len"] = max(0, max_len) if max_len >= min_sus else 0
    solos = list(ff_exp.get("solos") or [])
    sections = list(ff_exp.get("sections") or [])
    info = {
        "mode": GUITAR_MODE_FF2_DIRECT,
        "notes": len(notes),
        "hopos": sum(1 for n in notes if n.get("hopo")),
        "taps": sum(1 for n in notes if n.get("tap")),
        "solos": len(solos),
        "sections": len(sections),
    }
    return notes, solos, sections, info


class GuitarConformerV1Runner:
    """Inference wrapper for GuitarWebGPU_V1 (GuitarConformerV6): supports PyTorch .pt (GPU/CPU) or ONNX .onnx."""

    def __init__(
        self,
        *,
        torch_model=None,
        torch_device: str = "cpu",
        onnx_sess: ort.InferenceSession | None = None,
        onset_th: float = 0.55,
        backend_label: str = "torch",
    ):
        self.torch_model = torch_model
        self.torch_device = str(torch_device)
        self.onnx_sess = onnx_sess
        self.onset_th = float(onset_th)
        self.backend_label = backend_label

    def predict_probs(
        self,
        lead_mono: np.ndarray,
        *,
        seg_frames: int = 1024,
        stride: int = 768,
    ) -> np.ndarray:
        """Compute 5-ch features on isolated guitar stem and run Hann-windowed overlap inference -> (T, 29)."""
        from guitar_config import GUITAR_SAMPLE_RATE
        from guitar_v4_features import compute_guitar_v4_features

        mono = np.asarray(lead_mono, dtype=np.float32)
        if mono.size < GUITAR_SAMPLE_RATE:
            return np.zeros((0, 29), dtype=np.float32)
        peak = float(np.max(np.abs(mono)))
        if peak < 1e-3:
            return np.zeros((0, 29), dtype=np.float32)
        mono = (mono * (0.95 / peak)).astype(np.float32, copy=False)

        f5 = compute_guitar_v4_features(mono, sr=GUITAR_SAMPLE_RATE)
        total_t = int(f5.shape[1])
        if total_t < 16:
            return np.zeros((0, 29), dtype=np.float32)

        out = np.zeros((total_t, 29), dtype=np.float32)
        w_acc = np.zeros(total_t, dtype=np.float32)
        win = np.maximum(np.hanning(seg_frames).astype(np.float32), 0.15)
        starts = list(range(0, max(1, total_t - seg_frames + 1), stride))
        if not starts or starts[-1] + seg_frames < total_t:
            starts.append(max(0, total_t - seg_frames))

        if self.torch_model is not None:
            import torch

            dev = torch.device(self.torch_device)
            use_amp = dev.type == "cuda"
            with torch.no_grad():
                for st in starts:
                    en = min(total_t, st + seg_frames)
                    alen = en - st
                    seg = f5[:, st:en, :]
                    if alen < seg_frames:
                        seg = np.pad(seg, ((0, 0), (0, seg_frames - alen), (0, 0)), mode="edge")
                    x = torch.from_numpy(seg[None].astype(np.float32, copy=False)).to(dev)
                    with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                        pr = self.torch_model(x)[0, :alen].float().cpu().numpy()
                    out[st:en] += pr * win[:alen, None]
                    w_acc[st:en] += win[:alen]
        elif self.onnx_sess is not None:
            for st in starts:
                en = min(total_t, st + seg_frames)
                alen = en - st
                seg = f5[:, st:en, :]
                if alen < seg_frames:
                    seg = np.pad(seg, ((0, 0), (0, seg_frames - alen), (0, 0)), mode="edge")
                pr = self.onnx_sess.run(["probs"], {"mel": seg[None].astype(np.float32, copy=False)})[0][0, :alen]
                out[st:en] += pr * win[:alen, None]
                w_acc[st:en] += win[:alen]
        else:
            return np.zeros((0, 29), dtype=np.float32)

        return out / np.maximum(w_acc[:, None], 1e-6)


def load_guitar_conformer_v1(
    ckpt_path=None,
    onnx_path=None,
    *,
    device: str = "cpu",
    providers: list[str] | None = None,
) -> GuitarConformerV1Runner | None:
    """Load GuitarWebGPU_V1 from PyTorch .pt (preferred for ROCm/CUDA/CPU native speed) or ONNX fallback."""
    from pathlib import Path
    import sys

    if ckpt_path is not None and Path(ckpt_path).is_file():
        try:
            import torch

            ml_dir = Path(__file__).resolve().parent.parent
            arch_dir = ml_dir / "archive"
            for p in (str(ml_dir), str(arch_dir)):
                if p not in sys.path:
                    sys.path.insert(0, p)
            from guitar_v6_model import GuitarConformerV6, GuitarConformerV6Inference

            ck = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
            base = GuitarConformerV6()
            base.load_state_dict(ck["model_state"])
            mean_t = torch.as_tensor(ck["norm_mean"], dtype=torch.float32)
            std_t = torch.as_tensor(ck["norm_std"], dtype=torch.float32)
            dev = str(device or "cpu")
            inf_model = GuitarConformerV6Inference(base, mean_t, std_t).to(dev).eval()
            onset_th = float(ck.get("onset_th", 0.55))
            return GuitarConformerV1Runner(
                torch_model=inf_model,
                torch_device=dev,
                onset_th=onset_th,
                backend_label=f"torch:{dev}",
            )
        except Exception as exc:
            log.warning("GuitarConformerV1 PyTorch load failed (%s); trying ONNX fallback", exc)

    if onnx_path is not None and Path(onnx_path).is_file():
        try:
            from v8_limits import make_safe_ort_session

            sess = make_safe_ort_session(Path(onnx_path), providers=providers)
            return GuitarConformerV1Runner(
                onnx_sess=sess,
                onset_th=0.55,
                backend_label="onnx",
            )
        except Exception as exc:
            log.warning("GuitarConformerV1 ONNX load failed: %s", exc)
    return None


def run_guitar_conformer_v1(
    runner: GuitarConformerV1Runner,
    lead_mono: np.ndarray,
    *,
    to_tick: Callable[[float], float],
    to_sec: Callable[[float], float],
    beats: list[float],
    downbeat_tick: int,
    duration: float,
    sensitivity: int = 2,
    res: int = RES,
    repeating_sections: list[tuple[int, int, int]] | None = None,
) -> tuple[list[dict], np.ndarray | None, np.ndarray | None, dict]:
    """Run GuitarWebGPU_V1 (GuitarConformerV6) on isolated stem + Viterbi + riff-lock + ergonomics."""
    from guitar_decoder import decode_guitar_v2_probs
    from guitar_v10_hybrid import enforce_guitar_ergonomics_and_memory

    probs = runner.predict_probs(lead_mono)
    if len(probs) < 3:
        return [], None, None, {"mode": GUITAR_MODE_CONFORMER_V1, "backend": runner.backend_label, "notes": 0}

    mono = np.asarray(lead_mono, dtype=np.float32)
    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    if peak > 1e-6:
        mono = (mono * (0.95 / peak)).astype(np.float32, copy=False)

    notes = decode_guitar_v2_probs(
        probs[:, :27],
        to_tick=to_tick,
        to_sec=to_sec,
        guitar_mono=mono,
        beats=beats,
        downbeat_tick=downbeat_tick,
        duration=duration,
        sensitivity=sensitivity,
        res=res,
        onset_th=float(runner.onset_th),
    )
    if notes:
        try:
            notes = enforce_guitar_ergonomics_and_memory(
                notes,
                res=res,
                downbeat_tick=downbeat_tick,
                repeating_sections=repeating_sections,
            )
        except Exception as exc:
            log.warning("GuitarConformerV1 ergonomics pass skipped: %s", exc)
    hopo_probs = probs[:, 27].copy()
    tap_probs = probs[:, 28].copy()
    info = {
        "mode": GUITAR_MODE_CONFORMER_V1,
        "backend": runner.backend_label,
        "onset_th": float(runner.onset_th),
        "notes": len(notes),
    }
    return notes, hopo_probs, tap_probs, info


def run_guitar_v12_gen(
    model,
    lead_mono: np.ndarray,
    beats: list[float],
    downbeat_p: int,
    time_sig: int,
    bpm: float,
    ymt3_notes: list[dict] | None = None,
    *,
    n_candidates: int = V12_GEN_N_CANDIDATES,
    block_bars: int = V12_GEN_BLOCK_BARS,
    top_p: float = V12_GEN_TOP_P,
    temperature: float = V12_GEN_TEMPERATURE,
    device: str = "cpu",
    res: int = RES,
    seed: int = 1234,
    on_progress: Callable[[int, int], None] | None = None,
) -> tuple[list[dict], dict]:
    """Clean V12 flow: Transformer grid generation + Best-of-N verifier, block by block.

    Returns ``(guitar_notes, info)``. Notes use the renderer format ``{tick, t, lanes, len, hopo, tap}``.
    Legacy ``guitar_v1..v7`` / ``guitar_decoder`` code is intentionally never referenced here.
    """
    import torch

    from guitar_transformer_v12 import (
        build_block_grid,
        compute_stem_features,
        segment_beats_into_blocks,
        slot_notes_to_chart_notes,
    )
    from guitar_verifier_v12 import RiffMemory, best_of_n_block

    info: dict = {
        "mode": GUITAR_MODE_V12_GEN, "blocks": 0, "candidates": int(n_candidates), "ymt3": bool(ymt3_notes),
        "zero_violation_blocks": 0, "mean_score": 0.0, "riff_refs": 0,
    }
    if len(beats) < 2 or lead_mono is None or len(lead_mono) < SAMPLE_RATE:
        return [], info
    mono_arr = np.asarray(lead_mono, dtype=np.float32)
    blocks = segment_beats_into_blocks(len(beats), downbeat_p, time_sig, block_bars)
    memory = RiffMemory()
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    if device != "cpu":
        gen = torch.Generator(device=device).manual_seed(int(seed))
    ymt3_sorted = sorted(ymt3_notes, key=lambda n: n["start"]) if ymt3_notes else None
    song_peak = float(np.max(np.abs(mono_arr))) if mono_arr.size else 0.0
    song_rms = float(np.sqrt(np.mean(mono_arr * mono_arr))) if mono_arr.size else 0.0
    notes: list[dict] = []
    score_acc: list[float] = []
    for bi, (lo, nb) in enumerate(blocks):
        # Match exact training distribution: per-block peak/log-Mel/onset/RMS normalization (+0.5s pad)
        t0, t1 = float(beats[lo]), float(beats[lo + nb])
        c0 = max(0, int(t0 * SAMPLE_RATE))
        c1 = min(len(mono_arr), max(c0 + 1, int(t1 * SAMPLE_RATE)))
        core_seg = mono_arr[c0:c1]
        core_pk = float(np.max(np.abs(core_seg))) if core_seg.size else 0.0
        core_rms = float(np.sqrt(np.mean(core_seg * core_seg))) if core_seg.size else 0.0
        has_core_ymt3 = bool(
            ymt3_sorted
            and any(float(n["end"]) >= t0 and float(n["start"]) <= t1 for n in ymt3_sorted)
        )
        # Prevent per-block peak normalization from amplifying digital silence / -55 dB bleed (e.g. lead-in pickup beat)
        if not has_core_ymt3 and core_pk < max(0.008, 0.02 * song_peak) and core_rms < max(0.002, 0.025 * song_rms):
            info["zero_violation_blocks"] += 1
            if on_progress:
                on_progress(bi + 1, len(blocks))
            continue
        off = max(0.0, t0 - 0.5)
        win_end = t1 + 0.5
        i0 = max(0, int(off * SAMPLE_RATE))
        i1 = min(len(mono_arr), max(i0 + 2048, int(win_end * SAMPLE_RATE)))
        seg = mono_arr[i0:i1]
        stem_block = compute_stem_features(seg, sr=SAMPLE_RATE, hop=HOP_LENGTH)
        shifted_beats = [float(b) - off for b in beats]
        grid_local = build_block_grid(shifted_beats, lo, nb, time_sig, downbeat_p, bpm=bpm)
        grid_full = build_block_grid(beats, lo, nb, time_sig, downbeat_p, bpm=bpm)
        if ymt3_sorted is not None:
            win_ymt3 = [
                dict(n, start=float(n["start"]) - off, end=float(n["end"]) - off)
                for n in ymt3_sorted
                if float(n["end"]) >= off and float(n["start"]) <= win_end
            ]
            # Preserve exact ymt3_present=True semantics during silent guitar breaks
            block_ymt3 = win_ymt3 if (win_ymt3 or not ymt3_sorted) else [{"start": -99.0, "end": -99.0, "pitch": 0, "amp": 0.0}]
        else:
            block_ymt3 = None
        res_b = best_of_n_block(
            model, stem_block, block_ymt3, grid_local, memory,
            n=n_candidates, top_p=top_p, temperature=temperature, device=device, generator=gen,
        )
        notes.extend(slot_notes_to_chart_notes(res_b.notes, grid_full, res=res))
        win = res_b.scores[res_b.winner]
        score_acc.append(win.total)
        info["zero_violation_blocks"] += int(win.violations == 0)
        info["riff_refs"] += int(res_b.ref_rho > 0.5)
        if on_progress:
            on_progress(bi + 1, len(blocks))
    notes.sort(key=lambda n: n["tick"])
    for i, n in enumerate(notes):  # global sustain trim across block borders
        if n["len"] and i + 1 < len(notes) and notes[i + 1]["tick"] - n["tick"] - 32 < n["len"]:
            n["len"] = max(0, notes[i + 1]["tick"] - n["tick"] - 32)
            if n["len"] < res // 4:
                n["len"] = 0
    info["blocks"] = len(blocks)
    info["mean_score"] = float(np.mean(score_acc)) if score_acc else 0.0
    return notes, info
