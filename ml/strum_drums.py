"""MIT-licensed STRUM Pro Drums wrapper (V14 BiLSTM+Attn + Phase3 8-class + Two-Pass Onset Classifier Ensemble)."""
from __future__ import annotations

import gc
import importlib.util
from pathlib import Path
import sys
from typing import Optional

import librosa
import numpy as np
import torch
import torchaudio

from config import FPS, ML_ROOT, SAMPLE_RATE
from device_utils import get_torch_device_str

STRUM_DIR = ML_ROOT / "models" / "strum_drums"
STRUM_SRC = STRUM_DIR / "_ref_src"

V14_SR = 44100
V14_N_FFT = 2048
V14_HOP = 512
V14_N_MELS = 128

OC_SR = 44100
FINE_N_FFT = 1024
FINE_HOP = 256
COARSE_N_FFT = 4096
COARSE_HOP = 512
WINDOW_BEFORE_SAMP = int(0.100 * OC_SR)
WINDOW_AFTER_SAMP = int(0.400 * OC_SR)
WINDOW_SAMPLES = WINDOW_BEFORE_SAMP + WINDOW_AFTER_SAMP
FINE_FRAMES = WINDOW_SAMPLES // FINE_HOP + 1      # 87
COARSE_FRAMES = WINDOW_SAMPLES // COARSE_HOP + 1  # 44
CQT_FMIN = 30.0
CQT_BINS_PER_OCT = 24
CQT_N_BINS = 144
CQT_TRIM_BINS = 128
CQT_HOP = 512
CQT_FRAMES = WINDOW_SAMPLES // CQT_HOP + 1        # 44

_LOADED_MODS: dict[str, object] = {}


def _import_strum_mod(name: str):
    if name in _LOADED_MODS:
        return _LOADED_MODS[name]
    p = STRUM_SRC / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_strum_{name}", str(p))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load STRUM module {p}")
    mod = importlib.util.module_from_spec(spec)
    # Register into sys.modules so relative/intra imports resolve cleanly
    sys.modules[f"_strum_{name}"] = mod
    if str(STRUM_SRC) not in sys.path:
        sys.path.insert(0, str(STRUM_SRC))
    spec.loader.exec_module(mod)
    _LOADED_MODS[name] = mod
    return mod


def is_strum_available() -> bool:
    return (STRUM_DIR / "drums" / "drums_phase3" / "best.pt").is_file() and (
        STRUM_DIR / "drums" / "drums_v14" / "best.pt"
    ).is_file()


def _resample_frames_to_fps(arr: np.ndarray, src_fps: float, target_frames: int, dst_fps: float = FPS) -> np.ndarray:
    """Linearly resample (T_src, ...) probabilities from src_fps (~86.13) to dst_fps (100.0)."""
    t_src = np.arange(arr.shape[0], dtype=np.float64) / float(src_fps)
    t_dst = np.arange(target_frames, dtype=np.float64) / float(dst_fps)
    if arr.ndim == 1:
        return np.interp(t_dst, t_src, arr, left=0.0, right=0.0).astype(np.float32)
    out = np.empty((target_frames, arr.shape[1]), dtype=np.float32)
    for c in range(arr.shape[1]):
        out[:, c] = np.interp(t_dst, t_src, arr[:, c], left=0.0, right=0.0)
    return out


def _build_two_stage_model(ckpt: dict, add_mc_head: bool = False):
    mod = _import_strum_mod("drums_v13")
    cfg = (ckpt.get("config") or {}).get("model", {})
    m = mod.TwoStageDrumsCRNN(
        n_mels=cfg.get("n_mels", 128),
        conv_channels=cfg.get("conv_channels", [64, 128, 256, 512]),
        freq_subbands=cfg.get("freq_subbands", [32, 64, 96, 128]),
        subband_proj_dim=cfg.get("subband_proj_dim", 256),
        lstm_hidden=cfg.get("lstm_hidden", 640),
        lstm_layers=cfg.get("lstm_layers", 3),
        attention_heads=cfg.get("attention_heads", 10),
        attention_type=cfg.get("attention_type", "flash"),
        attention_window=cfg.get("attention_window", 512),
        dropout=0.0,
        onset_detector_hidden=cfg.get("onset_detector_hidden", 320),
        classifier_hidden=cfg.get("classifier_hidden", 640),
        num_classes=cfg.get("num_classes", 8),
        predict_velocity=cfg.get("predict_velocity", not add_mc_head),
    )
    if add_mc_head:
        m.add_multiclass_onset_head()
    m.load_state_dict(ckpt["model_state_dict"], strict=False)
    m.eval()
    return m


def _compute_strum_log_mel(mono_44k: np.ndarray) -> torch.Tensor:
    y = np.asarray(mono_44k, dtype=np.float32)
    audio = torch.from_numpy(np.ascontiguousarray(y)).unsqueeze(0)
    mel_tf = torchaudio.transforms.MelSpectrogram(
        sample_rate=V14_SR, n_fft=V14_N_FFT, hop_length=V14_HOP, n_mels=V14_N_MELS
    )
    with torch.no_grad():
        return torch.log(mel_tf(audio) + 1e-8)  # (1, 128, T)


def _run_two_stage_overlap(
    model,
    mel_spec: torch.Tensor,
    device: str,
    want_mc: bool = False,
    segment_duration: float = 10.0,
    overlap: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Run STRUM V14 or Phase3 with 50% overlap -> (onset_or_mc, class_probs) at 86.13 fps."""
    total_frames = mel_spec.shape[-1]
    seg_f = int(segment_duration * V14_SR / V14_HOP)
    hop_f = int(seg_f * (1.0 - overlap))
    num_seg = max(1, (total_frames - seg_f) // hop_f + 1)

    onset_avg = np.zeros(total_frames, dtype=np.float32)
    class_avg = np.zeros((total_frames, 8), dtype=np.float32)
    mc_avg = np.zeros((total_frames, 8), dtype=np.float32) if want_mc else None
    cnt = np.zeros(total_frames, dtype=np.float32)

    with torch.no_grad():
        for i in range(num_seg):
            st = i * hop_f
            en = min(st + seg_f, total_frames)
            seg = mel_spec[:, :, st:en]
            if seg.shape[-1] < seg_f:
                seg = torch.nn.functional.pad(seg, (0, seg_f - seg.shape[-1]))
            seg = seg.unsqueeze(0).to(device)
            if device == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = model(seg)
            else:
                out = model(seg)
            on_p = out["onset_probs"].squeeze(0).squeeze(-1).float().cpu().numpy()
            cl_p = out["class_probs"].squeeze(0).float().cpu().numpy()
            alen = min(en - st, len(on_p))
            onset_avg[st : st + alen] += on_p[:alen]
            class_avg[st : st + alen] += cl_p[:alen]
            if want_mc and "mc_onset_probs" in out:
                mc_p = out["mc_onset_probs"].squeeze(0).float().cpu().numpy()
                mc_avg[st : st + alen] += mc_p[:alen]
            cnt[st : st + alen] += 1.0

    cnt = np.maximum(cnt, 1.0)
    onset_avg /= cnt
    class_avg /= cnt[:, None]
    if want_mc and mc_avg is not None:
        mc_avg /= cnt[:, None]
        return mc_avg, class_avg
    return onset_avg, class_avg


def infer_strum_v14_and_phase3_probs(
    drums_mono_44k: np.ndarray,
    target_frames: int,
    device: Optional[str] = None,
    v14_model=None,
    p3_model=None,
) -> dict[str, np.ndarray]:
    """Run STRUM V14 + Phase3 on mono 44.1kHz drums stem -> 100 FPS arrays.

    Returns dict with:
      - 'p_v14_onset': (target_frames,) float32
      - 'p_v14_cls':   (target_frames, 8) float32 (onset_prob * class_prob)
      - 'p_p3_mc':     (target_frames, 8) float32 (dedicated 8-class multi-class onset probs)
    """
    dev = device or get_torch_device_str()
    mel = _compute_strum_log_mel(drums_mono_44k)
    src_fps = V14_SR / float(V14_HOP)
    out: dict[str, np.ndarray] = {}

    own_v14 = v14_model is None
    if own_v14:
        ck = torch.load(STRUM_DIR / "drums" / "drums_v14" / "best.pt", map_location="cpu", weights_only=False)
        v14_model = _build_two_stage_model(ck, add_mc_head=False).to(dev)
    on_86, cls_86 = _run_two_stage_overlap(v14_model, mel, dev, want_mc=False)
    out["p_v14_onset"] = _resample_frames_to_fps(on_86, src_fps, target_frames, FPS)
    out["p_v14_cls"] = _resample_frames_to_fps(cls_86 * on_86[:, None], src_fps, target_frames, FPS)
    out["p_v14_cls_raw"] = _resample_frames_to_fps(cls_86, src_fps, target_frames, FPS)
    if own_v14:
        v14_model.to("cpu")
        del v14_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    own_p3 = p3_model is None
    if own_p3:
        ck = torch.load(STRUM_DIR / "drums" / "drums_phase3" / "best.pt", map_location="cpu", weights_only=False)
        p3_model = _build_two_stage_model(ck, add_mc_head=True).to(dev)
    mc_86, _ = _run_two_stage_overlap(p3_model, mel, dev, want_mc=True)
    out["p_p3_mc"] = _resample_frames_to_fps(mc_86, src_fps, target_frames, FPS)
    if own_p3:
        p3_model.to("cpu")
        del p3_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return out


def load_strum_onset_classifiers(device: str) -> list[dict]:
    """Load downloaded STRUM onset classifier checkpoints (v12_clean, v12c_community, v17)."""
    import inspect

    mod = _import_strum_mod("onset_classifier")
    valid_keys = set(inspect.signature(mod.OnsetClassifier.__init__).parameters.keys()) - {"self"}
    entries = [
        ("v12_clean", STRUM_DIR / "drums_classifier_ensemble" / "onset_classifier_v12_clean" / "best_f1.pt"),
        ("v12c_comm", STRUM_DIR / "drums_classifier_ensemble" / "onset_classifier_v12c_community" / "best_f1.pt"),
        ("v17",       STRUM_DIR / "drums_classifier_ensemble" / "onset_classifier_v17" / "best_f1.pt"),
    ]
    loaded = []
    for name, p in entries:
        if not p.is_file():
            continue
        ck = torch.load(p, map_location="cpu", weights_only=False)
        cfg = ck.get("config") or {}
        m_cfg = dict(cfg.get("model", cfg))
        init_kw = {k: v for k, v in m_cfg.items() if k in valid_keys}
        init_kw["dropout"] = 0.0
        try:
            model = mod.OnsetClassifier(**init_kw)
            model.load_state_dict(ck["model_state_dict"], strict=True)
            model.to(device).eval()
            needs_cqt = bool(init_kw.get("use_lowfreq_branch", False) or init_kw.get("use_lowfreq_spectral", False))
            loaded.append({"name": name, "model": model, "needs_cqt": needs_cqt})
        except Exception as exc:
            print(f"[STRUM WARN] Could not load onset classifier {name}: {exc}", flush=True)
    return loaded


def classify_onsets_strum_two_pass(
    drums_mono_44k: np.ndarray,
    onset_times_sec: list[float] | np.ndarray,
    classifiers: list[dict],
    device: str,
    batch_size: int = 256,
) -> np.ndarray:
    """Two-pass contextual classification of candidate onsets -> (N, 8) sigmoid probabilities."""
    times = np.asarray(onset_times_sec, dtype=np.float64)
    n = len(times)
    if n == 0 or not classifiers:
        return np.zeros((n, 8), dtype=np.float32)

    y = np.asarray(drums_mono_44k, dtype=np.float32)
    audio_len = len(y)
    fine_tf = torchaudio.transforms.MelSpectrogram(
        sample_rate=OC_SR, n_fft=FINE_N_FFT, hop_length=FINE_HOP, n_mels=128, power=2.0
    )
    coarse_tf = torchaudio.transforms.MelSpectrogram(
        sample_rate=OC_SR, n_fft=COARSE_N_FFT, hop_length=COARSE_HOP, n_mels=128, power=2.0
    )
    needs_cqt = any(e["needs_cqt"] for e in classifiers)
    cqt_full = None
    if needs_cqt:
        C = np.abs(librosa.cqt(y=y, sr=OC_SR, hop_length=CQT_HOP, fmin=CQT_FMIN, n_bins=CQT_N_BINS, bins_per_octave=CQT_BINS_PER_OCT))
        cqt_full = np.log(C + 1e-8).astype(np.float32)[:CQT_TRIM_BINS, :]

    mel_fine = np.zeros((n, 128, FINE_FRAMES), dtype=np.float32)
    mel_coarse = np.zeros((n, 128, COARSE_FRAMES), dtype=np.float32)
    cqt_win = np.zeros((n, CQT_TRIM_BINS, CQT_FRAMES), dtype=np.float32) if needs_cqt else None

    for i, t_s in enumerate(times):
        c_samp = int(round(t_s * OC_SR))
        st = c_samp - WINDOW_BEFORE_SAMP
        en = c_samp + WINDOW_AFTER_SAMP
        pad_l = max(0, -st)
        pad_r = max(0, en - audio_len)
        sl = y[max(0, st) : min(audio_len, en)]
        if pad_l or pad_r:
            sl = np.pad(sl, (pad_l, pad_r), mode="constant")
        if len(sl) < WINDOW_SAMPLES:
            sl = np.pad(sl, (0, WINDOW_SAMPLES - len(sl)), mode="constant")
        elif len(sl) > WINDOW_SAMPLES:
            sl = sl[:WINDOW_SAMPLES]
        at = torch.from_numpy(sl).unsqueeze(0)
        with torch.no_grad():
            mf = torch.log(fine_tf(at) + 1e-8).squeeze(0).numpy()
            mc = torch.log(coarse_tf(at) + 1e-8).squeeze(0).numpy()
        mel_fine[i, :, : min(FINE_FRAMES, mf.shape[-1])] = mf[:, :FINE_FRAMES]
        mel_coarse[i, :, : min(COARSE_FRAMES, mc.shape[-1])] = mc[:, :COARSE_FRAMES]
        if needs_cqt and cqt_full is not None:
            cs = max(0, st) // CQT_HOP
            ce = min(cqt_full.shape[1], cs + CQT_FRAMES)
            if ce > cs:
                cqt_win[i, :, : ce - cs] = cqt_full[:, cs:ce]

    def _build_ctx(probs: Optional[np.ndarray]) -> np.ndarray:
        ctx = np.zeros((n, 64), dtype=np.float32)
        if probs is None:
            return ctx
        for i in range(n):
            off = 0
            for j in (*range(i - 4, i), *range(i + 1, i + 5)):
                if 0 <= j < n:
                    ctx[i, off : off + 8] = probs[j]
                off += 8
        return ctx

    def _run_pass(ctx: np.ndarray) -> np.ndarray:
        avg_logits = np.zeros((n, 8), dtype=np.float32)
        for entry in classifiers:
            model = entry["model"]
            nc = entry["needs_cqt"]
            lg_all = np.zeros((n, 8), dtype=np.float32)
            with torch.no_grad():
                for st in range(0, n, batch_size):
                    en = min(n, st + batch_size)
                    tf = torch.from_numpy(mel_fine[st:en]).unsqueeze(1).to(device)
                    tc = torch.from_numpy(mel_coarse[st:en]).unsqueeze(1).to(device)
                    tx = torch.from_numpy(ctx[st:en]).to(device)
                    kw = {}
                    if nc and cqt_win is not None:
                        kw["mel_lowfreq"] = torch.from_numpy(cqt_win[st:en]).unsqueeze(1).to(device)
                    if device == "cuda":
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            lg = model(tf, tc, tx, **kw)
                    else:
                        lg = model(tf, tc, tx, **kw)
                    lg_all[st:en] = lg.float().cpu().numpy()
            avg_logits += lg_all / len(classifiers)
        return (1.0 / (1.0 + np.exp(-np.clip(avg_logits, -30.0, 30.0)))).astype(np.float32)

    p1 = _run_pass(_build_ctx(None))
    p2 = _run_pass(_build_ctx(p1))
    return p2
