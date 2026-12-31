"""Pro Drums inference, multi-model blending, DrumSep gating, Viterbi cymbals, and quantization."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import onnxruntime as ort

from config import CLASS_TO_CH, DRUM_CLASSES, FPS, NUM_CLASSES, SAMPLE_RATE
from guitar_decoder import compute_quantized_ticks
from metrics import MIN_GAP_FRAMES, compute_dynamic_min_gap_frames, pick_peaks
from pipeline.audio_io import RES, predict_drums_onnx, predict_multichannel_onnx

log = logging.getLogger("pipeline.drums")


SURGICAL_DRUM_THRESHOLDS = [0.55, 0.60, 0.55, 0.675, 0.60, 0.575, 0.71, 0.675]
V7_DRUM_CLASS_WEIGHTS = (
    (0.25, 0.25, 0.25, 0.25),
    (0.0, 0.5, 0.5, 0.0),
    (0.35, 0.35, 0.3, 0.0),
    (0.35, 0.35, 0.3, 0.0),
    (0.2, 0.3, 0.0, 0.5),
    (0.0, 0.5, 0.5, 0.0),
    (0.35, 0.35, 0.0, 0.3),
    (0.4, 0.6, 0.0, 0.0),
)
V7_DRUM_THRESHOLDS = [0.55, 0.6, 0.5, 0.675, 0.6, 0.63, 0.62, 0.6]
V7_DRUM_DECODER_CFG = {
    "use_cymbal_viterbi": True,
    "groove_stay_bonus": 2.0,
    "cymbal_ds_w": 1.5,
    "hh_ride_excl_th": 0.92,
    "crash_suppress_cym_th": 0.68,
    "use_tom_disambig": False,
    "hh_silence_gate": 0.018,
    "ride_silence_gate": 0.015,
    "snare_silence_gate": 0.06,
    "snare_kick_bleed_gate": 0.12,
    "snare_ghost_burst_gate": 0.14,
    "kick_silence_gate": 0.045,
    "tom_silence_gate": 0.0,
    "tom_ks_bleed_gate": 0.18,
    "kick_companion_rescue": True,
}

V8_DRUM_BLEND_WEIGHTS = (0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15)
V8_DRUM_THRESHOLDS = list(V7_DRUM_THRESHOLDS)
V8_TOM_CQT_CFG = {
    "alpha_cqt": 0.30,
    "suppress_w": 0.50,
    "ft_rescue_boost": 0.0,
}

V10_DRUM_W_V8 = (1.00, 0.25, 0.40, 1.00, 1.00, 1.00, 0.85, 1.00)
V10_DRUM_W_P3 = (0.00, 0.75, 0.45, 0.00, 0.00, 0.00, 0.15, 0.00)
V10_DRUM_W_V14 = (0.00, 0.00, 0.15, 0.00, 0.00, 0.00, 0.00, 0.00)
V10_DRUM_THRESHOLDS = [0.55, 0.34, 0.46, 0.675, 0.60, 0.63, 0.58, 0.60]
V10_DRUM_REFINER_WEIGHTS = (0.00, 0.00, 0.00, 0.40, 0.00, 0.40, 0.00, 0.45)
V10_DS_ENV_ORDER = ("kick", "snare", "toms", "hh", "ride", "crash")
# V10 Guitar Surgical Fretformer 2 Chord Rescue (verified Blind record: 72.82% Div / 82.22% Chord F1 / 68.25% Leg)

V11_CONF_GAMMA = 0.70
V11_DRUM_W_C11 = (0.25, 0.10, 0.35, 0.20, 0.25, 0.10, 0.00, 0.25)
V11_DRUM_W_V8 = (0.75, 0.225, 0.26, 0.80, 0.75, 0.90, 0.85, 0.75)
V11_DRUM_W_P3 = (0.00, 0.675, 0.2925, 0.00, 0.00, 0.00, 0.15, 0.00)
V11_DRUM_W_V14 = (0.00, 0.00, 0.0975, 0.00, 0.00, 0.00, 0.00, 0.00)
V11_DRUM_REF10_WEIGHTS = (0.00, 0.00, 0.00, 0.40, 0.00, 0.40, 0.00, 0.45)
V11_DRUM_REF11_WEIGHTS = (0.00, 0.00, 0.00, 0.00, 0.35, 0.00, 0.00, 0.00)
V11_DRUM_THRESHOLDS = list(V10_DRUM_THRESHOLDS)

# V12 Clean 2-Model Pro Drums pipeline: DrumsConformerV11 (V12) + DrumOnsetRefinerV11 (2-pass song-relative)
# Excludes legacy drums_pro_v1/v4/v5/v7/v8, TomCQTNetV8, DrumOnsetRefinerV10, and STRUM.
V12_DRUM_REF11_WEIGHTS = (0.15, 0.15, 0.20, 0.45, 0.40, 0.45, 0.25, 0.50)
V12_DRUM_THRESHOLDS = [0.50, 0.50, 0.50, 0.55, 0.52, 0.55, 0.55, 0.55]
V12_DRUM_DECODER_CFG = {
    **V7_DRUM_DECODER_CFG,
    "kick_companion_rescue": False,
    "use_dynamic_gap": True,
}


def get_drum_decoder_cfg(drums_mode: str) -> dict:
    """Return the tuned Pro Drums decoder configuration for `drums_mode` (`v12_clean` vs legacy)."""
    return dict(V12_DRUM_DECODER_CFG if drums_mode == "v12_clean" else V7_DRUM_DECODER_CFG)
_CH_TO_CLASS = {pair: idx for idx, pair in enumerate(CLASS_TO_CH)}




def compute_toms_spectral_centroid(f7: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract normalized low-to-mid spectral centroid & energy from f7[3] (DrumSep toms Log-Mel)."""
    if f7.ndim != 3 or f7.shape[0] < 4 or f7.shape[1] == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
    toms_log = np.clip(f7[3, :, :72].astype(np.float32, copy=False), -12.0, 12.0)
    floor = float(np.exp(-12.0))
    pwr = np.maximum(0.0, np.exp(toms_log) - floor)
    bins = np.linspace(0.0, 1.0, 72, dtype=np.float32)[None, :]
    energy = pwr.sum(axis=1).astype(np.float32)
    centroid = ((pwr * bins).sum(axis=1) / np.maximum(1e-7, energy)).astype(np.float32)
    return centroid, energy


def blend_drums_v7_quad(
    p1: np.ndarray,
    p4: np.ndarray,
    p5: np.ndarray,
    p7: np.ndarray | None = None,
    class_weights: list[tuple[float, float, float, float]] | tuple[tuple[float, float, float, float], ...] | None = None,
) -> np.ndarray:
    """Blend 8-class drum probabilities per-class using (w1, w4, w5, w7) weights."""
    if class_weights is None:
        return blend_drums_v7(p1, p4, p5, class_weights=None)
    n = min(len(p1), len(p4), len(p5)) if p7 is None else min(len(p1), len(p4), len(p5), len(p7))
    out = np.empty((n, p1.shape[1]), dtype=np.float32)
    for ci, w_tuple in enumerate(class_weights):
        w1, w4, w5 = float(w_tuple[0]), float(w_tuple[1]), float(w_tuple[2])
        w7 = float(w_tuple[3]) if (p7 is not None and len(w_tuple) >= 4) else 0.0
        s = w1 + w4 + w5 + w7
        if s <= 1e-6:
            out[:, ci] = p4[:n, ci]
        else:
            acc = w1 * p1[:n, ci] + w4 * p4[:n, ci] + w5 * p5[:n, ci]
            if p7 is not None and w7 != 0.0:
                acc = acc + w7 * p7[:n, ci]
            out[:, ci] = acc / s
    return out


def blend_drums_v7(
    p1: np.ndarray,
    p4: np.ndarray,
    p5: np.ndarray,
    class_weights: list[tuple[float, float, float]] | tuple[tuple[float, float, float], ...] | None = None,
) -> np.ndarray:
    """Blend 8-class drum probabilities per-class using (w1, w4, w5) weights."""
    if class_weights is None:
        class_weights = tuple(
            (0.35, 0.35, 0.30) if ci in (0, 4, 6) else (0.40, 0.60, 0.0)
            for ci in range(NUM_CLASSES)
        )
    if len(class_weights[0]) >= 4:
        return blend_drums_v7_quad(p1, p4, p5, p7=None, class_weights=class_weights)  # type: ignore[arg-type]
    n = min(len(p1), len(p4), len(p5))
    out = np.empty((n, p1.shape[1]), dtype=np.float32)
    for ci, (w1, w4, w5) in enumerate(class_weights):
        s = float(w1) + float(w4) + float(w5)
        if s <= 1e-6:
            out[:, ci] = p4[:n, ci]
        else:
            out[:, ci] = (float(w1) * p1[:n, ci] + float(w4) * p4[:n, ci] + float(w5) * p5[:n, ci]) / s
    return out


def blend_drums_v1_v4_v5_surgical(p1: np.ndarray, p4: np.ndarray, p5: np.ndarray) -> np.ndarray:
    """Apply V5 only on kick [0], ride [4], crash [6]; keep V1+V4 unchanged on snare, hihat, and toms."""
    return blend_drums_v7(p1, p4, p5, class_weights=None)


def hits_to_class_times(hits: list[dict]) -> list[np.ndarray]:
    """Convert decoded Pro Drums hit dicts back into sorted per-class onset time arrays [0..7]."""
    buckets: list[list[float]] = [[] for _ in range(NUM_CLASSES)]
    for h in hits:
        ci = _CH_TO_CLASS.get((int(h["lane"]), bool(h["cymbal"])))
        if ci is not None:
            buckets[ci].append(float(h["t"]))
    return [np.sort(np.asarray(b, dtype=np.float64)) for b in buckets]


def infer_pro_drums_v12_clean(
    drums_stereo: np.ndarray,
    *,
    drum_refiner_v11_sess=None,
    conformer_model=None,
    conformer_ckpt: Path | None = None,
    temperatures: Sequence[float] | np.ndarray | None = None,
    thresholds: Sequence[float] | None = None,
    refiner_weights: Sequence[float] = V12_DRUM_REF11_WEIGHTS,
    use_drumsep: bool = True,
    ds_parts: dict[str, np.ndarray] | None = None,
    device: str | None = None,
    seg_frames: int = 1024,
    overlap: float = 0.5,
    on_drumsep: Callable[[], None] | None = None,
    extras_out: dict | None = None,
) -> tuple[np.ndarray, list[float], bool, str]:
    """V12 Clean 2-Model Pro Drums inference: DrumsConformerV11 (V12) + DrumOnsetRefinerV11 (2-pass).

    Strictly omits legacy drums_pro_v1/v4/v5/v7/v8, TomCQTNetV8, DrumOnsetRefinerV10, and STRUM.
    Applies per-class Temperature Scaling calibration before passing probabilities to DrumOnsetRefinerV11.
    """
    from drums_conformer_v11 import (
        infer_drums_conformer_v11_probs,
        load_drums_conformer_v11,
        resolve_drums_conformer_ckpt,
    )
    from drums_v4_model import compute_drums_v4_features
    from v8_utils import compute_tom_cqt_3ch

    drumsep_used = ds_parts is not None
    ds_envs: dict[str, np.ndarray] | None = None

    if ds_parts is None and use_drumsep:
        try:
            from pro_separator import (
                separate_drum_parts_drumsep,
                unload_separator_models,
            )

            if on_drumsep is not None:
                on_drumsep()
            ds_parts = separate_drum_parts_drumsep(drums_stereo, sr=SAMPLE_RATE, overlap=2)
            unload_separator_models("drumsep")
            drumsep_used = ds_parts is not None
        except Exception as exc:
            log.warning("V12 clean DrumSep fallback (continuing with mix-only 7-ch): %s", exc)
            ds_parts = None
            drumsep_used = False

    f7 = compute_drums_v4_features(drums_stereo, ds_parts, sr=SAMPLE_RATE)
    n_frames = int(f7.shape[1])
    if n_frames == 0:
        active_ths = [float(x) for x in (thresholds if thresholds is not None else V12_DRUM_THRESHOLDS)]
        return np.zeros((0, NUM_CLASSES), dtype=np.float32), active_ths, drumsep_used, "v12_clean"

    tom_cqt = compute_tom_cqt_3ch(ds_parts, n_frames, sr=SAMPLE_RATE)

    if ds_parts is not None:
        try:
            from pro_separator import compute_drumsep_envelopes

            ds_envs = compute_drumsep_envelopes(ds_parts, n_frames, sr=SAMPLE_RATE)
        except Exception as exc:
            log.warning("V12 clean DrumSep envelope extraction failed: %s", exc)
            ds_envs = None

    # Model 1: DrumsConformerV11 (V12-upgraded) with per-class Temperature Scaling BEFORE Stage 2
    ckpt_to_use = conformer_ckpt
    loaded_model = conformer_model
    if loaded_model is None:
        if ckpt_to_use is None:
            ckpt_to_use = resolve_drums_conformer_ckpt(prefer_v12=True)
            if ckpt_to_use is None:
                raise FileNotFoundError(
                    "No DrumsConformer checkpoint found (expected drums_conformer_v12_best.pt or drums_conformer_v11_best.pt)"
                )
        loaded_model = load_drums_conformer_v11(ckpt_to_use, device=device or "cpu")

    probs = infer_drums_conformer_v11_probs(
        f7,
        tom_cqt,
        ckpt_path=ckpt_to_use if ckpt_to_use is not None else Path(),
        model=loaded_model,
        device=device,
        seg_frames=seg_frames,
        overlap=overlap,
        temperatures=temperatures,
        apply_temperature=True,
    )

    ckpt_val_thresholds = getattr(loaded_model, "val_thresholds", None)
    temps_recorded: list[float] | None = None
    if temperatures is not None:
        temps_recorded = [float(x) for x in temperatures]
    elif loaded_model is not None and hasattr(loaded_model, "class_temperatures"):
        temps_recorded = [float(x) for x in loaded_model.class_temperatures.detach().cpu().tolist()]

    # Model 2: DrumOnsetRefinerV11 (2-pass with song-relative TomCQT normalization)
    refiner_v11_used = False
    if drum_refiner_v11_sess is not None and n_frames >= 16:
        try:
            from drum_onset_refiner_v11 import refine_drum_probs_with_v11_refiner

            if ds_envs is not None:
                n_env = min(len(probs), *(len(ds_envs[k]) for k in V10_DS_ENV_ORDER if k in ds_envs))
                ds_envs_arr = np.stack(
                    [
                        ds_envs[k][:n_env].astype(np.float32, copy=False)
                        if k in ds_envs
                        else np.zeros(n_env, dtype=np.float32)
                        for k in V10_DS_ENV_ORDER
                    ],
                    axis=0,
                )
            else:
                n_env = len(probs)
                ds_envs_arr = np.zeros((len(V10_DS_ENV_ORDER), n_env), dtype=np.float32)

            if n_env >= 16:
                probs = refine_drum_probs_with_v11_refiner(
                    probs[:n_env],
                    f7[:, :n_env, :],
                    tom_cqt[:, :n_env, :],
                    ds_envs_arr,
                    drum_refiner_v11_sess,
                    class_weights=tuple(float(w) for w in refiner_weights),
                    cand_min_prob=0.18,
                    two_pass=True,
                    fps=FPS,
                    device=device or "cpu",
                )
                refiner_v11_used = True
        except Exception as exc:
            log.warning("V12 clean DrumOnsetRefinerV11 fallback: %s", exc)
            refiner_v11_used = False

    resolved_ths = thresholds if thresholds is not None else (
        ckpt_val_thresholds
        if (isinstance(ckpt_val_thresholds, (list, tuple)) and len(ckpt_val_thresholds) == NUM_CLASSES)
        else V12_DRUM_THRESHOLDS
    )
    active_thresholds = [float(x) for x in resolved_ths]
    if extras_out is not None:
        extras_out["ds_envs"] = ds_envs
        extras_out["v12_clean"] = True
        extras_out["conformer_v12_used"] = True
        extras_out["conformer_v11_used"] = True
        extras_out["refiner_v11_used"] = refiner_v11_used
        extras_out["strum_used"] = False
        extras_out["tom_cqt_used"] = False
        extras_out["refiner_v10_used"] = False
        extras_out["legacy_models_used"] = []
        if temps_recorded is not None:
            extras_out["temperatures"] = temps_recorded

    return probs.astype(np.float32, copy=False), active_thresholds, drumsep_used, "v12_clean"


def infer_pro_drums_probs(
    drums_stereo: np.ndarray,
    sess: ort.InferenceSession | None = None,
    meta: dict | None = None,
    drums_v4_sess: ort.InferenceSession | None = None,
    drums_v4_meta: dict | None = None,
    drums_v5_sess: ort.InferenceSession | None = None,
    drums_v5_meta: dict | None = None,
    drums_v7_sess: ort.InferenceSession | None = None,
    drums_v7_meta: dict | None = None,
    drums_v8_sess: ort.InferenceSession | None = None,
    drums_v8_meta: dict | None = None,
    tom_cqt_sess: ort.InferenceSession | None = None,
    drum_refiner_v10_sess: ort.InferenceSession | None = None,
    drum_refiner_v11_sess: ort.InferenceSession | None = None,
    use_drumsep: bool = True,
    use_strum_drums: bool = True,
    use_conformer_v11: bool = True,
    strum_device: str | None = None,
    drums_mode: str = "v11_ens",
    on_drumsep: Callable[[], None] | None = None,
    extras_out: dict | None = None,
    *,
    conformer_model=None,
    conformer_ckpt: Path | None = None,
    v12_temperatures: Sequence[float] | np.ndarray | None = None,
    ds_parts_override: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, list[float], bool, str]:
    """Shared Pro Drums inference.

    - `v12_clean`: Pruned 2-model pipeline (DrumsConformerV11/V12 + DrumOnsetRefinerV11 2-pass only).
    - `v11_ens` / legacy modes: Backward-compatible multi-model ensemble.
    """
    if drums_mode == "v12_clean":
        return infer_pro_drums_v12_clean(
            drums_stereo,
            drum_refiner_v11_sess=drum_refiner_v11_sess,
            conformer_model=conformer_model,
            conformer_ckpt=conformer_ckpt,
            temperatures=v12_temperatures,
            use_drumsep=use_drumsep,
            ds_parts=ds_parts_override,
            device=strum_device,
            on_drumsep=on_drumsep,
            extras_out=extras_out,
        )

    if sess is None or meta is None:
        raise ValueError(f"Legacy drums_mode={drums_mode!r} requires base ONNX sess and meta")

    drums_mono = drums_stereo.mean(axis=0).astype(np.float32)
    probs = predict_drums_onnx(drums_mono, sess)
    active_thresholds = [float(x) for x in meta["thresholds"]]
    drumsep_used = False
    active_mode = "v1"
    ds_parts = None
    ds_envs = None

    if use_drumsep:
        try:
            from pro_separator import (
                compute_drumsep_envelopes,
                fuse_drumsep_with_probs,
                separate_drum_parts_drumsep,
                unload_separator_models,
            )

            if on_drumsep is not None:
                on_drumsep()
            ds_parts = separate_drum_parts_drumsep(drums_stereo, sr=SAMPLE_RATE, overlap=2)
            unload_separator_models("drumsep")
            if ds_parts is not None:
                probs = fuse_drumsep_with_probs(probs, ds_parts, sr=SAMPLE_RATE)
                ds_envs = compute_drumsep_envelopes(ds_parts, len(probs), sr=SAMPLE_RATE)
                if extras_out is not None:
                    extras_out["ds_envs"] = ds_envs
                drumsep_used = True
                active_mode = "v1+drumsep"
        except Exception as exc:
            log.warning("Drums pipeline fallback (%s): %s", "ds_parts =".strip(), exc)
            ds_parts = None
            ds_envs = None
            drumsep_used = False

    if (
        ds_parts is not None
        and drums_v4_sess is not None
        and drums_v4_meta is not None
        and drums_mode in ("v4_7ch", "v1_v4_ens", "v1_v4_v5_surg", "v7_ens", "v8_ens", "v10_ens", "v11_ens")
    ):
        try:
            from drums_v4_model import compute_drums_v4_features

            f7 = compute_drums_v4_features(drums_stereo, ds_parts, sr=SAMPLE_RATE)
            p_d4 = predict_multichannel_onnx(f7, drums_v4_sess, NUM_CLASSES)
            if drums_mode == "v4_7ch":
                probs = p_d4
                active_thresholds = [float(x) for x in drums_v4_meta["thresholds"]]
                active_mode = "v4_7ch"
            elif drums_mode in ("v7_ens", "v8_ens", "v10_ens", "v11_ens") and drums_v5_sess is not None and drums_v7_sess is not None:
                p_d5 = predict_multichannel_onnx(f7, drums_v5_sess, NUM_CLASSES)
                p_d7 = predict_multichannel_onnx(f7, drums_v7_sess, NUM_CLASSES)
                probs = blend_drums_v7_quad(probs, p_d4, p_d5, p7=p_d7, class_weights=V7_DRUM_CLASS_WEIGHTS)
                active_thresholds = list(V7_DRUM_THRESHOLDS)
                active_mode = "v7_ens"
                if drums_mode in ("v8_ens", "v10_ens", "v11_ens") and (drums_v8_sess is not None or tom_cqt_sess is not None):
                    if drums_v8_sess is not None:
                        p_d8 = predict_multichannel_onnx(f7, drums_v8_sess, NUM_CLASSES)
                        n8 = min(len(probs), len(p_d8))
                        probs = probs[:n8].copy()
                        for ci in range(NUM_CLASSES):
                            w = float(V8_DRUM_BLEND_WEIGHTS[ci])
                            if w > 0.0:
                                probs[:, ci] = (1.0 - w) * probs[:, ci] + w * p_d8[:n8, ci]

                    # Compute 3-ch TomCQT early so BOTH DrumsConformerV11 and TomCQTNetV8/Refiners share it!
                    tom_cqt = None
                    if tom_cqt_sess is not None or drums_mode == "v11_ens":
                        try:
                            from v8_utils import compute_tom_cqt_3ch

                            tom_cqt = compute_tom_cqt_3ch(ds_parts, len(probs), sr=SAMPLE_RATE)
                        except Exception as exc:
                            log.warning("Drums pipeline fallback (%s): %s", "tom_cqt =".strip(), exc)
                            tom_cqt = None

                    conf11_used = False
                    p_c11 = None
                    if drums_mode == "v11_ens" and use_conformer_v11:
                        try:
                            from drums_conformer_v11 import infer_drums_conformer_v11_probs, is_drums_conformer_v11_available

                            if is_drums_conformer_v11_available():
                                p_c11_raw = infer_drums_conformer_v11_probs(
                                    f7,
                                    tom_cqt,
                                    device=strum_device,
                                    seg_frames=1024,
                                    overlap=0.5,
                                )
                                p_c11 = np.power(np.clip(p_c11_raw, 0.0, 1.0), V11_CONF_GAMMA).astype(np.float32)
                                conf11_used = True
                                if extras_out is not None:
                                    extras_out["conformer_v11_used"] = True
                        except Exception as exc:
                            log.warning("Drums pipeline fallback (%s): %s", "p_c11 =".strip(), exc)
                            p_c11 = None
                            conf11_used = False
                            if extras_out is not None:
                                extras_out["conformer_v11_used"] = False

                    strum_used = False
                    if drums_mode in ("v10_ens", "v11_ens") and use_strum_drums:
                        try:
                            from strum_drums import infer_strum_v14_and_phase3_probs, is_strum_available

                            if is_strum_available():
                                st_res = infer_strum_v14_and_phase3_probs(
                                    drums_mono,
                                    len(probs),
                                    device=strum_device,
                                )
                                p_p3 = st_res["p_p3_mc"]
                                p_v14 = st_res["p_v14_cls"]
                                if conf11_used and p_c11 is not None:
                                    n11 = min(len(probs), len(p_p3), len(p_v14), len(p_c11))
                                    blended = np.empty((n11, NUM_CLASSES), dtype=np.float32)
                                    for ci in range(NUM_CLASSES):
                                        wc, w8, wp, w4 = V11_DRUM_W_C11[ci], V11_DRUM_W_V8[ci], V11_DRUM_W_P3[ci], V11_DRUM_W_V14[ci]
                                        blended[:, ci] = (
                                            wc * p_c11[:n11, ci] + w8 * probs[:n11, ci] + wp * p_p3[:n11, ci] + w4 * p_v14[:n11, ci]
                                        ) / (wc + w8 + wp + w4)
                                    probs = blended
                                else:
                                    n10 = min(len(probs), len(p_p3), len(p_v14))
                                    blended = np.empty((n10, NUM_CLASSES), dtype=np.float32)
                                    for ci in range(NUM_CLASSES):
                                        a, b, d = V10_DRUM_W_V8[ci], V10_DRUM_W_P3[ci], V10_DRUM_W_V14[ci]
                                        blended[:, ci] = (
                                            a * probs[:n10, ci] + b * p_p3[:n10, ci] + d * p_v14[:n10, ci]
                                        ) / (a + b + d)
                                    probs = blended
                                strum_used = True
                                if extras_out is not None:
                                    extras_out["strum_used"] = True
                        except Exception as exc:
                            log.warning("Drums pipeline fallback (%s): %s", "strum_used =".strip(), exc)
                            strum_used = False
                            if extras_out is not None:
                                extras_out["strum_used"] = False

                    if tom_cqt_sess is not None and tom_cqt is not None:
                        try:
                            from tom_cqt_model import refine_probs_with_tom_cqt

                            probs = refine_probs_with_tom_cqt(
                                probs,
                                tom_cqt,
                                ds_envs or {},
                                tom_cqt_sess,
                                fps=FPS,
                                **V8_TOM_CQT_CFG,
                            )
                            if extras_out is not None:
                                extras_out["tom_cqt_used"] = True
                        except Exception as exc:
                            log.warning("TomCQT refinement failed: %s", exc)
                            if extras_out is not None:
                                extras_out["tom_cqt_used"] = False

                    ds_envs_arr = None
                    if (
                        drums_mode in ("v10_ens", "v11_ens")
                        and tom_cqt is not None
                        and ds_envs is not None
                        and (drum_refiner_v10_sess is not None or drum_refiner_v11_sess is not None)
                    ):
                        n_env = min(len(probs), *(len(ds_envs[k]) for k in V10_DS_ENV_ORDER if k in ds_envs))
                        if n_env >= 16:
                            ds_envs_arr = np.stack(
                                [
                                    ds_envs[k][:n_env].astype(np.float32, copy=False)
                                    if k in ds_envs
                                    else np.zeros(n_env, dtype=np.float32)
                                    for k in V10_DS_ENV_ORDER
                                ],
                                axis=0,
                            )

                    refiner_v10_used = False
                    if drums_mode in ("v10_ens", "v11_ens") and drum_refiner_v10_sess is not None and ds_envs_arr is not None and tom_cqt is not None:
                        try:
                            from drum_onset_refiner_v10 import refine_drum_probs_with_v10_refiner

                            n_env = ds_envs_arr.shape[1]
                            rw10 = V11_DRUM_REF10_WEIGHTS if drums_mode == "v11_ens" else V10_DRUM_REFINER_WEIGHTS
                            probs = refine_drum_probs_with_v10_refiner(
                                probs[:n_env],
                                f7[:, :n_env, :],
                                tom_cqt[:, :n_env, :],
                                ds_envs_arr,
                                drum_refiner_v10_sess,
                                class_weights=rw10,
                                cand_min_prob=0.22,
                                fps=FPS,
                            )
                            refiner_v10_used = True
                            if extras_out is not None:
                                extras_out["refiner_v10_used"] = True
                        except Exception as exc:
                            log.warning("Drums pipeline fallback (%s): %s", "refiner_v10_used =".strip(), exc)
                            refiner_v10_used = False
                            if extras_out is not None:
                                extras_out["refiner_v10_used"] = False

                    refiner_v11_used = False
                    if drums_mode == "v11_ens" and drum_refiner_v11_sess is not None and ds_envs_arr is not None and tom_cqt is not None:
                        try:
                            from drum_onset_refiner_v11 import refine_drum_probs_with_v11_refiner

                            n_env = min(len(probs), ds_envs_arr.shape[1])
                            probs = refine_drum_probs_with_v11_refiner(
                                probs[:n_env],
                                f7[:, :n_env, :],
                                tom_cqt[:, :n_env, :],
                                ds_envs_arr[:, :n_env],
                                drum_refiner_v11_sess,
                                class_weights=V11_DRUM_REF11_WEIGHTS,
                                cand_min_prob=0.20,
                                two_pass=True,
                                fps=FPS,
                            )
                            refiner_v11_used = True
                            if extras_out is not None:
                                extras_out["refiner_v11_used"] = True
                        except Exception as exc:
                            log.warning("Drums pipeline fallback (%s): %s", "refiner_v11_used =".strip(), exc)
                            refiner_v11_used = False
                            if extras_out is not None:
                                extras_out["refiner_v11_used"] = False

                    if drums_mode == "v11_ens" and (conf11_used or refiner_v11_used):
                        active_thresholds = list(V11_DRUM_THRESHOLDS if strum_used else V8_DRUM_THRESHOLDS)
                        active_mode = "v11_ens"
                    elif drums_mode in ("v10_ens", "v11_ens") and (strum_used or refiner_v10_used):
                        active_thresholds = list(V10_DRUM_THRESHOLDS if strum_used else V8_DRUM_THRESHOLDS)
                        active_mode = "v10_ens"
                    else:
                        active_thresholds = list(V8_DRUM_THRESHOLDS)
                        active_mode = "v8_ens"
            elif drums_mode in ("v1_v4_v5_surg", "v7_ens", "v8_ens", "v10_ens", "v11_ens") and drums_v5_sess is not None:
                p_d5 = predict_multichannel_onnx(f7, drums_v5_sess, NUM_CLASSES)
                probs = blend_drums_v1_v4_v5_surgical(probs, p_d4, p_d5)
                active_thresholds = list(SURGICAL_DRUM_THRESHOLDS)
                active_mode = "v1_v4_v5_surg"
            else:
                n_d = min(len(probs), len(p_d4))
                probs = (0.40 * probs[:n_d] + 0.60 * p_d4[:n_d]).astype(np.float32, copy=False)
                active_thresholds = [
                    0.5 * (float(a) + float(b))
                    for a, b in zip(meta["thresholds"], drums_v4_meta["thresholds"])
                ]
                active_mode = "v1_v4_ens"
        except Exception as exc:
            log.warning("Drums pipeline stage failed: %s", exc)

    return probs, active_thresholds, drumsep_used, active_mode


def _viterbi_cymbal_hits(
    probs: np.ndarray,
    eff_thresholds: list[float],
    fill_mask: np.ndarray,
    drumsep_envs: dict[str, np.ndarray] | None = None,
    groove_stay_bonus: float = 1.6,
    cymbal_ds_w: float = 0.0,
    hh_ride_excl_th: float = 0.92,
    hh_silence_gate: float = 0.0,
    ride_silence_gate: float = 0.0,
    fps: float = FPS,
    bpm: float | None = None,
    use_dynamic_gap: bool = True,
) -> list[dict]:
    """Disambiguate hihat (lane 2) vs ride (lane 3) via 2-state groove Viterbi & strict mutual exclusion."""
    n_frames = len(probs)
    hh_times = pick_peaks(
        probs[:, 2],
        eff_thresholds[2],
        MIN_GAP_FRAMES[2],
        fps=fps,
        bpm=bpm,
        dynamic_suppression=use_dynamic_gap,
    )
    rr_times = pick_peaks(
        probs[:, 4],
        eff_thresholds[4],
        MIN_GAP_FRAMES[4],
        fps=fps,
        bpm=bpm,
        dynamic_suppression=use_dynamic_gap,
    )

    # Merge nearby cymbal candidates within +-30 ms around peak max(p_hh, p_ride)
    raw_cands: list[tuple[float, float]] = []
    for t in hh_times:
        f = min(n_frames - 1, max(0, int(round(t * fps)))) if n_frames else 0
        raw_cands.append((float(t), float(probs[f, 2])))
    for t in rr_times:
        f = min(n_frames - 1, max(0, int(round(t * fps)))) if n_frames else 0
        raw_cands.append((float(t), float(probs[f, 4])))
    raw_cands.sort(key=lambda x: x[0])
    if not raw_cands:
        return []

    events: list[dict] = []
    ds_hh = drumsep_envs.get("hh") if drumsep_envs else None
    ds_rr = drumsep_envs.get("ride") if drumsep_envs else None
    for t, _ in raw_cands:
        f = min(n_frames - 1, max(0, int(round(t * fps)))) if n_frames else 0
        lo, hi = max(0, f - 1), min(n_frames, f + 2)
        p_hh = float(np.max(probs[lo:hi, 2])) if hi > lo else float(probs[f, 2])
        p_rr = float(np.max(probs[lo:hi, 4])) if hi > lo else float(probs[f, 4])
        if events and abs(t - events[-1]["t"]) <= 0.030:
            prev = events[-1]
            prev_max = max(prev["p_hh"], prev["p_rr"])
            prev["p_hh"] = max(prev["p_hh"], p_hh)
            prev["p_rr"] = max(prev["p_rr"], p_rr)
            if max(p_hh, p_rr) > prev_max:
                prev["t"] = t
                prev["f"] = f
            continue
        events.append({"t": t, "f": f, "p_hh": p_hh, "p_rr": p_rr})

    n_ev = len(events)
    em = np.zeros((n_ev, 2), dtype=np.float32)  # 0 = hihat, 1 = ride
    th_hh, th_rr = eff_thresholds[2], eff_thresholds[4]
    for k, ev in enumerate(events):
        p_hh, p_rr = ev["p_hh"], ev["p_rr"]
        m_hh = (p_hh - th_hh) / max(0.05, 1.0 - th_hh)
        m_rr = (p_rr - th_rr) / max(0.05, 1.0 - th_rr)
        ld = float(np.log(max(1e-3, p_hh) / max(1e-3, p_rr))) + 1.5 * (m_hh - m_rr)
        if ds_hh is not None and ds_rr is not None and cymbal_ds_w != 0.0 and len(ds_hh) == n_frames:
            f = ev["f"]
            lo, hi = max(0, f - 1), min(n_frames, f + 2)
            eh = float(np.max(ds_hh[lo:hi]))
            er = float(np.max(ds_rr[lo:hi]))
            ld += float(cymbal_ds_w) * (eh - er)
        em[k, 0] = 0.5 * ld
        em[k, 1] = -0.5 * ld

    dp = np.zeros((n_ev, 2), dtype=np.float32)
    back = np.zeros((n_ev, 2), dtype=np.int32)
    dp[0] = em[0]
    for k in range(1, n_ev):
        dt = events[k]["t"] - events[k - 1]["t"]
        stay = float(groove_stay_bonus) if dt <= 1.8 else (0.5 * float(groove_stay_bonus) if dt <= 3.5 else 0.0)
        tr = np.asarray([[stay, 0.0], [0.0, stay]], dtype=np.float32)
        sc = dp[k - 1][:, None] + tr
        bp = np.argmax(sc, axis=0)
        dp[k] = sc[bp, [0, 1]] + em[k]
        back[k] = bp

    states = np.zeros(n_ev, dtype=np.int32)
    states[-1] = int(np.argmax(dp[-1]))
    for k in range(n_ev - 2, -1, -1):
        states[k] = back[k + 1, states[k + 1]]

    out: list[dict] = []
    for k, ev in enumerate(events):
        p_hh, p_rr = ev["p_hh"], ev["p_rr"]
        f = ev["f"]
        lo2, hi2 = max(0, f - 2), min(n_frames, f + 3)
        both_strong = (p_hh >= hh_ride_excl_th) and (p_rr >= hh_ride_excl_th)
        chosen = [0, 1] if both_strong else [int(states[k])]
        for st in chosen:
            if st == 0:
                if hh_silence_gate > 0.0 and ds_hh is not None and len(ds_hh) == n_frames and p_hh < 0.56:
                    if float(np.max(ds_hh[lo2:hi2])) < hh_silence_gate:
                        continue
                conf = (p_hh - th_hh) / max(0.05, 1.0 - th_hh)
                out.append({"t": ev["t"], "lane": 2, "cymbal": True, "conf": conf, "prob": p_hh, "cls": "hihat", "f": f})
            else:
                if ride_silence_gate > 0.0 and ds_rr is not None and len(ds_rr) == n_frames and p_rr < 0.66:
                    if float(np.max(ds_rr[lo2:hi2])) < ride_silence_gate:
                        continue
                conf = (p_rr - th_rr) / max(0.05, 1.0 - th_rr)
                out.append({"t": ev["t"], "lane": 3, "cymbal": True, "conf": conf, "prob": p_rr, "cls": "ride", "f": f})
    return out


def probs_to_hits(
    probs: np.ndarray,
    thresholds: list[float],
    sensitivity: int = 2,
    fps: float = FPS,
    drumsep_envs: dict[str, np.ndarray] | None = None,
    use_cymbal_viterbi: bool = False,
    groove_stay_bonus: float = 1.6,
    cymbal_ds_w: float = 0.0,
    hh_ride_excl_th: float = 0.92,
    crash_suppress_cym_th: float = 0.72,
    toms_centroid: np.ndarray | None = None,
    use_tom_disambig: bool = False,
    ft_rescue_ratio: float = 0.65,
    ft_min_prob: float = 0.36,
    ft_centroid_q: float = 0.35,
    hh_silence_gate: float = 0.0,
    ride_silence_gate: float = 0.0,
    snare_silence_gate: float = 0.0,
    snare_kick_bleed_gate: float = 0.0,
    snare_ghost_burst_gate: float = 0.0,
    kick_silence_gate: float = 0.0,
    tom_silence_gate: float = 0.0,
    tom_ks_bleed_gate: float = 0.0,
    kick_companion_rescue: bool = False,
    bpm: float | None = None,
    use_dynamic_gap: bool = True,
) -> list[dict]:
    """Convert (T, 8) probabilities to clean Pro Drums hit list with BPM/density-adaptive NMS & groove smoothing."""
    sens_offset = [0.08, 0.04, 0.0, -0.05][max(0, min(3, int(sensitivity)))]
    n_frames = len(probs)
    eff_thresholds = [
        min(0.90, max(0.25, float(thresholds[c_idx]) + sens_offset))
        for c_idx in range(len(DRUM_CLASSES))
    ]

    # Precompute song-relative DrumSep tom energy reference so K/S bleed gating only activates
    # on songs where DrumSep actually captures toms/bongos (leaving electronic/cowbell kits untouched).
    ds_tm_arr = drumsep_envs.get("toms") if drumsep_envs is not None else None
    ds_kk_arr = drumsep_envs.get("kick") if drumsep_envs is not None else None
    ds_sn_arr = drumsep_envs.get("snare") if drumsep_envs is not None else None
    has_ds_tm = ds_tm_arr is not None and len(ds_tm_arr) == n_frames and n_frames > 0
    has_ds_kk = ds_kk_arr is not None and len(ds_kk_arr) == n_frames and n_frames > 0
    has_ds_sn = ds_sn_arr is not None and len(ds_sn_arr) == n_frames and n_frames > 0
    tom_rel_cap = 0.0
    if tom_ks_bleed_gate > 0.0 and has_ds_tm and (has_ds_kk or has_ds_sn):
        solo_tms: list[float] = []
        for tc_idx in (3, 5, 7):
            for t_pk in pick_peaks(
                probs[:, tc_idx],
                eff_thresholds[tc_idx],
                MIN_GAP_FRAMES[tc_idx],
                fps=fps,
                bpm=bpm,
                dynamic_suppression=use_dynamic_gap,
            ):
                fpk = min(n_frames - 1, max(0, int(round(t_pk * fps))))
                lo_s, hi_s = max(0, fpk - 2), min(n_frames, fpk + 3)
                if float(np.max(probs[lo_s:hi_s, 0])) < 0.50 and float(np.max(probs[lo_s:hi_s, 1])) < 0.50:
                    solo_tms.append(float(np.max(ds_tm_arr[lo_s:hi_s])))
        tom_med = float(np.median(solo_tms)) if len(solo_tms) >= 3 else float(np.percentile(ds_tm_arr, 99.5))
        if tom_med >= 0.35:
            tom_rel_cap = min(float(tom_ks_bleed_gate), 0.30 * tom_med)

    def _is_tom_ks_bleed(f_idx: int, p_tom: float) -> bool:
        if tom_rel_cap <= 0.0 or p_tom >= 0.85:
            return False
        lo2, hi2 = max(0, f_idx - 2), min(n_frames, f_idx + 3)
        if float(np.max(ds_tm_arr[lo2:hi2])) >= tom_rel_cap:
            return False
        k_hit = has_ds_kk and float(np.max(probs[lo2:hi2, 0])) >= 0.82 and float(np.max(ds_kk_arr[lo2:hi2])) >= 0.60
        s_hit = has_ds_sn and float(np.max(probs[lo2:hi2, 1])) >= 0.82 and float(np.max(ds_sn_arr[lo2:hi2])) >= 0.60
        return bool(k_hit or s_hit)

    # Gated Tom Fill Boost: mark +-0.28s context only around strong non-bleed tom anchors
    fill_mask = np.zeros(n_frames, dtype=bool)
    pad_fill = int(round(0.28 * fps))
    for c_idx in (3, 5, 7):
        anchor_th = min(0.90, eff_thresholds[c_idx] + 0.05)
        anchors = pick_peaks(
            probs[:, c_idx],
            anchor_th,
            MIN_GAP_FRAMES[c_idx],
            fps=fps,
            bpm=bpm,
            dynamic_suppression=use_dynamic_gap,
        )
        for t in anchors:
            f = min(n_frames - 1, max(0, int(round(t * fps)))) if n_frames else 0
            if n_frames and _is_tom_ks_bleed(f, float(probs[f, c_idx])):
                continue
            fill_mask[max(0, f - pad_fill) : min(n_frames, f + pad_fill + 1)] = True

    raw_hits: list[dict] = []
    if use_cymbal_viterbi:
        raw_hits.extend(
            _viterbi_cymbal_hits(
                probs,
                eff_thresholds,
                fill_mask,
                drumsep_envs=drumsep_envs,
                groove_stay_bonus=groove_stay_bonus,
                cymbal_ds_w=cymbal_ds_w,
                hh_ride_excl_th=hh_ride_excl_th,
                hh_silence_gate=hh_silence_gate,
                ride_silence_gate=ride_silence_gate,
                fps=fps,
                bpm=bpm,
                use_dynamic_gap=use_dynamic_gap,
            )
        )

    for c_idx, cls_name in enumerate(DRUM_CLASSES):
        if use_cymbal_viterbi and c_idx in (2, 4):
            continue
        th = eff_thresholds[c_idx]
        if c_idx in (3, 5):
            fill_th = max(0.56, th - 0.05)
        elif c_idx == 7:
            fill_th = max(0.60, th - 0.03)
        else:
            fill_th = th
        pick_th = fill_th if c_idx in (3, 5, 7) else th

        times = pick_peaks(
            probs[:, c_idx],
            pick_th,
            MIN_GAP_FRAMES[c_idx],
            fps=fps,
            bpm=bpm,
            dynamic_suppression=use_dynamic_gap,
        )
        lane, is_cymbal = CLASS_TO_CH[c_idx]
        for t in times:
            f = min(n_frames - 1, max(0, int(round(t * fps)))) if n_frames else 0
            p_val = float(probs[f, c_idx])
            cymbal_busy = (probs[f, 2] >= 0.65) or (probs[f, 4] >= 0.65)
            in_fill = bool((c_idx in (3, 5, 7)) and fill_mask[f] and not cymbal_busy)
            used_th = fill_th if in_fill else th
            if p_val < used_th:
                continue

            # Suppress kick bleed masquerading as floor tom
            if c_idx == 7 and n_frames > 0:
                k_max = float(np.max(probs[max(0, f - 2) : min(n_frames, f + 3), 0]))
                if use_tom_disambig:
                    if k_max >= 0.80 and p_val < 0.68:
                        continue
                elif k_max >= 0.75:
                    if p_val < 0.72 or (not in_fill and p_val < 0.76):
                        continue

            # Acoustic DrumSep anti-ghost gates for snare & kick (suppress -20..-24 dB Log-Mel ghosts & kick-bleed snares)
            if drumsep_envs is not None and n_frames > 0:
                lo2, hi2 = max(0, f - 2), min(n_frames, f + 3)
                if c_idx == 1:
                    ds_sn = drumsep_envs.get("snare")
                    ds_kk = drumsep_envs.get("kick")
                    if ds_sn is not None and len(ds_sn) == n_frames:
                        e_sn = float(np.max(ds_sn[lo2:hi2]))
                        if snare_silence_gate > 0.0 and p_val < 0.78 and e_sn < snare_silence_gate:
                            continue
                        if (
                            snare_kick_bleed_gate > 0.0
                            and p_val < 0.80
                            and e_sn < snare_kick_bleed_gate
                            and ds_kk is not None
                            and len(ds_kk) == n_frames
                        ):
                            k_prob = float(np.max(probs[lo2:hi2, 0]))
                            e_kk = float(np.max(ds_kk[lo2:hi2]))
                            if k_prob >= 0.72 and e_kk >= 0.40:
                                continue
                elif c_idx == 0 and kick_silence_gate > 0.0 and p_val < 0.76:
                    ds_kk = drumsep_envs.get("kick")
                    if ds_kk is not None and len(ds_kk) == n_frames and float(np.max(ds_kk[lo2:hi2])) < kick_silence_gate:
                        continue
                elif c_idx in (3, 5, 7) and (tom_silence_gate > 0.0 or tom_rel_cap > 0.0):
                    if has_ds_tm:
                        if tom_silence_gate > 0.0 and p_val < 0.94 and float(np.max(ds_tm_arr[lo2:hi2])) < tom_silence_gate:
                            continue
                        if _is_tom_ks_bleed(f, p_val):
                            continue

            conf = (p_val - used_th) / max(0.05, 1.0 - used_th)
            if in_fill:
                conf += 0.05
            raw_hits.append(
                {
                    "t": float(t),
                    "lane": lane,
                    "cymbal": is_cymbal,
                    "conf": conf,
                    "prob": p_val,
                    "cls": cls_name,
                    "f": f,
                }
            )

    raw_hits.sort(key=lambda h: (h["t"], -h["conf"]))

    # Resolve cymbal vs tom (within +-20..25ms) while preserving fast 20ms same-class hits (blast beats / double bass)
    cross_cym_conflict_sec = 0.020 if (bpm is not None and bpm >= 165.0) else 0.025
    max_scan_sec = max(cross_cym_conflict_sec, max(MIN_GAP_FRAMES) / float(fps))
    resolved: list[dict] = []
    for h in raw_hits:
        h_ci = _CH_TO_CLASS.get((int(h["lane"]), bool(h["cymbal"])), 0)
        same_cls_conflict_sec = max(0.012, (MIN_GAP_FRAMES[h_ci] - 0.5) / float(fps))
        conflict_idx = None
        for idx in range(len(resolved) - 1, -1, -1):
            prev = resolved[idx]
            dt = h["t"] - prev["t"]
            if dt > max_scan_sec:
                break
            if prev["lane"] == h["lane"]:
                limit = same_cls_conflict_sec if (prev["cymbal"] == h["cymbal"]) else cross_cym_conflict_sec
                if dt <= limit:
                    conflict_idx = idx
                    break
        if conflict_idx is None:
            resolved.append(h)
        elif h["conf"] > resolved[conflict_idx]["conf"]:
            resolved[conflict_idx] = h

    resolved.sort(key=lambda h: (h["t"], h["lane"]))

    # Suppress quiet ghost snare echoes sitting 15..120 ms next to a strong real snare (keeps genuine rolls where every hit has real snare energy)
    if snare_ghost_burst_gate > 0.0 and drumsep_envs is not None and n_frames > 0:
        ds_sn = drumsep_envs.get("snare")
        if ds_sn is not None and len(ds_sn) == n_frames:
            strong_sn_times = np.asarray(
                [
                    h["t"]
                    for h in resolved
                    if h["cls"] == "snare"
                    and float(np.max(ds_sn[max(0, int(h["f"]) - 2) : min(n_frames, int(h["f"]) + 3)])) >= 0.35
                ],
                dtype=np.float64,
            )
            if len(strong_sn_times):
                pruned: list[dict] = []
                for h in resolved:
                    if h["cls"] == "snare" and h["prob"] < 0.80:
                        f_h = int(h["f"])
                        e_sn = float(np.max(ds_sn[max(0, f_h - 2) : min(n_frames, f_h + 3)]))
                        if e_sn < snare_ghost_burst_gate:
                            d_strong = np.abs(strong_sn_times - float(h["t"]))
                            if np.any((d_strong >= 0.015) & (d_strong <= 0.120)):
                                continue
                    pruned.append(h)
                resolved = pruned

    if use_tom_disambig and n_frames > 0:
        has_cent = toms_centroid is not None and len(toms_centroid) == n_frames
        tom_frames = (
            [h["f"] for h in resolved if h["cls"] in ("tom1", "tom2", "floor_tom") and 0 <= h["f"] < n_frames]
            if has_cent
            else []
        )
        q_low = (
            float(np.percentile(toms_centroid[tom_frames], float(ft_centroid_q) * 100.0))
            if (has_cent and len(tom_frames) >= 6)
            else None
        )
        ft_times = np.asarray([h["t"] for h in resolved if h["cls"] == "floor_tom"], dtype=np.float64)
        for h in resolved:
            if h["cls"] != "tom2":
                continue
            if len(ft_times) and np.any(np.abs(ft_times - h["t"]) <= 0.030):
                continue
            if any(x["lane"] == 4 and abs(x["t"] - h["t"]) <= 0.025 for x in resolved):
                continue
            f = int(h["f"])
            p_ft = float(np.max(probs[max(0, f - 1) : min(n_frames, f + 2), 7]))
            p_kick = float(np.max(probs[max(0, f - 2) : min(n_frames, f + 3), 0]))
            if p_kick < 0.78 and p_ft >= float(ft_min_prob):
                is_low_cent = q_low is not None and float(toms_centroid[f]) <= q_low
                eff_ft = p_ft * (1.12 if is_low_cent else 1.0)
                if eff_ft >= float(ft_rescue_ratio) * float(h["prob"]):
                    h["cls"] = "floor_tom"
                    h["lane"] = 4
                    h["cymbal"] = False
                    h["prob"] = p_ft

    if kick_companion_rescue and drumsep_envs is not None and n_frames > 0 and resolved:
        ds_cr = drumsep_envs.get("crash")
        ds_hh = drumsep_envs.get("hh")
        ds_rr = drumsep_envs.get("ride")
        ds_sn = drumsep_envs.get("snare")
        has_envs = all(arr is not None and len(arr) == n_frames for arr in (ds_cr, ds_hh, ds_rr, ds_sn))
        if has_envs:
            hand_times = np.asarray([h["t"] for h in resolved if h["lane"] != 0], dtype=np.float64)
            cym_hits = [(h["t"], h["cls"]) for h in resolved if h["cls"] in ("hihat", "ride")]
            rescued: list[dict] = []
            for h in resolved:
                if h["cls"] != "kick" or h["prob"] < 0.65:
                    continue
                tk = float(h["t"])
                if len(hand_times) and np.any(np.abs(hand_times - tk) <= 0.035):
                    continue
                fk = int(h["f"])
                lo, hi = max(0, fk - 2), min(n_frames, fk + 3)
                e_cr = float(np.max(ds_cr[lo:hi]))
                e_hh = float(np.max(ds_hh[lo:hi]))
                e_rr = float(np.max(ds_rr[lo:hi]))
                e_sn = float(np.max(ds_sn[lo:hi]))
                p_cr = float(np.max(probs[lo:hi, 6]))
                p_hh = float(np.max(probs[lo:hi, 2]))
                p_rr = float(np.max(probs[lo:hi, 4]))
                p_sn = float(np.max(probs[lo:hi, 1]))

                # Priority 1: Crash + Kick masked by low-end kick energy
                if p_cr >= max(0.46, eff_thresholds[6] - 0.12) and e_cr >= 0.34 and e_cr >= max(e_hh, e_rr) * 1.05:
                    rescued.append({"t": tk, "lane": 4, "cymbal": True, "conf": 0.12, "prob": p_cr, "cls": "crash", "f": fk})
                    continue
                # Priority 2: Snare + Kick
                if p_sn >= max(0.30, eff_thresholds[1] - 0.05) and e_sn >= 0.36:
                    rescued.append({"t": tk, "lane": 1, "cymbal": False, "conf": 0.12, "prob": p_sn, "cls": "snare", "f": fk})
                    continue
                # Priority 3: Groove-consistent Hi-Hat or Ride + Kick
                near_hh = sum(1 for tc, cl in cym_hits if abs(tc - tk) <= 1.6 and cl == "hihat")
                near_rr = sum(1 for tc, cl in cym_hits if abs(tc - tk) <= 1.6 and cl == "ride")
                prefer_rr = near_rr > near_hh
                if (not prefer_rr) and p_hh >= max(0.38, eff_thresholds[2] - 0.08) and e_hh >= 0.30:
                    rescued.append({"t": tk, "lane": 2, "cymbal": True, "conf": 0.10, "prob": p_hh, "cls": "hihat", "f": fk})
                elif p_rr >= max(0.48, eff_thresholds[4] - 0.12) and e_rr >= 0.32:
                    rescued.append({"t": tk, "lane": 3, "cymbal": True, "conf": 0.10, "prob": p_rr, "cls": "ride", "f": fk})
                elif p_hh >= max(0.40, eff_thresholds[2] - 0.06) and e_hh >= 0.34:
                    rescued.append({"t": tk, "lane": 2, "cymbal": True, "conf": 0.10, "prob": p_hh, "cls": "hihat", "f": fk})
            if rescued:
                resolved.extend(rescued)
                resolved.sort(key=lambda h: (h["t"], h["lane"]))

    if use_cymbal_viterbi:
        crash_times = np.asarray([h["t"] for h in resolved if h["cls"] == "crash" and h["prob"] >= crash_suppress_cym_th], dtype=np.float64)
        smoothed = []
        for h in resolved:
            if h["cls"] in ("hihat", "ride") and h["prob"] < 0.80 and len(crash_times):
                if np.any(np.abs(crash_times - h["t"]) <= 0.025):
                    continue
            smoothed.append({k: v for k, v in h.items() if k != "f"})
        smoothed.sort(key=lambda h: (h["t"], h["lane"]))
        return smoothed

    # Hi-hat / Ride Groove Smoother: fix isolated stray ride detections mid hi-hat groove
    ride_times = np.asarray([h["t"] for h in resolved if h["cls"] == "ride"], dtype=np.float64)
    hh_times = np.asarray([h["t"] for h in resolved if h["cls"] == "hihat"], dtype=np.float64)
    smoothed: list[dict] = []
    for h in resolved:
        if h["cls"] == "ride" and h["prob"] < 0.85:
            t = h["t"]
            near_rides = int(np.sum(np.abs(ride_times - t) <= 1.5)) - 1
            near_hhs = int(np.sum(np.abs(hh_times - t) <= 1.0))
            if near_rides <= 0 and near_hhs >= 2:
                p_hh = float(probs[h["f"], 2]) if 0 <= h["f"] < n_frames else 0.0
                if p_hh >= 0.32:
                    if any(prev["lane"] == 2 and t - prev["t"] <= 0.025 for prev in smoothed[-4:]):
                        continue
                    h = {
                        "t": t,
                        "lane": 2,
                        "cymbal": True,
                        "conf": max(0.05, h["conf"] * 0.8),
                        "prob": p_hh,
                        "cls": "hihat",
                    }
                elif h["prob"] < 0.76:
                    continue
        smoothed.append({k: v for k, v in h.items() if k != "f"})

    smoothed.sort(key=lambda h: (h["t"], h["lane"]))
    return smoothed




def quantize_drum_hits(
    hits: list[dict],
    to_tick: Callable[[float], float],
    res: int = RES,
    to_sec: Callable[[float], float] | None = None,
    chord_cluster_sec: float = 0.036,
) -> list[tuple[int, int, bool]]:
    """Quantize Pro Drums hits with polyphonic chord-onset clustering, triplet gating, anti-drift, and 2-hand limit.

    Simultaneous cross-piece hits (e.g. snare + hi-hat where the cymbal sizzle peaks 15-35 ms after
    the sharper snare/kick transient) are clustered onto the sharpest anchor onset before quantization
    so they never trigger false 32nd/64th-note visual flams.
    """
    if not hits:
        return []

    ordered = sorted(hits, key=lambda h: (float(h["t"]), int(h["lane"])))

    # 1. Polyphonic Cross-Piece Chord Clustering (<= 36 ms across distinct lanes)
    # Priority: sharp drum transients (kick/snare) anchor softer-attack cymbals (hihat/ride/crash).
    def _anchor_priority(h: dict) -> tuple[int, float]:
        cls = str(h.get("cls", ""))
        lane = int(h["lane"])
        if cls == "snare" or (lane == 1 and not h.get("cymbal")):
            rank = 3
        elif cls == "kick" or lane == 0:
            rank = 3
        elif not h.get("cymbal"):
            rank = 2
        else:
            rank = 1
        return (rank, float(h.get("conf", 0.0)))

    clusters: list[list[dict]] = []
    cur_cluster: list[dict] = []
    cur_lanes: set[int] = set()
    cur_t0 = 0.0
    for h in ordered:
        t_h = float(h["t"])
        lane_h = int(h["lane"])
        if cur_cluster and (t_h - cur_t0) <= chord_cluster_sec and lane_h not in cur_lanes:
            cur_cluster.append(h)
            cur_lanes.add(lane_h)
        else:
            if cur_cluster:
                clusters.append(cur_cluster)
            cur_cluster = [h]
            cur_lanes = {lane_h}
            cur_t0 = t_h
    if cur_cluster:
        clusters.append(cur_cluster)

    # Quantize ONE unified anchor timestamp per polyphonic cluster so simultaneous snare+hihat
    # never fools compute_quantized_ticks's `is_fast` roll detector into splitting them onto 32nds/64ths.
    cluster_times: list[float] = []
    cluster_fast_eligible: list[bool] = []
    for cl in clusters:
        anchor = max(cl, key=_anchor_priority)
        cluster_times.append(float(anchor["t"]))
        cluster_fast_eligible.append(any(float(h["conf"]) >= 0.18 for h in cl))

    cluster_qts = compute_quantized_ticks(
        cluster_times,
        to_tick=to_tick,
        to_sec=to_sec,
        fast_eligible=cluster_fast_eligible,
        res=res,
    )

    by_tick: dict[int, dict[int, dict]] = {}
    for cl, qt in zip(clusters, cluster_qts):
        slot = by_tick.setdefault(qt, {})
        for h in cl:
            lane = int(h["lane"])
            prev = slot.get(lane)
            if prev is None or h["conf"] > prev["conf"]:
                slot[lane] = h

    # 2. Post-quantization micro-flam guard: snap a stray sub-16th trailing cymbal (36-44 ms late)
    # onto an immediately preceding strong-grid snare/kick beat when not part of a 32nd-note cymbal run.
    step16 = res // 4
    step32 = res // 8
    sorted_qts = sorted(by_tick.keys())
    for idx_q, qt in enumerate(sorted_qts):
        if qt % step16 == 0:
            continue
        slot = by_tick.get(qt)
        if not slot:
            continue
        # Find nearest preceding strong-grid beat within <= step32
        prev_strong = None
        for j in range(idx_q - 1, -1, -1):
            pqt = sorted_qts[j]
            if qt - pqt > step32:
                break
            if pqt % step16 == 0 and by_tick.get(pqt):
                prev_strong = pqt
                break
        if prev_strong is None:
            continue
        p_slot = by_tick[prev_strong]
        anchors = [ah for ah in p_slot.values() if not ah.get("cymbal")]
        if not anchors:
            continue
        t_anchor = min(float(ah["t"]) for ah in anchors)
        for lane in list(slot.keys()):
            h = slot[lane]
            if not h.get("cymbal") or lane in p_slot:
                continue
            dt = float(h["t"]) - t_anchor
            if not (0.0 <= dt <= 0.044):
                continue
            # Preserve genuine 32nd-note cymbal runs (another hit on same lane right after)
            in_fast_run = any(
                (sorted_qts[k] - qt) <= step32 and lane in by_tick.get(sorted_qts[k], {})
                for k in range(idx_q + 1, min(len(sorted_qts), idx_q + 4))
            )
            if not in_fast_run:
                p_slot[lane] = slot.pop(lane)

    # 3. Prune marginal 32nd-note ghost doubles on the same hand lane
    last_hand_tick: dict[int, tuple[int, float]] = {}
    for qt in sorted(by_tick.keys()):
        slot = by_tick[qt]
        for lane in list(slot.keys()):
            if lane == 0:
                continue
            conf_now = float(slot[lane]["conf"])
            prev_info = last_hand_tick.get(lane)
            if prev_info is not None and (qt - prev_info[0]) <= step32:
                prev_qt, prev_conf = prev_info
                if conf_now < 0.08 and prev_conf >= conf_now:
                    del slot[lane]
                    continue
                if prev_conf < 0.08 and conf_now > prev_conf and prev_qt in by_tick:
                    by_tick[prev_qt].pop(lane, None)
            last_hand_tick[lane] = (qt, conf_now)

    out: list[tuple[int, int, bool]] = []
    for qt in sorted(by_tick.keys()):
        slot = by_tick[qt]
        if not slot:
            continue
        if 0 in slot:
            out.append((qt, 0, False))
        hands = [slot[l] for l in sorted(slot.keys()) if l != 0]
        # Anti-double-tom guard: only keep 2 simultaneous toms when BOTH are strongly confident
        # (prevents fake [tom1+tom2] pairs on light percussion / bongo / bleed while preserving rock fills).
        tom_hands = [x for x in hands if not x["cymbal"] and x["lane"] in (2, 3, 4)]
        if len(tom_hands) >= 2:
            tom_hands_sorted = sorted(tom_hands, key=lambda x: (-x["prob"], -x["conf"]))
            keep_toms = {tom_hands_sorted[0]["lane"]}
            for th in tom_hands_sorted[1:]:
                if float(th["prob"]) >= 0.72 and float(th["conf"]) >= 0.14:
                    keep_toms.add(th["lane"])
            hands = [x for x in hands if (x["cymbal"] or x["lane"] not in (2, 3, 4) or x["lane"] in keep_toms)]
        if len(hands) > 2:
            has_snare = any(x["cls"] == "snare" for x in hands)
            hands = sorted(
                hands,
                key=lambda x: (
                    -(x["prob"] + (0.03 if has_snare and x["cls"] == "floor_tom" else 0.0)),
                    -x["conf"],
                ),
            )[:2]
            hands.sort(key=lambda x: x["lane"])
        for h in hands:
            out.append((qt, int(h["lane"]), bool(h["cymbal"])))

    return out




def _apply_section_drum_dynamics(
    probs: np.ndarray,
    sections: list[dict] | None,
    beats: list[float],
    downbeat_p: int,
    fps: float = FPS,
) -> np.ndarray:
    """Apply subtle section-aware dynamics on crash (6): support chorus/solo 4-bar downbeats, curb stray verse crashes."""
    if not sections or len(probs) == 0 or len(beats) < 8:
        return probs
    out = probs.copy()
    nf = len(out)
    for sec in sections:
        kind = sec.get("kind", "")
        b0 = int(sec.get("bar", 0))
        b1 = int(sec.get("bar_end", b0 + 4))
        t0 = beats[downbeat_p + b0 * 4] if (downbeat_p + b0 * 4) < len(beats) else float("inf")
        t1 = beats[min(len(beats) - 1, downbeat_p + b1 * 4)]
        f0 = max(0, int(round(t0 * fps)))
        f1 = min(nf, int(round(t1 * fps)))
        if f1 <= f0:
            continue
        if kind in ("verse", "intro"):
            out[f0:f1, 6] = np.clip(out[f0:f1, 6] - 0.04, 0.0, 0.99)
        elif kind in ("chorus", "solo"):
            # Slightly accentuate 4-bar phrase boundary crash hits when model already hears crash >= 0.35
            for bar_idx in range(b0, b1, 4):
                bi = downbeat_p + bar_idx * 4
                if 0 <= bi < len(beats):
                    fb = int(round(beats[bi] * fps))
                    lo, hi = max(0, fb - 3), min(nf, fb + 4)
                    out[lo:hi, 6] = np.where(
                        out[lo:hi, 6] >= 0.35,
                        np.clip(out[lo:hi, 6] + 0.05, 0.0, 0.99),
                        out[lo:hi, 6],
                    )
    return out


