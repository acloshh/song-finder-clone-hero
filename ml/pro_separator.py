"""High-accuracy source separation wrappers: MDX23C-DrumSep & BS-Roformer-SW (ROCm/CUDA/DirectML)."""
from __future__ import annotations

import gc
import logging
import os
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Optional

import librosa
import numpy as np
import soundfile as sf
import torch

from config import FPS, HOP_LENGTH, ML_ROOT, SAMPLE_RATE, UVR_MDX_VOCAL_MODEL, UVR_ROOT
from device_utils import get_ort_providers, is_rocm

log = logging.getLogger("pro_separator")

AUDIO_SEP_MODEL_DIR = ML_ROOT / "models" / "audio_separator"
ROFORMER_MODEL_FILE = "BS-Roformer-SW.ckpt"
DRUMSEP_MODEL_FILE = "MDX23C-DrumSep-aufr33-jarredou.ckpt"
MEL_GUITAR_MODEL_FILE = "becruily_guitar.ckpt"
MEL_GUITAR_YAML_FILE = "config_guitar_becruily.yaml"
MDX_VOCAL_MODEL_FILE = UVR_MDX_VOCAL_MODEL.name

_SEP_LOCK = threading.Lock()
_CACHED_MODELS: dict[str, object] = {}


def ensure_ffmpeg_in_path() -> None:
    """Prepend bundled UVR ffmpeg directory to PATH on Windows for audio-separator."""
    if os.name != "nt":
        return
    uvr = str(UVR_ROOT)
    cur = os.environ.get("PATH", "")
    if UVR_ROOT.is_dir() and uvr.lower() not in cur.lower():
        os.environ["PATH"] = uvr + os.pathsep + cur


def _load_audio_separator_model(
    model_filename: str,
    use_dml: bool = True,
    overlap: int = 2,
    segment_size: int = 256,
    model_file_dir: Optional[Path] = None,
    mdx_params: Optional[dict] = None,
    batch_size: int = 1,
    single_stem: Optional[str] = None,
    use_autocast: bool = False,
):
    ensure_ffmpeg_in_path()
    m_dir = Path(model_file_dir) if model_file_dir is not None else AUDIO_SEP_MODEL_DIR
    key = f"{m_dir}:{model_filename}:{use_dml}:{overlap}:{segment_size}:{bool(mdx_params)}:{batch_size}:{single_stem}:{use_autocast}"
    with _SEP_LOCK:
        inst = _CACHED_MODELS.get(key)
        if inst is not None:
            return inst

        from audio_separator.separator import Separator
        import shutil as _shutil

        m_dir.mkdir(parents=True, exist_ok=True)
        env_tmp = os.environ.get("CHB_SEP_TMPDIR")
        if env_tmp:
            out_tmp = Path(env_tmp)
        elif os.name != "nt" and Path("/dev/shm").is_dir() and _shutil.disk_usage("/dev/shm").free >= 4 * (1024 ** 3):
            out_tmp = Path("/dev/shm/chb_sep_cache")
        else:
            out_tmp = Path(tempfile.gettempdir()) / "chb_sep_cache"
        out_tmp.mkdir(parents=True, exist_ok=True)

        sep_kwargs = dict(
            model_file_dir=str(m_dir),
            output_dir=str(out_tmp),
            output_format="WAV",
            log_level=30,
            use_autocast=bool(use_autocast and torch.cuda.is_available()),
        )
        if single_stem:
            sep_kwargs["output_single_stem"] = str(single_stem)
        if mdx_params is not None:
            if os.name == "nt":
                sep_kwargs["use_directml"] = bool(use_dml)
            sep_kwargs["mdx_params"] = mdx_params
        else:
            sep_kwargs["mdxc_params"] = {"overlap": overlap, "segment_size": segment_size, "batch_size": int(batch_size)}

        sep = Separator(**sep_kwargs)
        if sep.onnx_execution_provider is None or (
            is_rocm() and "CUDAExecutionProvider" in sep.onnx_execution_provider
        ):
            sep.onnx_execution_provider = get_ort_providers()
        sep.load_model(model_filename=model_filename)
        if os.name == "nt" and use_dml and mdx_params is None:
            try:
                import torch_directml

                if torch_directml.is_available():
                    dml = torch_directml.device()
                    sep.torch_device = dml
                    sep.model_instance.torch_device = dml
                    if hasattr(sep.model_instance, "model_run"):
                        sep.model_instance.model_run.to(dml)
            except Exception as exc:
                log.warning("Could not bind %s to DirectML (%s); staying on CPU", model_filename, exc)

        _CACHED_MODELS[key] = sep
        return sep


def preload_vocal_cleaner() -> bool:
    """Eagerly load UVR-MDX-NET-Inst_HQ_3.onnx on DirectML when available."""
    if not UVR_MDX_VOCAL_MODEL.is_file():
        return False
    try:
        _load_audio_separator_model(
            MDX_VOCAL_MODEL_FILE,
            use_dml=True,
            model_file_dir=UVR_MDX_VOCAL_MODEL.parent,
            mdx_params={"hop_length": 1024, "segment_size": 256, "overlap": 0.25, "batch_size": 1, "enable_denoise": False},
        )
        return True
    except Exception as exc:
        log.warning("Could not preload MDX Vocal Cleaner: %s", exc)
        return False


def separate_vocals_mdx_gpu(
    stereo_audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    overlap: float = 0.25,
) -> Optional[dict[str, np.ndarray]]:
    """Pre-strip vocals cleanly on DirectML via UVR-MDX-NET-Inst_HQ_3.onnx, returning phase-exact {'instrumental', 'vocals'}."""
    n_samples = stereo_audio.shape[1]
    if n_samples < sr // 2 or not UVR_MDX_VOCAL_MODEL.is_file():
        return None

    import uuid

    sep = _load_audio_separator_model(
        MDX_VOCAL_MODEL_FILE,
        use_dml=True,
        model_file_dir=UVR_MDX_VOCAL_MODEL.parent,
        mdx_params={"hop_length": 1024, "segment_size": 256, "overlap": float(overlap), "batch_size": 1, "enable_denoise": False},
    )
    sep_dir = Path(sep.output_dir)
    sep_dir.mkdir(parents=True, exist_ok=True)
    uid = uuid.uuid4().hex[:8]
    in_wav = sep_dir / f"vm_{uid}.wav"
    created_paths: list[Path] = [in_wav]
    try:
        sf.write(str(in_wav), stereo_audio.T, sr, subtype="FLOAT")
        with _SEP_LOCK:
            out_files = sep.separate(str(in_wav))

        inst_arr = None
        vox_arr = None
        for fn in out_files:
            fp = Path(fn)
            if not fp.is_file():
                fp = sep_dir / fp.name
            if not fp.is_file():
                continue
            created_paths.append(fp)
            low = fp.name.lower()
            audio, _ = sf.read(str(fp), dtype="float32", always_2d=True)
            st = _align_stereo(audio.T, n_samples)
            st = np.nan_to_num(st, nan=0.0, posinf=0.0, neginf=0.0)
            if "(instrumental)" in low:
                inst_arr = st
            elif "(vocals)" in low:
                vox_arr = st
        if inst_arr is None:
            return None
        # Keep exact linear phase complement against input stereo_audio so mix reconstruction is lossless
        vox_comp = (stereo_audio - inst_arr).astype(np.float32) if vox_arr is None else (stereo_audio - inst_arr).astype(np.float32)
        return {"instrumental": inst_arr.astype(np.float32), "vocals": vox_comp}
    except Exception as exc:
        log.warning("MDX vocal pre-cleaning failed (%s)", exc)
        return None
    finally:
        for p in created_paths:
            try:
                p.unlink(missing_ok=True)
            except Exception as exc:
                log.debug("Could not remove temp separator file %s: %s", p, exc)


def preload_drumsep() -> bool:
    """Eagerly load MDX23C-DrumSep on DirectML when available."""
    model_path = AUDIO_SEP_MODEL_DIR / DRUMSEP_MODEL_FILE
    if not model_path.is_file():
        return False
    try:
        _load_audio_separator_model(DRUMSEP_MODEL_FILE, use_dml=True, overlap=2, segment_size=256)
        return True
    except Exception as exc:
        log.warning("Could not preload MDX23C-DrumSep: %s", exc)
        return False


def _align_stereo(arr: np.ndarray, n_samples: int) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=0)
    elif arr.shape[0] > 2 and arr.shape[1] == 2:
        arr = arr.T
    elif arr.shape[0] == 1:
        arr = np.repeat(arr, 2, axis=0)
    out = np.zeros((2, n_samples), dtype=np.float32)
    m = min(n_samples, arr.shape[1])
    out[:, :m] = arr[:2, :m]
    return out


def separate_drum_parts_drumsep(
    drums_stereo: np.ndarray,
    sr: int = SAMPLE_RATE,
    overlap: int = 2,
    batch_size: int = 1,
    use_autocast: bool = False,
) -> Optional[dict[str, np.ndarray]]:
    """Split an isolated drum stem into {'kick', 'snare', 'toms', 'hh', 'ride', 'crash'} (2, N) float32."""
    n_samples = drums_stereo.shape[1]
    if n_samples < sr:
        return None
    if not (AUDIO_SEP_MODEL_DIR / DRUMSEP_MODEL_FILE).is_file():
        return None

    import uuid

    sep = _load_audio_separator_model(
        DRUMSEP_MODEL_FILE,
        use_dml=True,
        overlap=overlap,
        segment_size=256,
        batch_size=batch_size,
        use_autocast=use_autocast,
    )
    sep_dir = Path(sep.output_dir)
    sep_dir.mkdir(parents=True, exist_ok=True)
    uid = uuid.uuid4().hex[:8]
    in_wav = sep_dir / f"ds_{uid}.wav"
    created_paths: list[Path] = [in_wav]
    try:
        sf.write(str(in_wav), drums_stereo.T, sr, subtype="FLOAT")
        with _SEP_LOCK:
            out_files = sep.separate(str(in_wav))

        parts: dict[str, np.ndarray] = {}
        for fn in out_files:
            fp = Path(fn)
            if not fp.is_file():
                fp = sep_dir / fp.name
            if not fp.is_file():
                continue
            created_paths.append(fp)
            low = fp.name.lower()
            audio, _ = sf.read(str(fp), dtype="float32", always_2d=True)
            st = _align_stereo(audio.T, n_samples)
            for tag in ("kick", "snare", "toms", "hh", "ride", "crash"):
                if f"({tag})" in low:
                    parts[tag] = st
                    break
        return parts if len(parts) >= 4 else None
    except Exception as exc:
        log.warning("DrumSep separation failed (%s)", exc)
        return None
    finally:
        for p in created_paths:
            try:
                p.unlink(missing_ok=True)
            except Exception as exc:
                log.debug("Could not remove temp separator file %s: %s", p, exc)


def unload_separator_models(name_substr: Optional[str] = None) -> None:
    """Release cached separator models and free GPU VRAM cleanly (keeps RX 6600 < 7.5 GB)."""
    with _SEP_LOCK:
        keys = list(_CACHED_MODELS.keys())
        for k in keys:
            if name_substr is None or name_substr in k:
                inst = _CACHED_MODELS.pop(k, None)
                try:
                    mi = getattr(inst, "model_instance", None) if inst is not None else None
                    if mi is not None:
                        for attr in ("model_run", "model", "ort_session"):
                            if hasattr(mi, attr):
                                try:
                                    obj = getattr(mi, attr)
                                    if hasattr(obj, "to"):
                                        obj.to("cpu")
                                    setattr(mi, attr, None)
                                except Exception as exc:
                                    log.debug("Unload attribute %s warning: %s", attr, exc)
                        inst.model_instance = None
                except Exception as exc:
                    log.warning("Unload separator model %s warning: %s", k, exc)
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception as exc:
            log.debug("torch.cuda.synchronize warning during unload: %s", exc)
        torch.cuda.empty_cache()


def _load_custom_mdxc_model(
    model_filename: str,
    yaml_filename: str,
    overlap: int = 2,
    segment_size: int = 256,
    model_file_dir: Optional[Path] = None,
):
    """Load a local MDXC/RoFormer .ckpt + .yaml pair directly via audio-separator's MDXCSeparator."""
    ensure_ffmpeg_in_path()
    m_dir = Path(model_file_dir) if model_file_dir is not None else AUDIO_SEP_MODEL_DIR
    key = f"custom:{m_dir}:{model_filename}:{yaml_filename}:{overlap}:{segment_size}"
    with _SEP_LOCK:
        inst = _CACHED_MODELS.get(key)
        if inst is not None:
            return inst

        from audio_separator.separator import Separator
        from audio_separator.separator.architectures.mdxc_separator import MDXCSeparator

        model_path = m_dir / model_filename
        yaml_path = m_dir / yaml_filename
        if not model_path.is_file() or not yaml_path.is_file():
            raise FileNotFoundError(f"Missing custom MDXC files: {model_path} / {yaml_path}")

        out_tmp = Path(tempfile.gettempdir()) / "chb_sep_cache"
        out_tmp.mkdir(parents=True, exist_ok=True)
        sep = Separator(
            model_file_dir=str(m_dir),
            output_dir=str(out_tmp),
            output_format="WAV",
            log_level=30,
            mdxc_params={"overlap": overlap, "segment_size": segment_size, "batch_size": 1},
        )
        if sep.onnx_execution_provider is None or (
            is_rocm() and "CUDAExecutionProvider" in sep.onnx_execution_provider
        ):
            sep.onnx_execution_provider = get_ort_providers()

        model_data = sep.load_model_data_from_yaml(str(yaml_path))
        model_data["is_roformer"] = True
        common_params = {
            "logger": sep.logger,
            "log_level": sep.log_level,
            "torch_device": sep.torch_device,
            "torch_device_cpu": sep.torch_device_cpu,
            "torch_device_mps": sep.torch_device_mps,
            "onnx_execution_provider": sep.onnx_execution_provider,
            "model_name": model_path.stem,
            "model_path": str(model_path),
            "model_data": model_data,
            "output_format": sep.output_format,
            "output_bitrate": sep.output_bitrate,
            "output_dir": sep.output_dir,
            "normalization_threshold": sep.normalization_threshold,
            "amplification_threshold": sep.amplification_threshold,
            "output_single_stem": sep.output_single_stem,
            "invert_using_spec": sep.invert_using_spec,
            "sample_rate": sep.sample_rate,
            "use_soundfile": sep.use_soundfile,
            "use_autocast": sep.use_autocast,
            "use_native_fp16": sep.use_native_fp16,
            "use_torch_compile": sep.use_torch_compile,
        }
        mlp_exp = (model_data.get("model") or {}).get("mlp_expansion_factor")
        if mlp_exp is not None and int(mlp_exp) != 4:
            # Work around upstream audio-separator MelBandRoformer bug that omits mlp_expansion_factor in MaskEstimator()
            from audio_separator.separator.uvr_lib_v5.roformer import mel_band_roformer as _mbr

            _orig_me = _mbr.MaskEstimator

            def _patched_me(*args, **kwargs):
                kwargs.setdefault("mlp_expansion_factor", int(mlp_exp))
                return _orig_me(*args, **kwargs)

            _mbr.MaskEstimator = _patched_me
            try:
                model_instance = MDXCSeparator(common_config=common_params, arch_config=sep.arch_specific_params["MDXC"])
            finally:
                _mbr.MaskEstimator = _orig_me
        else:
            model_instance = MDXCSeparator(common_config=common_params, arch_config=sep.arch_specific_params["MDXC"])
        resolve_policy = getattr(model_instance, "resolve_execution_policy", None)
        if callable(resolve_policy) and not getattr(model_instance, "_execution_policy_resolved", False):
            resolve_policy("mdxc")

        sep.model_instance = model_instance
        sep.model_filename = model_filename
        sep.model_filenames = [model_filename]
        sep._loaded_model_filename = model_filename
        _CACHED_MODELS[key] = sep
        return sep


def separate_guitar_mel_roformer(
    stereo_audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    overlap: int = 2,
    fast_mode: bool = False,
) -> Optional[dict[str, np.ndarray]]:
    """Dedicated Mel-Band RoFormer Guitar isolation (becruily_guitar.ckpt) returning {'guitar', 'other'} (2, N)."""
    n_samples = stereo_audio.shape[1]
    if n_samples < sr // 2:
        return None
    if not (AUDIO_SEP_MODEL_DIR / MEL_GUITAR_MODEL_FILE).is_file() or not (AUDIO_SEP_MODEL_DIR / MEL_GUITAR_YAML_FILE).is_file():
        return None

    eff_overlap = 1 if fast_mode else max(1, int(overlap))
    sep = _load_custom_mdxc_model(
        MEL_GUITAR_MODEL_FILE,
        MEL_GUITAR_YAML_FILE,
        overlap=eff_overlap,
        segment_size=256,
    )
    try:
        with _SEP_LOCK:
            inp = np.ascontiguousarray(stereo_audio.T, dtype=np.float32)
            if torch.cuda.is_available():
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    raw = sep.separate_numpy(inp, sr)
            else:
                raw = sep.separate_numpy(inp, sr)
        out: dict[str, np.ndarray] = {}
        for k, arr in raw.items():
            kl = str(k).lower()
            st = _align_stereo(np.asarray(arr, dtype=np.float32).T, n_samples)
            st = np.nan_to_num(st, nan=0.0, posinf=0.0, neginf=0.0)
            if "guitar" in kl:
                out["guitar"] = st
            else:
                out["other"] = st
        if "guitar" not in out:
            return None
        if "other" not in out:
            out["other"] = (stereo_audio - out["guitar"]).astype(np.float32)
        return out
    except Exception as exc:
        log.warning("Mel-Band RoFormer Guitar separation failed (%s)", exc)
        return None


def separate_roformer_6s(
    stereo_audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    overlap: int = 2,
    batch_size: int = 1,
    single_stem: Optional[str] = None,
    use_autocast: bool = False,
    fast_mode: bool = False,
) -> Optional[dict[str, np.ndarray]]:
    """High-accuracy BS-Roformer-SW 6-stem separation (default overlap=2, fast_mode=False; ROCm/CUDA/CPU)."""
    n_samples = stereo_audio.shape[1]
    if not (AUDIO_SEP_MODEL_DIR / ROFORMER_MODEL_FILE).is_file():
        return None

    import uuid

    eff_overlap = 1 if fast_mode else max(1, int(overlap))
    sep = _load_audio_separator_model(
        ROFORMER_MODEL_FILE,
        use_dml=False,
        overlap=eff_overlap,
        segment_size=256,
        batch_size=batch_size,
        single_stem=single_stem,
        use_autocast=use_autocast,
    )
    sep_dir = Path(sep.output_dir)
    sep_dir.mkdir(parents=True, exist_ok=True)
    uid = uuid.uuid4().hex[:8]
    in_wav = sep_dir / f"ro_{uid}.wav"
    created_paths: list[Path] = [in_wav]
    try:
        sf.write(str(in_wav), stereo_audio.T, sr, subtype="FLOAT")
        with _SEP_LOCK:
            out_files = sep.separate(str(in_wav))

        stems: dict[str, np.ndarray] = {}
        for fn in out_files:
            fp = Path(fn)
            if not fp.is_file():
                fp = sep_dir / fp.name
            if not fp.is_file():
                continue
            created_paths.append(fp)
            low = fp.name.lower()
            audio, _ = sf.read(str(fp), dtype="float32", always_2d=True)
            st = _align_stereo(audio.T, n_samples)
            for tag in ("drums", "bass", "guitar", "piano", "vocals", "other"):
                if f"({tag})" in low:
                    stems[tag] = st
                    break
        if single_stem:
            return stems if single_stem.lower() in stems else None
        return stems if "drums" in stems and "guitar" in stems else None
    except Exception as exc:
        log.warning("BS-Roformer-SW separation failed (%s)", exc)
        return None
    finally:
        for p in created_paths:
            try:
                p.unlink(missing_ok=True)
            except Exception as exc:
                log.debug("Could not remove temp separator file %s: %s", p, exc)


def compute_drumsep_envelopes(drumsep_parts: dict[str, np.ndarray], target_frames: int, sr: int = SAMPLE_RATE) -> dict[str, np.ndarray]:
    """Extract normalized 100-fps transient envelopes for each DrumSep stem."""
    envs: dict[str, np.ndarray] = {}
    all_rms = {}
    ref_peak = 1e-4
    for tag in ("kick", "snare", "toms", "hh", "ride", "crash"):
        arr = drumsep_parts.get(tag)
        if arr is None:
            all_rms[tag] = np.zeros(target_frames, dtype=np.float32)
            continue
        mono = arr.mean(axis=0).astype(np.float32)
        rms = librosa.feature.rms(y=mono, frame_length=882, hop_length=HOP_LENGTH)[0]
        out = np.zeros(target_frames, dtype=np.float32)
        m = min(target_frames, len(rms))
        out[:m] = rms[:m]
        all_rms[tag] = out
        p99 = float(np.percentile(out, 99.5)) if m > 0 else 0.0
        if p99 > ref_peak:
            ref_peak = p99

    for tag, r in all_rms.items():
        # Combine normalized stem level with positive onset rise
        norm_r = np.clip(r / max(1e-4, float(np.percentile(r, 99.2)) if np.any(r > 0) else ref_peak), 0.0, 1.5)
        global_r = np.clip(r / max(1e-4, ref_peak), 0.0, 1.5)
        dr = np.maximum(0.0, np.diff(norm_r, prepend=norm_r[:1]))
        envs[tag] = np.clip(0.55 * np.minimum(norm_r, global_r * 2.5) + 0.45 * np.minimum(1.2, dr * 3.0), 0.0, 1.0).astype(np.float32)
    return envs


def fuse_drumsep_with_probs(
    probs: np.ndarray,
    drumsep_parts: Optional[dict[str, np.ndarray]],
    sr: int = SAMPLE_RATE,
    tom_suppress_w: float = 0.25,
    tom_boost_w: float = 0.08,
    cymbal_disambig_w: float = 0.03,
) -> np.ndarray:
    """Refine (T, 8) Pro Drums probabilities using isolated DrumSep stems (kick/snare/toms/hh/ride/crash)."""
    if not drumsep_parts or len(probs) == 0:
        return probs

    T = len(probs)
    env = compute_drumsep_envelopes(drumsep_parts, T, sr=sr)
    out = probs.copy().astype(np.float32)

    e_tom = env["toms"]
    e_hh = env["hh"]
    e_ride = env["ride"]
    e_crash = env["crash"]
    dom_non_tom = np.maximum.reduce([e_hh, e_ride, e_crash, env["snare"] * 0.9, env["kick"] * 0.85])

    # Local 3-frame peak around each frame so +-10ms timing jitter doesn't misalign DrumSep vs Mel
    def _dilate3(v: np.ndarray) -> np.ndarray:
        d = v.copy()
        if len(v) > 1:
            d[1:] = np.maximum(d[1:], v[:-1])
            d[:-1] = np.maximum(d[:-1], v[1:])
        return d

    e_tom_d = _dilate3(e_tom)
    e_ride_d = _dilate3(e_ride)
    e_hh_d = _dilate3(e_hh)
    e_crash_d = _dilate3(e_crash)

    # 1. Toms (indices 3=tom1, 5=tom2, 7=floor_tom): cut bleed false positives & support true toms
    silent_tom = np.clip((0.12 - e_tom_d) / 0.12, 0.0, 1.0) * np.clip(dom_non_tom * 2.5, 0.0, 1.0)
    tom_scale = 1.0 - tom_suppress_w * silent_tom
    tom_present = np.clip((e_tom_d - 0.16) / 0.45, 0.0, 1.0) * np.clip((e_tom_d - 0.45 * dom_non_tom) * 2.0, 0.0, 1.0)
    for c_idx in (3, 5, 7):
        col = out[:, c_idx] * tom_scale
        # Only boost when ONNX already has nonzero tom activation (prevents DrumSep from inventing all-tom hits)
        boost_mask = col >= 0.24
        col = np.where(boost_mask, np.clip(col + tom_boost_w * tom_present, 0.0, 0.99), col)
        out[:, c_idx] = col

    # 2. Ride (4) vs Hi-Hat (2) & Crash (6) disambiguation
    if cymbal_disambig_w > 0.0:
        ride_over_hh = np.clip((e_ride_d - 1.15 * e_hh_d) * 1.5, 0.0, 1.0)
        hh_over_ride = np.clip((e_hh_d - 1.25 * e_ride_d) * 1.5, 0.0, 1.0)
        crash_peak = np.clip((e_crash_d - 0.20) * 1.8, 0.0, 1.0) * np.clip((e_crash_d - 0.85 * np.maximum(e_hh_d, e_ride_d)) * 2.0, 0.0, 1.0)

        out[:, 4] = np.where(out[:, 4] >= 0.25, np.clip(out[:, 4] + cymbal_disambig_w * ride_over_hh, 0.0, 0.99), out[:, 4])
        out[:, 2] = np.clip(out[:, 2] - 0.55 * cymbal_disambig_w * ride_over_hh, 0.0, 0.99)
        out[:, 2] = np.where(out[:, 2] >= 0.25, np.clip(out[:, 2] + 0.65 * cymbal_disambig_w * hh_over_ride, 0.0, 0.99), out[:, 2])
        out[:, 4] = np.clip(out[:, 4] - 0.55 * cymbal_disambig_w * hh_over_ride, 0.0, 0.99)
        out[:, 6] = np.where(out[:, 6] >= 0.28, np.clip(out[:, 6] + cymbal_disambig_w * crash_peak, 0.0, 0.99), out[:, 6])

    return out
