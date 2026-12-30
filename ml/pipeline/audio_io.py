"""Audio I/O (ffmpeg decode/encode, LUFS normalization, soft limiter, HTDemucs & ONNX chunked runners)."""
from __future__ import annotations

import logging
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import onnxruntime as ort
import torch

from config import FPS, NUM_CLASSES, SAMPLE_RATE, UVR_FFMPEG
from features import compute_log_mel

log = logging.getLogger("pipeline.audio_io")

RES = 192


def build_4stem_view_from_roformer(
    stems: dict[str, np.ndarray],
    stereo_ref: np.ndarray,
) -> dict[str, np.ndarray]:
    """Build a 4-stem view (drums, bass, vocals, other) from BS-Roformer-SW 6-stem output without re-running HTDemucs."""
    zeros = np.zeros_like(stereo_ref, dtype=np.float32)
    drums = stems.get("drums", zeros).astype(np.float32, copy=False)
    bass = stems.get("bass", zeros).astype(np.float32, copy=False)
    vocals = stems.get("vocals", zeros).astype(np.float32, copy=False)
    n = min(stereo_ref.shape[1], drums.shape[1], bass.shape[1], vocals.shape[1])
    if "guitar" in stems or "piano" in stems or "other" in stems:
        other = np.zeros((2, n), dtype=np.float32)
        for tag in ("guitar", "piano", "other"):
            arr = stems.get(tag)
            if arr is not None:
                m = min(n, arr.shape[1])
                other[:, :m] += arr[:, :m].astype(np.float32, copy=False)
    else:
        other = (stereo_ref[:, :n] - drums[:, :n] - bass[:, :n] - vocals[:, :n]).astype(np.float32)
    return {
        "drums": drums[:, :n],
        "bass": bass[:, :n],
        "vocals": vocals[:, :n],
        "other": other,
    }


def decode_audio_ffmpeg(in_path: Path, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Decode any audio file via UVR ffmpeg.exe to stereo float32 (2, N) at target_sr."""
    cmd = [
        str(UVR_FFMPEG),
        "-v", "error",
        "-i", str(in_path),
        "-f", "f32le",
        "-acodec", "pcm_f32le",
        "-ac", "2",
        "-ar", str(target_sr),
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0 or not proc.stdout:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"No se pudo decodificar el audio con ffmpeg: {err or 'archivo inválido'}")
    pcm = np.frombuffer(proc.stdout, dtype=np.float32)
    n_samples = len(pcm) // 2
    if n_samples == 0:
        raise RuntimeError("El audio decodificado está vacío.")
    return pcm[: n_samples * 2].reshape(n_samples, 2).T.copy()


def decode_audio_bytes_ffmpeg(data: bytes, ext: str = ".ogg", target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Decode in-memory compressed audio bytes via a temporary file."""
    suffix = ext if ext.startswith(".") else f".{ext}"
    fd, tmp_name = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_bytes(data)
        return decode_audio_ffmpeg(tmp_path, target_sr=target_sr)
    finally:
        tmp_path.unlink(missing_ok=True)


def normalize_loudness_stereo(
    stereo: np.ndarray,
    sr: int = SAMPLE_RATE,
    target_lufs: float = -13.5,
    max_peak: float = 0.94,
) -> np.ndarray:
    """Apply single uniform linear gain targeting perceptual loudness while preserving phase & headroom."""
    arr = np.asarray(stereo, dtype=np.float32)
    if arr.size == 0:
        return arr
    peak = float(np.max(np.abs(arr)))
    if peak < 1e-5:
        return arr

    # K-weighted loudness approximation: 80 Hz high-pass removes sub-rumble before RMS measurement
    from scipy.signal import butter, sosfilt

    sos = butter(2, 80.0 / (0.5 * sr), btype="highpass", output="sos")
    kw = sosfilt(sos, arr, axis=1)
    # Gate out near-silence below -60 dB before measuring mean loudness
    pow_frame = np.mean(kw * kw, axis=0)
    active = pow_frame[pow_frame > 1e-6]
    rms_k = float(np.sqrt(np.mean(active))) if len(active) else float(np.sqrt(np.mean(pow_frame)))
    if rms_k < 1e-5:
        return arr

    # Approximate ITU-R BS.1770 LUFS offset (~ -0.7 dB for stereo RMS of sine)
    cur_lufs = 20.0 * float(np.log10(rms_k)) - 0.7
    desired_gain = 10.0 ** ((target_lufs - cur_lufs) / 20.0)
    gain = float(min(desired_gain, max_peak / peak, 3.5))
    return (arr * gain).astype(np.float32, copy=False)


def _soft_limit_stereo(stereo: np.ndarray, knee: float = 0.94, ceiling: float = 0.985) -> np.ndarray:
    """Identity below `knee`; smooth soft saturation above `knee` so stems sum without digital clipping."""
    arr = np.asarray(stereo, dtype=np.float32)
    abs_x = np.abs(arr)
    if float(np.max(abs_x)) <= knee:
        return arr
    excess = np.maximum(0.0, abs_x - knee)
    head = ceiling - knee
    limited = np.sign(arr) * (knee + head * np.tanh(excess / max(1e-4, head)))
    return np.where(abs_x > knee, limited, arr).astype(np.float32, copy=False)


def encode_ogg_ffmpeg(audio: np.ndarray, sr: int = SAMPLE_RATE, quality: int = 6) -> bytes:
    """Encode (2, N) or (N,) float32 audio to Ogg Vorbis using UVR ffmpeg.exe."""
    if audio.ndim == 1:
        stereo = np.stack([audio, audio], axis=1)
    elif audio.shape[0] == 2 and audio.shape[1] != 2:
        stereo = audio.T
    else:
        stereo = audio
    pcm = np.clip(stereo, -0.999, 0.999).astype(np.float32, copy=False).tobytes()

    fd, tmp_name = tempfile.mkstemp(suffix=".ogg")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        cmd = [
            str(UVR_FFMPEG),
            "-y", "-v", "error",
            "-f", "f32le", "-ar", str(sr), "-ac", "2", "-i", "pipe:0",
            "-c:a", "libvorbis", "-q:a", str(quality),
            str(tmp_path),
        ]
        proc = subprocess.run(cmd, input=pcm, capture_output=True, check=False)
        if proc.returncode != 0 or not tmp_path.is_file():
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Error al codificar OGG: {err}")
        return tmp_path.read_bytes()
    finally:
        tmp_path.unlink(missing_ok=True)


def separate_with_htdemucs(
    stereo_audio: np.ndarray,
    demucs_model,
    device: str = "cpu",
) -> dict[str, np.ndarray]:
    """Run HTDemucs separation returning {'drums', 'bass', 'other', 'vocals'} as (2, N) float32."""
    from demucs.apply import apply_model

    wav_t = torch.from_numpy(np.ascontiguousarray(stereo_audio, dtype=np.float32)).unsqueeze(0)
    with torch.no_grad():
        sources = apply_model(
            demucs_model,
            wav_t,
            device=device,
            shifts=1,
            split=True,
            overlap=0.25,
            progress=False,
        )
    out = {}
    for idx, name in enumerate(demucs_model.sources):
        out[name] = sources[0, idx].cpu().numpy().astype(np.float32, copy=False)
    return out


def predict_drums_onnx(
    drums_mono: np.ndarray,
    sess: ort.InferenceSession,
    chunk_frames: int = 2000,
    overlap: int = 100,
) -> np.ndarray:
    """Compute Log-Mel and run overlap-windowed ONNX inference -> (T, 8) probabilities."""
    mono = np.asarray(drums_mono, dtype=np.float32)
    peak = float(np.max(np.abs(mono))) if len(mono) else 0.0
    if peak > 1e-6:
        mono = mono * (0.95 / peak)

    mel = compute_log_mel(mono, sr=SAMPLE_RATE)
    total_t = mel.shape[0]
    if total_t == 0:
        return np.zeros((0, NUM_CLASSES), dtype=np.float32)

    out = np.zeros((total_t, NUM_CLASSES), dtype=np.float32)
    stride = max(1, chunk_frames - 2 * overlap)
    start = 0
    while start < total_t:
        end = min(total_t, start + chunk_frames)
        win = mel[start:end]
        pad_t = 0
        if win.shape[0] < 64:
            pad_t = 64 - win.shape[0]
            win = np.pad(win, ((0, pad_t), (0, 0)), mode="edge")
        probs = sess.run(["probs"], {"mel": win[None, :, :]})[0][0]
        if pad_t:
            probs = probs[:-pad_t]

        keep_lo = 0 if start == 0 else overlap
        keep_hi = probs.shape[0] if end == total_t else probs.shape[0] - overlap
        out[start + keep_lo : start + keep_hi] = probs[keep_lo:keep_hi]
        if end == total_t:
            break
        start += stride
    return out


def predict_multichannel_onnx(
    feat: np.ndarray,
    sess: ort.InferenceSession,
    out_ch: int,
    chunk_frames: int = 1600,
    overlap: int = 128,
) -> np.ndarray:
    """Run overlap-windowed ONNX inference on (C, T, F) multichannel features -> (T, out_ch)."""
    total_t = feat.shape[1]
    if total_t == 0:
        return np.zeros((0, out_ch), dtype=np.float32)
    out = np.zeros((total_t, out_ch), dtype=np.float32)
    stride = max(1, chunk_frames - 2 * overlap)
    start = 0
    while start < total_t:
        end = min(total_t, start + chunk_frames)
        win = feat[:, start:end, :]
        pad_t = 0
        if win.shape[1] < 64:
            pad_t = 64 - win.shape[1]
            win = np.pad(win, ((0, 0), (0, pad_t), (0, 0)), mode="edge")
        probs = sess.run(["probs"], {"mel": win[None, :, :, :].astype(np.float32, copy=False)})[0][0]
        if pad_t:
            probs = probs[:-pad_t]
        k0 = 0 if start == 0 else overlap
        k1 = probs.shape[0] if end == total_t else probs.shape[0] - overlap
        out[start + k0 : start + k1] = probs[k0:k1]
        if end == total_t:
            break
        start += stride
    return out


