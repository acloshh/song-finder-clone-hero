"""Phase 4c: Live end-to-end verification of the V8 FastAPI server, .sng generation, and Phase Reconstruction SNR."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
import urllib.request
import urllib.error

import numpy as np

ML_DIR = Path(__file__).resolve().parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from chart_builder import decode_audio_bytes_ffmpeg, decode_audio_ffmpeg, normalize_loudness_stereo
from config import CHECKPOINTS_DIR, SAMPLE_RATE
from sng_format import read_sng
import v8_progress as vp

DEFAULT_AUDIO = Path("/run/media/santi/1TB 2/Canciones Guitar Hero/custom/Jaze - las consecuencias.ogg")
DEFAULT_OUT_SNG = Path("/home/santi/.gemini/antigravity/brain/38fcbfa1-f474-4e56-91d1-ef87437c5143/scratch/e2e_jaze_v8.sng")
DEFAULT_REPORT = CHECKPOINTS_DIR / "v8_e2e_report.json"


def _multipart_upload(url: str, file_path: Path, fields: dict[str, str]) -> dict:
    boundary = "----CHBuscadorV8Boundary987654321"
    parts: list[bytes] = []
    for k, v in fields.items():
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8")
        )
    data = file_path.read_bytes()
    parts.append(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{file_path.name}\"\r\n"
        f"Content-Type: application/octet-stream\r\n\r\n".encode("utf-8")
        + data
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(parts)
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    base = "http://127.0.0.1:8080"
    audio_path = DEFAULT_AUDIO
    if not audio_path.is_file():
        raise FileNotFoundError(f"E2E audio not found: {audio_path}")

    # Wait for server to be ready
    status = None
    for _ in range(90):
        try:
            with urllib.request.urlopen(f"{base}/api/ai/status", timeout=5) as r:
                status = json.loads(r.read().decode("utf-8"))
            if status.get("ready"):
                break
        except Exception:
            pass
        time.sleep(2.0)
    if not status or not status.get("ready"):
        raise RuntimeError(f"Server did not become ready: {status}")

    print("=== /api/ai/status ===", flush=True)
    print(json.dumps(status, indent=2, ensure_ascii=False), flush=True)

    vp.update_phase(
        4,
        pct=90.0,
        detail="Fase 4c: ejecutando prueba E2E en vivo sobre Jaze - las consecuencias.ogg",
        substep="Enviando audio a POST /api/ai/create (servidor V8 ROCm)...",
        log_msg="Iniciando verificación E2E en vivo V8 (.sng + Phase SNR) sobre Jaze - las consecuencias.ogg",
    )

    t0 = time.perf_counter()
    job_resp = _multipart_upload(
        f"{base}/api/ai/create",
        audio_path,
        {
            "name": "Las Consecuencias",
            "artist": "Jaze",
            "sensitivity": "2",
            "drums": "true",
            "guitar": "true",
            "bass": "true",
            "include_stems": "true",
            "studio_mode": "false",
        },
    )
    job_id = job_resp["job_id"]
    print(f"[E2E] Submitted job_id={job_id}", flush=True)

    last_msg = None
    peak_vram_mb = 0.0
    while True:
        with urllib.request.urlopen(f"{base}/api/ai/jobs/{job_id}", timeout=15) as r:
            st = json.loads(r.read().decode("utf-8"))
        gpu = vp.read_gpu_stats()
        vram = float(gpu.get("vram_used_mb") or 0.0)
        if vram > peak_vram_mb:
            peak_vram_mb = vram
        msg = f"{st.get('pct', 0):3d}% [{st.get('stage')}] {st.get('message')}"
        if msg != last_msg:
            print(f"  {time.perf_counter()-t0:6.1f}s | {msg} | VRAM={vram:.0f} MB", flush=True)
            last_msg = msg
        if st["status"] == "done":
            summary = st.get("summary") or {}
            break
        if st["status"] == "error":
            raise RuntimeError(f"E2E job failed: {st.get('error')}")
        time.sleep(2.5)

    elapsed = time.perf_counter() - t0
    with urllib.request.urlopen(f"{base}/api/ai/jobs/{job_id}/result", timeout=120) as r:
        sng_bytes = r.read()

    DEFAULT_OUT_SNG.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_OUT_SNG.write_bytes(sng_bytes)

    sng = read_sng(sng_bytes)
    files_by_name = {f["name"].lower(): f["data"] for f in sng["files"]}
    file_names = sorted(files_by_name.keys())
    print(f"\n[E2E] .sng saved ({len(sng_bytes)/1e6:.2f} MB) in {elapsed:.1f}s | files={file_names}", flush=True)

    required = ["notes.chart", "drums.ogg", "guitar.ogg", "bass.ogg", "song.ogg"]
    missing = [f for f in required if f not in files_by_name]
    if missing:
        raise RuntimeError(f"Missing files in .sng: {missing}")

    # Phase Reconstruction SNR check (Ogg Vorbis decode of summed stems vs LUFS-normalized original)
    orig_raw = decode_audio_ffmpeg(audio_path, target_sr=SAMPLE_RATE)
    orig_norm = normalize_loudness_stereo(orig_raw, sr=SAMPLE_RATE, target_lufs=-13.5, max_peak=0.94)
    stems_sum = None
    for sname in ("drums.ogg", "guitar.ogg", "bass.ogg", "song.ogg"):
        dec = decode_audio_bytes_ffmpeg(files_by_name[sname], ext=".ogg", target_sr=SAMPLE_RATE)
        if stems_sum is None:
            stems_sum = dec.copy()
        else:
            n = min(stems_sum.shape[1], dec.shape[1])
            stems_sum = stems_sum[:, :n] + dec[:, :n]

    n_cmp = min(orig_norm.shape[1], stems_sum.shape[1])
    # Trim 1024 samples at edges for Vorbis codec padding
    sl = slice(1024, max(1025, n_cmp - 1024))
    ref = orig_norm[:, sl].astype(np.float64)
    rec = stems_sum[:, sl].astype(np.float64)
    err = ref - rec
    snr_db = float(10.0 * np.log10(np.sum(ref * ref) / max(1e-12, np.sum(err * err))))

    chart_txt = files_by_name["notes.chart"].decode("utf-8", errors="replace")
    report = {
        "audio": str(audio_path),
        "output_sng": str(DEFAULT_OUT_SNG),
        "sng_size_bytes": len(sng_bytes),
        "elapsed_sec": round(elapsed, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "phase_snr_db": round(snr_db, 2),
        "files": file_names,
        "status": status,
        "summary": summary,
        "chart_has_drums": "[ExpertDrums]" in chart_txt,
        "chart_has_guitar": "[ExpertSingle]" in chart_txt,
        "chart_has_bass": "[ExpertDoubleBass]" in chart_txt,
        "pass": bool(
            snr_db > 25.0
            and summary.get("drumHits", 0) > 100
            and summary.get("guitarNotes", 0) > 100
            and summary.get("bassNotes", 0) > 50
            and summary.get("drumsMode") == "v8_ens"
            and summary.get("tomCqt") is True
            and summary.get("melGuitar") is True
            and summary.get("yourmt3") is True
        ),
    }
    DEFAULT_REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== E2E V8 VERIFICATION REPORT ===", flush=True)
    print(json.dumps({k: v for k, v in report.items() if k != "status"}, indent=2, ensure_ascii=False), flush=True)
    if not report["pass"]:
        raise RuntimeError(f"E2E verification check failed! SNR={snr_db:.2f} dB, summary={summary}")
    print("\nE2E V8 VERIFICATION PASSED!", flush=True)


if __name__ == "__main__":
    main()
