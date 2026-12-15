"""Batch-extract phase-exact drums.ogg + drumless song.ogg for Guitar Hero III using BS-Roformer-SW (ROCm GPU).

For each song folder containing song.ini + song.mp3:
  1. Backs up original song.mp3 to BACKUP_ROOT/<rel_path>/song.mp3 (verified byte-for-byte size).
  2. Separates drums from song.mp3 with BS-Roformer-SW (FP16 autocast, batch_size=2, single_stem="drums").
  3. Computes phase-exact backing = song.mp3 - drums (preserving original volume relative to guitar.mp3/rhythm.mp3).
  4. Atomically writes drums.ogg and song.ogg (Vorbis q=6) and removes song.mp3 ONLY after verifying backup + both OGGs.
  5. Fully resumable: skips folders that already have valid drums.ogg + song.ogg without song.mp3.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

ML_DIR = Path(__file__).resolve().parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from chart_builder import _soft_limit_stereo, decode_audio_bytes_ffmpeg, decode_audio_ffmpeg, encode_ogg_ffmpeg
from config import CHECKPOINTS_DIR, SAMPLE_RATE
from pro_separator import separate_roformer_6s, unload_separator_models
from v8_limits import apply_resource_limits

DEFAULT_GH3_ROOT = Path("/run/media/santi/1TB 2/Canciones Guitar Hero/Guitar Hero III - Legends of Rock")
DEFAULT_BACKUP_ROOT = Path("/run/media/santi/1TB 1/gh3_song_mp3_backup")
STATUS_PATH = CHECKPOINTS_DIR / "gh3_drums_progress.json"


def _discover_songs(root: Path) -> list[Path]:
    return sorted(p.parent for p in root.rglob("song.ini"))


def _is_done(song_dir: Path) -> bool:
    d_ogg = song_dir / "drums.ogg"
    s_ogg = song_dir / "song.ogg"
    s_mp3 = song_dir / "song.mp3"
    return (
        d_ogg.is_file()
        and d_ogg.stat().st_size > 50_000
        and s_ogg.is_file()
        and s_ogg.stat().st_size > 50_000
        and not s_mp3.exists()
    )


def _compute_phase_snr(orig: np.ndarray, drums_bytes: bytes, song_bytes: bytes) -> float:
    d_dec = decode_audio_bytes_ffmpeg(drums_bytes, ext=".ogg", target_sr=SAMPLE_RATE)
    s_dec = decode_audio_bytes_ffmpeg(song_bytes, ext=".ogg", target_sr=SAMPLE_RATE)
    n = min(orig.shape[1], d_dec.shape[1], s_dec.shape[1])
    sl = slice(1024, max(1025, n - 1024))
    ref = orig[:, sl].astype(np.float64)
    rec = (d_dec[:, sl] + s_dec[:, sl]).astype(np.float64)
    err = ref - rec
    return float(10.0 * np.log10(np.sum(ref * ref) / max(1e-12, np.sum(err * err))))


def _save_progress(total: int, done_cnt: int, failed: list[str], avg_sec: float, last_song: str, last_snr: float | None) -> None:
    rem = max(0, total - done_cnt)
    eta_min = round((rem * avg_sec) / 60.0, 1) if avg_sec > 0 else None
    payload = {
        "total": total,
        "done": done_cnt,
        "remaining": rem,
        "pct": round(100.0 * done_cnt / max(1, total), 1),
        "avg_sec_per_song": round(avg_sec, 1),
        "eta_min": eta_min,
        "last_song": last_song,
        "last_phase_snr_db": round(last_snr, 2) if last_snr is not None else None,
        "failed": failed,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    tmp = STATUS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(STATUS_PATH)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=DEFAULT_GH3_ROOT)
    ap.add_argument("--backup-root", type=Path, default=DEFAULT_BACKUP_ROOT)
    ap.add_argument("--max-songs", type=int, default=10, help="Process at most N pending songs per invocation.")
    ap.add_argument("--verify-snr", action="store_true", help="Verify phase SNR on every processed song in this run.")
    ap.add_argument("--quality", type=int, default=6, help="Ogg Vorbis quality (default 6 ~= 192kbps).")
    args = ap.parse_args()

    apply_resource_limits(cpu_threads=4, vram_fraction=0.80, nice_delta=5)

    root: Path = args.root
    backup_root: Path = args.backup_root
    if not root.is_dir():
        raise FileNotFoundError(f"GH3 root not found: {root}")
    backup_root.mkdir(parents=True, exist_ok=True)

    all_songs = _discover_songs(root)
    total = len(all_songs)
    pending = [d for d in all_songs if not _is_done(d)]
    done_before = total - len(pending)
    print(f"[GH3 Drums] Total={total} | Done={done_before} | Pending={len(pending)} | BatchLimit={args.max_songs}", flush=True)
    if not pending:
        _save_progress(total, total, [], 0.0, "ALL DONE", None)
        print("[GH3 Drums] ALL 75 SONGS ALREADY DONE!", flush=True)
        return

    batch = pending[: max(1, int(args.max_songs))]
    times: list[float] = []
    failed: list[str] = []
    done_cnt = done_before

    for idx_b, song_dir in enumerate(batch, 1):
        rel = song_dir.relative_to(root)
        rel_str = str(rel)
        t0 = time.perf_counter()

        song_mp3 = song_dir / "song.mp3"
        bak_mp3 = backup_root / rel / "song.mp3"
        bak_mp3.parent.mkdir(parents=True, exist_ok=True)

        # Resolve source MP3 (backup if song.mp3 already moved in interrupted run)
        if song_mp3.is_file():
            if not bak_mp3.is_file() or bak_mp3.stat().st_size != song_mp3.stat().st_size:
                shutil.copy2(song_mp3, bak_mp3)
            if bak_mp3.stat().st_size != song_mp3.stat().st_size:
                raise RuntimeError(f"Backup size mismatch for {rel_str}")
            src_mp3 = song_mp3
        elif bak_mp3.is_file():
            src_mp3 = bak_mp3
        else:
            print(f"  [SKIP/WARN] No song.mp3 or backup for {rel_str}", flush=True)
            failed.append(rel_str)
            continue

        try:
            orig_stereo = decode_audio_ffmpeg(src_mp3, target_sr=SAMPLE_RATE)
            stems = separate_roformer_6s(
                orig_stereo,
                sr=SAMPLE_RATE,
                overlap=2,
                batch_size=2,
                single_stem="drums",
                use_autocast=True,
            )
            if not stems or "drums" not in stems:
                raise RuntimeError("BS-Roformer-SW returned no drums stem")

            drums_stereo = stems["drums"]
            n = min(orig_stereo.shape[1], drums_stereo.shape[1])
            orig_c = orig_stereo[:, :n]
            drums_out = _soft_limit_stereo(drums_stereo[:, :n])
            backing_out = _soft_limit_stereo(orig_c - drums_out)

            drums_bytes = encode_ogg_ffmpeg(drums_out, sr=SAMPLE_RATE, quality=int(args.quality))
            song_bytes = encode_ogg_ffmpeg(backing_out, sr=SAMPLE_RATE, quality=int(args.quality))
            if len(drums_bytes) < 50_000 or len(song_bytes) < 50_000:
                raise RuntimeError(f"Encoded OGG too small: drums={len(drums_bytes)} song={len(song_bytes)}")

            snr_db = None
            if args.verify_snr or done_cnt == 0:
                snr_db = _compute_phase_snr(orig_c, drums_bytes, song_bytes)
                if snr_db < 22.0:
                    raise RuntimeError(f"Phase SNR too low ({snr_db:.2f} dB) for {rel_str}")

            d_tmp = song_dir / "drums.ogg.tmp"
            s_tmp = song_dir / "song.ogg.tmp"
            d_tmp.write_bytes(drums_bytes)
            s_tmp.write_bytes(song_bytes)
            d_tmp.replace(song_dir / "drums.ogg")
            s_tmp.replace(song_dir / "song.ogg")

            # Verify backup + both outputs exist before deleting original song.mp3
            if (
                bak_mp3.is_file()
                and bak_mp3.stat().st_size > 50_000
                and (song_dir / "drums.ogg").stat().st_size == len(drums_bytes)
                and (song_dir / "song.ogg").stat().st_size == len(song_bytes)
            ):
                if song_mp3.is_file():
                    song_mp3.unlink()
            else:
                raise RuntimeError(f"Post-write verification failed for {rel_str}")

            dt = time.perf_counter() - t0
            times.append(dt)
            done_cnt += 1
            avg_s = sum(times) / len(times)
            rem = total - done_cnt
            eta_m = (rem * avg_s) / 60.0
            snr_txt = f" | SNR={snr_db:.2f}dB" if snr_db is not None else ""
            print(
                f"  [{done_cnt:2d}/{total}] {rel_str} | {dt:.1f}s | drums={len(drums_bytes)/1e6:.2f}MB song={len(song_bytes)/1e6:.2f}MB{snr_txt} | ETA={eta_m:.1f}m",
                flush=True,
            )
            _save_progress(total, done_cnt, failed, avg_s, rel_str, snr_db)

            del orig_stereo, stems, drums_stereo, orig_c, drums_out, backing_out, drums_bytes, song_bytes
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as exc:
            print(f"  [ERROR] {rel_str}: {exc}", flush=True)
            failed.append(f"{rel_str}: {exc}")
            for tmpf in (song_dir / "drums.ogg.tmp", song_dir / "song.ogg.tmp"):
                tmpf.unlink(missing_ok=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    unload_separator_models("roformer")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[GH3 Drums Batch Done] Processed {len(times)}/{len(batch)} | Total Done={done_cnt}/{total} | Failed={len(failed)}", flush=True)


if __name__ == "__main__":
    main()
