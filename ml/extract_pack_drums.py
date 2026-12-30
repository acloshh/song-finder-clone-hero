"""Unified resumable BS-Roformer-SW drum stem extractor for GH3/GH1/GH2/GH80s/Redonditos packs.

Supports both song.mp3 (GH3) and song.ogg (GH1/GH2/GH80s/Redonditos) source backing tracks:
  - Always backs up the untouched original song.mp3/song.ogg to BACKUP_ROOT/<rel>/ ONCE before modifying.
  - Separates drums with BS-Roformer-SW (ROCm GPU, FP16 autocast, overlap=2, batch_size=2).
  - Writes phase-exact drums.ogg + drumless song.ogg preserving original volume relative to guitar/bass stems.
  - Optionally (--save-guitar-env) extracts the isolated guitar stem in the SAME pass and saves a lightweight
    100-fps onset envelope (<20 KB .npy) in BACKUP_ROOT/<rel>/guitar_env.npy for Redonditos alignment.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import shutil
import sys
import time

import librosa
import numpy as np
import torch

ML_DIR = Path(__file__).resolve().parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from chart_builder import _soft_limit_stereo, decode_audio_ffmpeg, encode_ogg_ffmpeg
from config import CHECKPOINTS_DIR, SAMPLE_RATE
from pro_separator import separate_roformer_6s, unload_separator_models
from v8_limits import apply_resource_limits

STATUS_PATH = CHECKPOINTS_DIR / "gh_all_packs_progress.json"


def _discover_songs(root: Path) -> list[Path]:
    return sorted(p.parent for p in root.rglob("song.ini"))


def _is_audio_done(song_dir: Path, backup_dir: Path, save_guitar_env: bool = False) -> bool:
    d_ogg = song_dir / "drums.ogg"
    s_ogg = song_dir / "song.ogg"
    s_mp3 = song_dir / "song.mp3"
    bak_ok = (backup_dir / "song.mp3").is_file() or (backup_dir / "song.ogg").is_file()
    base_ok = (
        d_ogg.is_file()
        and d_ogg.stat().st_size > 50_000
        and s_ogg.is_file()
        and s_ogg.stat().st_size > 50_000
        and (not s_mp3.exists())
        and bak_ok
    )
    if not base_ok:
        return False
    if save_guitar_env and not (backup_dir / "guitar_env.npy").is_file():
        return False
    return True


def _update_global_status(pack_name: str, phase: str, total: int, done: int, avg_sec: float, last_song: str, failed: list[str]) -> None:
    st = {}
    if STATUS_PATH.is_file():
        try:
            st = json.loads(STATUS_PATH.read_text(encoding="utf-8"))
        except Exception:
            st = {}
    st.setdefault("packs", {})
    st["active_pack"] = pack_name
    st["active_phase"] = phase
    st["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    rem = max(0, total - done)
    st["packs"][pack_name] = {
        **st["packs"].get(pack_name, {}),
        "total": total,
        f"{phase}_done": done,
        f"{phase}_remaining": rem,
        f"{phase}_pct": round(100.0 * done / max(1, total), 1),
        f"{phase}_avg_sec": round(avg_sec, 1),
        f"{phase}_eta_min": round((rem * avg_sec) / 60.0, 1) if avg_sec > 0 else 0.0,
        "last_song": last_song,
        f"{phase}_failed": failed,
    }
    tmp = STATUS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(STATUS_PATH)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack-name", required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--backup-root", type=Path, required=True)
    ap.add_argument("--max-songs", type=int, default=8)
    ap.add_argument("--overlap", type=int, default=2)
    ap.add_argument("--quality", type=int, default=6)
    ap.add_argument("--save-guitar-env", action="store_true", help="Also extract isolated guitar onset envelope (100fps) for alignment.")
    args = ap.parse_args()

    apply_resource_limits(cpu_threads=4, vram_fraction=0.80, nice_delta=5)

    root: Path = args.root
    backup_root: Path = args.backup_root
    if not root.is_dir():
        raise FileNotFoundError(f"Pack root not found: {root}")
    backup_root.mkdir(parents=True, exist_ok=True)

    all_songs = _discover_songs(root)
    total = len(all_songs)
    pending = [d for d in all_songs if not _is_audio_done(d, backup_root / d.relative_to(root), args.save_guitar_env)]
    done_before = total - len(pending)
    print(f"[{args.pack_name} Audio] Total={total} | Done={done_before} | Pending={len(pending)} | Batch={args.max_songs}", flush=True)
    if not pending:
        _update_global_status(args.pack_name, "audio", total, total, 0.0, "ALL DONE", [])
        return

    batch = pending[: max(1, int(args.max_songs))]
    times: list[float] = []
    failed: list[str] = []
    done_cnt = done_before

    for song_dir in batch:
        rel = song_dir.relative_to(root)
        rel_str = str(rel)
        bak_dir = backup_root / rel
        bak_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()

        # Resolve untouched original source file & ensure backup exists before ANY write
        s_mp3 = song_dir / "song.mp3"
        s_ogg = song_dir / "song.ogg"
        bak_mp3 = bak_dir / "song.mp3"
        bak_ogg = bak_dir / "song.ogg"

        if bak_mp3.is_file():
            src_audio = bak_mp3
        elif bak_ogg.is_file():
            src_audio = bak_ogg
        elif s_mp3.is_file():
            shutil.copy2(s_mp3, bak_mp3)
            if bak_mp3.stat().st_size != s_mp3.stat().st_size:
                raise RuntimeError(f"Backup size mismatch: {rel_str}")
            src_audio = bak_mp3
        elif s_ogg.is_file():
            shutil.copy2(s_ogg, bak_ogg)
            if bak_ogg.stat().st_size != s_ogg.stat().st_size:
                raise RuntimeError(f"Backup size mismatch: {rel_str}")
            src_audio = bak_ogg
        else:
            print(f"  [SKIP/WARN] No song.mp3 or song.ogg for {rel_str}", flush=True)
            failed.append(rel_str)
            continue

        try:
            orig_stereo = decode_audio_ffmpeg(src_audio, target_sr=SAMPLE_RATE)
            # Guard against accidental full-album audio (>10 min) where notes.mid is normal song length
            if orig_stereo.shape[1] > SAMPLE_RATE * 600 and (song_dir / "notes.mid").is_file():
                try:
                    import mido as _mido

                    _mlen = float(_mido.MidiFile(str(song_dir / "notes.mid")).length)
                    if 30.0 < _mlen < 600.0:
                        _cut = min(orig_stereo.shape[1], int(round((_mlen + 20.0) * SAMPLE_RATE)))
                        print(
                            f"  [TRIM] {rel_str}: audio={orig_stereo.shape[1]/SAMPLE_RATE/60:.1f}m -> trimmed to {_cut/SAMPLE_RATE/60:.2f}m (mid={_mlen/60:.2f}m)",
                            flush=True,
                        )
                        orig_stereo = orig_stereo[:, :_cut].copy()
                except Exception:
                    pass
            stems = separate_roformer_6s(
                orig_stereo,
                sr=SAMPLE_RATE,
                overlap=int(args.overlap),
                batch_size=2,
                single_stem=None if args.save_guitar_env else "drums",
                use_autocast=True,
            )
            if not stems or "drums" not in stems:
                # Safe fallback fp32 batch=1
                unload_separator_models("roformer")
                stems = separate_roformer_6s(
                    orig_stereo,
                    sr=SAMPLE_RATE,
                    overlap=int(args.overlap),
                    batch_size=1,
                    single_stem=None if args.save_guitar_env else "drums",
                    use_autocast=False,
                )
            if not stems or "drums" not in stems:
                raise RuntimeError("BS-Roformer-SW returned no drums stem")

            drums_stereo = stems.pop("drums")
            guitar_stereo = stems.pop("guitar", None)
            stems.clear()
            del stems
            gc.collect()
            n = min(orig_stereo.shape[1], drums_stereo.shape[1])
            orig_c = orig_stereo[:, :n]
            drums_out = _soft_limit_stereo(drums_stereo[:, :n])
            backing_out = _soft_limit_stereo(orig_c - drums_out)

            # Save isolated guitar 100-fps onset envelope if requested (for Redonditos alignment)
            if args.save_guitar_env:
                g_st = guitar_stereo if guitar_stereo is not None else backing_out
                g_mono = g_st.mean(axis=0).astype(np.float32)
                del guitar_stereo
                g_22k = librosa.resample(g_mono, orig_sr=SAMPLE_RATE, target_sr=22050)
                del g_mono
                g_env = librosa.onset.onset_strength(y=g_22k, sr=22050, hop_length=220).astype(np.float32)
                del g_22k
                tmp_env = bak_dir / "guitar_env.npy.tmp"
                with tmp_env.open("wb") as fh:
                    np.save(fh, g_env)
                tmp_env.replace(bak_dir / "guitar_env.npy")
            else:
                del guitar_stereo

            drums_bytes = encode_ogg_ffmpeg(drums_out, sr=SAMPLE_RATE, quality=int(args.quality))
            song_bytes = encode_ogg_ffmpeg(backing_out, sr=SAMPLE_RATE, quality=int(args.quality))
            if len(drums_bytes) < 40_000 or len(song_bytes) < 40_000:
                raise RuntimeError(f"Encoded OGG too small: drums={len(drums_bytes)} song={len(song_bytes)}")

            d_tmp = song_dir / "drums.ogg.tmp"
            s_tmp = song_dir / "song.ogg.tmp"
            d_tmp.write_bytes(drums_bytes)
            s_tmp.write_bytes(song_bytes)
            d_tmp.replace(song_dir / "drums.ogg")
            s_tmp.replace(song_dir / "song.ogg")

            if (
                (song_dir / "drums.ogg").stat().st_size == len(drums_bytes)
                and (song_dir / "song.ogg").stat().st_size == len(song_bytes)
            ):
                if s_mp3.is_file() and bak_mp3.is_file():
                    s_mp3.unlink()
            else:
                raise RuntimeError(f"Post-write size check failed for {rel_str}")

            dt = time.perf_counter() - t0
            times.append(dt)
            done_cnt += 1
            avg_s = sum(times) / len(times)
            eta_m = ((total - done_cnt) * avg_s) / 60.0
            print(
                f"  [{args.pack_name} Audio {done_cnt:2d}/{total}] {rel_str} | {dt:.1f}s | drums={len(drums_bytes)/1e6:.2f}MB song={len(song_bytes)/1e6:.2f}MB | ETA={eta_m:.1f}m",
                flush=True,
            )
            _update_global_status(args.pack_name, "audio", total, done_cnt, avg_s, rel_str, failed)

            del orig_stereo, drums_stereo, orig_c, drums_out, backing_out, drums_bytes, song_bytes
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as exc:
            print(f"  [ERROR {args.pack_name}] {rel_str}: {exc}", flush=True)
            failed.append(f"{rel_str}: {exc}")
            for tmpf in (song_dir / "drums.ogg.tmp", song_dir / "song.ogg.tmp", bak_dir / "guitar_env.npy.tmp"):
                tmpf.unlink(missing_ok=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    unload_separator_models("roformer")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[{args.pack_name} Audio Batch Done] Processed {len(times)}/{len(batch)} | Total={done_cnt}/{total} | Failed={len(failed)}", flush=True)


if __name__ == "__main__":
    main()
