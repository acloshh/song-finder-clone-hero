"""Inject V11 Pro Drums (PART DRUMS EMHX + 110/111/112 tom markers + 116 Star Power) into GH3 notes.mid & song.ini.

Uses each song's official Neversoft MIDI tempo map (zero BPM drift!) and already-separated drums.ogg,
backs up original notes.mid & song.ini to BACKUP_ROOT before any edit, and verifies the resulting MIDI
with parse_rock_band_drums() before atomically replacing notes.mid.
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
import gc
import json
from pathlib import Path
import re
import shutil
import sys
import time

import mido
import numpy as np
import torch

ML_DIR = Path(__file__).resolve().parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from chart_builder import (
    RES,
    V7_DRUM_DECODER_CFG,
    decode_audio_ffmpeg,
    infer_pro_drums_probs,
    probs_to_hits,
    quantize_drum_hits,
)
from config import CHECKPOINTS_DIR, FPS, SAMPLE_RATE
from device_utils import get_ort_providers, get_torch_device_str
from emhx_downcharter import downchart_pro_drums
from midi_parser import _build_tempo_segments, parse_rock_band_drums, parse_song_ini
from structure_analyzer import generate_star_power_phrases
from v8_limits import apply_resource_limits, make_safe_ort_session

DEFAULT_GH3_ROOT = Path("/run/media/santi/1TB 2/Canciones Guitar Hero/Guitar Hero III - Legends of Rock")
DEFAULT_BACKUP_ROOT = Path("/run/media/santi/1TB 1/gh3_song_mp3_backup")
STATUS_PATH = CHECKPOINTS_DIR / "gh3_pro_drums_progress.json"

_DIFF_MIDI_BASE = {
    "easy": 60,
    "medium": 72,
    "hard": 84,
    "expert": 96,
}
_TOM_LANE_TO_MARKER = {
    2: 110,  # Yellow Tom
    3: 111,  # Blue Tom
    4: 112,  # Green Tom
}


def _has_part_drums(song_dir: Path) -> bool:
    mid_path = song_dir / "notes.mid"
    if not mid_path.is_file():
        return False
    try:
        mid = mido.MidiFile(str(mid_path))
        return any(t.name.strip().upper() == "PART DRUMS" for t in mid.tracks)
    except Exception:
        return False


def _midi_tempo_converters(mid: mido.MidiFile, duration: float, delay_sec: float = 0.0):
    """Build exact sec <-> chart_tick (RES=192) converters from Neversoft's official MIDI tempo map."""
    segments, tempos_sec = _build_tempo_segments(mid)
    tpb = int(mid.ticks_per_beat or 480)
    seg_ticks = [s[0] for s in segments]
    seg_secs = [s[1] for s in segments]

    def sec_to_midi_tick(sec: float) -> float:
        t = max(0.0, float(sec) - delay_sec)
        idx = bisect_right(seg_secs, t) - 1
        idx = max(0, min(len(segments) - 1, idx))
        st_tick, st_sec, uspq = segments[idx]
        return float(st_tick) + (t - st_sec) * (1_000_000.0 / uspq) * tpb

    def midi_tick_to_sec(mtick: float) -> float:
        mt = max(0.0, float(mtick))
        idx = bisect_right(seg_ticks, mt) - 1
        idx = max(0, min(len(segments) - 1, idx))
        st_tick, st_sec, uspq = segments[idx]
        return delay_sec + st_sec + (mt - st_tick) / tpb * (uspq / 1_000_000.0)

    def to_tick_res(sec: float) -> float:
        return sec_to_midi_tick(sec) * (float(RES) / float(tpb))

    def to_sec_res(ctick: float) -> float:
        return midi_tick_to_sec(float(ctick) * (float(tpb) / float(RES)))

    # Estimate median BPM & total bars
    bpms = [b for _, b in tempos_sec if 35.0 <= b <= 320.0]
    med_bpm = float(np.median(bpms)) if bpms else 120.0
    end_mtick = sec_to_midi_tick(duration)
    total_bars = max(1, int(end_mtick // (4 * tpb)))
    return to_tick_res, to_sec_res, med_bpm, total_bars, tpb


def _build_part_drums_track(
    drum_diffs: dict[str, list[tuple[int, int, bool]]],
    sp_phrases: list[tuple[int, int]],
    tpb: int,
) -> mido.MidiTrack:
    """Build a spec-compliant Clone Hero / Rock Band PART DRUMS MIDI track (EMHX + 110/111/112 + 116)."""
    scale = float(tpb) / float(RES)
    note_len_default = max(20, int(round(tpb / 4)))  # 16th note (120 ticks at tpb=480)

    # Collect (start_tick, pitch) intervals per pitch so note_on/note_off NEVER overlap
    starts_by_pitch: dict[int, set[int]] = {}
    for diff_name, base_pitch in _DIFF_MIDI_BASE.items():
        for ctick, lane, is_cymbal in drum_diffs.get(diff_name, []):
            mt = max(0, int(round(int(ctick) * scale)))
            ln = int(lane)
            if 0 <= ln <= 4:
                starts_by_pitch.setdefault(base_pitch + ln, set()).add(mt)
                if (not is_cymbal) and ln in _TOM_LANE_TO_MARKER:
                    starts_by_pitch.setdefault(_TOM_LANE_TO_MARKER[ln], set()).add(mt)

    # Build non-overlapping (start, end, pitch) events
    events: list[tuple[int, int, mido.Message]] = []  # (abs_tick, order: 0=off, 1=on, msg)

    for pitch, tick_set in sorted(starts_by_pitch.items()):
        ticks = sorted(tick_set)
        for i, t0 in enumerate(ticks):
            nxt = ticks[i + 1] if i + 1 < len(ticks) else (t0 + note_len_default + 10)
            dur = min(note_len_default, max(10, nxt - t0 - 10))
            if nxt - t0 <= 12:
                dur = max(4, (nxt - t0) // 2)
            t1 = t0 + dur
            events.append((t0, 1, mido.Message("note_on", note=pitch, velocity=100, channel=0, time=0)))
            events.append((t1, 0, mido.Message("note_off", note=pitch, velocity=0, channel=0, time=0)))

    # Star Power (Overdrive = MIDI note 116)
    sp_clean: list[tuple[int, int]] = []
    for s_ctk, l_ctk in sorted(sp_phrases):
        t0 = max(0, int(round(int(s_ctk) * scale)))
        t1 = max(t0 + tpb, int(round((int(s_ctk) + int(l_ctk)) * scale)))
        if sp_clean and t0 <= sp_clean[-1][1] + 20:
            continue
        sp_clean.append((t0, t1))
        events.append((t0, 1, mido.Message("note_on", note=116, velocity=100, channel=0, time=0)))
        events.append((t1, 0, mido.Message("note_off", note=116, velocity=0, channel=0, time=0)))

    events.sort(key=lambda e: (e[0], e[1], e[2].note))

    tr = mido.MidiTrack()
    tr.append(mido.MetaMessage("track_name", name="PART DRUMS", time=0))
    cur_t = 0
    for abs_t, _, msg in events:
        dt = max(0, abs_t - cur_t)
        msg.time = dt
        tr.append(msg)
        cur_t = abs_t
    tr.append(mido.MetaMessage("end_of_track", time=0))
    return tr


def _estimate_drum_tier(expert_hits: list[tuple[int, int, bool]], duration: float) -> int:
    nps = len(expert_hits) / max(15.0, float(duration))
    if nps < 2.2:
        return 1
    if nps < 3.2:
        return 2
    if nps < 4.3:
        return 3
    if nps < 5.5:
        return 4
    if nps < 7.0:
        return 5
    return 6


def _update_song_ini(ini_path: Path, diff_tier: int) -> None:
    raw = ini_path.read_text(encoding="utf-8", errors="replace")
    newline = "\r\n" if "\r\n" in raw else "\n"
    lines = raw.splitlines()
    updates = {
        "diff_drums": str(int(diff_tier)),
        "diff_drums_real": str(int(diff_tier)),
        "pro_drums": "True",
        "five_lane_drums": "False",
    }
    seen: set[str] = set()
    out_lines: list[str] = []
    for line in lines:
        m = re.match(r"^(\s*)([A-Za-z0-9_]+)(\s*=\s*)(.*)$", line)
        if m:
            key_low = m.group(2).lower()
            if key_low in updates:
                out_lines.append(f"{m.group(1)}{m.group(2)}{m.group(3)}{updates[key_low]}")
                seen.add(key_low)
                continue
        out_lines.append(line)
    for k, v in updates.items():
        if k not in seen:
            out_lines.append(f"{k} = {v}")
    tmp = ini_path.with_suffix(".ini.tmp")
    tmp.write_text(newline.join(out_lines) + newline, encoding="utf-8")
    tmp.replace(ini_path)


def _save_progress(total: int, done: int, failed: list[str], avg_sec: float, last_song: str) -> None:
    rem = max(0, total - done)
    payload = {
        "total_ready_drums_ogg": total,
        "done": done,
        "remaining": rem,
        "pct": round(100.0 * done / max(1, total), 1),
        "avg_sec_per_song": round(avg_sec, 1),
        "eta_min": round((rem * avg_sec) / 60.0, 1) if avg_sec > 0 else None,
        "last_song": last_song,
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
    ap.add_argument("--max-songs", type=int, default=15)
    args = ap.parse_args()

    apply_resource_limits(cpu_threads=4, vram_fraction=0.80, nice_delta=5)

    root: Path = args.root
    backup_root: Path = args.backup_root
    backup_root.mkdir(parents=True, exist_ok=True)

    ready_songs = [
        p.parent
        for p in sorted(root.rglob("song.ini"))
        if (p.parent / "drums.ogg").is_file()
        and (p.parent / "drums.ogg").stat().st_size > 50_000
        and (p.parent / "notes.mid").is_file()
    ]
    pending = [d for d in ready_songs if not _has_part_drums(d)]
    total = len(ready_songs)
    done_before = total - len(pending)
    print(f"[GH3 Pro Drums V11] ReadyWithDrumsOgg={total} | AlreadyInjected={done_before} | Pending={len(pending)} | Batch={args.max_songs}", flush=True)
    if not pending:
        _save_progress(total, total, [], 0.0, "ALL DONE")
        print("[GH3 Pro Drums V11] ALL READY SONGS ALREADY HAVE PART DRUMS!", flush=True)
        return

    # Preload V11 Pro Drums ONNX models once for the batch
    providers = get_ort_providers()
    torch_dev = get_torch_device_str()
    sess_v1 = make_safe_ort_session(CHECKPOINTS_DIR / "drums_pro_v1.onnx", providers=providers)
    meta_v1 = json.loads((CHECKPOINTS_DIR / "drums_pro_v1_meta.json").read_text(encoding="utf-8"))
    sess_v4 = make_safe_ort_session(CHECKPOINTS_DIR / "drums_pro_v4.onnx", providers=providers)
    meta_v4 = json.loads((CHECKPOINTS_DIR / "drums_pro_v4_meta.json").read_text(encoding="utf-8"))
    sess_v5 = make_safe_ort_session(CHECKPOINTS_DIR / "drums_pro_v5.onnx", providers=providers)
    meta_v5 = json.loads((CHECKPOINTS_DIR / "drums_pro_v5_meta.json").read_text(encoding="utf-8"))
    sess_v7 = make_safe_ort_session(CHECKPOINTS_DIR / "drums_pro_v7.onnx", providers=providers)
    meta_v7 = json.loads((CHECKPOINTS_DIR / "drums_pro_v7_meta.json").read_text(encoding="utf-8"))
    sess_v8 = make_safe_ort_session(CHECKPOINTS_DIR / "drums_pro_v8.onnx", providers=providers)
    meta_v8 = json.loads((CHECKPOINTS_DIR / "drums_pro_v8_meta.json").read_text(encoding="utf-8"))
    sess_cqt = make_safe_ort_session(CHECKPOINTS_DIR / "tom_cqt_v8.onnx", providers=providers)
    sess_r10 = make_safe_ort_session(CHECKPOINTS_DIR / "drum_onset_refiner_v10.onnx", providers=providers)
    sess_r11 = make_safe_ort_session(CHECKPOINTS_DIR / "drum_onset_refiner_v11.onnx", providers=providers)

    batch = pending[: max(1, int(args.max_songs))]
    times: list[float] = []
    failed: list[str] = []
    done_cnt = done_before

    for song_dir in batch:
        rel = song_dir.relative_to(root)
        rel_str = str(rel)
        t0 = time.perf_counter()
        mid_path = song_dir / "notes.mid"
        ini_path = song_dir / "song.ini"
        bak_dir = backup_root / rel
        bak_dir.mkdir(parents=True, exist_ok=True)
        bak_mid = bak_dir / "notes.mid"
        bak_ini = bak_dir / "song.ini"

        try:
            # Backup untouched originals once
            if not bak_mid.is_file():
                shutil.copy2(mid_path, bak_mid)
            if not bak_ini.is_file():
                shutil.copy2(ini_path, bak_ini)

            ini_meta = parse_song_ini(song_dir)
            delay_sec = float(ini_meta.get("delay_sec", 0.0))
            mid = mido.MidiFile(str(mid_path))

            drums_stereo = decode_audio_ffmpeg(song_dir / "drums.ogg", target_sr=SAMPLE_RATE)
            duration = drums_stereo.shape[1] / float(SAMPLE_RATE)
            to_tick, to_sec, med_bpm, total_bars, tpb = _midi_tempo_converters(mid, duration, delay_sec=delay_sec)

            drum_extras: dict = {}
            probs, active_ths, _, _ = infer_pro_drums_probs(
                drums_stereo,
                sess_v1,
                meta_v1,
                drums_v4_sess=sess_v4,
                drums_v4_meta=meta_v4,
                drums_v5_sess=sess_v5,
                drums_v5_meta=meta_v5,
                drums_v7_sess=sess_v7,
                drums_v7_meta=meta_v7,
                drums_v8_sess=sess_v8,
                drums_v8_meta=meta_v8,
                tom_cqt_sess=sess_cqt,
                drum_refiner_v10_sess=sess_r10,
                drum_refiner_v11_sess=sess_r11,
                use_drumsep=True,
                use_strum_drums=True,
                use_conformer_v11=True,
                strum_device=torch_dev,
                drums_mode="v11_ens",
                extras_out=drum_extras,
            )

            hits = probs_to_hits(
                probs,
                active_ths,
                sensitivity=2,
                fps=FPS,
                drumsep_envs=drum_extras.get("ds_envs"),
                **V7_DRUM_DECODER_CFG,
            )
            drum_notes = quantize_drum_hits(hits, to_tick=to_tick, res=RES, to_sec=to_sec)
            if len(drum_notes) < 20:
                raise RuntimeError(f"Too few drum hits detected ({len(drum_notes)})")

            drum_diffs = downchart_pro_drums(drum_notes, bpm=med_bpm, downbeat_tick=0, res=RES)
            expert_notes = drum_diffs["expert"]
            sp_drums = generate_star_power_phrases(
                [tk for tk, _, _ in expert_notes], total_bars, downbeat_tick=0, res=RES, sections=None
            )

            part_drums_track = _build_part_drums_track(drum_diffs, sp_drums, tpb=tpb)
            # Remove any stale PART DRUMS if present and append clean track
            mid.tracks = [t for t in mid.tracks if t.name.strip().upper() != "PART DRUMS"]
            mid.tracks.append(part_drums_track)

            tmp_mid = song_dir / "notes.mid.tmp"
            mid.save(str(tmp_mid))

            # Round-trip verification with our Rock Band MIDI parser!
            parsed = parse_rock_band_drums(tmp_mid, delay_sec=delay_sec)
            parsed_hits = len(parsed["events"])
            if parsed_hits < max(20, int(0.85 * len(expert_notes))):
                raise RuntimeError(f"Round-trip MIDI verify failed: parsed={parsed_hits} vs expert={len(expert_notes)}")

            tmp_mid.replace(mid_path)
            diff_tier = _estimate_drum_tier(expert_notes, duration)
            _update_song_ini(ini_path, diff_tier)

            cym_n = sum(1 for _, l, c in expert_notes if c and l in (2, 3, 4))
            tom_n = sum(1 for _, l, c in expert_notes if (not c) and l in (2, 3, 4))
            dt = time.perf_counter() - t0
            times.append(dt)
            done_cnt += 1
            avg_s = sum(times) / len(times)
            eta_m = ((total - done_cnt) * avg_s) / 60.0
            print(
                f"  [{done_cnt:2d}/{total}] {rel_str} | {dt:.1f}s | Exp={len(expert_notes)} (Cym={cym_n} Tom={tom_n}) "
                f"H={len(drum_diffs['hard'])} M={len(drum_diffs['medium'])} E={len(drum_diffs['easy'])} "
                f"SP={len(sp_drums)} Tier={diff_tier} | Verified={parsed_hits} | ETA={eta_m:.1f}m",
                flush=True,
            )
            _save_progress(total, done_cnt, failed, avg_s, rel_str)

            del drums_stereo, probs, drum_extras, hits, drum_notes, drum_diffs, mid
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as exc:
            print(f"  [ERROR] {rel_str}: {exc}", flush=True)
            failed.append(f"{rel_str}: {exc}")
            (song_dir / "notes.mid.tmp").unlink(missing_ok=True)
            (song_dir / "song.ini.tmp").unlink(missing_ok=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print(f"[GH3 Pro Drums V11 Batch Done] Processed {len(times)}/{len(batch)} | Total={done_cnt}/{total} | Failed={len(failed)}", flush=True)


if __name__ == "__main__":
    main()
