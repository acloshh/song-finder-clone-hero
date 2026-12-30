"""Unified V11 Pro Drums injector + optional isolated-guitar auto-aligner for GH3/GH1/GH2/GH80s/Redonditos.

Features:
  - Uses each song's official MIDI tempo map (zero BPM drift!) and already-extracted drums.ogg.
  - Backs up untouched notes.mid, notes.chart (if present), and song.ini to BACKUP_ROOT/<rel>/ ONCE.
  - Optional --auto-align (for Redonditos Temas): measures audio-to-guitar alignment on the isolated guitar
    onset envelope (guitar_env.npy). Fixes constant offset (delay in song.ini) AND linear BPM drift
    (proportional tempo scaling in both notes.mid and notes.chart) ONLY when high-confidence (z >= 5.0
    and >= +35% correlation gain), logging every song to redonditos_alignment_report.json.
  - Injects full EMHX Pro Drums (Expert/Hard/Medium/Easy + 110/111/112 tom markers + 116 Star Power)
    into notes.mid AND (when notes.chart exists) into notes.chart ([ExpertDrums]..[EasyDrums] with N 66/67/68).
  - Verifies every notes.mid round-trip with parse_rock_band_drums() before atomic replacement.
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

import librosa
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
from inject_gh3_pro_drums import (
    _build_part_drums_track,
    _estimate_drum_tier,
    _midi_tempo_converters,
    _update_song_ini,
)
from midi_parser import _build_tempo_segments, parse_rock_band_drums, parse_song_ini
from structure_analyzer import generate_star_power_phrases
from v8_limits import apply_resource_limits, make_safe_ort_session

STATUS_PATH = CHECKPOINTS_DIR / "gh_all_packs_progress.json"
ALIGN_REPORT_PATH = CHECKPOINTS_DIR / "redonditos_alignment_report.json"


def _is_chart_done(song_dir: Path) -> bool:
    mid_path = song_dir / "notes.mid"
    if not mid_path.is_file():
        return False
    try:
        mid = mido.MidiFile(str(mid_path))
        has_mid_drums = any(t.name.strip().upper() == "PART DRUMS" for t in mid.tracks)
    except Exception:
        return False
    if not has_mid_drums:
        return False
    cht_path = song_dir / "notes.chart"
    if cht_path.is_file():
        txt = cht_path.read_text(encoding="utf-8", errors="replace")
        if "[ExpertDrums]" not in txt:
            return False
    return True


def _get_guitar_note_times(mid: mido.MidiFile, delay_sec: float = 0.0) -> np.ndarray:
    segs, _ = _build_tempo_segments(mid)
    tpb = int(mid.ticks_per_beat or 480)
    st_ticks = [s[0] for s in segs]

    def t2s(tk: int) -> float:
        i = max(0, min(len(segs) - 1, bisect_right(st_ticks, tk) - 1))
        return delay_sec + segs[i][1] + (tk - segs[i][0]) / float(tpb) * (segs[i][2] / 1_000_000.0)

    tr = next((t for t in mid.tracks if t.name.strip().upper() == "PART GUITAR"), None)
    if tr is None:
        return np.zeros(0, dtype=np.float64)
    abs_t = 0
    times = set()
    for msg in tr:
        abs_t += msg.time
        if msg.type == "note_on" and msg.velocity > 0 and 96 <= msg.note <= 100:
            times.add(round(t2s(abs_t), 4))
    return np.asarray(sorted(times), dtype=np.float64)


def _best_shift_corr(
    note_t: np.ndarray,
    env: np.ndarray,
    fps: float,
    t0: float,
    t1: float,
    max_lag_s: float = 4.5,
) -> tuple[float, float, float, float]:
    """Return (best_shift_sec, z_score, best_val, zero_val) aligning note_t -> env."""
    sub = note_t[(note_t >= t0) & (note_t <= t1)]
    if len(sub) < 15:
        return 0.0, 0.0, 0.0, 0.0
    n = len(env)
    imp = np.zeros(n, dtype=np.float32)
    idx = np.clip(np.round(sub * fps).astype(int), 0, n - 1)
    imp[idx] = 1.0
    k = np.asarray([0.25, 0.65, 1.0, 0.65, 0.25], dtype=np.float32)
    imp = np.convolve(imp, k, mode="same")

    s0 = max(0, int(round(t0 * fps)))
    s1 = min(n, int(round(t1 * fps)))
    if s1 - s0 < 150:
        return 0.0, 0.0, 0.0, 0.0
    e_norm = (env - float(np.mean(env[s0:s1]))).astype(np.float32)

    max_lg = int(round(max_lag_s * fps))
    lags = np.arange(-max_lg, max_lg + 1)
    vals = np.empty(len(lags), dtype=np.float32)
    zero_val = 0.0
    for i_l, lg in enumerate(lags):
        a0 = max(0, s0 + int(lg))
        a1 = min(n, s1 + int(lg))
        c0 = a0 - int(lg)
        c1 = a1 - int(lg)
        if a1 - a0 < 100:
            vals[i_l] = 0.0
            continue
        v = float(np.dot(imp[c0:c1], e_norm[a0:a1]))
        vals[i_l] = v
        if lg == 0:
            zero_val = v
    best_idx = int(np.argmax(vals))
    best_lag = int(lags[best_idx])
    best_val = float(vals[best_idx])
    med = float(np.median(vals))
    std = float(np.std(vals))
    z = (best_val - med) / max(1e-6, std)
    return best_lag / fps, z, best_val, zero_val


def _scale_midi_tempos(mid: mido.MidiFile, factor: float) -> None:
    """Multiply all set_tempo uspq by `factor` (>1 slows chart down, <1 speeds chart up)."""
    has_tempo = False
    for tr in mid.tracks:
        for msg in tr:
            if msg.type == "set_tempo" and msg.tempo > 0:
                msg.tempo = max(100_000, min(3_000_000, int(round(msg.tempo * factor))))
                has_tempo = True
    if not has_tempo and mid.tracks:
        mid.tracks[0].insert(0, mido.MetaMessage("set_tempo", tempo=int(round(500_000 * factor)), time=0))


def _scale_chart_tempos(chart_text: str, factor: float) -> str:
    """Divide all [SyncTrack] `= B <milli_bpm>` by `factor` (matching _scale_midi_tempos)."""
    def _repl_sync(m: re.Match) -> str:
        body = m.group(2)

        def _repl_b(bm: re.Match) -> str:
            bpm_m = int(bm.group(2))
            new_b = max(20_000, min(600_000, int(round(bpm_m / factor))))
            return f"{bm.group(1)}{new_b}"

        new_body = re.sub(r"(=\s*B\s+)(\d+)", _repl_b, body)
        return f"{m.group(1)}{new_body}{m.group(3)}"

    return re.sub(r"(\[SyncTrack\]\s*\{)(.*?)(\})", _repl_sync, chart_text, count=1, flags=re.S)


def _update_song_ini_delay(ini_path: Path, new_delay_ms: int) -> None:
    raw = ini_path.read_text(encoding="utf-8", errors="replace")
    newline = "\r\n" if "\r\n" in raw else "\n"
    lines = raw.splitlines()
    found = False
    out = []
    for line in lines:
        m = re.match(r"^(\s*)(delay)(\s*=\s*)(.*)$", line, re.I)
        if m:
            out.append(f"{m.group(1)}{m.group(2)}{m.group(3)}{int(new_delay_ms)}")
            found = True
        else:
            out.append(line)
    if not found:
        out.append(f"delay = {int(new_delay_ms)}")
    tmp = ini_path.with_suffix(".ini.tmp")
    tmp.write_text(newline.join(out) + newline, encoding="utf-8")
    tmp.replace(ini_path)


def _auto_align_redonditos(
    song_dir: Path,
    bak_dir: Path,
    mid: mido.MidiFile,
    delay_sec: float,
    duration: float,
) -> tuple[float, float, dict]:
    """Check & repair constant offset or linear BPM drift using isolated guitar_env.npy.

    Returns (new_delay_sec, tempo_factor_applied, info_dict).
    """
    env_path = bak_dir / "guitar_env.npy"
    if env_path.is_file():
        env = np.load(env_path).astype(np.float32)
    else:
        y = decode_audio_ffmpeg(bak_dir / "song.ogg", target_sr=22050).mean(axis=0)
        env = librosa.onset.onset_strength(y=y, sr=22050, hop_length=220).astype(np.float32)
    fps = 22050.0 / 220.0
    nt = _get_guitar_note_times(mid, delay_sec=delay_sec)
    if len(nt) < 25 or len(env) < 300:
        return delay_sec, 1.0, {"action": "skip_short", "n_notes": int(len(nt))}

    sh_all, z_all, val_all, val_0 = _best_shift_corr(nt, env, fps, 0.0, duration, max_lag_s=4.5)
    t_first, t_last = float(nt[0]), float(nt[-1])
    t_mid = 0.5 * (t_first + t_last)
    sh_1, z_1, val_1, val_1_0 = _best_shift_corr(nt, env, fps, max(0.0, t_first - 2.0), t_mid, max_lag_s=4.5)
    sh_2, z_2, val_2, val_2_0 = _best_shift_corr(nt, env, fps, t_mid, min(duration, t_last + 2.0), max_lag_s=4.5)

    info = {
        "orig_delay_ms": int(round(delay_sec * 1000)),
        "sh_all_ms": int(round(sh_all * 1000)),
        "z_all": round(float(z_all), 2),
        "sh_1_ms": int(round(sh_1 * 1000)),
        "z_1": round(float(z_1), 2),
        "sh_2_ms": int(round(sh_2 * 1000)),
        "z_2": round(float(z_2), 2),
        "action": "kept_already_aligned",
    }

    # Already well-aligned (both halves within +-40ms or zero-lag already strong)
    if abs(sh_all) <= 0.040 and (abs(sh_2 - sh_1) <= 0.080 or min(z_1, z_2) < 4.5):
        return delay_sec, 1.0, info

    # Case A: Linear BPM drift (both halves confident and shifting linearly apart by > 90ms, |scale-1| <= 4%)
    span_t = max(20.0, 0.5 * (t_last - t_first))
    if z_1 >= 4.8 and z_2 >= 4.8 and abs(sh_2 - sh_1) > 0.090:
        t_c1 = 0.5 * (t_first + t_mid)
        t_c2 = 0.5 * (t_mid + t_last)
        scale = 1.0 + (sh_2 - sh_1) / max(15.0, (t_c2 - t_c1))
        if 0.96 <= scale <= 1.04:
            # Intercept shift at t = 0
            shift_at_0 = sh_1 - (scale - 1.0) * (t_c1 - delay_sec)
            new_delay = delay_sec + shift_at_0
            # Verify transformed notes actually score >= 35% higher and z >= 5.0!
            nt_test = new_delay + (nt - delay_sec) * scale
            sh_check, z_check, val_check, val_check_0 = _best_shift_corr(nt_test, env, fps, 0.0, duration, max_lag_s=0.5)
            gain = val_check_0 / max(1e-6, max(val_0, 0.0)) if val_0 > 0 else 2.0
            if abs(sh_check) <= 0.050 and z_check >= 5.0 and gain >= 1.35:
                _scale_midi_tempos(mid, scale)
                info.update(
                    action="fixed_linear_drift",
                    tempo_scale=round(float(scale), 6),
                    new_delay_ms=int(round(new_delay * 1000)),
                    verify_z=round(float(z_check), 2),
                    gain=round(float(gain), 2),
                )
                return new_delay, float(scale), info

    # Case B: Constant offset (both halves agree within +-90ms, high confidence z >= 5.0, >= +35% gain over zero-lag)
    gain_all = val_all / max(1e-6, max(val_0, 0.0)) if val_0 > 0 else 2.0
    if z_all >= 5.0 and abs(sh_all) > 0.040 and abs(sh_2 - sh_1) <= 0.110 and gain_all >= 1.35:
        new_delay = delay_sec + sh_all
        info.update(
            action="fixed_constant_offset",
            new_delay_ms=int(round(new_delay * 1000)),
            gain=round(float(gain_all), 2),
        )
        return new_delay, 1.0, info

    info["action"] = "kept_uncertain"
    return delay_sec, 1.0, info


def _inject_drums_into_chart_file(
    chart_path: Path,
    drum_diffs: dict[str, list[tuple[int, int, bool]]],
    sp_drums: list[tuple[int, int]],
    tempo_factor: float = 1.0,
) -> None:
    """Append/replace [ExpertDrums]..[EasyDrums] (with Pro Drums N 66/67/68 cymbals) in notes.chart."""
    txt = chart_path.read_text(encoding="utf-8", errors="replace")
    newline = "\r\n" if "\r\n" in txt else "\n"

    # Match notes.chart's own Resolution (usually 192, occasionally 480)
    m_res = re.search(r"Resolution\s*=\s*(\d+)", txt, re.I)
    c_res = int(m_res.group(1)) if m_res else RES
    scale = float(c_res) / float(RES)

    if abs(tempo_factor - 1.0) > 1e-5:
        txt = _scale_chart_tempos(txt, tempo_factor)

    # Remove any previous drum sections cleanly
    for sec in ("ExpertDrums", "HardDrums", "MediumDrums", "EasyDrums"):
        txt = re.sub(rf"\r?\n?\[{sec}\]\s*\{{.*?\}}\r?\n?", newline, txt, flags=re.S)

    sec_map = [
        ("EasyDrums", "easy"),
        ("MediumDrums", "medium"),
        ("HardDrums", "hard"),
        ("ExpertDrums", "expert"),
    ]
    blocks: list[str] = []
    for sec_name, diff_key in sec_map:
        lines_ev: list[tuple[int, int, str]] = []
        for tk, ln, is_cym in drum_diffs.get(diff_key, []):
            ct = max(0, int(round(int(tk) * scale)))
            lines_ev.append((ct, 0, f"  {ct} = N {int(ln)} 0"))
            if is_cym and int(ln) in (2, 3, 4):
                lines_ev.append((ct, 1, f"  {ct} = N {64 + int(ln)} 0"))
        for st, dur in sp_drums:
            cs = max(0, int(round(int(st) * scale)))
            cd = max(c_res, int(round(int(dur) * scale)))
            lines_ev.append((cs, 2, f"  {cs} = S 2 {cd}"))
        lines_ev.sort(key=lambda x: (x[0], x[1]))
        blk = [f"[{sec_name}]", "{", *[x[2] for x in lines_ev], "}"]
        blocks.append(newline.join(blk))

    new_txt = txt.rstrip() + newline + newline.join(blocks) + newline
    tmp = chart_path.with_suffix(".chart.tmp")
    tmp.write_text(new_txt, encoding="utf-8")
    tmp.replace(chart_path)


def _update_global_status(pack_name: str, total: int, done: int, avg_sec: float, last_song: str, failed: list[str]) -> None:
    st = {}
    if STATUS_PATH.is_file():
        try:
            st = json.loads(STATUS_PATH.read_text(encoding="utf-8"))
        except Exception:
            st = {}
    st.setdefault("packs", {})
    st["active_pack"] = pack_name
    st["active_phase"] = "drums_chart"
    st["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    rem = max(0, total - done)
    st["packs"][pack_name] = {
        **st["packs"].get(pack_name, {}),
        "total": total,
        "chart_done": done,
        "chart_remaining": rem,
        "chart_pct": round(100.0 * done / max(1, total), 1),
        "chart_avg_sec": round(avg_sec, 1),
        "chart_eta_min": round((rem * avg_sec) / 60.0, 1) if avg_sec > 0 else 0.0,
        "last_song": last_song,
        "chart_failed": failed,
    }
    tmp = STATUS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(STATUS_PATH)


def _record_align_report(rel_str: str, info: dict) -> None:
    rep = {}
    if ALIGN_REPORT_PATH.is_file():
        try:
            rep = json.loads(ALIGN_REPORT_PATH.read_text(encoding="utf-8"))
        except Exception:
            rep = {}
    rep[rel_str] = info
    tmp = ALIGN_REPORT_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(ALIGN_REPORT_PATH)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack-name", required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--backup-root", type=Path, required=True)
    ap.add_argument("--max-songs", type=int, default=12)
    ap.add_argument("--auto-align", action="store_true", help="Run isolated-guitar auto-alignment (for Redonditos Temas).")
    args = ap.parse_args()

    apply_resource_limits(cpu_threads=4, vram_fraction=0.80, nice_delta=5)

    root: Path = args.root
    backup_root: Path = args.backup_root
    backup_root.mkdir(parents=True, exist_ok=True)

    ready_songs = [
        p.parent
        for p in sorted(root.rglob("song.ini"))
        if (p.parent / "drums.ogg").is_file()
        and (p.parent / "drums.ogg").stat().st_size > 40_000
        and (p.parent / "notes.mid").is_file()
    ]
    pending = [d for d in ready_songs if not _is_chart_done(d)]
    total = len(ready_songs)
    done_before = total - len(pending)
    print(f"[{args.pack_name} ProDrums V11] Ready={total} | Done={done_before} | Pending={len(pending)} | Batch={args.max_songs}", flush=True)
    if not pending:
        _update_global_status(args.pack_name, total, total, 0.0, "ALL DONE", [])
        return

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
        cht_path = song_dir / "notes.chart"
        ini_path = song_dir / "song.ini"
        bak_dir = backup_root / rel
        bak_dir.mkdir(parents=True, exist_ok=True)

        try:
            # Backup untouched originals ONCE
            if not (bak_dir / "notes.mid").is_file():
                shutil.copy2(mid_path, bak_dir / "notes.mid")
            if cht_path.is_file() and not (bak_dir / "notes.chart").is_file():
                shutil.copy2(cht_path, bak_dir / "notes.chart")
            if not (bak_dir / "song.ini").is_file():
                shutil.copy2(ini_path, bak_dir / "song.ini")

            ini_meta = parse_song_ini(song_dir)
            delay_sec = float(ini_meta.get("delay_sec", 0.0))
            mid = mido.MidiFile(str(bak_dir / "notes.mid"))

            drums_stereo = decode_audio_ffmpeg(song_dir / "drums.ogg", target_sr=SAMPLE_RATE)
            duration = drums_stereo.shape[1] / float(SAMPLE_RATE)

            tempo_factor = 1.0
            align_note = ""
            if args.auto_align:
                new_delay_sec, tempo_factor, align_info = _auto_align_redonditos(
                    song_dir, bak_dir, mid, delay_sec, duration
                )
                _record_align_report(rel_str, align_info)
                if align_info["action"] in ("fixed_constant_offset", "fixed_linear_drift"):
                    delay_sec = new_delay_sec
                    _update_song_ini_delay(ini_path, int(round(delay_sec * 1000)))
                    align_note = f" | ALIGN={align_info['action']}({align_info.get('new_delay_ms')}ms)"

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
            mid.tracks = [t for t in mid.tracks if t.name.strip().upper() != "PART DRUMS"]
            mid.tracks.append(part_drums_track)

            tmp_mid = song_dir / "notes.mid.tmp"
            mid.save(str(tmp_mid))

            parsed = parse_rock_band_drums(tmp_mid, delay_sec=delay_sec)
            parsed_hits = len(parsed["events"])
            if parsed_hits < max(20, int(0.85 * len(expert_notes))):
                raise RuntimeError(f"Round-trip MIDI verify failed: parsed={parsed_hits} vs expert={len(expert_notes)}")

            tmp_mid.replace(mid_path)

            if cht_path.is_file():
                # Restore untouched notes.chart from backup before applying clean tempo_factor + drums
                shutil.copy2(bak_dir / "notes.chart", cht_path)
                _inject_drums_into_chart_file(cht_path, drum_diffs, sp_drums, tempo_factor=tempo_factor)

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
                f"  [{args.pack_name} Chart {done_cnt:2d}/{total}] {rel_str} | {dt:.1f}s | Exp={len(expert_notes)} "
                f"(Cym={cym_n} Tom={tom_n}) SP={len(sp_drums)} Tier={diff_tier}{align_note} | ETA={eta_m:.1f}m",
                flush=True,
            )
            _update_global_status(args.pack_name, total, done_cnt, avg_s, rel_str, failed)

            del drums_stereo, probs, drum_extras, hits, drum_notes, drum_diffs, mid
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as exc:
            print(f"  [ERROR {args.pack_name}] {rel_str}: {exc}", flush=True)
            failed.append(f"{rel_str}: {exc}")
            for tmpf in (song_dir / "notes.mid.tmp", song_dir / "notes.chart.tmp", song_dir / "song.ini.tmp"):
                tmpf.unlink(missing_ok=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print(f"[{args.pack_name} Chart Batch Done] Processed {len(times)}/{len(batch)} | Total={done_cnt}/{total} | Failed={len(failed)}", flush=True)


if __name__ == "__main__":
    main()
