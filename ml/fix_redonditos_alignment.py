"""Apply verified constant-offset alignment fixes to misaligned Redonditos Temas songs.

For each song with confirmed constant offset (both halves or >=2/3 thirds agree within +-75ms,
|shift| >= 80ms, z_all >= 2.8, correlation gain >= 1.35x over zero-lag on isolated guitar stem):
  1. Updates `delay = orig_delay_ms + shift_ms` in song.ini so PART GUITAR aligns to the audio.
  2. Shifts PART DRUMS in notes.mid AND [Easy/Medium/Hard/ExpertDrums] in notes.chart by `-shift_sec`
     (via exact tempo map) so Pro Drums stays 100% locked to drums.ogg while Guitar snaps into sync.
  3. Verifies round-trip MIDI parsing and updates redonditos_alignment_report.json.
"""
from __future__ import annotations

from bisect import bisect_right
import json
from pathlib import Path
import re
import shutil
import sys

import mido
import numpy as np

ML_DIR = Path(__file__).resolve().parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from config import CHECKPOINTS_DIR
from inject_pack_pro_drums import (
    _best_shift_corr,
    _get_guitar_note_times,
    _update_song_ini_delay,
)
from midi_parser import _build_tempo_segments, parse_rock_band_drums, parse_song_ini

RED_ROOT = Path("/run/media/santi/1TB 2/Canciones Guitar Hero/Redonditos Temas")
BAK_ROOT = Path("/run/media/santi/1TB 1/gh_packs_backup/Redonditos")
REPORT_PATH = CHECKPOINTS_DIR / "redonditos_alignment_report.json"
FPS_ENV = 22050.0 / 220.0


def _make_sec_tick_maps(mid: mido.MidiFile):
    segs, _ = _build_tempo_segments(mid)
    tpb = int(mid.ticks_per_beat or 480)
    seg_ticks = [s[0] for s in segs]
    seg_secs = [s[1] for s in segs]

    def tick_to_sec(tk: float) -> float:
        i = max(0, min(len(segs) - 1, bisect_right(seg_ticks, tk) - 1))
        return segs[i][1] + (tk - segs[i][0]) / float(tpb) * (segs[i][2] / 1_000_000.0)

    def sec_to_tick(sec: float) -> int:
        s = max(0.0, float(sec))
        i = max(0, min(len(segs) - 1, bisect_right(seg_secs, s) - 1))
        return max(0, int(round(segs[i][0] + (s - segs[i][1]) * (1_000_000.0 / segs[i][2]) * float(tpb))))

    return tick_to_sec, sec_to_tick, tpb


def _shift_midi_drums_track(mid: mido.MidiFile, shift_sec: float) -> None:
    """Shift all note events in PART DRUMS by `shift_sec` (preserving exact note order & durations)."""
    t2s, s2t, _ = _make_sec_tick_maps(mid)
    for ti, tr in enumerate(mid.tracks):
        if tr.name.strip().upper() != "PART DRUMS":
            continue
        abs_t = 0
        evs: list[tuple[int, int, mido.Message]] = []
        meta_start: list[mido.MetaMessage] = []
        for msg in tr:
            abs_t += msg.time
            if msg.type == "track_name":
                meta_start.append(msg.copy(time=0))
            elif msg.type == "end_of_track":
                continue
            elif msg.is_meta:
                new_t = s2t(t2s(abs_t) + shift_sec)
                evs.append((new_t, 2, msg.copy(time=0)))
            else:
                new_t = s2t(t2s(abs_t) + shift_sec)
                order = 0 if (msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0)) else 1
                evs.append((new_t, order, msg.copy(time=0)))
        evs.sort(key=lambda e: (e[0], e[1], getattr(e[2], "note", 0)))
        new_tr = mido.MidiTrack()
        for m in meta_start:
            new_tr.append(m)
        cur = 0
        for t_ev, _, msg in evs:
            msg.time = max(0, t_ev - cur)
            new_tr.append(msg)
            cur = max(cur, t_ev)
        new_tr.append(mido.MetaMessage("end_of_track", time=0))
        mid.tracks[ti] = new_tr
        break


def _shift_chart_drums_sections(chart_path: Path, mid: mido.MidiFile, shift_sec: float) -> None:
    """Shift all drum events in [Easy/Medium/Hard/ExpertDrums] inside notes.chart by `shift_sec`."""
    txt = chart_path.read_text(encoding="utf-8", errors="replace")
    m_res = re.search(r"Resolution\s*=\s*(\d+)", txt, re.I)
    c_res = int(m_res.group(1)) if m_res else 192
    t2s, s2t, tpb = _make_sec_tick_maps(mid)
    m2c = float(c_res) / float(tpb)
    c2m = float(tpb) / float(c_res)

    def _shift_sec_block(m: re.Match) -> str:
        header, body, footer = m.group(1), m.group(2), m.group(3)
        out_lines = []
        for ln in body.splitlines():
            em = re.match(r"^(\s*)(\d+)(\s*=\s*.*)$", ln)
            if not em:
                out_lines.append(ln)
                continue
            ctk = int(em.group(2))
            sec_old = t2s(ctk * c2m)
            sec_new = sec_old + shift_sec
            if sec_new < 0.0:
                continue
            new_ctk = max(0, int(round(s2t(sec_new) * m2c)))
            out_lines.append(f"{em.group(1)}{new_ctk}{em.group(3)}")
        return header + "\n".join(out_lines) + footer

    for sec in ("EasyDrums", "MediumDrums", "HardDrums", "ExpertDrums"):
        txt = re.sub(rf"(\[{sec}\]\s*\{{)(.*?)(\}})", _shift_sec_block, txt, count=1, flags=re.S)
    tmp = chart_path.with_suffix(".chart.tmp")
    tmp.write_text(txt, encoding="utf-8")
    tmp.replace(chart_path)


def main() -> None:
    report = {}
    fixed = []
    for d in sorted(p.parent for p in RED_ROOT.rglob("song.ini")):
        rel = d.relative_to(RED_ROOT)
        bdir = BAK_ROOT / rel
        env_p = bdir / "guitar_env.npy"
        if not env_p.is_file():
            continue
        env = np.load(env_p).astype(np.float32)
        dur = len(env) / FPS_ENV
        ini = parse_song_ini(d)
        orig_delay_sec = float(ini["delay_sec"])
        mid_bak = mido.MidiFile(str(bdir / "notes.mid"))
        nt = _get_guitar_note_times(mid_bak, delay_sec=orig_delay_sec)
        if len(nt) < 30:
            report[str(rel)] = {"action": "skip_short"}
            continue

        sh_all, z_all, val_all, val_0 = _best_shift_corr(nt, env, FPS_ENV, 0.0, dur, 4.5)
        t0, t1 = float(nt[0]), float(nt[-1])
        span = t1 - t0
        if span < 30.0:
            report[str(rel)] = {"action": "skip_short"}
            continue
        t_mid = 0.5 * (t0 + t1)
        h1, zh1, _, _ = _best_shift_corr(nt, env, FPS_ENV, max(0.0, t0 - 2.0), t_mid, 4.5)
        h2, zh2, _, _ = _best_shift_corr(nt, env, FPS_ENV, t_mid, min(dur, t1 + 2.0), 4.5)
        s1, _, _, _ = _best_shift_corr(nt, env, FPS_ENV, max(0.0, t0 - 2.0), t0 + span / 3.0, 4.5)
        s2, _, _, _ = _best_shift_corr(nt, env, FPS_ENV, t0 + span / 3.0, t0 + 2 * span / 3.0, 4.5)
        s3, _, _, _ = _best_shift_corr(nt, env, FPS_ENV, t0 + 2 * span / 3.0, min(dur, t1 + 2.0), 4.5)

        agree_3 = sum(1 for sx in (s1, s2, s3) if abs(sx - sh_all) <= 0.075)
        agree_halves = (abs(h1 - sh_all) <= 0.085 and abs(h2 - sh_all) <= 0.085 and abs(h1 - h2) <= 0.095)
        gain = val_all / max(1e-5, val_0) if val_0 > 0 else 9.9

        info = {
            "orig_delay_ms": int(round(orig_delay_sec * 1000)),
            "shift_ms": int(round(sh_all * 1000)),
            "z_all": round(float(z_all), 2),
            "gain": round(float(gain), 2),
            "agree_thirds": int(agree_3),
            "agree_halves": bool(agree_halves),
            "thirds_ms": [int(round(s1 * 1000)), int(round(s2 * 1000)), int(round(s3 * 1000))],
            "action": "kept",
        }

        should_fix = (
            abs(sh_all) >= 0.080
            and gain >= 1.35
            and (
                (agree_3 >= 2 and z_all >= 2.8)
                or (agree_halves and z_all >= 3.3)
            )
        )
        if should_fix:
            new_delay_ms = int(round((orig_delay_sec + sh_all) * 1000))
            mid_cur = mido.MidiFile(str(d / "notes.mid"))
            # Counter-shift PART DRUMS by -sh_all so Drums stays 100% locked to drums.ogg while Guitar shifts by +sh_all
            _shift_midi_drums_track(mid_cur, -sh_all)
            tmp_mid = d / "notes.mid.tmp"
            mid_cur.save(str(tmp_mid))
            parsed = parse_rock_band_drums(tmp_mid, delay_sec=new_delay_ms / 1000.0)
            if len(parsed["events"]) < 20:
                tmp_mid.unlink(missing_ok=True)
                info["action"] = "skip_verify_failed"
            else:
                tmp_mid.replace(d / "notes.mid")
                if (d / "notes.chart").is_file():
                    _shift_chart_drums_sections(d / "notes.chart", mid_cur, -sh_all)
                _update_song_ini_delay(d / "song.ini", new_delay_ms)
                info["action"] = "fixed_constant_offset"
                info["new_delay_ms"] = new_delay_ms
                fixed.append((str(rel), info["orig_delay_ms"], new_delay_ms, info["z_all"], info["gain"]))
        elif abs(sh_all) <= 0.045:
            info["action"] = "already_aligned"

        report[str(rel)] = info

    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Redonditos Alignment Fix Complete: {len(fixed)} / {len(report)} songs realigned!", flush=True)
    for name, od, nd, za, gn in fixed:
        print(f"  REALIGNED: {name:38s} | delay {od:+5d}ms -> {nd:+5d}ms (z={za:.1f}, gain={gn:.2f}x)", flush=True)


if __name__ == "__main__":
    main()
