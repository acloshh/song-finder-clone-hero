"""Fretformer 3 (dvar0/autochart) local ONNX runner bridge + CH AI Studio fusion utilities.

Built with Autochart (https://github.com/dvar0/autochart).
Model weights governed by Fretformer 3 Model License 1.0 (non-commercial, attribution required).
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Callable, Sequence

import numpy as np

from config import CLASS_TO_CH, FPS, ML_ROOT, NUM_CLASSES, SAMPLE_RATE

log = logging.getLogger("fretformer_v3")

F3_MODELS_DIR = ML_ROOT / "models" / "fretformer_v3"
F3_RUNNER_DIR = ML_ROOT / "vendor" / "autochart"
F3_RUNNER_SCRIPT = F3_RUNNER_DIR / "run_f3.cjs"

_CH_TO_CLASS: dict[tuple[int, bool], int] = {pair: idx for idx, pair in enumerate(CLASS_TO_CH)}


def find_node_binary() -> str | None:
    """Locate a working Node.js (>=18) executable on Linux, macOS, or Windows."""
    env_bin = os.environ.get("CHB_NODE_BIN", "").strip()
    if env_bin and Path(env_bin).is_file():
        return env_bin
    found = shutil.which("node") or shutil.which("node.exe")
    if found:
        return found
    for cand in (
        r"C:\Program Files\nodejs\node.exe",
        r"C:\Program Files (x86)\nodejs\node.exe",
        "/usr/local/bin/node",
        "/usr/bin/node",
    ):
        if Path(cand).is_file():
            return cand
    return None


def get_fretformer_v3_status() -> dict:
    """Report availability of the local Fretformer 3 ONNX runner and model weights."""
    node_bin = find_node_binary()
    ort_dir = F3_RUNNER_DIR / "node_modules" / "onnxruntime-node"
    has_runner = bool(node_bin and F3_RUNNER_SCRIPT.is_file() and ort_dir.is_dir())
    has_audio = bool(
        (F3_MODELS_DIR / "melsplit-1" / "manifest.json").is_file()
        and (F3_MODELS_DIR / "mel-80-1" / "manifest.json").is_file()
    )
    has_guitar = bool(has_runner and has_audio and (F3_MODELS_DIR / "f3-guitar-1" / "manifest.json").is_file())
    has_drums = bool(has_runner and has_audio and (F3_MODELS_DIR / "f3-drums-1" / "manifest.json").is_file())
    has_bass = bool(has_runner and has_audio and (F3_MODELS_DIR / "f3-bass-1" / "manifest.json").is_file())
    return {
        "available": bool(has_guitar or has_drums or has_bass),
        "node": bool(node_bin),
        "runner": has_runner,
        "guitar": has_guitar,
        "drums": has_drums,
        "bass": has_bass,
        "attribution": "Built with Autochart (https://github.com/dvar0/autochart)",
    }


def is_fretformer_v3_available() -> bool:
    return bool(get_fretformer_v3_status()["available"])


def _parse_sync_bpms(chart_text: str) -> tuple[int, list[tuple[int, float]]]:
    res = 192
    bpms: list[tuple[int, float]] = []
    in_sync = False
    for raw in chart_text.splitlines():
        s = raw.strip()
        if s.startswith("Resolution"):
            try:
                res = int(s.split("=")[1].strip())
            except Exception:
                pass
        elif s == "[SyncTrack]":
            in_sync = True
        elif s.startswith("[") and s.endswith("]"):
            in_sync = False
        elif in_sync and "= B " in s:
            tk_s, val_s = s.split("= B ", 1)
            try:
                bpms.append((int(tk_s.strip()), int(val_s.strip()) / 1000.0))
            except Exception:
                pass
    bpms.sort(key=lambda x: x[0])
    if not bpms:
        bpms = [(0, 120.0)]
    return res, bpms


def _tick_to_sec_from_bpms(tick: int, bpms: list[tuple[int, float]], res: int = 192) -> float:
    t = 0.0
    for i, (bt, bpm) in enumerate(bpms):
        nxt = bpms[i + 1][0] if i + 1 < len(bpms) else tick + 1
        if tick <= bt:
            break
        seg = min(tick, nxt) - bt
        if seg > 0:
            t += (seg / float(res)) * (60.0 / max(1e-3, bpm))
    return t


def parse_f3_events_sections(chart_text: str) -> list[dict]:
    """Parse [Events] section markers from a Fretformer 3 .chart output."""
    sections: list[dict] = []
    in_ev = False
    for raw in chart_text.splitlines():
        s = raw.strip()
        if s == "[Events]":
            in_ev = True
            continue
        if s.startswith("[") and s.endswith("]"):
            in_ev = False
            continue
        if in_ev:
            m = re.match(r'^(\d+)\s*=\s*E\s+"section\s+([^"]+)"', s)
            if m:
                sections.append({"tick": int(m.group(1)), "label": m.group(2).strip()})
    sections.sort(key=lambda x: x["tick"])
    return sections


def parse_f3_five_fret_chart(chart_text: str, section_name: str = "ExpertSingle") -> dict:
    """Parse a Fretformer 3 5-fret track ([ExpertSingle] or [ExpertDoubleBass]) into CH AI Studio note dicts."""
    by_tick: dict[int, dict] = {}
    star_power: list[tuple[int, int]] = []
    solos: list[tuple[int, int]] = []
    solo_open: int | None = None
    in_sec = False
    header = f"[{section_name}]"

    for raw in chart_text.splitlines():
        s = raw.strip()
        if s == header:
            in_sec = True
            continue
        if s.startswith("[") and s.endswith("]"):
            in_sec = False
            continue
        if not in_sec or "=" not in s:
            continue
        tk_s, rhs = s.split("=", 1)
        try:
            tk = int(tk_s.strip())
        except ValueError:
            continue
        parts = rhs.strip().split()
        if not parts:
            continue
        kind = parts[0]
        if kind == "N" and len(parts) >= 3:
            code = int(parts[1])
            length = max(0, int(parts[2]))
            slot = by_tick.setdefault(tk, {"tick": tk, "lanes": [], "len": 0, "hopo": False, "tap": False})
            if 0 <= code <= 4 or code == 7:
                if code not in slot["lanes"]:
                    slot["lanes"].append(code)
                if length > slot["len"]:
                    slot["len"] = length
            elif code == 5:
                slot["hopo"] = True
            elif code == 6:
                slot["tap"] = True
        elif kind == "S" and len(parts) >= 3 and int(parts[1]) == 2:
            sp_len = int(parts[2])
            if sp_len > 0:
                star_power.append((tk, sp_len))
        elif kind == "E" and len(parts) >= 2:
            ev = parts[1].strip('"').lower()
            if ev == "solo":
                solo_open = tk
            elif ev == "soloend" and solo_open is not None:
                if tk > solo_open:
                    solos.append((solo_open, tk))
                solo_open = None

    notes: list[dict] = []
    for tk in sorted(by_tick):
        slot = by_tick[tk]
        lanes = sorted(slot["lanes"])
        if not lanes:
            continue
        # Open note (7) cannot combine with fretted notes on the same tick
        if 7 in lanes and len(lanes) > 1:
            lanes = [l for l in lanes if l != 7]
        slot["lanes"] = lanes
        notes.append(slot)

    return {
        "notes": notes,
        "star_power": sorted(star_power, key=lambda x: x[0]),
        "solos": sorted(solos, key=lambda x: x[0]),
        "sections": parse_f3_events_sections(chart_text),
    }


def parse_f3_drums_chart(chart_text: str, section_name: str = "ExpertDrums") -> dict:
    """Parse a Fretformer 3 Pro Drums track ([ExpertDrums]) into quantized notes + 8-class timestamps."""
    res, bpms = _parse_sync_bpms(chart_text)
    by_tick: dict[int, set[int]] = {}
    star_power: list[tuple[int, int]] = []
    in_sec = False
    header = f"[{section_name}]"

    for raw in chart_text.splitlines():
        s = raw.strip()
        if s == header:
            in_sec = True
            continue
        if s.startswith("[") and s.endswith("]"):
            in_sec = False
            continue
        if not in_sec or "=" not in s:
            continue
        tk_s, rhs = s.split("=", 1)
        try:
            tk = int(tk_s.strip())
        except ValueError:
            continue
        parts = rhs.strip().split()
        if not parts:
            continue
        if parts[0] == "N" and len(parts) >= 3:
            code = int(parts[1])
            by_tick.setdefault(tk, set()).add(code)
        elif parts[0] == "S" and len(parts) >= 3 and int(parts[1]) == 2:
            sp_len = int(parts[2])
            if sp_len > 0:
                star_power.append((tk, sp_len))

    drum_notes: list[tuple[int, int, bool]] = []
    class_buckets: list[list[float]] = [[] for _ in range(NUM_CLASSES)]
    for tk in sorted(by_tick):
        cs = by_tick[tk]
        sec = _tick_to_sec_from_bpms(tk, bpms, res=res)
        for lane in (0, 1, 2, 3, 4):
            if lane not in cs:
                continue
            is_cym = (lane == 2 and 66 in cs) or (lane == 3 and 67 in cs) or (lane == 4 and 68 in cs)
            drum_notes.append((tk, lane, is_cym))
            ci = _CH_TO_CLASS.get((lane, is_cym))
            if ci is not None:
                class_buckets[ci].append(sec)

    class_times = [np.sort(np.asarray(b, dtype=np.float64)) for b in class_buckets]
    return {
        "drum_notes": drum_notes,
        "class_times": class_times,
        "star_power": sorted(star_power, key=lambda x: x[0]),
        "resolution": res,
    }


def fuse_drums_v12_probs_with_f3(
    probs_v12: np.ndarray,
    f3_class_times: Sequence[np.ndarray],
    class_weights: Sequence[float] = (0.15, 0.00, 0.25, 0.00, 0.25, 0.00, 0.00, 0.00),
    fps: float = FPS,
) -> np.ndarray:
    """Zero-retrain consensus fusion (Blind-Test tuned): blend Fretformer 3 Kick/HiHat/Ride into CH Pro Drums V12 while keeping V12 Snare/Crash/Toms intact."""
    if probs_v12 is None or len(probs_v12) == 0 or not f3_class_times:
        return probs_v12
    T = len(probs_v12)
    f3_p = np.zeros((T, NUM_CLASSES), dtype=np.float32)
    kern = np.array([0.25, 0.65, 1.0, 0.65, 0.25], dtype=np.float32)
    for ci in range(min(NUM_CLASSES, len(f3_class_times))):
        for t_hit in f3_class_times[ci]:
            fc = int(round(float(t_hit) * fps))
            for dk, kv in zip((-2, -1, 0, 1, 2), kern):
                ff = fc + dk
                if 0 <= ff < T and kv > f3_p[ff, ci]:
                    f3_p[ff, ci] = kv
    ws = np.asarray(class_weights, dtype=np.float32).reshape(1, NUM_CLASSES)
    return np.clip((1.0 - ws) * probs_v12.astype(np.float32, copy=False) + ws * f3_p, 0.0, 1.0)


def run_fretformer_v3(
    stereo_audio: np.ndarray,
    *,
    sr: int = SAMPLE_RATE,
    instruments: Sequence[str] = ("guitar", "drums", "bass"),
    beats: Sequence[float] | None = None,
    sync_lines: Sequence[str] | None = None,
    bpm: float | None = None,
    resolution: int = 192,
    difficulty: str = "expert",
    style: str = "standard",
    seed: int = 20260609,
    device: str = "auto",
    title: str = "Untitled",
    artist: str = "Unknown",
    on_progress: Callable[[str, int, str], None] | None = None,
    timeout_sec: int = 600,
) -> dict:
    """Run Fretformer 3 (Guitar / Pro Drums / Bass) via local onnxruntime-node bridge."""
    node_bin = find_node_binary()
    if not node_bin:
        raise RuntimeError("Node.js no está instalado; es necesario para ejecutar Fretformer 3 localmente.")
    if not F3_RUNNER_SCRIPT.is_file():
        raise RuntimeError(f"Falta el runner de Fretformer 3: {F3_RUNNER_SCRIPT}")
    if not F3_MODELS_DIR.is_dir():
        raise RuntimeError(f"Faltan los modelos de Fretformer 3 en {F3_MODELS_DIR}")

    arr = np.asarray(stereo_audio, dtype=np.float32)
    if arr.ndim == 1:
        planar = np.stack([arr, arr], axis=0)
    elif arr.shape[0] == 2 and arr.shape[1] != 2:
        planar = np.ascontiguousarray(arr, dtype=np.float32)
    else:
        planar = np.ascontiguousarray(arr[:, :2].T, dtype=np.float32)

    req_insts = [i.strip().lower() for i in instruments if i.strip().lower() in ("guitar", "drums", "bass")]
    if not req_insts:
        raise ValueError("No valid Fretformer 3 instruments requested.")

    with tempfile.TemporaryDirectory(prefix="chb_f3_") as td:
        td_p = Path(td)
        pcm_p = td_p / "audio.f32"
        out_p = td_p / "out.json"
        planar.tofile(pcm_p)

        cmd = [
            node_bin,
            str(F3_RUNNER_SCRIPT),
            "--models-dir", str(F3_MODELS_DIR),
            "--pcm-f32", str(pcm_p),
            "--samples", str(planar.shape[1]),
            "--channels", "2",
            "--sample-rate", str(int(sr)),
            "--instruments", ",".join(req_insts),
            "--difficulty", str(difficulty),
            "--style", str(style),
            "--seed", str(int(seed)),
            "--device", str(device),
            "--title", str(title),
            "--artist", str(artist),
            "--out-json", str(out_p),
        ]

        if beats is not None and len(beats) >= 2:
            beats_p = td_p / "beats.json"
            beats_p.write_text(
                json.dumps(
                    {
                        "beats": [float(b) for b in beats],
                        "syncLines": list(sync_lines) if sync_lines else None,
                        "resolution": int(resolution),
                        "bpm": float(bpm) if bpm else 120.0,
                    }
                ),
                encoding="utf-8",
            )
            cmd.extend(["--beats-json", str(beats_p)])

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        err_tail: list[str] = []
        assert proc.stderr is not None
        for line in proc.stderr:
            s = line.strip()
            if s.startswith("CHB_F3_PROG "):
                try:
                    ev = json.loads(s[len("CHB_F3_PROG "):])
                    if on_progress is not None:
                        on_progress(str(ev.get("stage", "f3")), int(ev.get("pct", 50)), str(ev.get("message", "")))
                except Exception:
                    pass
            elif s:
                err_tail.append(s)
                if len(err_tail) > 40:
                    err_tail.pop(0)
        rc = proc.wait(timeout=timeout_sec)
        if rc != 0 or not out_p.is_file():
            raise RuntimeError(f"Fretformer 3 falló (rc={rc}): {' | '.join(err_tail[-5:])}")

        raw = json.loads(out_p.read_text(encoding="utf-8"))

    parsed: dict = {
        "engine": "fretformer_v3",
        "attribution": raw.get("attribution", "Built with Autochart (https://github.com/dvar0/autochart)"),
        "device": raw.get("device", "cpu"),
        "bpm": float(raw.get("bpm", bpm or 120.0)),
        "resolution": int(raw.get("resolution", resolution)),
        "beats": [float(b) for b in (raw.get("beats") or [])],
        "sync_lines": list(raw.get("syncLines") or []),
        "total_seconds": float(raw.get("totalSeconds", 0.0)),
        "guitar": None,
        "drums": None,
        "bass": None,
    }
    inst_map = raw.get("instruments") or {}
    if "guitar" in inst_map and inst_map["guitar"].get("chartText"):
        parsed["guitar"] = parse_f3_five_fret_chart(inst_map["guitar"]["chartText"], "ExpertSingle")
        parsed["guitar"]["seconds"] = inst_map["guitar"].get("seconds", 0.0)
    if "bass" in inst_map and inst_map["bass"].get("chartText"):
        parsed["bass"] = parse_f3_five_fret_chart(inst_map["bass"]["chartText"], "ExpertDoubleBass")
        parsed["bass"]["seconds"] = inst_map["bass"].get("seconds", 0.0)
    if "drums" in inst_map and inst_map["drums"].get("chartText"):
        parsed["drums"] = parse_f3_drums_chart(inst_map["drums"]["chartText"], "ExpertDrums")
        parsed["drums"]["seconds"] = inst_map["drums"].get("seconds", 0.0)
    return parsed
