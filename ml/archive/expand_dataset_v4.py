"""Strict Quality Gate & manifest_v4 builder incorporating downloaded multi-genre community packs (.sng)."""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
import re
import time
import unicodedata

import librosa
import numpy as np

from chart_builder import decode_audio_bytes_ffmpeg
from config import DATA_DIR, DRUM_CLASSES
from dataset_index import make_song_id, normalize_artist
from expand_dataset_v3 import _is_excluded_user_test_song, _song_dedup_key
from guitar_config import MANIFEST_V3_PATH
from guitar_midi_parser import parse_guitar_from_sng_bytes
from midi_parser import parse_drums_from_sng_bytes
from sng_format import read_sng
from train import DEFAULT_STATUS_PATH, write_status

PACKS_DIR = Path(r"E:\Canciones Guitar Hero\Packs Diversos Géneros")
MANIFEST_V4_PATH = DATA_DIR / "manifest_v4.json"
GATE_SR = 22050
GATE_HOP = 221  # ~100 fps


def _onset_sync_ratio(
    env: np.ndarray,
    event_times: list[float],
    fps: float = GATE_SR / GATE_HOP,
    tol_sec: float = 0.045,
) -> float:
    """Measure local peak onset alignment vs +370ms off-grid baseline to reject desynced charts."""
    if len(env) < 20 or len(event_times) < 20:
        return 0.0
    n_f = len(env)
    rad = max(1, int(round(tol_sec * fps)))
    times = np.asarray(event_times, dtype=np.float64)
    if len(times) > 160:
        # Uniform sample across song for fast check
        idx = np.linspace(0, len(times) - 1, 160, dtype=np.int32)
        times = times[idx]

    on_vals = []
    off_vals = []
    off_shift = int(round(0.37 * fps))
    for t in times:
        f = int(round(t * fps))
        if f < 0 or f >= n_f:
            continue
        lo, hi = max(0, f - rad), min(n_f, f + rad + 1)
        on_vals.append(float(np.max(env[lo:hi])))
        f2 = (f + off_shift) % n_f
        lo2, hi2 = max(0, f2 - rad), min(n_f, f2 + rad + 1)
        off_vals.append(float(np.max(env[lo2:hi2])))
    if not on_vals:
        return 0.0
    return float(np.mean(on_vals)) / max(1e-4, float(np.mean(off_vals)))


def _choose_audio_bytes_for_gate(sng: dict) -> tuple[dict | None, dict | None, dict | None]:
    """Return (drums_audio_file, guitar_audio_file, mix_or_fallback_file) from unpacked .sng."""
    by_low = {f["name"].lower(): f for f in sng.get("files", []) if re.search(r"\.(ogg|opus|mp3|wav)$", f["name"], re.I)}
    drums_f = next((v for k, v in by_low.items() if re.match(r"^drums(_1)?\.", k)), None)
    guitar_f = next((v for k, v in by_low.items() if re.match(r"^guitar\.", k)), None)
    song_f = next((v for k, v in by_low.items() if re.match(r"^song\.", k)), None)
    fallback_f = drums_f or guitar_f or song_f or (next(iter(by_low.values()), None))
    return drums_f, guitar_f, song_f or fallback_f


def evaluate_one_community_sng(sng_path: Path, seen_keys: set[str]) -> dict:
    """Inspect .sng package through Quality Gate without mutating shared structures."""
    pack_id = sng_path.parent.name
    try:
        raw = sng_path.read_bytes()
        sng = read_sng(raw)
    except Exception as exc:
        return {"status": "corrupt_sng", "error": str(exc), "pack": pack_id}

    meta_dict = {k.lower(): v for k, v in sng.get("meta", [])}
    artist = (meta_dict.get("artist") or "Unknown").strip()
    name = (meta_dict.get("name") or sng_path.stem).strip()
    if _is_excluded_user_test_song(artist, name, sng_path):
        return {"status": "excluded_user_test", "pack": pack_id}

    d_key = _song_dedup_key(artist, name)
    if d_key in seen_keys:
        return {"status": "duplicate_song", "pack": pack_id, "dedup_key": d_key}

    try:
        delay_sec = float(meta_dict.get("delay", 0.0) or 0.0) / 1000.0
    except ValueError:
        delay_sec = 0.0

    drums_f, guitar_f, mix_f = _choose_audio_bytes_for_gate(sng)
    if mix_f is None:
        return {"status": "no_audio", "pack": pack_id}

    try:
        parsed_g = parse_guitar_from_sng_bytes(sng, delay_sec=delay_sec)
    except Exception:
        parsed_g = {"events": [], "has_guitar_track": False, "duration_midi": 0.0}

    try:
        parsed_d = parse_drums_from_sng_bytes(sng, delay_sec=delay_sec)
    except Exception:
        parsed_d = {"events": [], "counts": {c: 0 for c in DRUM_CLASSES}, "has_drums_track": False, "duration_midi": 0.0}

    g_evs = parsed_g.get("events", [])
    d_evs = parsed_d.get("events", [])
    if len(g_evs) < 40 and len(d_evs) < 80:
        return {"status": "no_valid_tracks", "pack": pack_id}

    # Decode primary audio once for duration & onset-sync gate
    probe_file = mix_f
    try:
        st = decode_audio_bytes_ffmpeg(probe_file["data"], ext=Path(probe_file["name"]).suffix or ".ogg", target_sr=GATE_SR)
    except Exception:
        return {"status": "bad_audio", "pack": pack_id}

    dur = st.shape[1] / float(GATE_SR)
    if dur < 45.0 or dur > 600.0:
        return {"status": "bad_duration", "pack": pack_id}

    mono = st.mean(axis=0).astype(np.float32)
    env = librosa.onset.onset_strength(y=mono, sr=GATE_SR, hop_length=GATE_HOP).astype(np.float32)

    # Strict Guitar Gate
    valid_guitar = False
    g_reason = "no_track"
    if parsed_g.get("has_guitar_track") and len(g_evs) >= 40:
        nps = len(g_evs) / max(1.0, dur)
        if not (0.35 <= nps <= 9.5):
            g_reason = "bad_nps"
        else:
            g_env = env
            if guitar_f is not None and guitar_f is not probe_file:
                try:
                    gst = decode_audio_bytes_ffmpeg(guitar_f["data"], ext=Path(guitar_f["name"]).suffix or ".ogg", target_sr=GATE_SR)
                    g_env = librosa.onset.onset_strength(y=gst.mean(axis=0).astype(np.float32), sr=GATE_SR, hop_length=GATE_HOP).astype(np.float32)
                except Exception:
                    pass
            sync_g = _onset_sync_ratio(g_env, [e["t"] for e in g_evs])
            if sync_g >= 1.32:
                valid_guitar = True
                g_reason = "ok"
            else:
                g_reason = f"desync({sync_g:.2f})"

    # Strict Pro Drums 8-Class Gate
    valid_drums = False
    d_reason = "no_track"
    d_counts = parsed_d.get("counts", {c: 0 for c in DRUM_CLASSES})
    if parsed_d.get("has_drums_track") and len(d_evs) >= 80:
        total_d = len(d_evs)
        hps = total_d / max(1.0, dur)
        cymbals = d_counts.get("hihat", 0) + d_counts.get("ride", 0) + d_counts.get("crash", 0)
        toms = d_counts.get("tom1", 0) + d_counts.get("tom2", 0) + d_counts.get("floor_tom", 0)
        cym_ratio = cymbals / max(1, total_d)
        has_five = bool(parsed_d.get("has_five_lane"))
        has_markers = bool(parsed_d.get("has_tom_markers") or parsed_d.get("has_pro_markers") or (toms >= 5 and cym_ratio >= 0.15))

        if has_five:
            d_reason = "five_lane"
        elif d_counts.get("kick", 0) < 15 or d_counts.get("snare", 0) < 15:
            d_reason = "low_kick_snare"
        elif cym_ratio < 0.12:
            d_reason = "low_cymbals"
        elif not has_markers:
            d_reason = "no_pro_markers"
        elif not (0.5 <= hps <= 16.0):
            d_reason = "bad_hps"
        else:
            d_env = env
            if drums_f is not None and drums_f is not probe_file:
                try:
                    dst = decode_audio_bytes_ffmpeg(drums_f["data"], ext=Path(drums_f["name"]).suffix or ".ogg", target_sr=GATE_SR)
                    d_env = librosa.onset.onset_strength(y=dst.mean(axis=0).astype(np.float32), sr=GATE_SR, hop_length=GATE_HOP).astype(np.float32)
                except Exception:
                    pass
            sync_d = _onset_sync_ratio(d_env, [t for t, _ in d_evs])
            if sync_d >= 1.32:
                valid_drums = True
                d_reason = "ok"
            else:
                d_reason = f"desync({sync_d:.2f})"

    if not valid_guitar and not valid_drums:
        return {"status": "rejected_gate", "pack": pack_id, "g_reason": g_reason, "d_reason": d_reason}

    sid = make_song_id(f"comm_{pack_id}", sng_path.stem, sng_path)
    return {
        "status": "ok",
        "pack": pack_id,
        "dedup_key": d_key,
        "entry": {
            "id": sid,
            "pack": f"comm_{pack_id}",
            "genre_pack": pack_id,
            "folder": sng_path.stem,
            "song_dir": str(sng_path.parent),
            "sng_path": str(sng_path),
            "midi_path": str(sng_path),
            "chart_path": str(sng_path),
            "chart_format": "sng",
            "artist": artist,
            "name": name,
            "genre": meta_dict.get("genre", ""),
            "delay_sec": delay_sec,
            "pro_drums": valid_drums,
            "song_length_ms": round(dur * 1000.0, 1),
            "duration_midi": round(max(float(parsed_g.get("duration_midi", 0.0)), float(parsed_d.get("duration_midi", 0.0))), 3),
            "drum_stems": [str(sng_path)] if (valid_drums and drums_f is not None) else [],
            "accomp_stems": [],
            "full_mix_audio": str(sng_path),
            "has_multitrack_drums": bool(drums_f is not None),
            "has_multitrack_guitar": bool(guitar_f is not None),
            "num_events": len(d_evs) if valid_drums else 0,
            "counts": d_counts if valid_drums else {c: 0 for c in DRUM_CLASSES},
            "has_valid_drums": valid_drums,
            "drum_format": "community_pro" if valid_drums else None,
            "has_valid_guitar": valid_guitar,
            "has_guitar_stem": bool(valid_guitar and guitar_f is not None),
            "needs_demucs_guitar": bool(valid_guitar and guitar_f is None),
            "is_community": True,
        },
        "g_reason": g_reason,
        "d_reason": d_reason,
    }


def build_manifest_v4(
    base_manifest_path: Path = MANIFEST_V3_PATH,
    packs_dir: Path = PACKS_DIR,
    out_path: Path = MANIFEST_V4_PATH,
    workers: int = 4,
    seed: int = 42,
    status_file: Path = DEFAULT_STATUS_PATH,
) -> dict:
    base = json.loads(base_manifest_path.read_text(encoding="utf-8"))
    songs = [dict(s) for s in base["songs"]]
    seen_keys = {_song_dedup_key(s["artist"], s["name"]) for s in songs}
    seen_ids = {s["id"] for s in songs}
    artist_split_map: dict[str, str] = {}
    for s in songs:
        artist_split_map.setdefault(normalize_artist(s["artist"]), s["split"])

    sng_files = sorted(packs_dir.rglob("*.sng")) if packs_dir.is_dir() else []
    print(f"[Quality Gate] Scanning {len(sng_files)} community .sng files across {packs_dir}...", flush=True)

    gate_stats = collections.Counter()
    g_rejects = collections.Counter()
    d_rejects = collections.Counter()
    by_pack = collections.defaultdict(lambda: {"ok": 0, "guitar": 0, "pro_drums": 0, "rejected": 0})
    new_entries: list[dict] = []
    t0 = time.perf_counter()
    last_st = 0.0

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = {pool.submit(evaluate_one_community_sng, sp, seen_keys): sp for sp in sng_files}
        for idx, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            st_k = res["status"]
            gate_stats[st_k] += 1
            pack_id = res.get("pack", "unknown")
            if st_k == "ok":
                ent = res["entry"]
                dk = res["dedup_key"]
                if dk in seen_keys or ent["id"] in seen_ids:
                    gate_stats["duplicate_within_packs"] += 1
                else:
                    seen_keys.add(dk)
                    seen_ids.add(ent["id"])
                    new_entries.append(ent)
                    by_pack[pack_id]["ok"] += 1
                    if ent["has_valid_guitar"]:
                        by_pack[pack_id]["guitar"] += 1
                    if ent["has_valid_drums"]:
                        by_pack[pack_id]["pro_drums"] += 1
            else:
                if st_k == "rejected_gate":
                    by_pack[pack_id]["rejected"] += 1
                    if res.get("g_reason"):
                        g_rejects[res["g_reason"]] += 1
                    if res.get("d_reason"):
                        d_rejects[res["d_reason"]] += 1

            now = time.perf_counter()
            if now - last_st >= 2.0 or idx == len(sng_files):
                last_st = now
                pct = 100.0 * idx / max(1, len(sng_files))
                write_status(status_file, {
                    "mode": "quality_gate",
                    "run_name": "quality_gate_v4",
                    "device": "CPU (Audio-Chart Gate)",
                    "phase": "quality_gate",
                    "phase_badge": f"Quality Gate ({idx}/{len(sng_files)})",
                    "overall_pct": pct,
                    "overall_label": f"Verificando calidad y sincronía audio↔chart ({idx}/{len(sng_files)})",
                    "phase_pct": pct,
                    "phase_label": f"Aprobadas={len(new_entries)} (Gtr+ProDrums) | Rechazadas={gate_stats['rejected_gate']}",
                    "elapsed_sec": now - t0,
                    "history": [],
                })

    # Leak-free artist-grouped split: test stays strictly frozen on original 76 RB songs!
    rng = random.Random(seed)
    unmapped = sorted({normalize_artist(e["artist"]) for e in new_entries if normalize_artist(e["artist"]) not in artist_split_map})
    rng.shuffle(unmapped)
    val_n = max(1, int(round(0.12 * len(unmapped)))) if unmapped else 0
    val_artists = set(unmapped[:val_n])

    for e in new_entries:
        an = normalize_artist(e["artist"])
        if an in artist_split_map:
            sp = artist_split_map[an]
            e["split"] = "val" if sp == "test" else sp
        else:
            e["split"] = "val" if an in val_artists else "train"

    songs.extend(new_entries)
    split_counts = collections.Counter(s["split"] for s in songs)
    summary = {
        "total_valid": len(songs),
        "base_v3": len(base["songs"]),
        "new_community_passed": len(new_entries),
        "new_community_guitar": sum(1 for e in new_entries if e["has_valid_guitar"]),
        "new_community_pro_drums": sum(1 for e in new_entries if e["has_valid_drums"]),
        "gate_stats": dict(gate_stats),
        "guitar_rejects": dict(g_rejects),
        "drums_rejects": dict(d_rejects),
        "by_pack": dict(by_pack),
        "splits": dict(split_counts),
    }
    manifest_v4 = {"summary": summary, "songs": songs}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest_v4, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest_v4


def main() -> None:
    parser = argparse.ArgumentParser(description="Build strict quality-gated manifest_v4.json")
    parser.add_argument("--base", type=Path, default=MANIFEST_V3_PATH)
    parser.add_argument("--packs-dir", type=Path, default=PACKS_DIR)
    parser.add_argument("--out", type=Path, default=MANIFEST_V4_PATH)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--status-file", type=Path, default=DEFAULT_STATUS_PATH)
    args = parser.parse_args()

    m4 = build_manifest_v4(args.base, args.packs_dir, args.out, workers=args.workers, status_file=args.status_file)
    s = m4["summary"]
    print(f"\nSaved {args.out}")
    print(f"Total songs: {s['total_valid']} (base_v3={s['base_v3']}, community_passed={s['new_community_passed']})")
    print(f"Community Guitar={s['new_community_guitar']} | Community Pro Drums={s['new_community_pro_drums']}")
    print(f"Gate stats: {s['gate_stats']}")
    print(f"Drums gate details: {s['drums_rejects']}")
    print(f"Guitar gate details: {s['guitar_rejects']}")
    print(f"Splits (76 RB test frozen): {s['splits']}")


if __name__ == "__main__":
    main()
