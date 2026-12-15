"""Fase 0 (V11): Auditoría Cero-Fuga de todas las 3,532 canciones de 1TB 2 + selección de +350 canciones Pro Drums nuevas de élite."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import re
import time

import numpy as np

from config import CHECKPOINTS_DIR, ML_ROOT, resolve_manifest_path
from midi_parser import parse_chart_drums, parse_rock_band_drums, parse_song_ini
import v11_progress as vp

SONGS_ROOT = Path("/run/media/santi/1TB 2/Canciones Guitar Hero")
BENCH_INDEX = ML_ROOT / "data_v8_ext4" / "v8_bench_cache" / "index.json"
MANIFEST_V5 = ML_ROOT / "data" / "manifest_v5.json"
DRUMS_V9_DIR = ML_ROOT / "data" / "v9_real_cache" / "drums_v9"
DRUMS_V4_DIR = ML_ROOT / "data" / "drums_v4_cache"
OUT_INDEX = CHECKPOINTS_DIR / "v11_drums_index.json"

AUDIO_RE = re.compile(r"\.(ogg|opus|mp3|wav|flac)$", re.IGNORECASE)
IGN_AUDIO_RE = re.compile(r"^(preview|crowd)\.", re.IGNORECASE)


def _norm_key(artist: str, name: str) -> str:
    s = f"{artist}::{name}".lower()
    s = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def _make_song_id(pack: str, folder: str) -> str:
    h = hashlib.sha1(f"{pack}/{folder}".encode("utf-8", errors="ignore")).hexdigest()[:10]
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", folder).strip("_")[:36]
    return f"v11_{slug}_{h}"


def main() -> None:
    t0 = time.perf_counter()
    vp.init_v11()
    vp.update_phase(0, status="running", pct=15.0, detail="Cargando lista cero-fuga del benchmark congelado...", substep="Verificando 28 canciones congeladas + test split")

    bench_idx = json.loads(BENCH_INDEX.read_text(encoding="utf-8"))
    bench_ids: set[str] = {s for v in bench_idx.values() if isinstance(v, list) for s in v}

    manifest = json.loads(MANIFEST_V5.read_text(encoding="utf-8"))
    m_songs = manifest["songs"] if isinstance(manifest, dict) and "songs" in manifest else manifest
    m_by_id = {s["id"]: s for s in m_songs}

    # Build strict blocked artist::title keys from ALL bench songs + ALL manifest test songs + Pleymo
    blocked_ids: set[str] = set(bench_ids)
    blocked_keys: set[str] = set()
    blocked_dirs: set[str] = set()

    for s in m_songs:
        sid = s["id"]
        if sid in bench_ids or s.get("split") == "test" or "pleymo" in (s.get("artist", "") + s.get("name", "") + sid).lower():
            blocked_ids.add(sid)
            blocked_keys.add(_norm_key(s.get("artist", ""), s.get("name", "")))
            if s.get("song_dir"):
                try:
                    blocked_dirs.add(str(resolve_manifest_path(s["song_dir"]).resolve()))
                except Exception:
                    pass

    # Also read meta from bench cache npz directly to guarantee no artist/title slips through
    for sid in bench_ids:
        mp = BENCH_INDEX.parent / f"{sid}_meta.json"
        if mp.is_file():
            try:
                mt = json.loads(mp.read_text(encoding="utf-8"))
                blocked_keys.add(_norm_key(mt.get("artist", ""), mt.get("name", "")))
            except Exception:
                pass

    # Record existing 450 real drums_v9 songs (so we never duplicate them)
    existing_v9_ids = {p.stem for p in DRUMS_V9_DIR.glob("*.npz")} if DRUMS_V9_DIR.is_dir() else set()
    existing_v9_keys: set[str] = set()
    existing_v9_dirs: set[str] = set()
    for sid in existing_v9_ids:
        s = m_by_id.get(sid)
        if s:
            existing_v9_keys.add(_norm_key(s.get("artist", ""), s.get("name", "")))
            if s.get("song_dir"):
                try:
                    existing_v9_dirs.add(str(resolve_manifest_path(s["song_dir"]).resolve()))
                except Exception:
                    pass

    print(f"[Audit] Blocked IDs={len(blocked_ids)}, Blocked (artist,title)={len(blocked_keys)}, Existing drums_v9={len(existing_v9_ids)}", flush=True)
    vp.update_phase(0, pct=35.0, detail="Escaneando las 3,532 carpetas de 1TB 2 en busca de Pro Drums reales...", substep="Parseando notes.mid / notes.chart")

    # Walk ALL folders in 1TB 2 (strictly read-only!)
    candidates: list[dict] = []
    skipped_reasons = Counter()
    seen_new_keys: set[str] = set()
    pack_counts = Counter()

    for dirpath, _, filenames in os.walk(SONGS_ROOT):
        fmap = {f.lower(): f for f in filenames}
        if "notes.mid" not in fmap and "notes.chart" not in fmap:
            continue
        sdir = Path(dirpath)
        # Skip our own AI output directory inside custom/
        if "canciones creadas con ia" in str(sdir).lower():
            continue

        rel = sdir.relative_to(SONGS_ROOT)
        pack = rel.parts[0] if rel.parts else "root"
        # Check audio files present
        audio_files = [
            fmap[fl] for fl in fmap if AUDIO_RE.search(fl) and not IGN_AUDIO_RE.match(fl)
        ]
        if not audio_files:
            skipped_reasons["no_audio"] += 1
            continue

        resolved_dir = str(sdir.resolve())
        if resolved_dir in blocked_dirs:
            skipped_reasons["blocked_dir"] += 1
            continue
        if resolved_dir in existing_v9_dirs:
            skipped_reasons["already_in_v9"] += 1
            continue

        ini = parse_song_ini(sdir)
        artist = (ini.get("artist") or "Unknown").strip()
        name = (ini.get("name") or sdir.name).strip()
        nk = _norm_key(artist, name)
        if not nk or nk in blocked_keys or "pleymo" in nk:
            skipped_reasons["blocked_key"] += 1
            continue
        if nk in existing_v9_keys:
            skipped_reasons["already_in_v9_key"] += 1
            continue
        if nk in seen_new_keys:
            skipped_reasons["dup_new_key"] += 1
            continue

        # Parse Pro Drums events strictly (must have genuine cymbal/tom markers!)
        parsed = None
        chart_fmt = None
        chart_file = None
        delay_sec = float(ini.get("delay_sec", 0.0))

        if "notes.mid" in fmap:
            mp = sdir / fmap["notes.mid"]
            try:
                pd = parse_rock_band_drums(mp, delay_sec=delay_sec)
                if pd.get("has_drums_track") and not pd.get("has_five_lane") and pd.get("has_tom_markers"):
                    parsed = pd
                    chart_fmt = "mid"
                    chart_file = str(mp)
            except Exception:
                parsed = None
        if parsed is None and "notes.chart" in fmap:
            cp = sdir / fmap["notes.chart"]
            try:
                pd = parse_chart_drums(cp, delay_sec=delay_sec)
                if pd.get("has_drums_track") and pd.get("has_cymbal_markers"):
                    parsed = pd
                    chart_fmt = "chart"
                    chart_file = str(cp)
            except Exception:
                parsed = None

        if parsed is None:
            skipped_reasons["not_pro_drums"] += 1
            continue

        dur = float(parsed.get("duration_midi", 0.0))
        cnt = parsed["counts"]
        tot_hits = int(sum(cnt.values()))
        # Quality filter: genuine full song (60s..480s), >= 180 drum hits, both kick+snare+cymbals present
        if dur < 60.0 or dur > 480.0 or tot_hits < 180:
            skipped_reasons["bad_dur_or_sparse"] += 1
            continue
        if cnt["kick"] < 15 or cnt["snare"] < 15 or (cnt["hihat"] + cnt["ride"] + cnt["crash"]) < 20:
            skipped_reasons["incomplete_kit"] += 1
            continue

        is_comm = bool(
            "csc" in pack.lower()
            or "packs diversos" in pack.lower()
            or "canciones sueltas" in pack.lower()
            or "charts 2" in pack.lower()
            or "redond" in pack.lower()
            or "custom" in pack.lower()
        )
        seen_new_keys.add(nk)
        pack_counts[pack] += 1
        candidates.append({
            "id": _make_song_id(pack, sdir.name),
            "pack": pack,
            "song_dir": str(sdir),
            "chart_format": chart_fmt,
            "chart_path": chart_file,
            "artist": artist,
            "name": name,
            "norm_key": nk,
            "delay_sec": delay_sec,
            "duration_sec": round(dur, 2),
            "is_community": is_comm,
            "counts": {k: int(v) for k, v in cnt.items()},
            "total_hits": tot_hits,
            "has_drums_stem": any(f.lower().startswith("drums") for f in audio_files),
        })

    print(f"[Audit] Found {len(candidates)} NEW zero-leakage Pro Drums songs in {time.perf_counter()-t0:.1f}s!", flush=True)
    print(f"[Audit] Skipped: {dict(skipped_reasons)}", flush=True)
    print(f"[Audit] New Pro Drums by pack: {pack_counts.most_common(20)}", flush=True)

    # Select top 350 diverse high-value NEW songs for real BS-Roformer-SW + MDX23C-DrumSep caching:
    # Prioritize: ALL community/CSC Pro Drums + high Floor-Tom/Tom1/Tom2/Ride songs + diverse kits (max 3/artist)
    rng = random.Random(1111)
    scored = []
    for c in candidates:
        cnt = c["counts"]
        t1, t2, ft, rd = cnt["tom1"], cnt["tom2"], cnt["floor_tom"], cnt["ride"]
        is_rb4 = "rock band 4" in c["pack"].lower()
        is_csc = "csc" in c["pack"].lower()
        score = (
            (6.0 if is_csc else (4.5 if c["is_community"] else 0.0))
            + (2.5 if is_rb4 else 0.0)
            + (4.0 if ft >= 25 else (2.8 if ft >= 8 else (1.2 if ft >= 2 else 0.0)))
            + min(2.5, (t1 + t2) / 35.0)
            + min(2.0, rd / 120.0)
        )
        scored.append((score, rng.random(), c))
    scored.sort(key=lambda x: (-x[0], x[1]))

    selected_350: list[dict] = []
    artist_cnt: dict[str, int] = defaultdict(int)
    for _, _, c in scored:
        a = c["artist"].lower()
        cap = 5 if c["is_community"] else 3
        if artist_cnt[a] >= cap:
            continue
        artist_cnt[a] += 1
        selected_350.append(c)
        if len(selected_350) >= 350:
            break
    if len(selected_350) < 350:
        picked = {x["id"] for x in selected_350}
        for _, _, c in scored:
            if c["id"] not in picked:
                selected_350.append(c)
                picked.add(c["id"])
                if len(selected_350) >= 350:
                    break

    # Assign train/val split (315 train, 35 val, stratified by artist — no artist in both!)
    by_artist = defaultdict(list)
    for c in selected_350:
        by_artist[c["artist"].lower()].append(c)
    artists = list(by_artist.keys())
    rng.shuffle(artists)
    val_cnt = 0
    for a in artists:
        sp = "val" if val_cnt < 35 else "train"
        for c in by_artist[a]:
            c["split"] = sp
            if sp == "val":
                val_cnt += 1

    sel_cls = Counter()
    for c in selected_350:
        for k, v in c["counts"].items():
            sel_cls[k] += v

    out_payload = {
        "created_at": time.time(),
        "blocked_ids_count": len(blocked_ids),
        "blocked_keys_count": len(blocked_keys),
        "existing_v9_count": len(existing_v9_ids),
        "total_new_pro_drums_found": len(candidates),
        "selected_new_count": len(selected_350),
        "selected_new_community": sum(1 for c in selected_350 if c["is_community"]),
        "selected_new_ft_songs": sum(1 for c in selected_350 if c["counts"]["floor_tom"] >= 5),
        "selected_new_hits": dict(sel_cls),
        "selected_new_packs": dict(Counter(c["pack"] for c in selected_350).most_common(25)),
        "selected_songs": selected_350,
    }
    OUT_INDEX.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== V11 SELECTED +350 NEW REAL SONGS ===", flush=True)
    print(f"  Total selected: {len(selected_350)} (train={sum(1 for c in selected_350 if c['split']=='train')}, val={sum(1 for c in selected_350 if c['split']=='val')})", flush=True)
    print(f"  Community/CSC: {out_payload['selected_new_community']} | FloorTom>=5 songs: {out_payload['selected_new_ft_songs']}", flush=True)
    print(f"  New hits: {dict(sel_cls)}", flush=True)
    print(f"  Packs: {out_payload['selected_new_packs']}", flush=True)

    vp.update_phase(
        0,
        status="done",
        pct=100.0,
        detail=f"Listo · {len(candidates)} Pro Drums nuevos hallados (0 fuga) · +350 seleccionados ({out_payload['selected_new_community']} comm, {out_payload['selected_new_ft_songs']} con FloorTom)",
        substep="Fase 0 completada -> arrancando Fase 1 (Cache 800 canciones 100% reales)",
        log_msg=f"Fase 0 OK: {len(candidates)} Pro Drums nuevos sin fuga; seleccionados +350 ({out_payload['selected_new_community']} comm/CSC, {out_payload['selected_new_ft_songs']} con Floor Tom) -> total 800 full songs reales!",
    )


if __name__ == "__main__":
    main()

