"""Download brand-new multi-genre community packs from packs.js (Chorus Encore CDN) into E:\\Canciones Guitar Hero\\Packs Diversos Géneros."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import time
import unicodedata
import urllib.error
import urllib.request

from config import DATA_DIR
from guitar_config import MANIFEST_V3_PATH
from train import DEFAULT_STATUS_PATH, write_status

REPO_ROOT = Path(__file__).resolve().parent.parent
PACKS_JS_PATH = REPO_ROOT / "packs.js"
DEFAULT_OUT_ROOT = Path(r"E:\Canciones Guitar Hero\Packs Diversos Géneros")
DEFAULT_SUMMARY_PATH = DATA_DIR / "community_packs_download.json"
ENCORE_FILES_URL = "https://files.enchor.us/"


def _norm_key(artist: str, name: str) -> str:
    def _clean(val: str) -> str:
        s = unicodedata.normalize("NFD", val or "")
        s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn").lower()
        s = re.sub(r"\(.*?\)|\[.*?\]", "", s)
        return re.sub(r"[^a-z0-9]", "", s)

    return f"{_clean(artist)}|{_clean(name)}"


def _safe_filename(artist: str, name: str, md5: str) -> str:
    raw = f"{artist} - {name}".strip()
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", raw)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()[:120] or md5[:8]
    return f"{cleaned} [{md5[:8]}].sng"


def load_pack_download_targets(
    manifest_path: Path = MANIFEST_V3_PATH,
    packs_js_path: Path = PACKS_JS_PATH,
) -> tuple[list[dict], dict]:
    """Return deduplicated list of brand-new community songs to download across packs."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    existing_keys = {_norm_key(s["artist"], s["name"]) for s in manifest["songs"]}

    txt = packs_js_path.read_text(encoding="utf-8")
    m = re.search(r"const\s+PACKS\s*=\s*(\[.*\]);?", txt, re.S)
    if not m:
        raise RuntimeError(f"Could not parse PACKS array in {packs_js_path}")
    packs = json.loads(m.group(1))

    seen_md5: set[str] = set()
    targets: list[dict] = []
    skipped_dup = 0
    skipped_test = 0
    for p in packs:
        pid = p["id"]
        for s in p["songs"]:
            md5 = s["m"].lower()
            if md5 in seen_md5:
                continue
            seen_md5.add(md5)
            artist, name = s["a"], s["n"]
            blob = f"{artist} {name}".lower()
            if "jaze" in blob or "consecuencias" in blob:
                skipped_test += 1
                continue
            if _norm_key(artist, name) in existing_keys:
                skipped_dup += 1
                continue
            targets.append({
                "pack_id": pid,
                "pack_title": p.get("title", pid),
                "md5": md5,
                "artist": artist,
                "name": name,
                "filename": _safe_filename(artist, name, md5),
            })

    stats = {
        "total_packs": len(packs),
        "unique_catalog_md5": len(seen_md5),
        "skipped_existing_v3": skipped_dup,
        "skipped_excluded_test": skipped_test,
        "targets": len(targets),
    }
    return targets, stats


def _is_valid_sng_file(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 128:
        return False
    try:
        with path.open("rb") as f:
            return f.read(6) == b"SNGPKG"
    except Exception:
        return False


def download_one_song(item: dict, out_root: Path, max_retries: int = 4) -> dict:
    pack_dir = out_root / item["pack_id"]
    pack_dir.mkdir(parents=True, exist_ok=True)
    out_path = pack_dir / item["filename"]
    if _is_valid_sng_file(out_path):
        return {"md5": item["md5"], "pack": item["pack_id"], "status": "cached", "bytes": out_path.stat().st_size, "path": str(out_path)}

    url = f"{ENCORE_FILES_URL}{item['md5']}.sng"
    part_path = out_path.with_suffix(".sng.part")
    last_err = ""
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "CH-Buscador-Trainer/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if len(data) < 128 or data[:6] != b"SNGPKG":
                raise ValueError(f"Invalid SNG header ({len(data)} bytes)")
            part_path.write_bytes(data)
            os.replace(part_path, out_path)
            return {"md5": item["md5"], "pack": item["pack_id"], "status": "downloaded", "bytes": len(data), "path": str(out_path)}
        except urllib.error.HTTPError as exc:
            last_err = f"HTTP {exc.code}"
            if exc.code == 404:
                break
            time.sleep(1.5 * (attempt + 1))
        except Exception as exc:
            last_err = str(exc)
            time.sleep(1.5 * (attempt + 1))
    part_path.unlink(missing_ok=True)
    return {"md5": item["md5"], "pack": item["pack_id"], "status": "failed", "error": last_err}


def main() -> None:
    parser = argparse.ArgumentParser(description="Download multi-genre community packs into Packs Diversos Géneros")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_V3_PATH)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--status-file", type=Path, default=DEFAULT_STATUS_PATH)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    targets, init_stats = load_pack_download_targets(manifest_path=args.manifest)
    print(f"[Packs] Targets={init_stats['targets']} brand-new songs | Skipped already in v3={init_stats['skipped_existing_v3']}", flush=True)

    counts = {"downloaded": 0, "cached": 0, "failed": 0}
    total_bytes = 0
    results = []
    t0 = time.perf_counter()
    last_st = 0.0

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {pool.submit(download_one_song, it, args.out_dir): it for it in targets}
        for idx, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            results.append(res)
            counts[res["status"]] = counts.get(res["status"], 0) + 1
            total_bytes += int(res.get("bytes", 0))
            now = time.perf_counter()
            if now - last_st >= 2.0 or idx == len(targets):
                last_st = now
                pct = 100.0 * idx / max(1, len(targets))
                rate = idx / max(0.5, now - t0)
                eta = (len(targets) - idx) / rate if rate > 0 else None
                write_status(args.status_file, {
                    "mode": "community_packs",
                    "run_name": "download_packs_v4",
                    "device": "Chorus Encore CDN",
                    "phase": "downloading_packs",
                    "phase_badge": f"Packs ({idx}/{len(targets)})",
                    "overall_pct": pct,
                    "overall_label": f"Descargando Packs Diversos Géneros ({idx}/{len(targets)} · {total_bytes / (1024**3):.2f} GB)",
                    "phase_pct": pct,
                    "phase_label": f"Nuevas={counts['downloaded']} | Ya en disco={counts['cached']} | Errores={counts['failed']}",
                    "elapsed_sec": now - t0,
                    "eta_sec": eta,
                    "steps_per_sec": rate,
                    "history": [],
                })
                if idx % 50 == 0 or idx == len(targets):
                    print(f"  [{idx}/{len(targets)}] dl={counts['downloaded']} cached={counts['cached']} fail={counts['failed']} ({total_bytes / (1024**3):.2f} GB)", flush=True)

    summary = {"init": init_stats, "counts": counts, "total_gb": round(total_bytes / (1024 ** 3), 3), "out_dir": str(args.out_dir)}
    DEFAULT_SUMMARY_PATH.write_text(json.dumps({"summary": summary, "results": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Packs] Done in {time.perf_counter() - t0:.1f}s -> {summary}", flush=True)


if __name__ == "__main__":
    main()
