#!/usr/bin/env bash
set -euo pipefail

cd /home/santi/proyectos/song-finder-clone-hero
PY="ml/.venv_rocm/bin/python"
BATCH_SIZE="${1:-10}"

export HSA_OVERRIDE_GFX_VERSION=10.3.0
export OMP_NUM_THREADS=4
export MALLOC_ARENA_MAX=2

round=1
while true; do
  pending=$($PY -c '
from pathlib import Path
root = Path("/run/media/santi/1TB 2/Canciones Guitar Hero/Guitar Hero III - Legends of Rock")
songs = sorted(p.parent for p in root.rglob("song.ini"))
done = sum(1 for d in songs if (d/"drums.ogg").is_file() and (d/"drums.ogg").stat().st_size > 50000 and (d/"song.ogg").is_file() and (d/"song.ogg").stat().st_size > 50000 and not (d/"song.mp3").exists())
print(len(songs) - done)
')
  if [ "$pending" -le 0 ]; then
    echo "[GH3 SAFE RUNNER] ALL 75 SONGS COMPLETED!"
    break
  fi
  echo "=== [GH3 SAFE RUNNER] Round $round | Pending=$pending | Batch=$BATCH_SIZE ==="
  systemd-run --user --scope --quiet -p MemoryMax=9500M -p MemorySwapMax=1G -- \
    timeout --foreground 2400 \
    "$PY" ml/extract_gh3_drums.py --max-songs "$BATCH_SIZE" < /dev/null
  round=$((round + 1))
  sleep 2
done
