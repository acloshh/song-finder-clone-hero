#!/usr/bin/env bash
set -euo pipefail

cd /home/santi/proyectos/song-finder-clone-hero
PY="ml/.venv_rocm/bin/python"
BATCH_SIZE="${1:-15}"

export HSA_OVERRIDE_GFX_VERSION=10.3.0
export OMP_NUM_THREADS=4
export MALLOC_ARENA_MAX=2

round=1
while true; do
  pending=$($PY -c '
import mido
from pathlib import Path
root = Path("/run/media/santi/1TB 2/Canciones Guitar Hero/Guitar Hero III - Legends of Rock")
ready = [p.parent for p in sorted(root.rglob("song.ini")) if (p.parent/"drums.ogg").is_file() and (p.parent/"drums.ogg").stat().st_size > 50000 and (p.parent/"notes.mid").is_file()]
done = 0
for d in ready:
    try:
        mid = mido.MidiFile(str(d/"notes.mid"))
        if any(t.name.strip().upper() == "PART DRUMS" for t in mid.tracks):
            done += 1
    except Exception:
        pass
print(len(ready) - done)
')
  if [ "$pending" -le 0 ]; then
    echo "[GH3 PRO DRUMS RUNNER] ALL READY SONGS INJECTED!"
    break
  fi
  echo "=== [GH3 PRO DRUMS RUNNER] Round $round | Pending=$pending | Batch=$BATCH_SIZE ==="
  systemd-run --user --scope --quiet -p MemoryMax=9500M -p MemorySwapMax=1G -- \
    timeout --foreground 2400 \
    "$PY" ml/inject_gh3_pro_drums.py --max-songs "$BATCH_SIZE" < /dev/null
  round=$((round + 1))
  sleep 2
done
