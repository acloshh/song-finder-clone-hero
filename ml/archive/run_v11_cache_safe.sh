#!/usr/bin/env bash
set -euo pipefail
cd /home/santi/proyectos/song-finder-clone-hero

TARGET_TOTAL="${1:-350}"
WAVE_SIZE="${2:-20}"
OUT_DIR="/run/media/santi/1TB 1/ch_v11_drums_cache"
mkdir -p "$OUT_DIR"

echo "[V11 Safe Wave Runner] Target=${TARGET_TOTAL} new real songs, wave=${WAVE_SIZE}, out=${OUT_DIR}"
for wave in $(seq 1 30); do
  DONE_CNT=$(find "$OUT_DIR" -maxdepth 1 -name '*.npz' ! -name '*.tmp.npz' 2>/dev/null | wc -l)
  echo "=== Wave ${wave} | done=${DONE_CNT}/${TARGET_TOTAL} ==="
  if [ "$DONE_CNT" -ge "$TARGET_TOTAL" ]; then
    echo "[V11 Safe Wave Runner] Target reached!"
    break
  fi
  HSA_OVERRIDE_GFX_VERSION=10.3.0 OMP_NUM_THREADS=4 MALLOC_ARENA_MAX=2 \
    systemd-run --user --scope --quiet -p MemoryMax=9500M -p MemorySwapMax=1G -- \
    timeout --foreground 3600 \
    ml/.venv_rocm/bin/python -u ml/prepare_v11_drums_cache.py \
      --out-dir "$OUT_DIR" \
      --max-new "$WAVE_SIZE" \
      --limit-total "$TARGET_TOTAL" < /dev/null
  # Stop if no more pending songs
  PENDING=$(ml/.venv_rocm/bin/python -c "
import json
from pathlib import Path
idx = json.loads(Path('ml/checkpoints/v11_drums_index.json').read_text())['selected_songs'][:${TARGET_TOTAL}]
od = Path('${OUT_DIR}')
done = {p.stem for p in od.glob('*.npz') if not p.name.endswith('.tmp.npz')}
fp = od / '_failed.json'
fail = set(json.loads(fp.read_text()).keys()) if fp.is_file() else set()
print(sum(1 for s in idx if s['id'] not in done and s['id'] not in fail))
")
  echo "=== Wave ${wave} finished | remaining pending=${PENDING} ==="
  if [ "$PENDING" -eq 0 ]; then
    break
  fi
  sleep 2
done
echo "[V11 Safe Wave Runner] ALL WAVES COMPLETE!"
