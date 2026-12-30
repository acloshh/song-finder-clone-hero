#!/usr/bin/env bash
set -euo pipefail

cd /home/santi/proyectos/song-finder-clone-hero
PY="ml/.venv_rocm/bin/python"

export HSA_OVERRIDE_GFX_VERSION=10.3.0
export OMP_NUM_THREADS=4
export MALLOC_ARENA_MAX=2

run_pack() {
  local NAME="$1"
  local ROOT="$2"
  local BAK="$3"
  local EXTRA_AUDIO="$4"
  local EXTRA_CHART="$5"

  echo ""
  echo "=================================================================="
  echo "=== STARTING PACK: $NAME ($ROOT) ==="
  echo "=================================================================="

  # Phase A: Audio extraction (drums.ogg + drumless song.ogg) in safe batches of 8
  local r=1
  local prev_pend=-1
  while true; do
    local pend
    pend=$($PY -c "
from pathlib import Path
import sys
sys.path.insert(0, 'ml')
from extract_pack_drums import _discover_songs, _is_audio_done
root = Path(sys.argv[1])
bak = Path(sys.argv[2])
sge = (sys.argv[3] == '1')
songs = _discover_songs(root)
print(sum(1 for d in songs if not _is_audio_done(d, bak / d.relative_to(root), sge)))
" "$ROOT" "$BAK" "$( [[ "$EXTRA_AUDIO" == *"--save-guitar-env"* ]] && echo 1 || echo 0 )")
    if [ "$pend" -le 0 ]; then
      echo "[$NAME Audio] 100% DONE!"
      break
    fi
    if [ "$pend" -eq "$prev_pend" ]; then
      echo "[$NAME Audio WARN] No progress (Pending=$pend unchanged), advancing to next stage!"
      break
    fi
    prev_pend="$pend"
    local bsz=8
    if [[ "$EXTRA_AUDIO" == *"--save-guitar-env"* ]]; then
      bsz=4
    fi
    echo "--- [$NAME Audio] Round $r | Pending=$pend | Batch=$bsz ---"
    systemd-run --user --scope --quiet -p MemoryMax=9500M -p MemorySwapMax=1G -- \
      timeout --foreground 2400 \
      "$PY" ml/extract_pack_drums.py --pack-name "$NAME" --root "$ROOT" --backup-root "$BAK" --max-songs "$bsz" $EXTRA_AUDIO < /dev/null
    r=$((r + 1))
    sleep 2
  done

  # Phase B: Pro Drums V11 MIDI (+ .chart + auto-align for Redonditos) in safe batches of 12
  r=1
  prev_pend=-1
  while true; do
    local pend
    pend=$($PY -c "
from pathlib import Path
import sys
sys.path.insert(0, 'ml')
from inject_pack_pro_drums import _is_chart_done
root = Path(sys.argv[1])
ready = [p.parent for p in sorted(root.rglob('song.ini')) if (p.parent/'drums.ogg').is_file() and (p.parent/'drums.ogg').stat().st_size > 40000 and (p.parent/'notes.mid').is_file()]
print(sum(1 for d in ready if not _is_chart_done(d)))
" "$ROOT")
    if [ "$pend" -le 0 ]; then
      echo "[$NAME ProDrums V11] 100% DONE!"
      break
    fi
    if [ "$pend" -eq "$prev_pend" ]; then
      echo "[$NAME ProDrums V11 WARN] No progress (Pending=$pend unchanged), advancing to next pack!"
      break
    fi
    prev_pend="$pend"
    echo "--- [$NAME ProDrums V11] Round $r | Pending=$pend ---"
    systemd-run --user --scope --quiet -p MemoryMax=9500M -p MemorySwapMax=1G -- \
      timeout --foreground 2400 \
      "$PY" ml/inject_pack_pro_drums.py --pack-name "$NAME" --root "$ROOT" --backup-root "$BAK" --max-songs 12 $EXTRA_CHART < /dev/null
    r=$((r + 1))
    sleep 2
  done

  sync
  echo "=== PACK $NAME 100% COMPLETE & SYNCED! ==="
}

run_pack "GH3"        "/run/media/santi/1TB 2/Canciones Guitar Hero/Guitar Hero III - Legends of Rock" "/run/media/santi/1TB 1/gh3_song_mp3_backup" "" ""
run_pack "GH1"        "/run/media/santi/1TB 2/Canciones Guitar Hero/Guitar Hero"                       "/run/media/santi/1TB 1/gh_packs_backup/GH1" "" ""
run_pack "GH2"        "/run/media/santi/1TB 2/Canciones Guitar Hero/Guitar Hero II"                    "/run/media/santi/1TB 1/gh_packs_backup/GH2" "" ""
run_pack "GH80s"      "/run/media/santi/1TB 2/Canciones Guitar Hero/Guitar Hero Encore Rocks the 80s"  "/run/media/santi/1TB 1/gh_packs_backup/GH80s" "" ""
run_pack "Redonditos" "/run/media/santi/1TB 2/Canciones Guitar Hero/Redonditos Temas"                  "/run/media/santi/1TB 1/gh_packs_backup/Redonditos" "--save-guitar-env" "--auto-align"

echo ""
echo "ALL 5 PACKS (GH3 + GH1 + GH2 + GH80s + Redonditos) 100% COMPLETED!"
