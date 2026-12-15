#!/usr/bin/env bash
set -euo pipefail

cd /home/santi/proyectos/song-finder-clone-hero

export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export MALLOC_ARENA_MAX=2
export PYTORCH_ALLOC_CONF=garbage_collection_threshold:0.65,max_split_size_mb:128
export HSA_OVERRIDE_GFX_VERSION=10.3.0
export PYTHONPATH=ml

PY="ml/.venv_rocm/bin/python"

run_capped() {
  local tmo="$1"
  shift
  # --foreground + < /dev/null prevents SIGTTIN/SIGTTOU (do_signal_stop) from ffmpeg/tqdm on PTY!
  systemd-run --user --scope --quiet \
    -p MemoryMax=9500M \
    -p MemorySwapMax=1G \
    -- timeout --foreground --signal=TERM --kill-after=30 "$tmo" nice -n 15 ionice -c 3 "$PY" "$@" < /dev/null
}

# Clean any orphaned temp files from earlier interruptions
rm -f ml/data/v9_real_cache/*/*.tmp.npz ml/data_v8_ext4/_tmp_v9_wave/*.wav 2>/dev/null || true

# Phase 1: Run 4 songs per fresh OS process so Linux reclaims 100% RAM & VRAM every ~10-12 min
while [ ! -f "ml/data/v9_real_cache/bass_v9_norm_stats.npz" ]; do
  echo "[run_v9_safe] Starting fresh cgroup-capped 4-song wave..."
  run_capped 1800 ml/prepare_v9_real_cache.py --n-train 380 --n-val 70 --wave-size 4 --max-waves 1 --max-duration-sec 390 || echo "[run_v9_safe] Wave interrupted/timed out, retrying cleanly..."
  rm -f ml/data_v8_ext4/_tmp_v9_wave/*.wav 2>/dev/null || true
  sleep 3
done

# Phase 2a: TomCQTNetV9
if [ ! -f "ml/checkpoints/tom_cqt_v9.onnx" ]; then
  echo "[run_v9_safe] Running Phase 2a: TomCQTNetV9..."
  run_capped 7200 ml/train_tom_cqt_v9.py
fi

# Phase 2b: Drums V9 (Mixed Real + Studio)
if [ ! -f "ml/checkpoints/drums_pro_v9.onnx" ]; then
  echo "[run_v9_safe] Running Phase 2b: Drums V9..."
  run_capped 21600 ml/train_drums_v9.py
fi

# Phase 3: Guitar V9 (Mixed TRUE Mel-Band Real + Studio)
if [ ! -f "ml/checkpoints/guitar_v9.onnx" ]; then
  echo "[run_v9_safe] Running Phase 3: Guitar V9..."
  run_capped 28800 ml/train_guitar_v9.py
fi

# Phase 4: Neural Bass v1
if [ ! -f "ml/checkpoints/bass_v1.onnx" ]; then
  echo "[run_v9_safe] Running Phase 4: Bass v1..."
  run_capped 14400 ml/train_bass_v1.py
fi

# Phase 5a: Dev calibration + Frozen 4-slice Blind verification
echo "[run_v9_safe] Running Phase 5a: Dev calibration + Frozen 4-slice Blind eval..."
run_capped 7200 ml/eval_v9_tune_and_blind.py

echo "[run_v9_safe] ALL V9 PHASES 1-5a COMPLETED SUCCESSFULLY!"
