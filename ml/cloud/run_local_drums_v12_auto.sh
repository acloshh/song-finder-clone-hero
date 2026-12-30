#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# CH AI Studio V12 — Autonomous Local Pro Drums V12 Pipeline (RX 6600 8 GB ROCm)
#   Cost: 0 Colab Compute Units ($0.00)
#   - Prevents system sleep via systemd-inhibit while running.
#   - Auto-resumes from existing 394 .npz cache + per-epoch checkpoints.
#   - Auto-uploads checkpoints to Hugging Face after EVERY stage (never loses work).
#   - Sanitizes & verifies ONNX parity, backs up V11, deploys V12 into ml/checkpoints/,
#     runs post-deploy verification, and restarts CH AI Studio GPU server on :8080!
# =============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

export HSA_OVERRIDE_GFX_VERSION="${HSA_OVERRIDE_GFX_VERSION:-10.3.0}"
export MIOPEN_FIND_MODE="${MIOPEN_FIND_MODE:-FAST}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

VENV_PY="${REPO_ROOT}/ml/.venv_rocm/bin/python"
SONGS_ROOT="/run/media/santi/1TB 2/Canciones Guitar Hero"
CACHE_DIR="/run/media/santi/1TB 1/v12_drums_cache"
WORK_DIR="/run/media/santi/1TB 1/v12_work/drums_v12_auto"
STAGE_OUT="/run/media/santi/1TB 1/v12_work/drums_v12_out"
RELEASE_DIR="/run/media/santi/1TB 1/v12_work/drums_v12_release"
export TMPDIR="/run/media/santi/1TB 1/v12_work/tmp"
CKPT_REPO="santiagod912/chb-v12-checkpoints"

CONFORMER_EPOCHS="${CHB_CONFORMER_EPOCHS:-16}"
REFINER_EPOCHS="${CHB_REFINER_EPOCHS:-10}"
REFINER_PRECISION="${CHB_REFINER_PRECISION:-fp32}"

mkdir -p "${CACHE_DIR}" "${WORK_DIR}" "${STAGE_OUT}" "${RELEASE_DIR}" "${TMPDIR}"
rm -rf "${TMPDIR}"/v12_sep_stage_* "${TMPDIR}"/v12_clean_stage_* 2>/dev/null || true

# If invoked without inhibitor wrapper, re-exec under systemd-inhibit so Ubuntu never suspends!
if [[ "${CHB_INHIBITED:-0}" != "1" ]] && command -v systemd-inhibit >/dev/null 2>&1; then
  export CHB_INHIBITED=1
  exec systemd-inhibit --what=sleep:idle --who="CH AI Studio V12" --why="Training Pro Drums V12 on RX 6600" bash "$0" "$@"
fi

ts() { date "+%Y-%m-%d %H:%M:%S"; }

upload_to_hf() {
  local stage_label="$1"
  shift
  "${VENV_PY}" - "${CKPT_REPO}" "${stage_label}" "$@" <<'PY' || echo "[WARN] HF upload failed for ${stage_label} (local files safe!)"
import sys
from pathlib import Path
from huggingface_hub import HfApi

repo = sys.argv[1]
label = sys.argv[2]
files = [Path(p) for p in sys.argv[3:] if Path(p).is_file()]
if not files:
    sys.exit(0)
api = HfApi()
api.create_repo(repo_id=repo, repo_type="dataset", private=True, exist_ok=True)
for fp in files:
    api.upload_file(
        path_or_fileobj=str(fp),
        path_in_repo=f"drums_v12/{fp.name}",
        repo_id=repo,
        repo_type="dataset",
        commit_message=f"Pro Drums V12 ({label}): {fp.name}",
    )
    print(f"[HF Backup OK] drums_v12/{fp.name} ({fp.stat().st_size/1e6:.2f} MB)", flush=True)
PY
}

echo "========================================================================"
echo "[$(ts)] CH AI Studio V12 — Autonomous Local Pro Drums V12 (RX 6600)"
echo "  Songs root:       ${SONGS_ROOT}"
echo "  Cache dir:        ${CACHE_DIR}"
echo "  Work dir:         ${WORK_DIR}"
echo "  Stage out dir:    ${STAGE_OUT}"
echo "  Conformer epochs: ${CONFORMER_EPOCHS} | Refiner epochs: ${REFINER_EPOCHS}"
echo "========================================================================"

# Stop local uvicorn server while training so RX 6600 has 100% of 8 GB VRAM free
pkill -f "uvicorn ml\.server:app" 2>/dev/null || true
sleep 2

# -----------------------------------------------------------------------------
# STEP 1: Build remaining Pro Drums V12 cache (--compressed-npz, auto-resumes!)
# -----------------------------------------------------------------------------
EXISTING_NPZ=$(ls "${CACHE_DIR}/drums"/*.npz 2>/dev/null | wc -l || echo 0)
if [[ "${EXISTING_NPZ}" -ge 3600 && "${CHB_FORCE_CACHE:-0}" != "1" ]]; then
  echo ""
  echo "[$(ts)] === STEP 1/5: Cache already complete (${EXISTING_NPZ} .npz files) — skipping straight to training! ==="
else
  echo ""
  echo "[$(ts)] === STEP 1/5: Pro Drums V12 Cache (auto-resume from ${EXISTING_NPZ} existing .npz) ==="
  "${VENV_PY}" -u ml/cloud/cloud_prepare_cache.py \
    --mode drums \
    --songs-root "${SONGS_ROOT}" \
    --cache-dir "${CACHE_DIR}" \
    --catalog ml/data/v12/v12_catalog.json \
    --splits ml/data/v12/v12_splits.json \
    --sep-count 700 \
    --overlap 2 \
    --mini-batch 16 \
    --sep-batch-size 1 \
    --compressed-npz \
    --cpu-workers 4
  echo "[$(ts)] Cache complete! Count: $(ls "${CACHE_DIR}/drums"/*.npz 2>/dev/null | wc -l) .npz files"
fi

# -----------------------------------------------------------------------------
# STEP 2: Stage 1 — DrumsConformerV11 (V12) training + immediate HF backup
# -----------------------------------------------------------------------------
CONFORMER_DONE=$("${VENV_PY}" - "${STAGE_OUT}/drums_conformer_v12_history.json" "${STAGE_OUT}/drums_conformer_v12_best.pt" "${CONFORMER_EPOCHS}" <<'PY'
import json, sys
from pathlib import Path
hist_p, best_p, target = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
if best_p.is_file() and hist_p.is_file():
    try:
        h = json.loads(hist_p.read_text(encoding="utf-8"))
        if isinstance(h, list) and len(h) >= target:
            print("1")
            sys.exit(0)
    except Exception:
        pass
print("0")
PY
)
if [[ "${CONFORMER_DONE}" == "1" && "${CHB_FORCE_CONFORMER:-0}" != "1" ]]; then
  echo ""
  echo "[$(ts)] === STEP 2/5: Stage 1 Conformer V12 already complete (${CONFORMER_EPOCHS} epochs) — skipping! ==="
else
  echo ""
  echo "[$(ts)] === STEP 2/5: Stage 1 Conformer V12 (${CONFORMER_EPOCHS} epochs, fp16, bs=4x4=16) ==="
  "${VENV_PY}" -u ml/cloud/train_drums_v12.py \
    --cache-dir "${CACHE_DIR}" \
    --catalog ml/data/v12/v12_catalog.json \
    --splits ml/data/v12/v12_splits.json \
    --out-dir "${STAGE_OUT}" \
    --work-dir "${WORK_DIR}" \
    --stages conformer \
    --conformer-epochs "${CONFORMER_EPOCHS}" \
    --batch-size 4 \
    --grad-accum 4 \
    --lr 4e-4 \
    --scheduler onecycle \
    --loss-mode asl+focal \
    --precision fp16 \
    --ema-decay 0.996 \
    --no-compile \
    --workers 2

  upload_to_hf "stage1_conformer" \
    "${STAGE_OUT}/drums_conformer_v12_best.pt" \
    "${STAGE_OUT}/drums_conformer_v12_history.json"
fi

# -----------------------------------------------------------------------------
# STEP 3: Stage 1.5 — Per-Class Temperature Calibration + immediate HF backup
# -----------------------------------------------------------------------------
if [[ -f "${STAGE_OUT}/drums_conformer_v12_calibration.json" && "${CHB_FORCE_CALIBRATE:-0}" != "1" ]]; then
  echo ""
  echo "[$(ts)] === STEP 3/5: Stage 1.5 Calibration already complete — skipping! ==="
else
  echo ""
  echo "[$(ts)] === STEP 3/5: Stage 1.5 Temperature Calibration ==="
  "${VENV_PY}" -u ml/cloud/train_drums_v12.py \
    --cache-dir "${CACHE_DIR}" \
    --catalog ml/data/v12/v12_catalog.json \
    --splits ml/data/v12/v12_splits.json \
    --out-dir "${STAGE_OUT}" \
    --work-dir "${WORK_DIR}" \
    --stages calibrate \
    --precision fp16 \
    --no-compile \
    --workers 4

  upload_to_hf "stage1.5_calibrated" \
    "${STAGE_OUT}/drums_conformer_v12_best.pt" \
    "${STAGE_OUT}/drums_conformer_v12_calibration.json"
fi

# -----------------------------------------------------------------------------
# STEP 4: Stage 2 — DrumOnsetRefinerV11 (vectorized, zero-fork, fp32 NaN-safe) + ONNX export
# -----------------------------------------------------------------------------
echo ""
echo "[$(ts)] === STEP 4/5: Stage 2 DrumOnsetRefinerV11 (${REFINER_EPOCHS} epochs, ${REFINER_PRECISION}, bs=256) ==="
"${VENV_PY}" -u ml/cloud/train_drums_v12.py \
  --cache-dir "${CACHE_DIR}" \
  --catalog ml/data/v12/v12_catalog.json \
  --splits ml/data/v12/v12_splits.json \
  --out-dir "${STAGE_OUT}" \
  --work-dir "${WORK_DIR}" \
  --stages refiner \
  --refiner-epochs "${REFINER_EPOCHS}" \
  --refiner-batch-size 256 \
  --refiner-lr 8e-4 \
  --scheduler onecycle \
  --loss-mode asl+focal \
  --precision "${REFINER_PRECISION}" \
  --ema-decay 0.996 \
  --no-compile \
  --workers 2

# -----------------------------------------------------------------------------
# STEP 5: Sanitize & Verify RX 6600 Release -> Upload HF -> Deploy -> Restart Server
# -----------------------------------------------------------------------------
echo ""
echo "[$(ts)] === STEP 5/5: Sanitize, Verify ONNX, Upload HF, Deploy to ml/checkpoints/ ==="
"${VENV_PY}" - "${STAGE_OUT}" "${RELEASE_DIR}" <<'PY'
import json, shutil, sys
from pathlib import Path
sys.path.insert(0, "ml")
sys.path.insert(0, "ml/cloud")
from export_for_rx6600 import export_clean_drums_conformer, export_clean_drum_refiner

stage_out = Path(sys.argv[1])
rel_dir = Path(sys.argv[2])
rel_dir.mkdir(parents=True, exist_ok=True)

conf_info = export_clean_drums_conformer(
    stage_out / "drums_conformer_v12_best.pt",
    rel_dir / "drums_conformer_v12_best.pt",
)
ref_info = export_clean_drum_refiner(
    stage_out / "drum_onset_refiner_v11_best.pt",
    rel_dir / "drum_onset_refiner_v11_best.pt",
    rel_dir / "drum_onset_refiner_v11.onnx",
    rel_dir / "drum_onset_refiner_v11_meta.json",
)
for extra in ("drums_conformer_v12_history.json", "drums_conformer_v12_calibration.json", "drums_v12_train_summary.json"):
    if (stage_out / extra).is_file():
        shutil.copy2(stage_out / extra, rel_dir / extra)
print("=== EXPORT RX 6600 VERIFIED ===")
print(json.dumps({"conformer": conf_info, "refiner": ref_info}, indent=2), flush=True)
PY

upload_to_hf "final_release" \
  "${RELEASE_DIR}/drums_conformer_v12_best.pt" \
  "${RELEASE_DIR}/drum_onset_refiner_v11_best.pt" \
  "${RELEASE_DIR}/drum_onset_refiner_v11.onnx" \
  "${RELEASE_DIR}/drum_onset_refiner_v11_meta.json" \
  "${RELEASE_DIR}/drums_conformer_v12_calibration.json" \
  "${RELEASE_DIR}/drums_conformer_v12_history.json" \
  "${RELEASE_DIR}/drums_v12_train_summary.json"

# Back up V11 refiner safely before deploying V12 release
mkdir -p ml/checkpoints/v11_backup
for f in drum_onset_refiner_v11_best.pt drum_onset_refiner_v11.onnx drum_onset_refiner_v11_meta.json; do
  if [[ -f "ml/checkpoints/${f}" && ! -f "ml/checkpoints/v11_backup/${f}" ]]; then
    cp -a "ml/checkpoints/${f}" "ml/checkpoints/v11_backup/${f}"
  fi
done

# Deploy verified V12 release into ml/checkpoints/
for f in drums_conformer_v12_best.pt drum_onset_refiner_v11_best.pt drum_onset_refiner_v11.onnx drum_onset_refiner_v11_meta.json drums_conformer_v12_calibration.json drums_conformer_v12_history.json; do
  if [[ -f "${RELEASE_DIR}/${f}" ]]; then
    cp -a "${RELEASE_DIR}/${f}" "ml/checkpoints/${f}"
  fi
done

echo "[$(ts)] Verifying ml/server.py detects Pro Drums V12..."
"${VENV_PY}" - <<'PY'
import sys
sys.path.insert(0, "ml")
from drums_conformer_v11 import is_drums_conformer_v12_available
from server import WINNING_DRUMS_MODE
assert is_drums_conformer_v12_available(), "drums_conformer_v12_best.pt missing!"
assert WINNING_DRUMS_MODE == "v12_clean", f"Expected v12_clean, got {WINNING_DRUMS_MODE}"
print(f"[DEPLOY VERIFIED] is_drums_conformer_v12_available=True | WINNING_DRUMS_MODE={WINNING_DRUMS_MODE}", flush=True)
PY

if [[ "${CHB_START_SERVER:-0}" == "1" ]]; then
  echo "[$(ts)] Restarting CH AI Studio GPU server on http://127.0.0.1:8080..."
  nohup bash ml/start_server_v11.sh --gpu > /tmp/chb_server_v12_full.log 2>&1 &
else
  echo "[$(ts)] Server auto-start disabled (CHB_START_SERVER=0). Ready in ml/checkpoints/!"
fi

echo ""
echo "========================================================================"
echo "[$(ts)] 🎉 PRO DRUMS V12 100% COMPLETADO, RESPALDADO EN HF Y DESPLEGADO!"
echo "========================================================================"
