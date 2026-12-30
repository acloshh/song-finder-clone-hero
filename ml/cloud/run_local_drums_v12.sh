#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# CH Buscador IA V12 — Carril 1 Local (AMD RX 6600 8 GB ROCm): Pro Drums V12
#   - 100% gratis ($0), auto-resume estricto canción por canción y epoch por epoch.
#   - Lee directo de "/run/media/santi/1TB 2/Canciones Guitar Hero" (sin descomprimir).
#   - Guarda caché (~55 GB) y checkpoints en "/run/media/santi/1TB 1/" (200 GB libres).
#   - Podés frenarlo con Ctrl+C cuando quieras usar la PC y relanzar el mismo comando.
# =============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

export HSA_OVERRIDE_GFX_VERSION="${HSA_OVERRIDE_GFX_VERSION:-10.3.0}"
export PYTORCH_HIP_ALLOC_CONF="${PYTORCH_HIP_ALLOC_CONF:-expandable_segments:True}"
export MIOPEN_FIND_MODE="${MIOPEN_FIND_MODE:-FAST}"

VENV_PY="${REPO_ROOT}/ml/.venv_rocm/bin/python"
SONGS_ROOT="${CHB_SONGS_ROOT:-/run/media/santi/1TB 2/Canciones Guitar Hero}"
CACHE_DIR="${CHB_DRUMS_CACHE_DIR:-/run/media/santi/1TB 1/v12_drums_cache}"
WORK_DIR="${CHB_DRUMS_WORK_DIR:-/run/media/santi/1TB 1/v12_work/drums}"
OUT_DIR="${CHB_DRUMS_OUT_DIR:-${REPO_ROOT}/ml/checkpoints}"

SEP_COUNT=700
OVERLAP=2
ONLY_CACHE=0
ONLY_TRAIN=0
NO_CLEAN_DRUMSEP=0
CONFORMER_EPOCHS=24
REFINER_EPOCHS=18

usage() {
  cat <<EOF
Uso: bash ml/cloud/run_local_drums_v12.sh [opciones]

Opciones:
  --only-cache            Ejecutar solo preparación de caché Drums (--mode drums)
  --only-train            Ejecutar solo entrenamiento Pro Drums V12 (usando caché ya armado)
  --sep-count N           Canciones estratificadas con BS-Roformer+DrumSep (default: ${SEP_COUNT})
  --overlap N             Overlap de separación MDXC (default: ${OVERLAP})
  --no-clean-drumsep      Omitir DrumSep en el tier clean (más rápido, solo si querés acelerar)
  --conformer-epochs N    Epochs de DrumsConformerV11 (default: ${CONFORMER_EPOCHS})
  --refiner-epochs N      Epochs de DrumOnsetRefinerV11 (default: ${REFINER_EPOCHS})
  --cache-dir DIR         Carpeta de caché (default: ${CACHE_DIR})
  --songs-root DIR        Carpeta de canciones locales (default: ${SONGS_ROOT})
  -h, --help              Mostrar esta ayuda
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --only-cache)       ONLY_CACHE=1; shift ;;
    --only-train)       ONLY_TRAIN=1; shift ;;
    --sep-count)        SEP_COUNT="$2"; shift 2 ;;
    --overlap)          OVERLAP="$2"; shift 2 ;;
    --no-clean-drumsep) NO_CLEAN_DRUMSEP=1; shift ;;
    --conformer-epochs) CONFORMER_EPOCHS="$2"; shift 2 ;;
    --refiner-epochs)   REFINER_EPOCHS="$2"; shift 2 ;;
    --cache-dir)        CACHE_DIR="$2"; shift 2 ;;
    --songs-root)       SONGS_ROOT="$2"; shift 2 ;;
    -h|--help)          usage; exit 0 ;;
    *) echo "Opción desconocida: $1" >&2; usage; exit 1 ;;
  esac
done

mkdir -p "${CACHE_DIR}" "${WORK_DIR}" "${OUT_DIR}"

echo "========================================================================"
echo "  CH Buscador IA V12 — Pro Drums Local (AMD RX 6600 8 GB ROCm)"
echo "  HSA_OVERRIDE_GFX_VERSION: ${HSA_OVERRIDE_GFX_VERSION}"
echo "  Songs root:               ${SONGS_ROOT}"
echo "  Drums cache dir:          ${CACHE_DIR}"
echo "  Work dir (auto-resume):   ${WORK_DIR}"
echo "  Checkpoints out dir:      ${OUT_DIR}"
echo "  Sep count:                ${SEP_COUNT} (overlap=${OVERLAP})"
echo "========================================================================"

if [[ "${ONLY_TRAIN}" -eq 0 ]]; then
  echo ""
  echo "=== [Paso 1/2] Caché Pro Drums V12 (--mode drums, auto-resume por canción) ==="
  CACHE_ARGS=(
    "${REPO_ROOT}/ml/cloud/cloud_prepare_cache.py"
    --mode drums
    --songs-root "${SONGS_ROOT}"
    --cache-dir "${CACHE_DIR}"
    --catalog "${REPO_ROOT}/ml/data/v12/v12_catalog.json"
    --splits "${REPO_ROOT}/ml/data/v12/v12_splits.json"
    --sep-count "${SEP_COUNT}"
    --overlap "${OVERLAP}"
    --mini-batch 4
    --sep-batch-size 1
  )
  if [[ "${NO_CLEAN_DRUMSEP}" -eq 1 ]]; then
    CACHE_ARGS+=(--no-clean-drumsep)
  fi
  "${VENV_PY}" -u "${CACHE_ARGS[@]}"
fi

if [[ "${ONLY_CACHE}" -eq 0 ]]; then
  echo ""
  echo "=== [Paso 2/2] Entrenamiento Pro Drums V12 (RX 6600 8 GB: bs=4 x accum=4, fp16) ==="
  "${VENV_PY}" -u "${REPO_ROOT}/ml/cloud/train_drums_v12.py" \
    --cache-dir "${CACHE_DIR}" \
    --catalog "${REPO_ROOT}/ml/data/v12/v12_catalog.json" \
    --splits "${REPO_ROOT}/ml/data/v12/v12_splits.json" \
    --out-dir "${OUT_DIR}" \
    --work-dir "${WORK_DIR}" \
    --stages all \
    --conformer-epochs "${CONFORMER_EPOCHS}" \
    --refiner-epochs "${REFINER_EPOCHS}" \
    --batch-size 4 \
    --grad-accum 4 \
    --refiner-batch-size 256 \
    --lr 4e-4 \
    --refiner-lr 8e-4 \
    --scheduler onecycle \
    --loss-mode asl+focal \
    --precision fp16 \
    --ema-decay 0.996 \
    --no-compile \
    --workers 2
fi

echo ""
echo "Pro Drums V12 local finalizado!"
