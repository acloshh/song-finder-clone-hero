#!/usr/bin/env bash
set -euo pipefail

# Launcher del servidor web CH Buscador IA (Pro Drums V11 / V12)
# Uso:
#   bash ml/start_server_v11.sh --gpu   # Máxima velocidad en RX 6600 ROCm (pausar drums_v12 antes!)
#   bash ml/start_server_v11.sh --cpu   # Solo CPU (no toca tu RX 6600 mientras corre drums_v12!)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

MODE="auto"
PORT="${CHB_PORT:-8080}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cpu) MODE="cpu"; shift ;;
    --gpu) MODE="gpu"; shift ;;
    --port) PORT="$2"; shift 2 ;;
    *) echo "Uso: bash ml/start_server_v11.sh [--gpu|--cpu] [--port 8080]" >&2; exit 1 ;;
  esac
done

if [[ "${MODE}" == "auto" ]]; then
  if pgrep -f "[c]loud_prepare_cache.py|[t]rain_drums_v12.py" >/dev/null 2>&1; then
    echo "[AVISO] Se detectó entrenamiento V12 usando tu RX 6600 -> arrancando server en modo --cpu para evitar OOM."
    echo "        (Para usar GPU rápida, pausá drums_v12 primero y corré: bash ml/start_server_v11.sh --gpu)"
    MODE="cpu"
  else
    MODE="gpu"
  fi
fi

if [[ "${MODE}" == "cpu" ]]; then
  export CUDA_VISIBLE_DEVICES=""
  export HIP_VISIBLE_DEVICES=""
  export ROCR_VISIBLE_DEVICES=""
  echo "=== CH Buscador IA V11 Server (MODO CPU — RX 6600 libre para drums_v12) en http://127.0.0.1:${PORT} ==="
else
  export HSA_OVERRIDE_GFX_VERSION="${HSA_OVERRIDE_GFX_VERSION:-10.3.0}"
  export PYTORCH_HIP_ALLOC_CONF="${PYTORCH_HIP_ALLOC_CONF:-expandable_segments:True}"
  export MIOPEN_FIND_MODE="${MIOPEN_FIND_MODE:-FAST}"
  echo "=== CH Buscador IA V11 Server (MODO GPU RX 6600 ROCm) en http://127.0.0.1:${PORT} ==="
fi

exec "${REPO_ROOT}/ml/.venv_rocm/bin/uvicorn" ml.server:app --host 0.0.0.0 --port "${PORT}" --app-dir "${REPO_ROOT}"
