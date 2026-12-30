#!/usr/bin/env bash
set -euo pipefail

# Empaqueta SOLO el código Python liviano de ml/ (~200 KB) para subir a santiagod912/chb-v12-raw
# (así los notebooks de Kaggle descargan el código exacto desde Hugging Face sin depender de GitHub).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
OUT_FILE="${1:-/run/media/santi/1TB 1/chb_v12_cloud_upload/v12_code.tar.gz}"

mkdir -p "$(dirname "${OUT_FILE}")"
cd "${REPO_ROOT}"

# Incluir todos los .py de ml/, ml/cloud/ y ml/pipeline/ (excluyendo archive/, models/, checkpoints/, data/, venvs)
tar -czf "${OUT_FILE}" \
  --exclude='__pycache__' \
  --exclude='*.pyc' \
  ml/*.py \
  ml/cloud/*.py \
  ml/pipeline/*.py

ls -lh "${OUT_FILE}"
echo "Listo: ${OUT_FILE}"
