#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# CH AI Studio V12 — One-command Modal.com Serverless GPU Deploy ($0/mo Free Tier)
# =============================================================================
# Prerequisites (once):
#   1. pip install modal && modal setup   (sign in with GitHub/Google at modal.com)
#   2. Either make HF repo santiagod912/chb-v12-checkpoints Public (set CHB_HF_PUBLIC=1),
#      OR create the secret once:
#        modal secret create chb-hf-secret HF_TOKEN="$(cat ~/.cache/huggingface/token)"
# =============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

if [[ -x "${REPO_ROOT}/ml/.venv_rocm/bin/modal" ]]; then
  export PATH="${REPO_ROOT}/ml/.venv_rocm/bin:${PATH}"
elif ! command -v modal >/dev/null 2>&1; then
  echo "Installing modal CLI into current Python environment..."
  ml/.venv_rocm/bin/pip install -q modal
  export PATH="${REPO_ROOT}/ml/.venv_rocm/bin:${PATH}"
fi

if [[ "${CHB_HF_PUBLIC:-0}" != "1" ]] && [[ -f "${HOME}/.cache/huggingface/token" ]]; then
  echo "Syncing Hugging Face token into Modal secret 'chb-hf-secret'..."
  modal secret create chb-hf-secret --force HF_TOKEN="$(cat "${HOME}/.cache/huggingface/token")" >/dev/null
fi

echo "Deploying CH AI Studio V12 to Modal.com (NVIDIA L4, max 1 container, 60s idle, persistent quota 2/user & 35/day)..."
modal deploy ml/modal_app.py
echo ""
echo "Copiá la URL 'https://...--ch-ai-studio-v12-web.modal.run' en DEFAULT_CLOUD_API_URL en app.js (línea 90) y hacé git push!"
