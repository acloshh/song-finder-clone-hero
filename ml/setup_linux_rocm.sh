#!/usr/bin/env bash
set -euo pipefail

# Setup automatizado de CH Buscador IA en Ubuntu 24.04 / 26.04.1 LTS + AMD RX 6600 (ROCm)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${SCRIPT_DIR}/.venv_rocm"

echo "=== [1/4] Instalando dependencias del sistema (ffmpeg, libsndfile1, nodejs, curl, git) ==="
sudo apt update
sudo apt install -y ffmpeg git curl libsndfile1 nodejs npm

echo "=== [2/4] Configurando HSA_OVERRIDE_GFX_VERSION=10.3.0 para RX 6600 (gfx1032) ==="
export HSA_OVERRIDE_GFX_VERSION=10.3.0
if ! grep -q "HSA_OVERRIDE_GFX_VERSION=10.3.0" "${HOME}/.bashrc" 2>/dev/null; then
  echo 'export HSA_OVERRIDE_GFX_VERSION=10.3.0' >> "${HOME}/.bashrc"
  echo "  -> Agregado a ~/.bashrc"
fi

echo "=== [3/4] Instalando uv y creando entorno virtual Python 3.11 (${VENV_DIR}) ==="
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="${HOME}/.local/bin:${PATH}"

uv venv --python 3.11 "${VENV_DIR}" --seed
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm6.3
uv pip install \
  "setuptools<81" fastapi uvicorn python-multipart \
  librosa soundfile mido scipy tqdm pyloudnorm \
  demucs "audio-separator" onnxruntime soxr basic-pitch
# Basic Pitch runs via ONNXRuntime without TensorFlow; remove TF (requires NumPy 1.x) and keep onnxruntime intact
uv pip uninstall tensorflow tensorflow-estimator tensorflow-io-gcs-filesystem || true
uv pip install --force-reinstall --no-deps onnxruntime
uv pip install --no-deps https://github.com/CPJKU/beat_this/archive/main.zip

echo "=== [4/4] Verificando GPU RX 6600 + ComplexFloat FFT en PyTorch ROCm ==="
python - <<'PY'
import torch
print("PyTorch:", torch.__version__, "| HIP:", torch.version.hip)
print("GPU disponible:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("ERROR: PyTorch no detectó la GPU ROCm. Verificá los grupos render/video y reiniciá sesión.")
print("GPU:", torch.cuda.get_device_name(0))
x = torch.randn(2, 44100, device="cuda")
spec = torch.fft.rfft(x)
print("ComplexFloat FFT en GPU OK:", spec.shape, spec.dtype)
PY

echo ""
echo "Listo! Para activar el entorno en Linux:"
echo "  source \"${VENV_DIR}/bin/activate\""
