#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# CH Buscador IA V12 — Cloud GPU Bootstrap (Ubuntu + CUDA RTX 4090 / 5090)
# Idempotent setup for RunPod / Vast.ai:
#   1. Installs system packages (ffmpeg, libsndfile1, zstd, rclone, rsync, tmux)
#   2. Creates Python 3.11 venv via uv (or python3 -m venv) & installs CUDA deps
#   3. Verifies torch.cuda.is_available(), bfloat16 & SDPA FlashAttention
#   4. Unpacks v12_raw_shard_*.tar shards onto NVMe or /dev/shm (idempotent)
# =============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ML_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${ML_DIR}/.." && pwd)"

VENV_DIR="${CHB_CLOUD_VENV:-${ML_DIR}/.venv_cloud}"
SHARDS_DIR="${CHB_SHARDS_DIR:-/workspace/v12_shards}"
EXTRACT_DIR="${CHB_RAW_SONGS_DIR:-/workspace/v12_data/raw_songs}"
USE_SHM=0
SKIP_APT=0
SKIP_EXTRACT=0
FORCE_REINSTALL=0
CUDA_WHEEL="${CHB_CUDA_WHEEL:-auto}"
EXTRACT_JOBS="${CHB_EXTRACT_JOBS:-4}"

usage() {
  cat <<EOF
Usage: bash ml/cloud/setup_cloud.sh [options]

Options:
  --venv-dir DIR        Python virtualenv path (default: ${VENV_DIR})
  --shards-dir DIR      Directory containing v12_raw_shard_*.tar (default: ${SHARDS_DIR})
  --extract-dir DIR     Target NVMe directory for unpacked songs (default: ${EXTRACT_DIR})
  --use-shm             Unpack into /dev/shm/v12_raw_songs if enough RAM is free (fallback: --extract-dir)
  --cuda-wheel TAG      PyTorch CUDA wheel tag: auto | cu124 | cu128 (default: auto)
  --extract-jobs N      Parallel tar extraction workers (default: ${EXTRACT_JOBS})
  --skip-apt            Skip apt-get system package installation
  --skip-extract        Skip .tar shard extraction
  --force-reinstall     Force reinstall of PyTorch & Python dependencies
  -h, --help            Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --venv-dir)       VENV_DIR="$2"; shift 2 ;;
    --shards-dir)     SHARDS_DIR="$2"; shift 2 ;;
    --extract-dir)    EXTRACT_DIR="$2"; shift 2 ;;
    --use-shm)        USE_SHM=1; shift ;;
    --cuda-wheel)     CUDA_WHEEL="$2"; shift 2 ;;
    --extract-jobs)   EXTRACT_JOBS="$2"; shift 2 ;;
    --skip-apt)       SKIP_APT=1; shift ;;
    --skip-extract)   SKIP_EXTRACT=1; shift ;;
    --force-reinstall) FORCE_REINSTALL=1; shift ;;
    -h|--help)        usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

run_root() {
  if [[ "${EUID}" -eq 0 ]]; then
    "$@"
  elif command -v sudo >/dev/null 2>&1; then
    sudo "$@"
  else
    "$@"
  fi
}

echo "========================================================================"
echo "  CH Buscador IA V12 — Cloud GPU Setup (RTX 4090 / 5090 CUDA bf16)"
echo "  Repo:        ${REPO_ROOT}"
echo "  Venv:        ${VENV_DIR}"
echo "  Shards dir:  ${SHARDS_DIR}"
echo "  Extract dir: ${EXTRACT_DIR} (use_shm=${USE_SHM})"
echo "========================================================================"

# -----------------------------------------------------------------------------
# [1/5] System dependencies (idempotent)
# -----------------------------------------------------------------------------
if [[ "${SKIP_APT}" -eq 0 ]]; then
  echo ""
  echo "=== [1/5] Verificando e instalando paquetes del sistema ==="
  MISSING_PKGS=()
  for pair in \
    "ffmpeg:ffmpeg" \
    "zstd:zstd" \
    "rsync:rsync" \
    "rclone:rclone" \
    "tmux:tmux" \
    "git:git" \
    "curl:curl" \
    "pv:pv"
  do
    bin_name="${pair%%:*}"
    pkg_name="${pair##*:}"
    if ! command -v "${bin_name}" >/dev/null 2>&1; then
      MISSING_PKGS+=("${pkg_name}")
    fi
  done
  if ! ldconfig -p 2>/dev/null | grep -q "libsndfile\.so"; then
    MISSING_PKGS+=("libsndfile1")
  fi
  if [[ "${#MISSING_PKGS[@]}" -gt 0 ]]; then
    export DEBIAN_FRONTEND=noninteractive
    run_root apt-get update -qq
    run_root apt-get install -y -qq --no-install-recommends \
      ca-certificates "${MISSING_PKGS[@]}"
  else
    echo "  -> Todos los paquetes del sistema ya están instalados."
  fi
else
  echo ""
  echo "=== [1/5] Omitiendo apt-get (--skip-apt) ==="
fi

# -----------------------------------------------------------------------------
# [2/5] Detect CUDA wheel tag (RTX 4090 -> cu124, RTX 5090 Blackwell -> cu128)
# -----------------------------------------------------------------------------
echo ""
echo "=== [2/5] Detectando GPU NVIDIA y entorno Python ==="
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_LINE="$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -n 1 || true)"
  echo "  -> GPU detectada: ${GPU_LINE}"
  if [[ "${CUDA_WHEEL}" == "auto" ]]; then
    if echo "${GPU_LINE}" | grep -qiE "5090|5080|5070|B200|B100|Blackwell"; then
      CUDA_WHEEL="cu128"
    else
      CUDA_WHEEL="cu124"
    fi
  fi
else
  echo "  -> AVISO: nvidia-smi no encontrado en PATH."
  if [[ "${CUDA_WHEEL}" == "auto" ]]; then
    CUDA_WHEEL="cu124"
  fi
fi
echo "  -> PyTorch CUDA wheel seleccionado: ${CUDA_WHEEL}"

if ! command -v uv >/dev/null 2>&1; then
  echo "  -> Instalando uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"

if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  echo "  -> Creando virtualenv Python 3.11 en ${VENV_DIR}..."
  if command -v uv >/dev/null 2>&1; then
    uv venv --python 3.11 "${VENV_DIR}" --seed
  else
    python3 -m venv "${VENV_DIR}"
  fi
else
  echo "  -> Virtualenv existente reutilizado: ${VENV_DIR}"
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

pip_install() {
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "${VENV_DIR}/bin/python" "$@"
  else
    "${VENV_DIR}/bin/python" -m pip install --upgrade "$@"
  fi
}

# -----------------------------------------------------------------------------
# [3/5] Install PyTorch CUDA + V12 Training/Separation dependencies (idempotent)
# -----------------------------------------------------------------------------
echo ""
echo "=== [3/5] Instalando dependencias PyTorch CUDA y pipeline V12 ==="
NEED_TORCH=1
if [[ "${FORCE_REINSTALL}" -eq 0 ]]; then
  if "${VENV_DIR}/bin/python" -c "import torch; assert torch.cuda.is_available() and not getattr(torch.version, 'hip', None)" >/dev/null 2>&1; then
    NEED_TORCH=0
    echo "  -> PyTorch CUDA ya operativo; omitiendo reinstalación."
  fi
fi

if [[ "${NEED_TORCH}" -eq 1 ]]; then
  pip_install torch torchvision torchaudio --index-url "https://download.pytorch.org/whl/${CUDA_WHEEL}"
fi

NEED_DEPS=1
if [[ "${FORCE_REINSTALL}" -eq 0 ]]; then
  if "${VENV_DIR}/bin/python" -c "import librosa, soundfile, mido, scipy, onnx, onnxruntime, audio_separator, zstandard, huggingface_hub, einops, beat_this" >/dev/null 2>&1; then
    NEED_DEPS=0
    echo "  -> Dependencias ML/Audio ya instaladas; omitiendo reinstalación."
  fi
fi

if [[ "${NEED_DEPS}" -eq 1 ]]; then
  pip_install \
    "setuptools<81" \
    numpy scipy librosa soundfile mido tqdm pyloudnorm soxr \
    einops timm transformers lightning \
    "audio-separator" \
    onnx onnxruntime-gpu \
    zstandard huggingface_hub hf_transfer
  pip_install --no-deps "https://github.com/CPJKU/beat_this/archive/main.zip"
fi

# -----------------------------------------------------------------------------
# [4/5] Verify CUDA, bfloat16, TF32, and SDPA FlashAttention
# -----------------------------------------------------------------------------
echo ""
echo "=== [4/5] Verificando CUDA, bfloat16 y SDPA FlashAttention ==="
"${VENV_DIR}/bin/python" - <<'PY'
import sys
import torch
import torch.nn.functional as F

print(f"Python:   {sys.version.split()[0]}")
print(f"PyTorch:  {torch.__version__} | CUDA runtime: {torch.version.cuda}")
if not torch.cuda.is_available():
    raise SystemExit("ERROR FATAL: torch.cuda.is_available() == False. Verificá drivers NVIDIA / contenedor CUDA.")

props = torch.cuda.get_device_properties(0)
vram_gb = props.total_memory / (1024 ** 3)
print(f"GPU:      {props.name} (sm_{props.major}{props.minor}, {vram_gb:.1f} GB VRAM)")

bf16_ok = bool(torch.cuda.is_bf16_supported())
print(f"bfloat16: supported={bf16_ok}")
if not bf16_ok:
    raise SystemExit("ERROR FATAL: esta GPU no soporta bfloat16 nativo (se requiere RTX 30/40/50 / Ampere+).")

# Verify real bf16 matmul
a = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
b = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
c = a @ b
torch.cuda.synchronize()
assert torch.isfinite(c).all(), "bf16 matmul produced NaN/Inf"
print("bf16 GEMM: OK")

# Verify SDPA FlashAttention (or Memory-Efficient fallback) in bf16
q = torch.randn(2, 8, 512, 64, device="cuda", dtype=torch.bfloat16)
k = torch.randn(2, 8, 512, 64, device="cuda", dtype=torch.bfloat16)
v = torch.randn(2, 8, 512, 64, device="cuda", dtype=torch.bfloat16)

flash_ok = False
try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()
    flash_ok = True
    print("SDPA FlashAttention (bf16 causal): OK")
except Exception as exc:
    print(f"AVISO: FlashAttention explícito no activado ({exc}); probando SDPA estándar...")
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()
    print("SDPA MemEfficient/CUDNN (bf16 causal): OK")

if not flash_ok:
    print("NOTA: SDPA funcionará con backend eficiente; para FlashAttention asegurate de usar CUDA 12.4/12.8 y GPU sm_80+.")

import onnxruntime as ort
print("ONNXRuntime providers:", ort.get_available_providers())
PY

# -----------------------------------------------------------------------------
# [5/5] Unpack .tar shards onto NVMe or /dev/shm (strictly idempotent)
# -----------------------------------------------------------------------------
echo ""
if [[ "${SKIP_EXTRACT}" -eq 1 ]]; then
  echo "=== [5/5] Omitiendo descompresión de shards (--skip-extract) ==="
elif [[ ! -d "${SHARDS_DIR}" ]]; then
  echo "=== [5/5] Shards dir no existe todavía (${SHARDS_DIR}); omitiendo extracción por ahora ==="
  echo "  -> Subí los shards y volvé a correr: bash ml/cloud/setup_cloud.sh --shards-dir <DIR> --extract-dir <DEST>"
else
  mapfile -t TAR_FILES < <(find "${SHARDS_DIR}" -maxdepth 2 -type f -name "*.tar" | sort)
  if [[ "${#TAR_FILES[@]}" -eq 0 ]]; then
    echo "=== [5/5] No se encontraron archivos .tar en ${SHARDS_DIR}; nada que descomprimir ==="
  else
    TARGET_DIR="${EXTRACT_DIR}"
    if [[ "${USE_SHM}" -eq 1 ]]; then
      SHARDS_KB="$(du -sk "${SHARDS_DIR}" | awk '{print $1}')"
      SHM_FREE_KB="$(df -Pk /dev/shm | awk 'NR==2 {print $4}')"
      HEADROOM_KB=$((10 * 1024 * 1024))  # 10 GB headroom
      if [[ "${SHM_FREE_KB}" -gt $((SHARDS_KB + HEADROOM_KB)) ]]; then
        TARGET_DIR="/dev/shm/v12_raw_songs"
        echo "=== [5/5] /dev/shm tiene suficiente RAM libre -> descomprimiendo en ${TARGET_DIR} ==="
      else
        echo "=== [5/5] /dev/shm insuficiente (${SHM_FREE_KB} KB libres vs ${SHARDS_KB} KB shards) -> usando NVMe ${TARGET_DIR} ==="
      fi
    else
      echo "=== [5/5] Descomprimiendo ${#TAR_FILES[@]} shards .tar en NVMe: ${TARGET_DIR} ==="
    fi

    mkdir -p "${TARGET_DIR}"
    MARKER_DIR="${TARGET_DIR}/.extracted_markers"
    mkdir -p "${MARKER_DIR}"

    extract_one() {
      local tar_f="$1"
      local dest="$2"
      local mdir="$3"
      local base
      base="$(basename "${tar_f}")"
      local marker="${mdir}/${base}.done"
      if [[ -f "${marker}" ]]; then
        echo "  [skip] ${base} ya descomprimido"
        return 0
      fi
      echo "  [extract] ${base} -> ${dest}"
      tar --no-same-owner -xf "${tar_f}" -C "${dest}"
      touch "${marker}"
    }
    export -f extract_one

    printf '%s\0' "${TAR_FILES[@]}" | xargs -0 -n 1 -P "${EXTRACT_JOBS}" bash -c 'extract_one "$1" "$2" "$3"' _ "{}" "${TARGET_DIR}" "${MARKER_DIR}"

    # Copy catalog & splits into ml/data/v12 if present inside shards dir
    mkdir -p "${ML_DIR}/data/v12"
    for meta_f in v12_catalog.json v12_splits.json; do
      if [[ -f "${SHARDS_DIR}/${meta_f}" && ! -f "${ML_DIR}/data/v12/${meta_f}" ]]; then
        cp -f "${SHARDS_DIR}/${meta_f}" "${ML_DIR}/data/v12/${meta_f}"
        echo "  -> Copiado ${meta_f} a ${ML_DIR}/data/v12/"
      fi
    done

    N_SONGS="$(find "${TARGET_DIR}" -mindepth 1 -maxdepth 1 -type d ! -name '.*' | wc -l)"
    echo "  -> Extracción completa: ${N_SONGS} carpetas de canciones listas en ${TARGET_DIR}"
  fi
fi

# Check pretrained separator & YourMT3+ models
echo ""
echo "=== Verificación de pesos preentrenados requeridos para cloud_prepare_cache.py ==="
MISSING_MODELS=0
for req_model in \
  "${ML_DIR}/models/audio_separator/BS-Roformer-SW.ckpt" \
  "${ML_DIR}/models/audio_separator/becruily_guitar.ckpt" \
  "${ML_DIR}/models/audio_separator/config_guitar_becruily.yaml" \
  "${ML_DIR}/models/audio_separator/MDX23C-DrumSep-aufr33-jarredou.ckpt" \
  "${ML_DIR}/models/yourmt3/amt/logs/2024/mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b36_nops/checkpoints/last.ckpt"
do
  if [[ -f "${req_model}" ]]; then
    echo "  [OK]      ${req_model#${REPO_ROOT}/}"
  else
    echo "  [MISSING] ${req_model#${REPO_ROOT}/}"
    MISSING_MODELS=$((MISSING_MODELS + 1))
  fi
done
if [[ "${MISSING_MODELS}" -gt 0 ]]; then
  echo "  -> Subí los pesos faltantes (~1.7 GB total) siguiendo ml/cloud/RUNBOOK_CLOUD.md antes de correr cloud_prepare_cache.py."
fi

echo ""
echo "Setup Cloud V12 finalizado con éxito!"
echo "Activá el entorno con:"
echo "  source \"${VENV_DIR}/bin/activate\""
