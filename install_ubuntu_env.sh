#!/usr/bin/env bash
set -euo pipefail

ENV_FILE="${1:-environment.ubuntu.yml}"
ENV_NAME="${ENV_NAME:-ria}"
FLASH_ATTN_VERSION="${FLASH_ATTN_VERSION:-2.8.3}"
MAX_JOBS="${MAX_JOBS:-8}"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda is not available in PATH" >&2
  exit 1
fi

if [[ ! -f "$ENV_FILE" ]]; then
  echo "environment file not found: $ENV_FILE" >&2
  exit 1
fi

eval "$(conda shell.bash hook)"

if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "Conda env '$ENV_NAME' already exists; skipping env creation."
else
  conda env create -f "$ENV_FILE"
fi

conda activate "$ENV_NAME"

python - <<'PY'
import torch

print("torch:", torch.__version__)
print("torch cuda:", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
PY

if ! command -v nvcc >/dev/null 2>&1; then
  if [[ -x /usr/local/cuda/bin/nvcc ]]; then
    export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
    export PATH="$CUDA_HOME/bin:$PATH"
    export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
  else
    echo "nvcc was not found. flash-attn may fail to build without a CUDA toolkit." >&2
    echo "Install CUDA toolkit or set CUDA_HOME before rerunning this script." >&2
  fi
fi

export MAX_JOBS
python -m pip install "flash-attn==${FLASH_ATTN_VERSION}" --no-build-isolation

python - <<'PY'
import flash_attn

print("flash-attn:", flash_attn.__version__)
PY
