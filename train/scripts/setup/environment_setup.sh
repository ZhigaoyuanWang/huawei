#!/usr/bin/env bash
set -euo pipefail

CONFIG=${1:-"default"}
FLASH_ATTN_VERSION="${FLASH_ATTN_VERSION:-2.7.0.post2}"

PIP="python -m pip"

prefer_python_cuda_libs() {
    local cuda_lib_dirs
    cuda_lib_dirs="$(python - <<'PY'
from pathlib import Path
import site

roots = []
for site_dir in site.getsitepackages():
    roots.append(Path(site_dir) / "nvidia")

user_site = site.getusersitepackages()
if user_site:
    roots.append(Path(user_site) / "nvidia")

lib_dirs = []
for root in roots:
    if not root.exists():
        continue
    lib_dirs.extend(path for path in root.glob("*/lib") if path.is_dir())

lib_dirs = sorted(lib_dirs, key=lambda path: (0 if "nvjitlink" in str(path) else 1, str(path)))
print(":".join(str(path) for path in lib_dirs))
PY
)"

    if [ -n "$cuda_lib_dirs" ]; then
        export LD_LIBRARY_PATH="${cuda_lib_dirs}:${LD_LIBRARY_PATH:-}"
    fi
}

check_torch_cuda_import() {
    prefer_python_cuda_libs

    python - <<'PY'
import torch

print("torch:", torch.__version__)
print("torch cuda:", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
PY
}

install_flash_attn() {
    check_torch_cuda_import

    echo "Installing flash-attn..."
    MAX_JOBS="${MAX_JOBS:-8}" $PIP install "flash_attn==${FLASH_ATTN_VERSION}" --no-build-isolation
}

if [ "$CONFIG" == "unsloth" ]; then
    echo "Installing spft [unsloth]..."
    $PIP install -e .[unsloth]
    
    $PIP uninstall unsloth unsloth_zoo -y && \
    $PIP install --no-deps unsloth_zoo==2025.6.7 && \
    $PIP install --no-deps unsloth==2025.6.9

    #* Alternatively use latest version, may hit some conflicts
    # pip uninstall unsloth unsloth_zoo -y && pip install --no-deps git+https://github.com/unslothai/unsloth_zoo.git && pip install --no-deps git+https://github.com/unslothai/unsloth.git

    $PIP install pillow==11.2.1

    install_flash_attn

else
    echo "Installing spft..."
    $PIP install -e .[base]

    install_flash_attn
fi
