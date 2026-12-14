#!/usr/bin/env bash
# Final GPU image dependency validation after FA3 + xLLM installs.
# Single-line Modal run_commands invocation; does not require a GPU.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VALIDATE_PY="${SCRIPT_DIR}/gpu_image_validate.py"

echo "=== T005-B post-install dependency validation ==="

INSTALLED_PATH="${ROUTERINTERP_INSTALLED_DEPS_PATH:-/opt/routerinterp-installed.txt}"
test -f "${INSTALLED_PATH}"
test -f "${VALIDATE_PY}"

GPU_CC="${ROUTERINTERP_GPU_CC:-/usr/bin/gcc-13}"
GPU_CXX="${ROUTERINTERP_GPU_CXX:-/usr/bin/g++-13}"
GPU_CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"

export PATH="${GPU_CUDA_HOME}/bin:${PATH}"
export CC="${GPU_CC}"
export CXX="${GPU_CXX}"
export CUDA_HOME="${GPU_CUDA_HOME}"
export PYTHONPATH="/opt/xllm-loop:${PYTHONPATH:-}"

PYTHON_BIN="${ROUTERINTERP_PYTHON:-python}"
if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  PYTHON_BIN=python3
fi

# Exact approved distribution versions via importlib.metadata.
"${PYTHON_BIN}" "${VALIDATE_PY}" post-install
