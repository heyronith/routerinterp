#!/usr/bin/env bash
# T005-B GPU image compiler preflight (fail early before FA3 / xLLM compile).
# Invoked as a single-line Modal run_commands entry after add_local_file(copy=True).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VALIDATE_PY="${SCRIPT_DIR}/gpu_image_validate.py"

echo "=== T005-B compiler preflight (fail early) ==="

GPU_CC="${ROUTERINTERP_GPU_CC:-/usr/bin/gcc-13}"
GPU_CXX="${ROUTERINTERP_GPU_CXX:-/usr/bin/g++-13}"
GPU_NVCC="${ROUTERINTERP_GPU_NVCC:-/usr/local/cuda/bin/nvcc}"
GPU_CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"

test -x "${GPU_CC}"
test -x "${GPU_CXX}"
test -x "${GPU_NVCC}"
test -f "${VALIDATE_PY}"

export PATH="$(dirname "${GPU_NVCC}"):${PATH}"
export CC="${GPU_CC}"
export CXX="${GPU_CXX}"
export CUDA_HOME="${GPU_CUDA_HOME}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0}"
export FLASH_ATTENTION_FORCE_BUILD="${FLASH_ATTENTION_FORCE_BUILD:-TRUE}"

echo "-- gcc-13 --"
"${GPU_CC}" --version
echo "-- g++-13 --"
"${GPU_CXX}" --version
echo "-- nvcc --"
NVCC_TEXT="$("${GPU_NVCC}" --version)"
printf '%s\n' "${NVCC_TEXT}"

echo "-- env --"
echo "CC=${CC}"
echo "CXX=${CXX}"
echo "CUDA_HOME=${CUDA_HOME}"
echo "TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}"
echo "FLASH_ATTENTION_FORCE_BUILD=${FLASH_ATTENTION_FORCE_BUILD}"

# Prefer explicit interpreter (Modal image provides ``python``; fixtures may set this).
PYTHON_BIN="${ROUTERINTERP_PYTHON:-python}"
if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  PYTHON_BIN=python3
fi

# Robust release-pattern parse (not positional awk / V12.8.93 tag).
"${PYTHON_BIN}" "${VALIDATE_PY}" check-nvcc --text "${NVCC_TEXT}"

# Torch CUDA build + get_compiler_abi_compatibility_and_version + build deps.
"${PYTHON_BIN}" "${VALIDATE_PY}" preflight
