#!/usr/bin/env bash
# T005-B GPU image compiler preflight (fail early before FA3 / xLLM compile).
# Invoked as a single-line Modal run_commands entry after add_local_file(copy=True).
set -euo pipefail

echo "=== T005-B compiler preflight (fail early) ==="

test -x /usr/bin/gcc-13
test -x /usr/bin/g++-13
test -x /usr/local/cuda/bin/nvcc

export PATH="/usr/local/cuda/bin:${PATH}"
export CC=/usr/bin/gcc-13
export CXX=/usr/bin/g++-13
export CUDA_HOME=/usr/local/cuda
export TORCH_CUDA_ARCH_LIST=9.0
export FLASH_ATTENTION_FORCE_BUILD=TRUE

echo "-- gcc-13 --"
/usr/bin/gcc-13 --version
echo "-- g++-13 --"
/usr/bin/g++-13 --version
echo "-- nvcc --"
nvcc --version

echo "-- env --"
echo "CC=${CC}"
echo "CXX=${CXX}"
echo "CUDA_HOME=${CUDA_HOME}"
echo "TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}"
echo "FLASH_ATTENTION_FORCE_BUILD=${FLASH_ATTENTION_FORCE_BUILD}"

# CUDA toolkit major.minor from nvcc
NVCC_RELEASE="$(nvcc --version | awk '/release/ {print $6}' | tr -d ',')"
echo "nvcc_release=${NVCC_RELEASE}"
case "${NVCC_RELEASE}" in
  12.8*) ;;
  *)
    echo "incompatible nvcc release: ${NVCC_RELEASE} (expected 12.8.x)" >&2
    exit 1
    ;;
esac

python - <<'PY'
import importlib
import os
import sys

import torch
from torch.utils import cpp_extension

required_env = {
    "CC": "/usr/bin/gcc-13",
    "CXX": "/usr/bin/g++-13",
    "CUDA_HOME": "/usr/local/cuda",
    "TORCH_CUDA_ARCH_LIST": "9.0",
    "FLASH_ATTENTION_FORCE_BUILD": "TRUE",
}
for key, expected in required_env.items():
    actual = os.environ.get(key)
    print(f"env {key}={actual!r}")
    if actual != expected:
        raise SystemExit(f"incompatible env {key}: {actual!r} != {expected!r}")

print(f"python={sys.version.split()[0]}")
print(f"torch={torch.__version__}")
print(f"torch.version.cuda={torch.version.cuda}")
if not str(torch.__version__).startswith("2.11.0"):
    raise SystemExit(f"unexpected torch version {torch.__version__!r}")
if torch.version.cuda is None:
    raise SystemExit("torch was not built with CUDA")
cuda_tag = str(torch.version.cuda)
if not cuda_tag.startswith("12.8"):
    raise SystemExit(f"unexpected torch CUDA build {cuda_tag!r} (expected 12.8.x)")

cxx = cpp_extension.get_cxx_compiler()
print(f"torch_cpp_extension_cxx={cxx!r}")
if "g++" not in os.path.basename(cxx) and "g++" not in cxx:
    raise SystemExit(f"PyTorch cxx compiler is not g++: {cxx!r}")
# Prefer explicit gcc-13/g++-13 selection via $CXX.
if os.environ.get("CXX") != "/usr/bin/g++-13":
    raise SystemExit("CXX must be /usr/bin/g++-13 before FA3 compilation")

for mod in ("wheel", "setuptools", "packaging", "ninja"):
    importlib.import_module(mod)
    print(f"python_dep_ok {mod}")

print("compiler_preflight_ok")
PY
