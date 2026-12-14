#!/usr/bin/env bash
# Final GPU image dependency validation after FA3 + xLLM installs.
# Single-line Modal run_commands invocation; does not require a GPU.
set -euo pipefail

echo "=== T005-B post-install dependency validation ==="

INSTALLED_PATH="${ROUTERINTERP_INSTALLED_DEPS_PATH:-/opt/routerinterp-installed.txt}"
test -f "${INSTALLED_PATH}"

export PATH="/usr/local/cuda/bin:${PATH}"
export CC=/usr/bin/gcc-13
export CXX=/usr/bin/g++-13
export CUDA_HOME=/usr/local/cuda
export PYTHONPATH="/opt/xllm-loop:${PYTHONPATH:-}"

python - <<'PY'
import importlib.util
import os
import sys
from pathlib import Path

installed_path = Path(os.environ.get(
    "ROUTERINTERP_INSTALLED_DEPS_PATH", "/opt/routerinterp-installed.txt"
))
text = installed_path.read_text(encoding="utf-8")
print(f"installed_freeze_path={installed_path}")
print(f"installed_freeze_lines={len(text.splitlines())}")

required_substrings = (
    "torch==2.11.0",
    "flash_attn_3",
    "huggingface_hub==",
)
for needle in required_substrings:
    if needle not in text:
        raise SystemExit(f"missing required freeze entry containing {needle!r}")
    print(f"freeze_ok {needle}")

# Package importability (CUDA ops may be unavailable on CPU builders).
for mod in ("torch", "flash_attn_3", "xllm"):
    if importlib.util.find_spec(mod) is None:
        raise SystemExit(f"module not importable: {mod}")
    print(f"import_spec_ok {mod}")

import torch

print(f"torch={torch.__version__}")
print(f"torch.version.cuda={torch.version.cuda}")
if not str(torch.__version__).startswith("2.11.0"):
    raise SystemExit(f"unexpected torch version {torch.__version__!r}")

print("post_install_validate_ok")
PY
