"""Stock xLLM + FA2 CUDA development environment specification (ITR-01-R2-A).

Diagnosis of the failed ≤$5 install + a compatible prep-only environment
spec. No installation attempt in this task. FA3 remains forbidden.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from routerinterp.execution.budget_types import repo_root
from routerinterp.execution.s0_deps import (
    PINNED_TORCH,
    PINNED_TORCH_BASE,
    TORCH_CUDA_INDEX,
)
from routerinterp.fidelity.differential_estimate import PINNED_IMAGE_ID
from routerinterp.fidelity.path_d import XLLM_PIN

EVIDENCE_DIR = Path("execution_records/itr01_r2_a")


def diagnose_stock_fa2_failure(
    *,
    root: Path | None = None,
) -> dict[str, Any]:
    """Parse archived install stderr and classify root causes."""
    root = root or repo_root()
    result_path = (
        root / "execution_records" / "itr01_r2" / "itr01_r2_stock_fa2_result.json"
    )
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    remote = payload.get("result") or {}
    steps = remote.get("steps") or []
    pip_step = next(
        (s for s in steps if s.get("name") == "pip_install_flash_attn_fa2"),
        {},
    )
    stderr = str(pip_step.get("stderr_tail") or "")
    root_causes = []
    if "nvcc was not found" in stderr:
        root_causes.append(
            {
                "id": "missing_nvcc",
                "detail": (
                    "flash-attn source build requires nvcc; the existing "
                    "PyTorch runtime image is not a CUDA devel image."
                ),
            }
        )
    if "CUDA_HOME environment variable is not set" in stderr:
        root_causes.append(
            {
                "id": "cuda_home_unset",
                "detail": (
                    "torch.utils.cpp_extension could not locate CUDA toolkit "
                    "root (CUDA_HOME unset)."
                ),
            }
        )
    if "metadata-generation-failed" in stderr or pip_step.get("returncode") == 1:
        root_causes.append(
            {
                "id": "no_prebuilt_wheel_matched",
                "detail": (
                    "pip fell back to sdist flash_attn-2.8.3.post2; no ABI/"
                    "platform wheel was used for the image's Python/torch."
                ),
            }
        )
    root_causes.append(
        {
            "id": "xllm_and_extension_absent",
            "detail": (
                "Even with FA2 wheels, stock path also requires xllm + "
                "xllm_extension CUDA ops; neither was present on the image."
            ),
        }
    )
    return {
        "app_id": payload.get("app_id"),
        "estimated_cost_usd": payload.get("estimated_cost_usd"),
        "stock_install_succeeded": False,
        "flash_attn_pip_returncode": pip_step.get("returncode"),
        "flash_attn_attempted_version_sdist": "2.8.3.post2",
        "torch_on_image": "2.6.0+cu124",
        "python_on_image": "3.11",
        "existing_image_id": PINNED_IMAGE_ID,
        "existing_image_class": "pytorch_runtime_not_cuda_devel",
        "root_causes": root_causes,
        "fa3_forbidden": True,
        "stock_kernel_equivalence_claimed": False,
        "automatic_f2_clearance": False,
        "stderr_excerpt_present": bool(stderr),
        "ok": True,
    }


def compatible_cuda_devel_environment_spec() -> dict[str, Any]:
    """Prepare-only environment that can build/install FA2 + xLLM (no FA3).

    Aligned to the project's pinned production torch (2.6.0+cu124) and L40S,
    not the obsolete FA3/cu128 xllm_dependencies.toml FA3 path.
    """
    return {
        "spec_id": "ITR-01-R2-A-stock-xllm-fa2-cuda-devel",
        "status": "specification_only",
        "installation_attempted": False,
        "paid_execution": False,
        "fa3_forbidden": True,
        "target_gpu": "L40S",
        "sm_arch": "8.9",
        "purpose": (
            "Compatible CUDA development environment for a future authorized "
            "stock xLLM + FA2 install; not executed in R2-A."
        ),
        "base_image": {
            "preferred": "nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04",
            "rationale": (
                "Must be a *devel* image providing nvcc + CUDA toolkit headers "
                "so flash-attn and xllm_extension can compile. The existing "
                f"pinned runtime image {PINNED_IMAGE_ID} lacks nvcc/CUDA_HOME."
            ),
            "alternatives": [
                "nvidia/cuda:12.4.1-devel-ubuntu22.04",
                "pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel",
            ],
            "forbidden": [
                "any hopper/FA3-only image",
                "runtime-only images without nvcc",
            ],
        },
        "compiler_toolkit": {
            "nvcc_required": True,
            "cuda_home_required": True,
            "cuda_home_example": "/usr/local/cuda",
            "gxx_compatible_with_nvcc": True,
            "verify_commands": [
                "nvcc --version",
                "echo $CUDA_HOME",
                "test -x \"$CUDA_HOME/bin/nvcc\"",
            ],
        },
        "python": {
            "version": "3.11",
            "note": (
                "Match the existing Modal image CPython 3.11 ABI used by the "
                "failed install attempt."
            ),
        },
        "pytorch": {
            "exact": PINNED_TORCH,
            "base": PINNED_TORCH_BASE,
            "cuda_tag": "cu124",
            "index_url": TORCH_CUDA_INDEX,
            "install_command": (
                f"pip install torch=={PINNED_TORCH_BASE} "
                f"--index-url {TORCH_CUDA_INDEX}"
            ),
        },
        "flash_attention_fa2": {
            "package": "flash-attn",
            "fa3_package_forbidden": "flash_attn_3",
            "preferred": "prebuilt wheel matching torch 2.6.0+cu124 / cp311",
            "fallback_source_build": {
                "requires": ["nvcc", "CUDA_HOME", "packaging", "ninja", "psutil"],
                "command": "pip install flash-attn --no-build-isolation",
                "note": (
                    "Only after wheel resolution fails; source build needs devel "
                    "toolkit. Do not set ENABLE_FLASH_ATTENTION_3."
                ),
            },
            "env_must_not_enable_fa3": {
                "ENABLE_FLASH_ATTENTION_3": "unset_or_false",
            },
        },
        "xllm": {
            "commit": XLLM_PIN,
            "repo": "https://github.com/ifm-ai/xllm-loop",
            "native_loader": "xllm.paper_part1.native_inference.load_native_model",
            "extension_module": "xllm_extension",
            "install_outline": [
                (
                    "git clone https://github.com/ifm-ai/xllm-loop && "
                    f"cd xllm-loop && git checkout {XLLM_PIN}"
                ),
                "pip install -r requirements.txt",
                "pip install -e . --no-build-isolation",
                "pip install transformers pyarrow",
            ],
            "builds_cuda_extension": True,
        },
        "modal_notes": {
            "reuse_existing_runtime_image_insufficient": True,
            "existing_image_id": PINNED_IMAGE_ID,
            "requires_new_devel_image_or_layer": True,
            "build_cap_usd_guidance": 5.0,
            "no_install_in_this_task": True,
        },
        "acceptance_of_environment": [
            "nvcc present and CUDA_HOME set",
            "import torch; torch.__version__ == '2.6.0+cu124'",
            "import flash_attn succeeds (FA2)",
            "import flash_attn_3 fails or package absent",
            "import xllm and xllm_extension succeed",
        ],
        "ok": True,
    }


def build_stock_fa2_diagnosis_report(*, root: Path | None = None) -> dict[str, Any]:
    diagnosis = diagnose_stock_fa2_failure(root=root)
    env = compatible_cuda_devel_environment_spec()
    return {
        "task_id": "ITR-01-R2-A",
        "diagnosis": diagnosis,
        "compatible_environment_spec": env,
        "installation_attempted": False,
        "ok": bool(diagnosis.get("ok")) and bool(env.get("ok")),
    }


def write_stock_fa2_diagnosis_artifacts(*, root: Path | None = None) -> Path:
    root = root or repo_root()
    out = root / EVIDENCE_DIR
    out.mkdir(parents=True, exist_ok=True)
    report = build_stock_fa2_diagnosis_report(root=root)
    path = out / "stock_fa2_diagnosis_and_env_spec.json"
    path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return path
