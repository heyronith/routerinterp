"""Stock xLLM + FA2 feasibility on the intended Modal environment (ITR-01-R1-B).

Local CPU import failures are **not** sufficient evidence of infeasibility.
This module inspects pinned dependency / image specifications for the L40S
Modal stack. No paid build and no FA3 compilation.
"""

from __future__ import annotations

import tomllib
from typing import Any

from routerinterp.execution.budget_types import repo_root
from routerinterp.execution.s0_deps import PINNED_TORCH, PINNED_TORCH_BASE
from routerinterp.fidelity.differential_estimate import PINNED_IMAGE_ID
from routerinterp.fidelity.path_d import (
    XLLM_PIN,
    investigate_stock_xllm_fa2_feasibility,
)
from routerinterp.runtime.flash_backend import flash_attention_probe

# FA2 (flash-attn) is distinct from FA3 (hopper/flash_attn_3).
FA2_PACKAGE = "flash-attn"
FA2_INSTALL = "pip install flash-attn --no-build-isolation"
FA3_PACKAGE = "flash_attn_3"
FA3_FORBIDDEN = True


def _load_xllm_deps() -> dict[str, Any]:
    path = repo_root() / "configs" / "xllm_dependencies.toml"
    with path.open("rb") as handle:
        return tomllib.load(handle)


def investigate_stock_xllm_fa2_on_modal() -> dict[str, Any]:
    """Feasibility for stock xLLM + FA2 on the pinned Modal L40S image path.

    Does not run a paid build. Uses committed pins + host probe contrast.
    """
    deps = _load_xllm_deps()
    local = investigate_stock_xllm_fa2_feasibility()
    flash = flash_attention_probe()

    # Intended production stack for differential study (reuse existing image).
    modal_target = {
        "gpu": "L40S",
        "existing_image_id": PINNED_IMAGE_ID,
        "torch_pin": PINNED_TORCH,
        "torch_base": PINNED_TORCH_BASE,
        "cuda_tag": "cu124",
        "xllm_commit": XLLM_PIN,
        "xllm_native_loader": deps.get("xllm_loop", {}).get("native_loader"),
        "fa2_package": FA2_PACKAGE,
        "fa2_install_command": FA2_INSTALL,
        "fa3_package": FA3_PACKAGE,
        "fa3_forbidden": FA3_FORBIDDEN,
        "fa3_env_must_remain_unset_or_false": True,
        "build_cap_usd": 5.0,
        "paid_build_authorized": False,
    }

    # L40S is Ada (sm_89): FA2 is the correct attention stack; FA3 is Hopper-only.
    hardware_notes = [
        "L40S supports FlashAttention-2 (Ampere/Ada/Hopper FA2 CUDA path).",
        "FA3 (hopper/flash_attn_3) targets H100/H200; forbidden for this study.",
        "Prior project FA3 failures do not imply FA2 install failure.",
    ]

    residual_risks = [
        "Existing Modal image may lack flash-attn and/or xllm_extension until "
        "an authorized ≤$5 install pass.",
        "FA2 wheel must match torch 2.6.0+cu124 / cp312 (or image Python) ABI; "
        "otherwise source build needs CUDA toolkit on the image.",
        "xllm_extension CUDA compile remains the larger residual under "
        "the build cap.",
        "Stock load_native_model wiring still requires validation after install.",
    ]

    # Evidence classes: local CPU import failure is recorded but not dispositive.
    modal_plausible = True  # based on pins + GPU class; not proven by paid build

    verdict = {
        "status": "plausibly_feasible_on_modal_pending_authorized_install",
        "local_cpu_infeasibility_is_not_dispositive": True,
        "local_host_feasible": local["stock_xllm_fa2_feasible_on_this_host"],
        "modal_target_plausible": modal_plausible,
        "fa3_compilation_forbidden": True,
        "paid_build_executed": False,
        "selected_for_execution_until_install": (
            "independent_sdpa_flash_fallback_with_documented_limitations"
        ),
        "preferred_if_install_succeeds": "stock_xllm_FA2",
    }

    return {
        "investigation_id": "ITR-01-R1-B-stock-xllm-fa2-modal",
        "modal_target": modal_target,
        "hardware_notes": hardware_notes,
        "residual_risks": residual_risks,
        "local_host_probe": local,
        "local_flash_probe": flash,
        "xllm_deps_meta": {
            "task": deps.get("meta", {}).get("task"),
            "xllm_commit": deps.get("xllm_loop", {}).get("commit"),
            "note": (
                "configs/xllm_dependencies.toml historically pins FA3 for the "
                "stock H100 path; differential path D forbids FA3 and targets "
                "FA2 on L40S instead."
            ),
        },
        "verdict": verdict,
        "ok": True,
    }


def path_c_d_shared_numerical_dependencies() -> dict[str, Any]:
    """Document shared attention-kernel dependencies between paths C and D.

    Call-site independence (CausalAttention vs
    ``references.ref_causal_attention_sdpa_flash``) must **not** be conflated
    with independence from the underlying FLASH kernel.
    """
    return {
        "doc_id": "ITR-01-R1-B-path-C-D-shared-kernels",
        "call_site_independence": {
            "path_C": "routerinterp.runtime.attention.CausalAttention",
            "path_D_fallback": (
                "routerinterp.runtime.references.ref_causal_attention_sdpa_flash"
            ),
            "same_python_call_site": False,
            "path_C_is_not_path_D": True,
        },
        "shared_when_both_use_sdpa_flash": {
            "api": "torch.nn.functional.scaled_dot_product_attention",
            "backend_enforcement": "SDPBackend.FLASH_ATTENTION",
            "kernel_independence": False,
            "claim_forbidden": (
                "Do not claim independence from the underlying attention kernel "
                "when path C and path-D fallback both execute SDPA FLASH."
            ),
        },
        "stock_path_D_if_installed": {
            "attention": "xLLM flash.py FA2 (flash-attn package)",
            "may_differ_from_path_C_sdpa": True,
            "still_not_bit_proof_vs_GroupRMSNorm_mgmm_without_extension": True,
        },
        "rmsnorm": {
            "path_C": "GroupRMSNorm kernel_param_dtype",
            "path_D_fallback": "references.ref_rmsnorm_affine",
            "formula_aligned": True,
            "cuda_kernel_bit_equality_unproven": True,
        },
        "ok": True,
    }
