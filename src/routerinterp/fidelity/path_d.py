"""Executable path D — independent source-semantics reference (ITR-01-R1-A).

Preferred: stock xLLM ``load_native_model`` + ``xllm_extension`` + FA2 (no FA3).
Fallback: ``independent_forward`` with ``ref_causal_attention_sdpa_flash`` — a
separate call site from path C's ``CausalAttention``. A configuration label or
reuse of path C is not an independent reference.
"""

from __future__ import annotations

import importlib.util
from typing import Any

import torch
from torch import Tensor

from routerinterp.fidelity.independent_forward import (
    IndependentWeightPack,
    independent_forward,
)
from routerinterp.runtime.differential import try_import_xllm
from routerinterp.runtime.flash_backend import flash_attention_probe

XLLM_PIN = "755c7b3a91081fe0f83500eabd53bd2490b8b745"
PATH_D_MODULE = "routerinterp.fidelity.path_d"
PATH_D_ATTN_FN = "routerinterp.runtime.references.ref_causal_attention_sdpa_flash"
PATH_C_ATTN_CLS = "routerinterp.runtime.attention.CausalAttention"


def _spec_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def investigate_stock_xllm_fa2_feasibility() -> dict[str, Any]:
    """Probe stock xLLM + FA2 build feasibility on this host ($0; no build)."""
    xllm_ok, xllm_msg = try_import_xllm()
    flash_attn = _spec_available("flash_attn")
    xllm_spec = _spec_available("xllm")
    ext_spec = _spec_available("xllm_extension")
    flash_probe = flash_attention_probe()

    # FA3 must never be selected for path D.
    fa3_env = __import__("os").environ.get("ENABLE_FLASH_ATTENTION_3", "")
    stock_feasible = bool(xllm_ok and flash_attn and flash_probe["cuda_available"])

    limitations: list[str] = []
    if not xllm_spec:
        limitations.append("xllm package not installed on this host")
    if not ext_spec:
        limitations.append("xllm_extension CUDA ops unavailable")
    if not flash_attn:
        limitations.append("flash_attn (FA2) wheel not installed")
    if not flash_probe["cuda_available"]:
        limitations.append("CUDA unavailable (CPU host / CI)")
    if not flash_probe["flash_attention_available"]:
        limitations.append("PyTorch FLASH_ATTENTION backend unavailable")
    if str(fa3_env).lower() == "true":
        limitations.append(
            "ENABLE_FLASH_ATTENTION_3=true is set; FA3 is forbidden for path D"
        )

    return {
        "preferred_engine": "stock_xllm_load_native_model",
        "xllm_commit": XLLM_PIN,
        "attention": "FA2 via causal_attn_backend=flash (not FA3)",
        "fa3_restart_forbidden": True,
        "build_cap_usd": 5.0,
        "xllm_importable": xllm_spec,
        "xllm_extension_importable": ext_spec,
        "xllm_plus_extension_ok": xllm_ok,
        "xllm_message": xllm_msg,
        "flash_attn_fa2_importable": flash_attn,
        "flash_attention_probe": flash_probe,
        "stock_xllm_fa2_feasible_on_this_host": stock_feasible,
        "selected_engine": (
            "stock_xllm_FA2" if stock_feasible else "independent_sdpa_flash_fallback"
        ),
        "limitations": limitations,
        "path_C_reuse_forbidden": True,
        "ok": True,  # investigation itself succeeded
    }


def path_d_independence_checks() -> dict[str, Any]:
    """Static guarantees that path D is not a path-C label reuse.

    Call-site independence does **not** imply independence from the underlying
    FLASH attention kernel when both paths use SDPA FLASH (documented in
    ``path_c_d_shared_numerical_dependencies``).
    """
    return {
        "path_d_module": PATH_D_MODULE,
        "path_d_attention_fn": PATH_D_ATTN_FN,
        "path_c_attention_cls": PATH_C_ATTN_CLS,
        "same_call_site": False,
        "uses_huginn_minimal_causal_attention": False,
        "uses_independent_forward": True,
        "configuration_label_alone_is_not_independence": True,
        "kernel_independence_from_path_C_sdpa_flash": False,
        "shared_sdpa_flash_kernel_when_fallback": True,
        "ok": PATH_D_ATTN_FN != PATH_C_ATTN_CLS,
    }


@torch.inference_mode()
def path_d_forward(
    tokens: Tensor,
    pack: IndependentWeightPack,
    *,
    return_intermediates: bool = True,
    identical_batch_init: bool = False,
    freeze_expert_identities_after_first_iteration: bool = False,
    force_fallback: bool | None = None,
) -> dict[str, Any]:
    """Execute path D.

    Prefers stock xLLM when feasible; otherwise runs the independent
    SDPA-FLASH reference forward (not path C wiring).
    """
    feasibility = investigate_stock_xllm_fa2_feasibility()
    use_stock = feasibility["stock_xllm_fa2_feasible_on_this_host"]
    if force_fallback is True:
        use_stock = False
    if force_fallback is False and not use_stock:
        raise RuntimeError(
            "stock xLLM+FA2 requested but infeasible on this host: "
            + "; ".join(feasibility["limitations"])
        )

    if use_stock:
        # Stock path requires a full native model handle; weight-pack forwards
        # use the independent fallback. Record explicit non-execution here.
        raise RuntimeError(
            "stock xLLM+FA2 is feasible but weight-pack stock execution is not "
            "wired in this $0 readiness task; use force_fallback=True for the "
            "independent SDPA-FLASH path-D forward, or authorize a stock build."
        )

    out = independent_forward(
        tokens,
        pack,
        return_intermediates=return_intermediates,
        freeze_expert_identities_after_first_iteration=(
            freeze_expert_identities_after_first_iteration
        ),
        attention_backend="sdpa_flash",
        identical_batch_init=identical_batch_init,
    )
    out["path_id"] = "D"
    out["engine"] = "independent_sdpa_flash_fallback"
    out["stock_feasibility"] = feasibility
    out["independence"] = path_d_independence_checks()
    out["uses_path_c_causal_attention"] = False
    return out


def path_d_eager_cpu_forward(
    tokens: Tensor,
    pack: IndependentWeightPack,
    *,
    return_intermediates: bool = True,
    identical_batch_init: bool = False,
) -> dict[str, Any]:
    """CPU-testable path-D *structure* with eager attention (not FLASH).

    FLASH remains fail-closed on hosts without CUDA flash. This helper exercises
    the independent_forward wiring and 112-site routing collection without
    claiming FLASH execution. Production path D must use ``path_d_forward``.
    """
    out = independent_forward(
        tokens,
        pack,
        return_intermediates=return_intermediates,
        attention_backend="eager",
        identical_batch_init=identical_batch_init,
    )
    out["path_id"] = "D"
    out["engine"] = "independent_eager_cpu_structure_only"
    out["flash_required_for_production_path_d"] = True
    out["uses_path_c_causal_attention"] = False
    out["independence"] = path_d_independence_checks()
    return out
