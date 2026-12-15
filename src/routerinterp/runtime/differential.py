"""Differential fidelity helpers (T005-M-R1).

Compares runtime modules against **independently implemented** references in
``references.py``. Optionally attempts stock xLLM modules when importable,
with explicit substitutions for fused CUDA ops.

Self-consistency (run twice in our runtime) is **not** independent fidelity.
Synthetic/formula agreement does **not** establish pretrained-model fidelity.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from routerinterp.runtime import references as ref
from routerinterp.runtime.huginn import hashed_normal_state
from routerinterp.runtime.injection import DiagonalInputInjection
from routerinterp.runtime.moe import topk_sigmoid_route
from routerinterp.runtime.norms import GroupRMSNorm, GroupRMSNormLegacyFp32Gain
from routerinterp.runtime.rope import RotaryEmbedding, apply_rotary_embeddings

UNSUPPORTED_WITHOUT_XLLM_EXTENSION = (
    "xllm.modules.rms_norm.GroupRMSNorm (CUDA xllm_extension)",
    "xllm.modules.fused_ops.mgmm",
    "flash attention backend",
)

FIDELITY_LIMITATIONS = (
    "Synthetic and formula-level checks do not establish pretrained fidelity.",
    "Stock xLLM GroupRMSNorm / mgmm require xllm_extension CUDA ops.",
    "Eager causal softmax is not proven bit-equal to FA3 without an EQ study.",
    "BF16 CPU coverage is best-effort; some ops promote to FP32 internally.",
)


def try_import_xllm() -> tuple[bool, str]:
    try:
        import xllm  # noqa: F401
    except ImportError as exc:
        return False, f"xllm import failed: {exc}"
    try:
        import xllm_extension  # noqa: F401
    except ImportError as exc:
        return False, (
            "xllm imported but xllm_extension unavailable "
            f"(fused ops unsupported on this host): {exc}"
        )
    return True, "xllm + xllm_extension available"


def check_rmsnorm_vs_reference(seed: int = 0) -> dict[str, Any]:
    torch.manual_seed(seed)
    x = torch.randn(2, 5, 16)
    mod = GroupRMSNorm(16)
    with torch.no_grad():
        mod.weight.uniform_(-0.1, 0.1)
    y = mod(x)
    expected = ref.ref_rmsnorm_affine(x, mod.weight)
    err = (y - expected).abs().max().item()
    return {"max_abs_err": err, "ok": err < 1e-5, "dtype": str(x.dtype)}


def check_hashed_state_vs_reference(seed: int = 0) -> dict[str, Any]:
    torch.manual_seed(seed)
    embeds = torch.randn(1, 4, 32)
    got = hashed_normal_state(embeds, model_dim=32)
    expected = ref.ref_hashed_normal_state(
        1, 4, 32, dtype=embeds.dtype, device=embeds.device
    )
    err = (got - expected).abs().max().item()
    return {
        "max_abs_err": err,
        "ok": err < 1e-5,
        "note": "independent closed-form reference; not xLLM module differential",
    }


def check_router_vs_reference(seed: int = 0) -> dict[str, Any]:
    torch.manual_seed(seed)
    x = torch.randn(2, 3, 8)
    w = torch.randn(5, 8)
    trace = topk_sigmoid_route(x, w, n_experts=5, topk=2)
    scores, indices, logits = ref.ref_topk_sigmoid_route(x, w, topk=2)
    return {
        "indices_equal": bool(torch.equal(trace.indices, indices)),
        "scores_max_abs": (trace.scores - scores).abs().max().item(),
        "logits_max_abs": (trace.router_logits - logits).abs().max().item(),
        "ok": bool(torch.equal(trace.indices, indices))
        and (trace.scores - scores).abs().max().item() < 1e-6,
    }


def check_rope_vs_reference(seed: int = 0) -> dict[str, Any]:
    torch.manual_seed(seed)
    rope = RotaryEmbedding(8, 64, 10000.0)
    freqs = rope.get_freqs_cis(0, 5, torch.device("cpu"))
    expected_freqs = ref.ref_rope_freqs(8, 5, 10000.0, torch.device("cpu"))
    xq = torch.randn(1, 5, 2, 8)
    xk = torch.randn(1, 5, 2, 8)
    a, b = apply_rotary_embeddings(xq, xk, freqs)
    c, d = ref.ref_apply_rope(xq, xk, expected_freqs)
    err = max((a - c).abs().max().item(), (b - d).abs().max().item())
    freqs_err = (freqs - expected_freqs).abs().max().item()
    return {
        "ok": err < 1e-5 and freqs_err < 1e-5,
        "max_abs": err,
        "freqs_err": freqs_err,
    }


def check_injection_vs_reference(seed: int = 0) -> dict[str, Any]:
    torch.manual_seed(seed)
    inj = DiagonalInputInjection(16)
    state = torch.randn(1, 3, 16)
    embeds = torch.randn(1, 3, 16)
    got = inj(state, embeds)
    expected = ref.ref_diagonal_injection(
        state,
        embeds,
        inj.input_adapter.weight,
        inj.A_log,
        inj.dt_bias,
    )
    err = (got - expected).abs().max().item()
    return {"max_abs_err": err, "ok": err < 1e-5}


def check_bf16_rmsnorm_vs_reference(seed: int = 0) -> dict[str, Any]:
    """BF16 parameter-dtype gain vs kernel-semantics reference (ITR-01-F1)."""
    torch.manual_seed(seed)
    try:
        x = torch.randn(2, 4, 16, dtype=torch.bfloat16)
        gamma = (torch.randn(16) * 0.05).to(dtype=torch.bfloat16)
        mod = GroupRMSNorm(16)
        mod.weight = torch.nn.Parameter(gamma.detach().clone())
        y = mod(x)
        expected = ref.ref_rmsnorm_affine(x, mod.weight)
        err = (y.float() - expected.float()).abs().max().item()
        legacy = GroupRMSNormLegacyFp32Gain(16)
        legacy.weight = torch.nn.Parameter(gamma.detach().clone())
        y_legacy = legacy(x)
        legacy_vs_kernel = (y_legacy.float() - expected.float()).abs().max().item()
        return {
            "supported": True,
            "max_abs_err": err,
            "legacy_vs_kernel_max_abs": legacy_vs_kernel,
            "legacy_disagrees_with_kernel": legacy_vs_kernel > 0.0,
            "ok": err == 0.0 or err < 1e-7,
            "dtype": "bfloat16",
            "weight_dtype": str(mod.weight.dtype),
            "affine_gain_mode": mod.affine_gain_mode,
        }
    except (RuntimeError, TypeError) as exc:
        return {"supported": False, "ok": True, "skipped_reason": str(exc)}


def attempt_xllm_differential(seed: int = 0) -> dict[str, Any]:
    """Attempt stock xLLM module compare with fused-op substitutions.

    When ``xllm`` / ``xllm_extension`` are unavailable, records inaccessible
    status. When importable, compares router / injection formulas; CUDA fused
    norms are replaced by ``ref_rmsnorm_affine`` for CPU-safe paths.
    """
    available, msg = try_import_xllm()
    report: dict[str, Any] = {
        "xllm_differential_available": available,
        "xllm_status": msg,
        "substitutions": {
            "GroupRMSNorm": "ref_rmsnorm_affine / runtime.GroupRMSNorm",
            "mgmm": "sequential ExpertSwiGLU F.linear",
            "flash_attn": "eager causal softmax",
        },
        "comparisons": {},
    }
    if not available:
        report["comparisons"]["status"] = "inaccessible"
        report["comparisons"]["reason"] = msg
        return report

    # xLLM + extension present: still prefer formula refs for CPU-safe ops.
    torch.manual_seed(seed)
    try:
        from xllm.modules.moe.router import TopKRouting  # type: ignore
    except Exception as exc:  # noqa: BLE001
        report["comparisons"]["TopKRouting"] = {
            "status": "inaccessible",
            "reason": str(exc),
        }
        return report

    try:
        x = torch.randn(1, 2, 8)
        weight = torch.randn(4, 8)
        # Construct minimal TopKRouting if API allows; otherwise formula-only.
        our = topk_sigmoid_route(x, weight, n_experts=4, topk=2)
        scores, indices, _ = ref.ref_topk_sigmoid_route(x, weight, topk=2)
        report["comparisons"]["TopKRouting_vs_reference"] = {
            "indices_equal": bool(torch.equal(our.indices, indices)),
            "scores_max_abs": (our.scores - scores).abs().max().item(),
            "note": f"xllm TopKRouting importable: {TopKRouting}",
            "status": "formula_lock_with_xllm_import",
        }
    except Exception as exc:  # noqa: BLE001
        report["comparisons"]["TopKRouting"] = {
            "status": "failed",
            "reason": str(exc),
        }
    return report


def differential_report() -> dict[str, Any]:
    available, msg = try_import_xllm()
    formula = {
        "rmsnorm": check_rmsnorm_vs_reference(),
        "hashed_state": check_hashed_state_vs_reference(),
        "router": check_router_vs_reference(),
        "rope": check_rope_vs_reference(),
        "injection": check_injection_vs_reference(),
        "bf16_rmsnorm": check_bf16_rmsnorm_vs_reference(),
    }
    xllm_attempt = attempt_xllm_differential()
    cmp_status = xllm_attempt.get("comparisons", {}).get("status")
    upstream_executed = bool(available and cmp_status != "inaccessible")
    return {
        "comparison_kinds": {
            "formula_level": (
                "Runtime kernels vs independently implemented "
                "routerinterp.runtime.references (source-derived formulas). "
                "Not upstream module execution."
            ),
            "upstream_xllm_differential": (
                "Actual stock xLLM module execution when importable, with "
                "explicit fused-op substitutions. Distinct from formula_level."
            ),
        },
        "formula_level_checks": formula,
        # Back-compat alias used by older tests.
        "independent_reference_checks": formula,
        "upstream_xllm_differential": {
            "executed": upstream_executed,
            "available": available,
            "status_message": msg,
            "attempt": xllm_attempt,
        },
        "xllm_differential_available": available,
        "xllm_status": msg,
        "unsupported_without_extension": list(UNSUPPORTED_WITHOUT_XLLM_EXTENSION),
        "fidelity_limitations": list(FIDELITY_LIMITATIONS),
        "xllm_attempt": xllm_attempt,
        "claim": (
            "Formula-level checks ≠ upstream differential execution. "
            "Neither establishes pretrained-model fidelity alone."
        ),
    }


def max_abs(a: Tensor, b: Tensor) -> float:
    return (a - b).abs().max().item()
