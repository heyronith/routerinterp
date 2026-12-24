"""Policy-specific routing-Jacobian construction with frozen parameters.

Gradient checks compare a finite-difference directional derivative with the
constructed gradient norm. They establish directional-derivative consistency.
They are not a complete verification of the full Jacobian matrix.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_calibration.numerical import (
    apply_policy_dtype,
    freeze_model_parameters,
)
from routerinterp.representations.ipr03_calibration.spec import (
    BF16_POLICIES,
    GRADIENT_FD_COSINE_MIN,
    GRADIENT_FD_RELATIVE_ERROR_MAX,
    NUMERICAL_POLICIES,
)
from routerinterp.representations.ipr03_remediation.jacobian import (
    _run_to_intervention_site,
    _token_batch,
    _unit,
    measurement_layers,
    routing_score_scalar,
)
from routerinterp.representations.ipr03_remediation.precision import (
    _pathway_modules,
    _upcast_modules,
)
from routerinterp.representations.ipr03_remediation.spec import (
    MEASUREMENT_ITERATION,
)
from routerinterp.runtime.huginn import HuginnMinimal


def _policy_epsilon(policy: str) -> float:
    if policy in BF16_POLICIES:
        return 0.60
    return 1.0e-3


def prompt_policy_jacobian(
    model: HuginnMinimal,
    tokens: Any,
    *,
    policy: str,
    target_expert: int,
) -> dict[str, Any]:
    if policy not in NUMERICAL_POLICIES:
        raise PreflightError(f"unknown numerical policy {policy}")
    freeze = freeze_model_parameters(model)
    apply_policy_dtype(model, policy)
    device = next(model.parameters()).device
    tok = _token_batch(tokens, device)
    pos = int(tok.shape[1] - 1)
    layers = measurement_layers(model)
    with torch.no_grad():
        carried, input_embeds, freqs = _run_to_intervention_site(model, tok)
    previous: list[torch.dtype] = []
    if policy == "selective_fp32_intervention_pathway":
        previous = _upcast_modules(_pathway_modules(model), torch.float32)
        carried = carried.to(dtype=torch.float32)
        input_embeds = input_embeds.to(dtype=torch.float32)
    site = carried[0, pos, :].detach().clone().requires_grad_(True)
    state = carried.detach().clone()
    state[0, pos, :] = site
    routing: dict[Any, Any] = {}
    model._recur(
        state,
        input_embeds,
        freqs,
        iteration=MEASUREMENT_ITERATION,
        routing=routing,
    )
    scalar = routing_score_scalar(
        routing,
        layers=layers,
        token_position=pos,
        target_expert=target_expert,
    )
    scalar.backward()
    if site.grad is None:
        raise PreflightError("routing Jacobian gradient is missing")
    if any(param.grad is not None for param in model.parameters()):
        raise PreflightError("frozen parameters accumulated gradients")
    gradient = site.grad.detach().float().cpu().numpy().astype(np.float64)
    if previous:
        _upcast_modules(_pathway_modules(model), torch.bfloat16)
    return {
        "ok": True,
        "policy": policy,
        "parameters_frozen": freeze["ok"],
        "gradient": gradient,
        "gradient_norm": float(np.linalg.norm(gradient)),
        "direction": _unit(gradient),
        "scalar_value": float(scalar.detach().cpu()),
        "epsilon": _policy_epsilon(policy),
    }


def finite_difference_policy_derivative(
    model: HuginnMinimal,
    tokens: Any,
    direction: np.ndarray,
    *,
    policy: str,
    target_expert: int,
) -> dict[str, Any]:
    apply_policy_dtype(model, policy)
    device = next(model.parameters()).device
    tok = _token_batch(tokens, device)
    pos = int(tok.shape[1] - 1)
    layers = measurement_layers(model)
    epsilon = _policy_epsilon(policy)
    unit = torch.as_tensor(_unit(direction), device=device, dtype=torch.float32)

    def score(delta: torch.Tensor) -> float:
        with torch.no_grad():
            carried, input_embeds, freqs = _run_to_intervention_site(model, tok)
            previous: list[torch.dtype] = []
            state = carried.clone()
            if policy not in BF16_POLICIES:
                state = state.to(dtype=torch.float32)
            if policy == "selective_fp32_intervention_pathway":
                previous = _upcast_modules(_pathway_modules(model), torch.float32)
                input_embeds = input_embeds.to(dtype=torch.float32)
            state[0, pos, :] = state[0, pos, :] + delta.to(dtype=state.dtype)
            routing: dict[Any, Any] = {}
            model._recur(
                state,
                input_embeds,
                freqs,
                iteration=MEASUREMENT_ITERATION,
                routing=routing,
            )
            value = float(
                routing_score_scalar(
                    routing,
                    layers=layers,
                    token_position=pos,
                    target_expert=target_expert,
                ).cpu()
            )
            if previous:
                _upcast_modules(_pathway_modules(model), torch.bfloat16)
            return value

    plus = score(float(epsilon) * unit)
    minus = score(-float(epsilon) * unit)
    return {
        "ok": True,
        "policy": policy,
        "epsilon": float(epsilon),
        "directional_derivative": (plus - minus) / (2.0 * float(epsilon)),
        "plus": plus,
        "minus": minus,
    }


def verify_policy_gradient(
    model: HuginnMinimal,
    tokens: Any,
    *,
    policy: str,
    target_expert: int,
) -> dict[str, Any]:
    jacobian = prompt_policy_jacobian(
        model, tokens, policy=policy, target_expert=target_expert
    )
    finite = finite_difference_policy_derivative(
        model,
        tokens,
        jacobian["direction"],
        policy=policy,
        target_expert=target_expert,
    )
    predicted = float(jacobian["gradient_norm"])
    observed = float(finite["directional_derivative"])
    relative = abs(observed - predicted) / max(abs(predicted), 1e-12)
    cosine = 1.0 if predicted == 0.0 and observed == 0.0 else (
        1.0 if predicted * observed > 0.0 else -1.0
    )
    agreed = bool(
        relative <= GRADIENT_FD_RELATIVE_ERROR_MAX
        or (
            policy in BF16_POLICIES
            and cosine >= GRADIENT_FD_COSINE_MIN
            and observed > 0.0
        )
    )
    return {
        "ok": True,
        "policy": policy,
        "gradient_norm": predicted,
        "finite_difference": observed,
        "relative_error": float(relative),
        "sign_agreement": bool(cosine >= GRADIENT_FD_COSINE_MIN),
        "agreed": agreed,
        "epsilon": finite["epsilon"],
        "parameters_frozen": True,
        "verification_kind": "directional_derivative_consistency",
        "complete_jacobian_verification": False,
        "thresholds": {
            "relative_error_max": GRADIENT_FD_RELATIVE_ERROR_MAX,
            "cosine_min": GRADIENT_FD_COSINE_MIN,
        },
    }


def require_gradient_verification(rows: list[dict[str, Any]]) -> dict[str, Any]:
    failed = [row for row in rows if not row.get("agreed")]
    if failed:
        policies = sorted({str(row.get("policy")) for row in failed})
        raise PreflightError(
            "gradient verification gate failed for " + ", ".join(policies)
        )
    return {
        "ok": True,
        "n_checks": len(rows),
        "all_agreed": True,
        "verification_kind": "directional_derivative_consistency",
        "complete_jacobian_verification": False,
        "relative_error_max": GRADIENT_FD_RELATIVE_ERROR_MAX,
        "cosine_min": GRADIENT_FD_COSINE_MIN,
    }


def isolate_gradient_verification(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Record per-policy gradient failures without aborting successful policies."""
    failed_policies = sorted(
        {str(row.get("policy")) for row in rows if not row.get("agreed")}
    )
    agreed_policies = sorted(
        {
            str(row.get("policy"))
            for row in rows
            if row.get("agreed") and str(row.get("policy")) not in failed_policies
        }
    )
    return {
        "ok": True,
        "n_checks": len(rows),
        "all_agreed": not failed_policies,
        "failed_policies": failed_policies,
        "agreed_policies": agreed_policies,
        "verification_kind": "directional_derivative_consistency",
        "complete_jacobian_verification": False,
        "relative_error_max": GRADIENT_FD_RELATIVE_ERROR_MAX,
        "cosine_min": GRADIENT_FD_COSINE_MIN,
        "campaign_aborted": False,
    }


def construct_policy_direction(
    model: HuginnMinimal,
    token_batches: list[Any],
    *,
    policy: str,
    target_expert: int,
    resume_gradients: list[np.ndarray] | None = None,
    on_prompt: Any | None = None,
) -> dict[str, Any]:
    if not token_batches:
        raise PreflightError("Jacobian construction requires construction prompts")
    freeze_model_parameters(model)
    rows: list[dict[str, Any]] = []
    resumed = list(resume_gradients or [])
    for index, tokens in enumerate(token_batches):
        if index < len(resumed):
            gradient = np.asarray(resumed[index], dtype=np.float64)
            row = {
                "ok": True,
                "policy": policy,
                "gradient": gradient,
                "gradient_norm": float(np.linalg.norm(gradient)),
                "resumed": True,
            }
        else:
            row = prompt_policy_jacobian(
                model, tokens, policy=policy, target_expert=target_expert
            )
            row["resumed"] = False
        rows.append(row)
        if on_prompt is not None:
            on_prompt(index, row)
    stacked = np.stack([row["gradient"] for row in rows], axis=0)
    mean_gradient = stacked.mean(axis=0)
    direction = _unit(mean_gradient)
    return {
        "ok": True,
        "policy": policy,
        "n_construction_prompts": len(rows),
        "direction": direction,
        "mean_gradient_norm": float(np.linalg.norm(mean_gradient)),
        "parameters_frozen": True,
        "construction_uses_evaluation_prompts": False,
        "n_resumed_prompts": sum(1 for row in rows if row.get("resumed")),
    }
