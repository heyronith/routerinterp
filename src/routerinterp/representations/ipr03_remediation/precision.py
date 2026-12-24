"""Compare BF16, selective FP32 and full FP32 numerical policies."""

from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np
import torch
from torch import nn

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r2.bf16_realization import (
    realized_bf16_perturbation,
)
from routerinterp.representations.ipr03_remediation.jacobian import (
    measurement_layers,
)
from routerinterp.representations.ipr03_remediation.spec import (
    INTERVENTION_ITERATION,
    L40S_MEMORY_GIB,
    MEASUREMENT_ITERATION,
    NUMERICAL_POLICIES,
    PRETRAINED_BF16_WEIGHT_GIB,
    REALIZED_COSINE_MIN,
    REALIZED_NORM_RATIO_MIN,
)
from routerinterp.runtime.huginn import HuginnMinimal, hashed_normal_state


def realized_fp32_perturbation(
    original_state: Any,
    requested_delta: Any,
) -> dict[str, Any]:
    orig = torch.as_tensor(original_state, dtype=torch.float32).reshape(-1)
    req = torch.as_tensor(requested_delta, dtype=torch.float32).reshape(-1)
    realized = ((orig + req) - orig).detach().cpu().numpy().astype(np.float64)
    req_np = req.detach().cpu().numpy().astype(np.float64)
    req_n = float(np.linalg.norm(req_np))
    real_n = float(np.linalg.norm(realized))
    ratio = real_n / req_n if req_n > 0 else 0.0
    cosine = (
        float(np.dot(req_np, realized) / (req_n * real_n))
        if req_n > 0 and real_n > 0
        else 0.0
    )
    return {
        "backend": "torch_float32",
        "requested_norm": req_n,
        "realized_norm": real_n,
        "realized_over_requested": ratio,
        "directional_cosine": cosine,
        "accepted_dose": bool(
            ratio >= REALIZED_NORM_RATIO_MIN and cosine >= REALIZED_COSINE_MIN
        ),
    }


def compare_site_fidelity(
    states: list[np.ndarray],
    direction: np.ndarray,
    doses: list[float],
) -> dict[str, Any]:
    unit = np.asarray(direction, dtype=np.float64).reshape(-1)
    unit = unit / float(np.linalg.norm(unit))
    rows = []
    for dose in doses:
        bf16_rows = []
        fp32_rows = []
        for state in states:
            delta = unit * float(dose)
            bf16 = realized_bf16_perturbation(state, delta)
            fp32 = realized_fp32_perturbation(state, delta)
            bf16.pop("realized_vector", None)
            bf16_rows.append(bf16)
            fp32_rows.append(fp32)
        rows.append(
            {
                "dose": float(dose),
                "bf16_all_accepted": all(item["accepted_dose"] for item in bf16_rows),
                "fp32_all_accepted": all(item["accepted_dose"] for item in fp32_rows),
                "bf16_min_cosine": min(
                    float(item["directional_cosine"]) for item in bf16_rows
                ),
                "fp32_min_cosine": min(
                    float(item["directional_cosine"]) for item in fp32_rows
                ),
                "bf16_min_ratio": min(
                    float(item["realized_over_requested"]) for item in bf16_rows
                ),
                "fp32_min_ratio": min(
                    float(item["realized_over_requested"]) for item in fp32_rows
                ),
            }
        )
    return {
        "ok": True,
        "n_states": len(states),
        "doses": rows,
        "note": (
            "Site fidelity is necessary and insufficient for a numerical-policy "
            "decision. Routing effects are not used."
        ),
    }


def cast_real_floating_tensors(module: nn.Module, dtype: torch.dtype) -> None:
    """Cast real floating tensors and leave complex RoPE tables unchanged."""
    for submodule in module.modules():
        for param in submodule.parameters(recurse=False):
            if param.is_floating_point() and not param.is_complex():
                param.data = param.data.to(dtype=dtype)
        for name, buffer in submodule.named_buffers(recurse=False):
            if (
                torch.is_tensor(buffer)
                and buffer.is_floating_point()
                and not buffer.is_complex()
            ):
                setattr(submodule, name, buffer.to(dtype=dtype))


def _upcast_modules(modules: list[nn.Module], dtype: torch.dtype) -> list[torch.dtype]:
    previous = []
    for module in modules:
        params = [
            param
            for param in module.parameters()
            if param.is_floating_point() and not param.is_complex()
        ]
        previous.append(params[0].dtype if params else dtype)
        cast_real_floating_tensors(module, dtype)
    return previous


def _pathway_modules(model: HuginnMinimal) -> list[nn.Module]:
    modules: list[nn.Module] = [model.input_injection]
    for index in range(model.cfg.loop_start_layer, model.cfg.loop_end_layer):
        modules.append(model.layers[index])
    return modules


def _dense_profile(
    routing: dict[Any, Any],
    *,
    layers: tuple[int, ...],
    token_position: int,
    n_experts: int,
) -> np.ndarray:
    found = []
    for layer in layers:
        trace = routing[("recurrent", MEASUREMENT_ITERATION, int(layer))]
        indices = trace.indices[0, token_position].detach().cpu().numpy()
        scores = trace.scores[0, token_position].detach().float().cpu().numpy()
        vec = np.zeros(n_experts, dtype=np.float64)
        for expert, score in zip(indices.reshape(-1), scores.reshape(-1), strict=True):
            vec[int(expert)] = float(score)
        found.append(vec)
    return np.stack(found, axis=0)


def _selection_margins(
    routing: dict[Any, Any],
    *,
    layers: tuple[int, ...],
    token_position: int,
) -> list[float]:
    margins = []
    for layer in layers:
        logits = (
            routing[("recurrent", MEASUREMENT_ITERATION, int(layer))]
            .router_logits[0, token_position]
            .detach()
            .float()
            .cpu()
            .numpy()
        )
        order = np.argsort(-logits)
        margins.append(float(logits[order[1]] - logits[order[2]]))
    return margins


def run_policy_forward(
    model: HuginnMinimal,
    tokens: Any,
    *,
    policy: str,
    delta: np.ndarray | None = None,
) -> dict[str, Any]:
    from routerinterp.representations.ipr03_calibration.spec import BF16_POLICIES
    from routerinterp.representations.ipr03_calibration.spec import (
        NUMERICAL_POLICIES as CALIBRATION_POLICIES,
    )

    allowed = set(NUMERICAL_POLICIES) | set(CALIBRATION_POLICIES)
    if policy not in allowed:
        raise PreflightError(f"unknown numerical policy {policy}")
    device = next(model.parameters()).device
    tok = torch.as_tensor(tokens, device=device)
    if tok.ndim == 1:
        tok = tok.unsqueeze(0)
    layers = measurement_layers(model)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    started = time.perf_counter()
    snapshot = getattr(model, "_ipr03_authenticated_snapshot", None)
    if snapshot:
        current = dict(model.named_parameters())
        current.update(
            {
                name: tensor
                for name, tensor in model.named_buffers()
                if name in model.state_dict()
            }
        )
        for name, tensor in snapshot.items():
            target = current.get(name)
            if target is None:
                raise PreflightError(f"authenticated tensor missing from model: {name}")
            target.data = tensor.to(device=target.device, dtype=tensor.dtype)
    if policy == "full_fp32":
        cast_real_floating_tensors(model, torch.float32)
    else:
        cast_real_floating_tensors(model, torch.bfloat16)
    if policy in CALIBRATION_POLICIES:
        from routerinterp.representations.ipr03_calibration.numerical import (
            apply_policy_attention,
        )

        apply_policy_attention(model, policy)
    hidden = model.embed(tok.long())
    freqs = model.rope.get_freqs_cis(0, int(tok.shape[1]), hidden.device)
    hidden = model._run_layers(
        range(model.cfg.loop_start_layer),
        hidden,
        freqs,
        stage="prelude",
        iteration=0,
    )
    input_embeds = hidden
    state = hashed_normal_state(
        input_embeds,
        model_dim=model.cfg.model_dim,
        identical_batch_init=True,
    )
    routing: dict[Any, Any] = {}
    for iteration in range(INTERVENTION_ITERATION + 1):
        state = model._recur(
            state,
            input_embeds,
            freqs,
            iteration=iteration,
            routing=routing,
        )
    pos = int(tok.shape[1] - 1)
    pre = state[0, pos, :].detach().clone()
    previous: list[torch.dtype] = []
    if delta is not None:
        requested = torch.as_tensor(delta, device=device)
        if policy in BF16_POLICIES or policy == "bf16_incumbent":
            state = state.clone()
            state[0, pos, :] = state[0, pos, :] + requested.to(dtype=state.dtype)
        else:
            state = state.to(dtype=torch.float32).clone()
            state[0, pos, :] = state[0, pos, :] + requested.to(dtype=torch.float32)
            if policy == "selective_fp32_intervention_pathway":
                previous = _upcast_modules(
                    _pathway_modules(model), torch.float32
                )
                input_embeds = input_embeds.to(dtype=torch.float32)
    else:
        if policy == "selective_fp32_intervention_pathway":
            previous = _upcast_modules(_pathway_modules(model), torch.float32)
            state = state.to(dtype=torch.float32)
            input_embeds = input_embeds.to(dtype=torch.float32)
    post = state[0, pos, :].detach().float().cpu().numpy()
    peak_parameter_bytes = int(
        sum(p.numel() * p.element_size() for p in model.parameters())
    )
    state = model._recur(
        state,
        input_embeds,
        freqs,
        iteration=MEASUREMENT_ITERATION,
        routing=routing,
    )
    if previous:
        _upcast_modules(_pathway_modules(model), torch.bfloat16)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    profile = _dense_profile(
        routing,
        layers=layers,
        token_position=pos,
        n_experts=int(model.cfg.num_experts),
    )
    realized = post - pre.float().cpu().numpy()
    req = (
        np.zeros_like(realized)
        if delta is None
        else np.asarray(delta, dtype=np.float64).reshape(-1)
    )
    req_n = float(np.linalg.norm(req))
    real_n = float(np.linalg.norm(realized))
    cosine = (
        float(np.dot(req, realized) / (req_n * real_n))
        if req_n > 0 and real_n > 0
        else None
    )
    param_bytes = int(
        sum(p.numel() * p.element_size() for p in model.parameters())
    )
    return {
        "policy": policy,
        "elapsed_seconds": elapsed,
        "parameter_bytes": peak_parameter_bytes,
        "parameter_bytes_after_restore": param_bytes,
        "carried_state": pre.float().cpu().numpy().astype(np.float64),
        "routing_profile": profile,
        "mean_selection_margin": float(
            np.mean(
                _selection_margins(
                    routing, layers=layers, token_position=pos
                )
            )
        ),
        "selection_margins": _selection_margins(
            routing, layers=layers, token_position=pos
        ),
        "realized_norm": real_n,
        "realized_over_requested": (real_n / req_n) if req_n > 0 else None,
        "directional_cosine": cosine,
    }


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    left = np.asarray(a, dtype=np.float64).reshape(-1)
    right = np.asarray(b, dtype=np.float64).reshape(-1)
    denom = float(np.linalg.norm(left) * np.linalg.norm(right))
    return float(np.dot(left, right) / denom) if denom else 0.0


def _tvd(a: np.ndarray, b: np.ndarray) -> float:
    return float(0.5 * np.abs(np.asarray(a) - np.asarray(b)).sum() / a.shape[0])


def compare_policies_on_fixture(
    model: HuginnMinimal,
    token_batches: list[Any],
    direction: np.ndarray,
    *,
    dose: float,
) -> dict[str, Any]:
    """Fixture-only comparison. Not pretrained evidence and not a policy choice."""
    baseline_model = copy.deepcopy(model)
    rows = []
    for tokens in token_batches:
        baseline = {}
        for policy in NUMERICAL_POLICIES:
            working = copy.deepcopy(baseline_model)
            baseline[policy] = run_policy_forward(
                working, tokens, policy=policy, delta=None
            )
        intervened = {}
        delta = np.asarray(direction, dtype=np.float64) * float(dose)
        for policy in NUMERICAL_POLICIES:
            working = copy.deepcopy(baseline_model)
            intervened[policy] = run_policy_forward(
                working, tokens, policy=policy, delta=delta
            )
        bf16 = baseline["bf16_incumbent"]
        policy_rows = {}
        for policy in NUMERICAL_POLICIES:
            current = baseline[policy]
            policy_rows[policy] = {
                "baseline_state_cosine_vs_bf16": _cosine(
                    current["carried_state"], bf16["carried_state"]
                ),
                "baseline_routing_tvd_vs_bf16": _tvd(
                    current["routing_profile"], bf16["routing_profile"]
                ),
                "baseline_top2_identity_match_vs_bf16": bool(
                    np.array_equal(
                        current["routing_profile"] > 0, bf16["routing_profile"] > 0
                    )
                ),
                "mean_selection_margin": float(np.mean(current["selection_margins"])),
                "runtime_seconds": current["elapsed_seconds"],
                "parameter_bytes": current["parameter_bytes"],
                "intervention_runtime_seconds": intervened[policy]["elapsed_seconds"],
                "intervention_parameter_bytes": intervened[policy]["parameter_bytes"],
                "intervention_cosine": intervened[policy]["directional_cosine"],
                "intervention_ratio": intervened[policy][
                    "realized_over_requested"
                ],
            }
        rows.append(policy_rows)
    summary = {}
    for policy in NUMERICAL_POLICIES:
        summary[policy] = {
            "mean_baseline_state_cosine_vs_bf16": float(
                np.mean([row[policy]["baseline_state_cosine_vs_bf16"] for row in rows])
            ),
            "mean_baseline_routing_tvd_vs_bf16": float(
                np.mean([row[policy]["baseline_routing_tvd_vs_bf16"] for row in rows])
            ),
            "top2_identity_match_rate_vs_bf16": float(
                np.mean(
                    [
                        float(row[policy]["baseline_top2_identity_match_vs_bf16"])
                        for row in rows
                    ]
                )
            ),
            "mean_selection_margin": float(
                np.mean([row[policy]["mean_selection_margin"] for row in rows])
            ),
            "mean_runtime_seconds": float(
                np.mean([row[policy]["runtime_seconds"] for row in rows])
            ),
            "parameter_gib": float(rows[0][policy]["parameter_bytes"] / (1024**3)),
            "mean_intervention_cosine": float(
                np.mean([row[policy]["intervention_cosine"] for row in rows])
            ),
        }
    memory = {
        "l40s_memory_gib": L40S_MEMORY_GIB,
        "pretrained_bf16_weights_gib": PRETRAINED_BF16_WEIGHT_GIB,
        "pretrained_fp32_weights_gib": PRETRAINED_BF16_WEIGHT_GIB * 2.0,
        "bf16_fits_l40s": PRETRAINED_BF16_WEIGHT_GIB < L40S_MEMORY_GIB,
        "fp32_weights_fit_l40s": (PRETRAINED_BF16_WEIGHT_GIB * 2.0) < L40S_MEMORY_GIB,
    }
    return {
        "ok": True,
        "scope": "cpu_fixture_only",
        "pretrained_comparison_executed": False,
        "routing_effects_used_for_policy_selection": False,
        "n_prompts": len(token_batches),
        "dose": float(dose),
        "policies": summary,
        "memory": memory,
        "prompt_rows": rows,
    }
