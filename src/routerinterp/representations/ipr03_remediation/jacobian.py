"""Routing-Jacobian positive-control direction.

The scalar is the mean target-expert sigmoid router score on the registered
measurement window at the subsequent recurrent iteration. The gradient is
taken through reinjection and the intervening recurrent computation.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch import Tensor

from routerinterp.execution.budget import PreflightError
from routerinterp.instrumentation.geometry import assert_intervention_window
from routerinterp.representations.ipr03_remediation.spec import (
    INTERVENTION_ITERATION,
    MEASUREMENT_ITERATION,
)
from routerinterp.runtime.huginn import HuginnMinimal, hashed_normal_state


def _unit(vector: np.ndarray) -> np.ndarray:
    flat = np.asarray(vector, dtype=np.float64).reshape(-1)
    norm = math.sqrt(math.fsum(float(v) * float(v) for v in flat))
    if norm == 0.0:
        raise PreflightError("routing Jacobian has zero norm")
    return flat / norm


def _token_batch(tokens: Any, device: torch.device) -> Tensor:
    tok = torch.as_tensor(tokens, device=device)
    if tok.ndim == 1:
        tok = tok.unsqueeze(0)
    if tok.ndim != 2 or int(tok.shape[0]) != 1:
        raise PreflightError("Jacobian construction requires batch size 1")
    return tok.long()


def measurement_layers(model: HuginnMinimal) -> tuple[int, ...]:
    window = assert_intervention_window(
        model, intervention_iteration=INTERVENTION_ITERATION
    )
    return tuple(int(x) for x in window["primary_measurement_layers"])


def _run_to_intervention_site(
    model: HuginnMinimal,
    tokens: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    hidden = model.embed(tokens)
    seq_len = int(tokens.shape[1])
    freqs = model.rope.get_freqs_cis(0, seq_len, hidden.device)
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
    for iteration in range(INTERVENTION_ITERATION + 1):
        state = model._recur(
            state,
            input_embeds,
            freqs,
            iteration=iteration,
        )
    return state, input_embeds, freqs


def routing_score_scalar(
    routing: dict[Any, Any],
    *,
    layers: tuple[int, ...],
    token_position: int,
    target_expert: int,
) -> Tensor:
    values = []
    for layer in layers:
        key = ("recurrent", MEASUREMENT_ITERATION, int(layer))
        if key not in routing:
            raise PreflightError(f"missing measurement routing site {key}")
        logit = routing[key].router_logits[0, token_position, int(target_expert)]
        values.append(torch.sigmoid(logit.float()))
    return torch.stack(values).mean()


def prompt_routing_jacobian(
    model: HuginnMinimal,
    tokens: Any,
    *,
    target_expert: int,
    token_position: int | None = None,
) -> dict[str, Any]:
    """Gradient of post-reinjection target routing score at the intervention site."""
    device = next(model.parameters()).device
    tok = _token_batch(tokens, device)
    pos = int(tok.shape[1] - 1 if token_position is None else token_position)
    layers = measurement_layers(model)
    with torch.no_grad():
        carried, input_embeds, freqs = _run_to_intervention_site(model, tok)
    site = carried[0, pos, :].detach().clone().requires_grad_(True)
    state = carried.detach().clone()
    state[0, pos, :] = site
    routing: dict[Any, Any] = {}
    state = model._recur(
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
    gradient = site.grad.detach().float().cpu().numpy().astype(np.float64)
    return {
        "ok": True,
        "scalar": "mean_target_expert_sigmoid_router_score",
        "accounts_for_reinjection": True,
        "accounts_for_subsequent_recurrent_computation": True,
        "measurement_iteration": MEASUREMENT_ITERATION,
        "measurement_layers": list(layers),
        "token_position": pos,
        "target_expert": int(target_expert),
        "scalar_value": float(scalar.detach().cpu()),
        "gradient": gradient,
        "gradient_norm": float(np.linalg.norm(gradient)),
        "direction": _unit(gradient),
        "carried_state_norm": float(torch.linalg.vector_norm(carried[0, pos]).cpu()),
    }


def construct_routing_jacobian_direction(
    model: HuginnMinimal,
    token_batches: list[Any],
    *,
    target_expert: int,
) -> dict[str, Any]:
    if not token_batches:
        raise PreflightError("Jacobian construction requires construction prompts")
    rows = [
        prompt_routing_jacobian(model, tokens, target_expert=target_expert)
        for tokens in token_batches
    ]
    stacked = np.stack([row["gradient"] for row in rows], axis=0)
    mean_gradient = stacked.mean(axis=0)
    direction = _unit(mean_gradient)
    return {
        "ok": True,
        "n_construction_prompts": len(rows),
        "target_expert": int(target_expert),
        "aggregation": "mean_prompt_jacobian_then_unit_normalize",
        "direction": direction,
        "mean_gradient_norm": float(np.linalg.norm(mean_gradient)),
        "prompt_gradient_norms": [row["gradient_norm"] for row in rows],
        "prompt_scalar_values": [row["scalar_value"] for row in rows],
        "construction_uses_evaluation_prompts": False,
        "scalar": rows[0]["scalar"],
        "accounts_for_reinjection": True,
        "accounts_for_subsequent_recurrent_computation": True,
    }


def finite_difference_directional_derivative(
    model: HuginnMinimal,
    tokens: Any,
    direction: np.ndarray,
    *,
    target_expert: int,
    epsilon: float = 1e-3,
) -> dict[str, Any]:
    """Central difference of the routing-score scalar along a unit direction."""
    device = next(model.parameters()).device
    tok = _token_batch(tokens, device)
    pos = int(tok.shape[1] - 1)
    layers = measurement_layers(model)
    unit = torch.as_tensor(_unit(direction), device=device, dtype=torch.float32)

    def score(delta: Tensor) -> float:
        with torch.no_grad():
            carried, input_embeds, freqs = _run_to_intervention_site(model, tok)
            state = carried.clone()
            state[0, pos, :] = state[0, pos, :] + delta.to(dtype=state.dtype)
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
            return float(scalar.cpu())

    plus = score(float(epsilon) * unit)
    minus = score(-float(epsilon) * unit)
    derivative = (plus - minus) / (2.0 * float(epsilon))
    return {
        "ok": True,
        "epsilon": float(epsilon),
        "plus": plus,
        "minus": minus,
        "directional_derivative": derivative,
    }
