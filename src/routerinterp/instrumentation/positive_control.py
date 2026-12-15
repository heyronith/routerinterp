"""Executable engineering router-logit positive control (T007-R1).

Independent of the sealed scientific dataset. Deterministic CPU-fixture
execution is authorized in T007-R1; pretrained T008 validation is not.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from routerinterp.architecture.mapping import PRIMARY_ROUTING_MEASUREMENT_LAYERS
from routerinterp.instrumentation.conditions import run_causal_condition
from routerinterp.instrumentation.geometry import assert_intervention_window
from routerinterp.instrumentation.hooks import snapshot_routing
from routerinterp.instrumentation.routing_override import (
    ClampMode,
    verify_targeted_route_reproduction,
)
from routerinterp.runtime.huginn import HuginnMinimal, RoutingIndex
from routerinterp.runtime.moe import RoutingTrace

ENGINEERING_POSITIVE_CONTROL_ID = "T008-eng-router-logit-bias-v1"


def engineering_positive_control_spec(
    model: HuginnMinimal | None = None,
) -> dict[str, Any]:
    """Freeze the engineering control recipe."""
    dim = int(model.cfg.model_dim) if model is not None else 1536
    n_experts = int(model.cfg.num_experts) if model is not None else 25
    if model is not None:
        layers = list(
            assert_intervention_window(model, intervention_iteration=0)[
                "primary_measurement_layers"
            ]
        )
    else:
        layers = list(PRIMARY_ROUTING_MEASUREMENT_LAYERS)
    return {
        "control_id": ENGINEERING_POSITIVE_CONTROL_ID,
        "task_ready_for": "T008",
        "executed_in_t007": False,
        "executable_in_t007_r1_cpu_fixture": True,
        "pretrained_t008_validation_executed": False,
        "kind": "router_logit_bias",
        "description": (
            "Add a fixed bias to a chosen expert’s router logits inside the "
            "primary measurement window of iterations after the intervention "
            "boundary, inducing a detectable routing shift. Validate that "
            "B−C and D−A recover the engineered effect relative to matched "
            "controls before scientific interpretation."
        ),
        "site": {
            "end_of_core_physical_layer": 19,
            "measurement_layers": layers,
            "apply_at": "recurrent_routers_in_measurement_window",
        },
        "parameters": {
            "target_expert_id": 0,
            "logit_bias": 5.0,
            "model_dim_reference": dim,
            "n_experts_reference": n_experts,
            "norm_matched_controls_required": True,
        },
        "detection_requirements": {
            "require_BC_detection": True,
            "require_DA_detection": True,
            "compare_against_matched_random_controls": True,
        },
        "independent_of_scientific_dataset": True,
        "ok": True,
    }


def engineering_representation_delta(
    model: HuginnMinimal,
    *,
    scale: float = 0.1,
    seed: int = 0,
) -> Tensor:
    """Nonzero end-of-core delta for representation-intervention fixture tests."""
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    delta = torch.randn(model.cfg.model_dim, generator=g)
    delta = delta / torch.linalg.vector_norm(delta) * scale
    return delta.to(next(model.parameters()).dtype)


def router_logit_bias_vector(
    *,
    n_experts: int,
    target_expert_id: int,
    logit_bias: float,
    device: torch.device | None = None,
) -> Tensor:
    if target_expert_id < 0 or target_expert_id >= n_experts:
        raise ValueError(
            f"target_expert_id={target_expert_id} out of range for "
            f"n_experts={n_experts}"
        )
    bias = torch.zeros(n_experts, dtype=torch.float32, device=device)
    bias[target_expert_id] = float(logit_bias)
    return bias


def _expert_mass(
    routing: dict[RoutingIndex, RoutingTrace],
    *,
    keys: list[RoutingIndex],
    expert_id: int,
) -> float:
    total = 0.0
    for key in keys:
        tr = routing[key]
        n_experts = int(tr.router_logits.shape[-1])
        full = torch.zeros(
            *tr.indices.shape[:-1],
            n_experts,
            dtype=torch.float32,
            device=tr.scores.device,
        )
        full.scatter_(-1, tr.indices, tr.scores.float())
        total += float(full[..., expert_id].sum().item())
    return total


@torch.inference_mode()
def run_engineering_positive_control(
    model: HuginnMinimal,
    tokens: Tensor,
    *,
    intervention_iteration: int = 0,
    target_expert_id: int | None = None,
    logit_bias: float | None = None,
    clamp_mode: ClampMode = "indices_and_weights",
    control_seed: int = 0,
) -> dict[str, Any]:
    """Execute the router-logit engineering control on a CPU fixture.

    Does **not** run pretrained T008 validation. Uses logit bias on primary
    measurement layers for iterations after ``intervention_iteration``.
    """
    spec = engineering_positive_control_spec(model)
    params = spec["parameters"]
    expert_id = (
        int(params["target_expert_id"])
        if target_expert_id is None
        else int(target_expert_id)
    )
    bias_val = float(params["logit_bias"] if logit_bias is None else logit_bias)
    layers = list(spec["site"]["measurement_layers"])
    bias_vec = router_logit_bias_vector(
        n_experts=model.cfg.num_experts,
        target_expert_id=expert_id,
        logit_bias=bias_val,
        device=tokens.device,
    )
    bias_by_layer = {int(lid): bias_vec for lid in layers}

    a = run_causal_condition(
        model,
        tokens,
        condition="A",
        intervention_iteration=intervention_iteration,
        clamp_layer_ids=layers,
    )
    b = run_causal_condition(
        model,
        tokens,
        condition="B",
        intervention_iteration=intervention_iteration,
        apply_logit_bias=True,
        logit_bias_by_layer=bias_by_layer,
        clamp_layer_ids=layers,
    )
    baseline = snapshot_routing(a.routing)
    replay = snapshot_routing(b.routing)
    c = run_causal_condition(
        model,
        tokens,
        condition="C",
        intervention_iteration=intervention_iteration,
        apply_logit_bias=True,
        logit_bias_by_layer=bias_by_layer,
        clamp_mode=clamp_mode,
        baseline_routing=baseline,
        clamp_layer_ids=layers,
    )
    d = run_causal_condition(
        model,
        tokens,
        condition="D",
        intervention_iteration=intervention_iteration,
        clamp_mode=clamp_mode,
        replay_routing=replay,
        clamp_layer_ids=layers,
    )

    targeted: list[RoutingIndex] = []
    for it in range(intervention_iteration + 1, model.cfg.loop_times):
        for lid in layers:
            targeted.append(("recurrent", it, int(lid)))

    c_repro = verify_targeted_route_reproduction(
        observed=c.routing, source=baseline, targeted_keys=targeted, mode=clamp_mode
    )
    d_repro = verify_targeted_route_reproduction(
        observed=d.routing, source=replay, targeted_keys=targeted, mode=clamp_mode
    )

    mass_a = _expert_mass(a.routing, keys=targeted, expert_id=expert_id)
    mass_b = _expert_mass(b.routing, keys=targeted, expert_id=expert_id)
    mass_c = _expert_mass(c.routing, keys=targeted, expert_id=expert_id)
    mass_d = _expert_mass(d.routing, keys=targeted, expert_id=expert_id)
    bc = mass_b - mass_c
    da = mass_d - mass_a

    # Norm-matched random controls: same L2 bias norm, random expert axis.
    g = torch.Generator(device="cpu")
    g.manual_seed(control_seed)
    random_effects: list[float] = []
    for _ in range(4):
        rid = int(torch.randint(0, model.cfg.num_experts, (1,), generator=g).item())
        if rid == expert_id:
            rid = (rid + 1) % model.cfg.num_experts
        rbias = router_logit_bias_vector(
            n_experts=model.cfg.num_experts,
            target_expert_id=rid,
            logit_bias=bias_val,
            device=tokens.device,
        )
        r_by = {int(lid): rbias for lid in layers}
        rb = run_causal_condition(
            model,
            tokens,
            condition="B",
            intervention_iteration=intervention_iteration,
            apply_logit_bias=True,
            logit_bias_by_layer=r_by,
            clamp_layer_ids=layers,
        )
        random_effects.append(
            _expert_mass(rb.routing, keys=targeted, expert_id=expert_id) - mass_a
        )

    detected_bc = bc > 0.0
    detected_da = da > 0.0
    # Engineered effect on the target expert should exceed random-control mean.
    random_mean = float(sum(random_effects) / max(len(random_effects), 1))
    exceeds_random = (mass_b - mass_a) > random_mean

    ok = (
        c_repro["ok"]
        and d_repro["ok"]
        and detected_bc
        and detected_da
        and exceeds_random
        and mass_b > mass_a
    )
    return {
        "ok": ok,
        "control_id": ENGINEERING_POSITIVE_CONTROL_ID,
        "spec": spec,
        "pretrained_t008_validation_executed": False,
        "cpu_fixture_executed": True,
        "target_expert_id": expert_id,
        "logit_bias": bias_val,
        "measurement_layers": layers,
        "expert_mass": {"A": mass_a, "B": mass_b, "C": mass_c, "D": mass_d},
        "effects": {
            "B_minus_A": mass_b - mass_a,
            "B_minus_C": bc,
            "D_minus_A": da,
            "random_control_mean_B_minus_A_on_target": random_mean,
        },
        "detection": {
            "BC": detected_bc,
            "DA": detected_da,
            "exceeds_random_controls": exceeds_random,
        },
        "route_reproduction": {"C_vs_A": c_repro, "D_vs_B": d_repro},
        "conditions": {"A": a, "B": b, "C": c, "D": d},
    }
