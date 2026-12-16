"""Executable engineering router-logit positive control (T007-R2).

Independent of the sealed scientific dataset. Deterministic CPU-fixture
execution is authorized; pretrained T008 validation is not.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from routerinterp.architecture.mapping import PRIMARY_ROUTING_MEASUREMENT_LAYERS
from routerinterp.instrumentation.conditions import run_causal_condition
from routerinterp.instrumentation.execution_flags import execution_flags_for_model
from routerinterp.instrumentation.geometry import assert_intervention_window
from routerinterp.instrumentation.hooks import snapshot_routing
from routerinterp.instrumentation.routing_override import (
    ClampMode,
    verify_targeted_route_reproduction,
)
from routerinterp.runtime.huginn import HuginnMinimal, RoutingIndex
from routerinterp.runtime.moe import RoutingTrace

ENGINEERING_POSITIVE_CONTROL_ID = "T008-eng-router-logit-bias-v1"

# Quantitative T008 acceptance criteria (pretrained execution not run in T007-R2).
T008_ACCEPTANCE_CRITERIA: dict[str, Any] = {
    "control_id": ENGINEERING_POSITIVE_CONTROL_ID,
    "clamp_mode_primary": "indices_and_weights",
    "require_AC_hidden_state_identity": True,
    "require_BD_hidden_state_identity": True,
    "require_AC_logits_identity": True,
    "require_BD_logits_identity": True,
    "downstream_representation_effect": {
        "metric": "max_abs_end_of_core_hidden_delta",
        "B_minus_C_min": 1e-6,
        "D_minus_A_min": 1e-6,
        "zero_bias_max_abs": 0.0,
    },
    "expert_mass_effect": {
        "B_minus_C_min": 0.0,
        "D_minus_A_min": 0.0,
        "require_exceed_random_controls": True,
    },
    "zero_bias_negative_control_required": True,
    "pretrained_execution_authorized_in_t007_r2": False,
}


def engineering_positive_control_spec(
    model: HuginnMinimal | None = None,
) -> dict[str, Any]:
    """Freeze the predetermined engineering control recipe (unchanged id/params)."""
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
        "executable_in_t007_r2_cpu_fixture": True,
        **execution_flags_for_model(model, executed=model is None),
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
            "require_downstream_hidden_state_effect": True,
            "require_AC_clean_reproduction": True,
            "require_BD_engineered_reproduction": True,
            "require_zero_bias_negative_control": True,
        },
        "t008_acceptance_criteria": dict(T008_ACCEPTANCE_CRITERIA),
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


def _max_abs_state_delta(
    left: dict[int, Tensor],
    right: dict[int, Tensor],
) -> float:
    if set(left) != set(right):
        raise ValueError("end_of_core key mismatch in state delta")
    err = 0.0
    for key in left:
        err = max(
            err,
            float((left[key].float() - right[key].float()).abs().max().item()),
        )
    return err


def _max_abs_traj_delta(
    left: dict[RoutingIndex, Tensor],
    right: dict[RoutingIndex, Tensor],
) -> float:
    keys = set(left) | set(right)
    err = 0.0
    for key in keys:
        if key not in left or key not in right:
            return float("inf")
        err = max(
            err,
            float((left[key].float() - right[key].float()).abs().max().item()),
        )
    return err


def _run_abcd_logit_pack(
    model: HuginnMinimal,
    tokens: Tensor,
    *,
    intervention_iteration: int,
    layers: list[int],
    bias_by_layer: dict[int, Tensor] | None,
    clamp_mode: ClampMode,
    allow_cpu_fixture: bool = True,
    load_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    apply_bias = bias_by_layer is not None
    a = run_causal_condition(
        model,
        tokens,
        condition="A",
        intervention_iteration=intervention_iteration,
        clamp_layer_ids=layers,
        allow_cpu_fixture=allow_cpu_fixture,
        load_meta=load_meta,
    )
    b = run_causal_condition(
        model,
        tokens,
        condition="B",
        intervention_iteration=intervention_iteration,
        apply_logit_bias=apply_bias,
        logit_bias_by_layer=bias_by_layer,
        clamp_layer_ids=layers,
        allow_cpu_fixture=allow_cpu_fixture,
        load_meta=load_meta,
    )
    baseline = snapshot_routing(a.routing)
    replay = snapshot_routing(b.routing)
    c = run_causal_condition(
        model,
        tokens,
        condition="C",
        intervention_iteration=intervention_iteration,
        apply_logit_bias=apply_bias,
        logit_bias_by_layer=bias_by_layer,
        clamp_mode=clamp_mode,
        baseline_routing=baseline,
        clamp_layer_ids=layers,
        allow_cpu_fixture=allow_cpu_fixture,
        load_meta=load_meta,
    )
    d = run_causal_condition(
        model,
        tokens,
        condition="D",
        intervention_iteration=intervention_iteration,
        clamp_mode=clamp_mode,
        replay_routing=replay,
        clamp_layer_ids=layers,
        allow_cpu_fixture=allow_cpu_fixture,
        load_meta=load_meta,
    )
    return {"A": a, "B": b, "C": c, "D": d}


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
    run_zero_bias_control: bool = True,
    allow_cpu_fixture: bool = True,
    load_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute the router-logit engineering control on a CPU fixture.

    For primary ``indices_and_weights`` clamping, verifies:
    - A and C reproduce the clean computation (hidden states + logits)
    - B and D reproduce the engineered computation
    - B−C and D−A detect a nonzero downstream representation effect

    The zero-bias negative control is mandatory and cannot be bypassed (T008-A).
    """
    if not run_zero_bias_control:
        raise ValueError(
            "zero-bias negative control is mandatory and cannot be bypassed"
        )
    if clamp_mode != "indices_and_weights":
        raise ValueError(
            "T007-R2 positive control primary demonstration requires "
            "clamp_mode='indices_and_weights'"
        )
    spec = engineering_positive_control_spec(model)
    params = spec["parameters"]
    criteria = dict(T008_ACCEPTANCE_CRITERIA)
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

    cond = _run_abcd_logit_pack(
        model,
        tokens,
        intervention_iteration=intervention_iteration,
        layers=layers,
        bias_by_layer=bias_by_layer,
        clamp_mode=clamp_mode,
        allow_cpu_fixture=allow_cpu_fixture,
        load_meta=load_meta,
    )
    a, b, c, d = cond["A"], cond["B"], cond["C"], cond["D"]

    targeted: list[RoutingIndex] = []
    for it in range(intervention_iteration + 1, model.cfg.loop_times):
        for lid in layers:
            targeted.append(("recurrent", it, int(lid)))

    c_repro = verify_targeted_route_reproduction(
        observed=c.routing, source=snapshot_routing(a.routing),
        targeted_keys=targeted, mode=clamp_mode,
    )
    d_repro = verify_targeted_route_reproduction(
        observed=d.routing, source=snapshot_routing(b.routing),
        targeted_keys=targeted, mode=clamp_mode,
    )

    # Clean / engineered computation reproduction via downstream states.
    ac_hidden = _max_abs_state_delta(a.end_of_core_states, c.end_of_core_states)
    bd_hidden = _max_abs_state_delta(b.end_of_core_states, d.end_of_core_states)
    ac_traj = _max_abs_traj_delta(a.state_trajectory, c.state_trajectory)
    bd_traj = _max_abs_traj_delta(b.state_trajectory, d.state_trajectory)
    ac_logits = float((a.logits.float() - c.logits.float()).abs().max().item())
    bd_logits = float((b.logits.float() - d.logits.float()).abs().max().item())
    ac_clean = ac_hidden == 0.0 and ac_traj == 0.0 and ac_logits == 0.0
    bd_engineered = bd_hidden == 0.0 and bd_traj == 0.0 and bd_logits == 0.0

    # Downstream representation effects (not merely expert mass).
    bc_hidden = _max_abs_state_delta(b.end_of_core_states, c.end_of_core_states)
    da_hidden = _max_abs_state_delta(d.end_of_core_states, a.end_of_core_states)
    bc_traj = _max_abs_traj_delta(b.state_trajectory, c.state_trajectory)
    da_traj = _max_abs_traj_delta(d.state_trajectory, a.state_trajectory)
    floor = float(criteria["downstream_representation_effect"]["B_minus_C_min"])
    detected_bc_hidden = bc_hidden > floor and bc_traj > 0.0
    detected_da_hidden = da_hidden > floor and da_traj > 0.0

    mass_a = _expert_mass(a.routing, keys=targeted, expert_id=expert_id)
    mass_b = _expert_mass(b.routing, keys=targeted, expert_id=expert_id)
    mass_c = _expert_mass(c.routing, keys=targeted, expert_id=expert_id)
    mass_d = _expert_mass(d.routing, keys=targeted, expert_id=expert_id)
    bc_mass = mass_b - mass_c
    da_mass = mass_d - mass_a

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
            allow_cpu_fixture=allow_cpu_fixture,
            load_meta=load_meta,
        )
        random_effects.append(
            _expert_mass(rb.routing, keys=targeted, expert_id=expert_id) - mass_a
        )
    random_mean = float(sum(random_effects) / max(len(random_effects), 1))
    exceeds_random = (mass_b - mass_a) > random_mean

    zvec = router_logit_bias_vector(
        n_experts=model.cfg.num_experts,
        target_expert_id=expert_id,
        logit_bias=0.0,
        device=tokens.device,
    )
    z_by = {int(lid): zvec for lid in layers}
    zcond = _run_abcd_logit_pack(
        model,
        tokens,
        intervention_iteration=intervention_iteration,
        layers=layers,
        bias_by_layer=z_by,
        clamp_mode=clamp_mode,
        allow_cpu_fixture=allow_cpu_fixture,
        load_meta=load_meta,
    )
    z_bc = _max_abs_state_delta(
        zcond["B"].end_of_core_states, zcond["C"].end_of_core_states
    )
    z_da = _max_abs_state_delta(
        zcond["D"].end_of_core_states, zcond["A"].end_of_core_states
    )
    z_ba = _max_abs_state_delta(
        zcond["B"].end_of_core_states, zcond["A"].end_of_core_states
    )
    zero_bias = {
        "ok": z_bc == 0.0 and z_da == 0.0 and z_ba == 0.0,
        "mandatory": True,
        "bypass_forbidden": True,
        "B_minus_C_hidden_max_abs": z_bc,
        "D_minus_A_hidden_max_abs": z_da,
        "B_minus_A_hidden_max_abs": z_ba,
        "note": "zero-bias negative control must leave downstream states unchanged",
    }

    ok = (
        c_repro["ok"]
        and d_repro["ok"]
        and ac_clean
        and bd_engineered
        and detected_bc_hidden
        and detected_da_hidden
        and bc_mass > 0.0
        and da_mass > 0.0
        and exceeds_random
        and zero_bias["ok"]
    )
    return {
        "ok": ok,
        "control_id": ENGINEERING_POSITIVE_CONTROL_ID,
        "spec": spec,
        "t008_acceptance_criteria": criteria,
        **execution_flags_for_model(model, executed=True, load_meta=load_meta),
        "target_expert_id": expert_id,
        "logit_bias": bias_val,
        "measurement_layers": layers,
        "clamp_mode": clamp_mode,
        "computation_reproduction": {
            "A_C_clean": {
                "ok": ac_clean,
                "end_of_core_max_abs": ac_hidden,
                "trajectory_max_abs": ac_traj,
                "logits_max_abs": ac_logits,
            },
            "B_D_engineered": {
                "ok": bd_engineered,
                "end_of_core_max_abs": bd_hidden,
                "trajectory_max_abs": bd_traj,
                "logits_max_abs": bd_logits,
            },
        },
        "downstream_representation_effects": {
            "B_minus_C_hidden_max_abs": bc_hidden,
            "D_minus_A_hidden_max_abs": da_hidden,
            "B_minus_C_trajectory_max_abs": bc_traj,
            "D_minus_A_trajectory_max_abs": da_traj,
            "detected_BC": detected_bc_hidden,
            "detected_DA": detected_da_hidden,
        },
        "expert_mass": {"A": mass_a, "B": mass_b, "C": mass_c, "D": mass_d},
        "effects": {
            "B_minus_A_mass": mass_b - mass_a,
            "B_minus_C_mass": bc_mass,
            "D_minus_A_mass": da_mass,
            "random_control_mean_B_minus_A_on_target": random_mean,
        },
        "detection": {
            "BC_hidden": detected_bc_hidden,
            "DA_hidden": detected_da_hidden,
            "BC_mass": bc_mass > 0.0,
            "DA_mass": da_mass > 0.0,
            "exceeds_random_controls": exceeds_random,
        },
        "zero_bias_negative_control": zero_bias,
        "route_reproduction": {"C_vs_A": c_repro, "D_vs_B": d_repro},
        "conditions": cond,
    }
