"""Empirical Huginn architecture / execution map (T006).

Distinguishes architectural *reachability* (which routers can receive state
shaped by a prior recurrent iteration) from *demonstrated causal influence*
(not measured here; requires interventions deferred to later tasks).
"""

from __future__ import annotations

from typing import Any

from routerinterp.models.schedule import (
    HUGINN_500B_LOGICAL_LAYER_APPLICATIONS,
    build_huginn_execution_schedule,
)
from routerinterp.runtime.config import HuginnRuntimeConfig
from routerinterp.runtime.huginn import HuginnMinimal

END_OF_CORE_PHYSICAL_LAYER = 19
PRIMARY_ROUTING_MEASUREMENT_LAYERS: tuple[int, ...] = (8, 9, 10)


def build_execution_map(
    cfg: HuginnRuntimeConfig | None = None,
) -> dict[str, Any]:
    """Machine-readable physical/logical/iteration/sharing/router map."""
    cfg = cfg or HuginnRuntimeConfig()
    cfg.validate()
    schedule = build_huginn_execution_schedule(
        num_layers=cfg.num_layers,
        prelude_layers=cfg.huginn_prelude_layers,
        recurrent_layers=cfg.huginn_recurrent_layers,
        coda_layers=cfg.huginn_coda_layers,
        loop_times=cfg.loop_times,
    )
    logical_n = len(schedule)
    if (
        cfg.num_layers == 28
        and cfg.huginn_prelude_layers == 8
        and cfg.huginn_recurrent_layers == 12
        and cfg.huginn_coda_layers == 8
        and cfg.loop_times == 8
        and logical_n != HUGINN_500B_LOGICAL_LAYER_APPLICATIONS
    ):
        raise RuntimeError(
            f"expected {HUGINN_500B_LOGICAL_LAYER_APPLICATIONS} logical apps, "
            f"got {logical_n}"
        )

    entries: list[dict[str, Any]] = []
    prelude = cfg.huginn_prelude_layers
    recurrent = cfg.huginn_recurrent_layers
    loop_end = cfg.loop_end_layer
    # Build per-logical-index metadata matching schedule order.
    logical_idx = 0
    for physical in range(prelude):
        entries.append(
            {
                "logical_execution_index": logical_idx,
                "physical_layer": physical,
                "stage": "prelude",
                "recurrent_iteration": None,
                "parameter_share_group": f"physical_{physical}",
                "router_site": True,
                "end_of_core_carried_state_site": False,
                "primary_routing_measurement_window": False,
            }
        )
        logical_idx += 1
    for it in range(cfg.loop_times):
        for offset in range(recurrent):
            physical = prelude + offset
            entries.append(
                {
                    "logical_execution_index": logical_idx,
                    "physical_layer": physical,
                    "stage": "recurrent",
                    "recurrent_iteration": it,
                    "parameter_share_group": f"physical_{physical}",
                    "router_site": True,
                    "end_of_core_carried_state_site": physical
                    == END_OF_CORE_PHYSICAL_LAYER,
                    "primary_routing_measurement_window": (
                        physical in PRIMARY_ROUTING_MEASUREMENT_LAYERS
                    ),
                }
            )
            logical_idx += 1
    for physical in range(loop_end, cfg.num_layers):
        entries.append(
            {
                "logical_execution_index": logical_idx,
                "physical_layer": physical,
                "stage": "coda",
                "recurrent_iteration": None,
                "parameter_share_group": f"physical_{physical}",
                "router_site": True,
                "end_of_core_carried_state_site": False,
                "primary_routing_measurement_window": False,
            }
        )
        logical_idx += 1

    if [e["physical_layer"] for e in entries] != list(schedule):
        raise RuntimeError("execution map physical order != schedule")

    end_of_core_ok = (
        cfg.loop_end_layer - 1 == END_OF_CORE_PHYSICAL_LAYER
        and END_OF_CORE_PHYSICAL_LAYER == prelude + recurrent - 1
    )
    primary_window = {
        "physical_layers": list(PRIMARY_ROUTING_MEASUREMENT_LAYERS),
        "stage": "recurrent",
        "description": (
            "Physical layers 8–10 of the immediately following recurrent "
            "iteration after end-of-core carried-state intervention"
        ),
        "verified_equals_first_three_recurrent": (
            list(PRIMARY_ROUTING_MEASUREMENT_LAYERS)
            == list(range(prelude, prelude + 3))
        ),
    }
    return {
        "config": {
            "num_layers": cfg.num_layers,
            "huginn_prelude_layers": cfg.huginn_prelude_layers,
            "huginn_recurrent_layers": cfg.huginn_recurrent_layers,
            "huginn_coda_layers": cfg.huginn_coda_layers,
            "loop_times": cfg.loop_times,
            "loop_start_layer": cfg.loop_start_layer,
            "loop_end_layer": cfg.loop_end_layer,
        },
        "sandwich_verified": {
            "prelude_layers": list(range(prelude)),
            "recurrent_layers": list(range(prelude, loop_end)),
            "coda_layers": list(range(loop_end, cfg.num_layers)),
            "prelude_count": prelude,
            "recurrent_count": recurrent,
            "coda_count": cfg.huginn_coda_layers,
            "ok": (
                prelude == 8
                and recurrent == 12
                and cfg.huginn_coda_layers == 8
                and cfg.loop_times == 8
                and cfg.num_layers == 28
            ),
        },
        "logical_layer_applications": logical_n,
        "logical_layer_applications_expected_112": logical_n == 112,
        "schedule": list(schedule),
        "entries": entries,
        "parameter_sharing": {
            "recurrent_physical_layers_shared_across_iterations": list(
                range(prelude, loop_end)
            ),
            "note": (
                "Each physical layer in 8–19 is applied once per iteration; "
                "weights are shared across the eight recurrent iterations."
            ),
        },
        "end_of_core_intervention_site": {
            "physical_layer": END_OF_CORE_PHYSICAL_LAYER,
            "verified": end_of_core_ok,
            "description": (
                "Carried state at the end of the recurrent core, before the "
                "next iteration's input injection (output of physical layer 19)"
            ),
        },
        "primary_routing_measurement_window": primary_window,
        "reachability_vs_causal_influence": {
            "architectural_reachability_only": True,
            "demonstrated_causal_influence_measured": False,
            "note": (
                "This map enumerates routers that can receive state shaped by "
                "a prior recurrent iteration. It does not demonstrate that "
                "interventions at the end-of-core site causally change those "
                "routers; causal influence requires later intervention studies."
            ),
        },
    }


def routers_potentially_influenced_by_prior_state(
    cfg: HuginnRuntimeConfig | None = None,
) -> dict[str, Any]:
    """Routers architecturally reachable from preceding recurrent carried state.

    After iteration ``t`` completes (ending at physical layer 19), the carried
    state is reinjected and then layers 8–19 of iteration ``t+1`` run. Every
    router in those layers is architecturally reachable from the prior state.
    Prelude/coda routers are not in the cross-iteration feedback locus.
    """
    cfg = cfg or HuginnRuntimeConfig()
    start = cfg.loop_start_layer
    end = cfg.loop_end_layer
    reachable: list[dict[str, Any]] = []
    for it in range(1, cfg.loop_times):
        for lid in range(start, end):
            reachable.append(
                {
                    "stage": "recurrent",
                    "recurrent_iteration": it,
                    "physical_layer": lid,
                    "in_primary_measurement_window": lid
                    in PRIMARY_ROUTING_MEASUREMENT_LAYERS,
                    "reachable_from_prior_carried_state": True,
                    "demonstrated_causal_influence": False,
                }
            )
    return {
        "cross_iteration_feedback_locus_physical_layers": list(range(start, end)),
        "coda_cannot_feed_back": list(range(end, cfg.num_layers)),
        "prelude_runs_once_before_init": list(range(start)),
        "routers_reachable_from_prior_state": reachable,
        "n_reachable_router_applications": len(reachable),
        "primary_window_physical_layers": list(PRIMARY_ROUTING_MEASUREMENT_LAYERS),
        "architectural_reachability_only": True,
        "demonstrated_causal_influence_measured": False,
    }


def empirical_router_execution_trace(
    model: HuginnMinimal,
    tokens,
    *,
    collect_scores: bool = True,
) -> dict[str, Any]:
    """Run a Path-ready forward and record router identities (+ optional weights)."""
    import torch

    if tokens.ndim != 2 or int(tokens.shape[0]) != 1:
        raise ValueError("empirical trace requires B=1 tokens")
    out = model(tokens, return_intermediates=True)
    assert isinstance(out, dict)
    routing = out["routing"]
    expected = model.logical_layer_count()
    if len(routing) != expected:
        raise RuntimeError(f"expected {expected} routing traces, got {len(routing)}")
    rows: list[dict[str, Any]] = []
    for (stage, iteration, layer_id), trace in sorted(
        routing.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])
    ):
        row: dict[str, Any] = {
            "stage": stage,
            "recurrent_iteration": iteration,
            "physical_layer": int(layer_id),
            "expert_indices": trace.indices.detach().cpu().tolist(),
        }
        if collect_scores:
            row["normalized_weights"] = trace.scores.detach().float().cpu().tolist()
        rows.append(row)
    return {
        "n_routing_traces": len(rows),
        "logical_layer_applications": expected,
        "layer_calls": int(out["layer_calls"]),
        "ok": len(rows) == expected == 112
        if model.cfg.num_layers == 28 and model.cfg.loop_times == 8
        else len(rows) == expected,
        "traces": rows,
        "seq_len": int(tokens.shape[1]),
        "dtype": str(tokens.dtype),
        "device": str(tokens.device),
        "torch_equal_layer_calls_to_schedule": int(out["layer_calls"]) == expected,
        "note": (
            "Trace records observed routing under the locked runtime. "
            "Reachability ≠ demonstrated causal influence."
        ),
        "logits_shape": list(out["logits"].shape)
        if isinstance(out.get("logits"), torch.Tensor)
        else None,
    }
