"""Causal conditions A–D execution (T007)."""

from __future__ import annotations

from typing import Any, Literal

import torch
from torch import Tensor

from routerinterp.architecture.mapping import PRIMARY_ROUTING_MEASUREMENT_LAYERS
from routerinterp.instrumentation.geometry import (
    assert_complete_tensor_geometry,
    assert_intervention_window,
    assert_matched_causal_inputs,
)
from routerinterp.instrumentation.hooks import (
    InstrumentationRecord,
    enrich_injection_boundaries,
    snapshot_routing,
    verify_injection_against_captured,
)
from routerinterp.instrumentation.intervention import apply_end_of_core_intervention
from routerinterp.instrumentation.routing_override import (
    ClampMode,
    clamp_coverage,
    override_dicts_for_iteration,
)
from routerinterp.runtime.huginn import HuginnMinimal, RoutingIndex, hashed_normal_state
from routerinterp.runtime.moe import RoutingTrace

CausalCondition = Literal["A", "B", "C", "D"]


def _resolve_overrides(
    *,
    condition: CausalCondition,
    iteration: int,
    intervention_iteration: int,
    clamp_mode: ClampMode,
    baseline_routing: dict[RoutingIndex, RoutingTrace] | None,
    replay_routing: dict[RoutingIndex, RoutingTrace] | None,
    clamp_layer_ids: list[int] | None,
) -> tuple[dict[int, Tensor] | None, dict[int, Tensor] | None]:
    """Routing overrides apply only on iterations *after* the intervention site."""
    if iteration <= intervention_iteration:
        return None, None
    if condition == "C":
        if baseline_routing is None:
            raise ValueError("condition C requires baseline_routing from A")
        return override_dicts_for_iteration(
            baseline_routing,
            iteration=iteration,
            mode=clamp_mode,
            layer_ids=clamp_layer_ids,
        )
    if condition == "D":
        if replay_routing is None:
            raise ValueError("condition D requires replay_routing from B")
        return override_dicts_for_iteration(
            replay_routing,
            iteration=iteration,
            mode=clamp_mode,
            layer_ids=clamp_layer_ids,
        )
    return None, None


@torch.inference_mode()
def run_causal_condition(
    model: HuginnMinimal,
    tokens: Tensor,
    *,
    condition: CausalCondition,
    intervention_iteration: int = 0,
    representation_delta: Tensor | None = None,
    token_positions: Tensor | list[int] | slice | None = None,
    clamp_mode: ClampMode = "indices_and_weights",
    baseline_routing: dict[RoutingIndex, RoutingTrace] | None = None,
    replay_routing: dict[RoutingIndex, RoutingTrace] | None = None,
    clamp_layer_ids: list[int] | None = None,
    identical_batch_init: bool = True,
    capture_trajectory_layers: tuple[int, ...] | None = None,
) -> InstrumentationRecord:
    """Run one causal condition with full instrumentation hooks."""
    window = assert_intervention_window(
        model, intervention_iteration=intervention_iteration
    )
    if tokens.ndim != 2:
        raise ValueError("tokens must be B×L")
    if condition in {"B", "C"} and representation_delta is None:
        raise ValueError(f"condition {condition} requires representation_delta")
    if condition in {"A", "D"} and representation_delta is not None:
        raise ValueError(f"condition {condition} must not apply representation_delta")

    if capture_trajectory_layers is not None:
        traj_layers = list(capture_trajectory_layers)
    elif model.cfg.num_layers == 28:
        traj_layers = list(PRIMARY_ROUTING_MEASUREMENT_LAYERS)
    else:
        traj_layers = list(
            range(
                model.cfg.loop_start_layer,
                min(model.cfg.loop_start_layer + 3, model.cfg.loop_end_layer),
            )
        )

    hidden = model.embed(tokens)
    seq_len = tokens.shape[1]
    freqs_cis = model.rope.get_freqs_cis(0, seq_len, hidden.device)
    routing: dict[RoutingIndex, RoutingTrace] = {}
    boundaries: list[Any] = []
    trajectory: dict[RoutingIndex, Tensor] = {}

    hidden = model._run_layers(
        range(model.cfg.loop_start_layer),
        hidden,
        freqs_cis,
        stage="prelude",
        iteration=0,
        routing=routing,
        state_trajectory=trajectory,
    )
    input_embeds = hidden
    state = hashed_normal_state(
        input_embeds,
        model_dim=model.cfg.model_dim,
        identical_batch_init=identical_batch_init,
    )
    assert_complete_tensor_geometry(
        input_embeds=input_embeds, recurrent_init=state, model=model
    )
    recurrent_init = state.detach().clone()
    end_of_core: dict[int, Tensor] = {}
    intervention_meta: dict[str, Any] | None = None
    intervened = False

    for it in range(model.cfg.loop_times):
        fixed_idx, fixed_scores = _resolve_overrides(
            condition=condition,
            iteration=it,
            intervention_iteration=intervention_iteration,
            clamp_mode=clamp_mode,
            baseline_routing=baseline_routing,
            replay_routing=replay_routing,
            clamp_layer_ids=clamp_layer_ids,
        )
        # Restrict trajectory capture to measurement layers on post-intervention iters.
        traj = trajectory
        state = model._recur(
            state,
            input_embeds,
            freqs_cis,
            iteration=it,
            routing=routing,
            record_boundaries=boundaries,
            fixed_indices_by_layer=fixed_idx,
            fixed_scores_by_layer=fixed_scores,
            state_trajectory=traj,
        )
        end_of_core[it] = state.detach().clone()
        if (
            not intervened
            and representation_delta is not None
            and it == intervention_iteration
        ):
            state, intervention_meta = apply_end_of_core_intervention(
                state,
                representation_delta,
                token_positions=token_positions,
            )
            end_of_core[it] = state.detach().clone()
            intervened = True

    hidden = model._run_layers(
        range(model.cfg.loop_end_layer, model.cfg.num_layers),
        state,
        freqs_cis,
        stage="coda",
        iteration=0,
        routing=routing,
        state_trajectory=trajectory,
    )
    logits = model.output(model.final_norm(hidden)).float()

    inj_records = enrich_injection_boundaries(model, boundaries, input_embeds)
    # Filter trajectory to requested layers for compactness in callers.
    filtered_traj = {
        k: v
        for k, v in trajectory.items()
        if k[0] == "recurrent" and int(k[2]) in traj_layers
    }
    record = InstrumentationRecord(
        condition=condition,
        input_embeds=input_embeds.detach().clone(),
        recurrent_init=recurrent_init,
        end_of_core_states=end_of_core,
        injection_records=inj_records,
        routing=routing,
        state_trajectory=filtered_traj,
        logits=logits,
        intervention_applied=intervened,
        intervention_iteration=intervention_iteration if intervened else None,
        token_positions=(
            intervention_meta.get("token_positions") if intervention_meta else None
        ),
        clamp_mode=clamp_mode if condition in {"C", "D"} else None,
        extras={
            "intervention_window": window,
            "intervention_meta": intervention_meta,
            "identical_batch_init": identical_batch_init,
            "n_routing_keys": len(routing),
            "logical_layer_applications": model.logical_layer_count(),
        },
    )
    return record


@torch.inference_mode()
def run_causal_pack(
    model: HuginnMinimal,
    tokens: Tensor,
    *,
    intervention_iteration: int = 0,
    representation_delta: Tensor,
    token_positions: Tensor | list[int] | slice | None = None,
    clamp_mode: ClampMode = "indices_and_weights",
    clamp_layer_ids: list[int] | None = None,
    identical_batch_init: bool = True,
) -> dict[str, Any]:
    """Execute A→B→C→D with matched encoding and shared intervention delta."""
    matched = assert_matched_causal_inputs(
        {"A": tokens, "B": tokens, "C": tokens, "D": tokens},
        identical_batch_init=identical_batch_init,
    )
    a = run_causal_condition(
        model,
        tokens,
        condition="A",
        intervention_iteration=intervention_iteration,
        identical_batch_init=identical_batch_init,
    )
    b = run_causal_condition(
        model,
        tokens,
        condition="B",
        intervention_iteration=intervention_iteration,
        representation_delta=representation_delta,
        token_positions=token_positions,
        identical_batch_init=identical_batch_init,
    )
    baseline = snapshot_routing(a.routing)
    replay = snapshot_routing(b.routing)
    c = run_causal_condition(
        model,
        tokens,
        condition="C",
        intervention_iteration=intervention_iteration,
        representation_delta=representation_delta,
        token_positions=token_positions,
        clamp_mode=clamp_mode,
        baseline_routing=baseline,
        clamp_layer_ids=clamp_layer_ids,
        identical_batch_init=identical_batch_init,
    )
    d = run_causal_condition(
        model,
        tokens,
        condition="D",
        intervention_iteration=intervention_iteration,
        clamp_mode=clamp_mode,
        replay_routing=replay,
        clamp_layer_ids=clamp_layer_ids,
        identical_batch_init=identical_batch_init,
    )

    # Clamp keys: subsequent recurrent iterations under the clamp layer filter.
    clamp_keys: list[RoutingIndex] = []
    for key in baseline:
        stage, it, lid = key
        if stage != "recurrent" or int(it) <= intervention_iteration:
            continue
        if clamp_layer_ids is not None and int(lid) not in clamp_layer_ids:
            continue
        clamp_keys.append(key)
    coverage = clamp_coverage(
        baseline=baseline, intervened=replay, clamp_keys=clamp_keys
    )

    inj_checks = [
        verify_injection_against_captured(model, rec, a.input_embeds)
        for rec in a.injection_records
    ]
    routing_complete = all(
        r.extras["n_routing_keys"] == model.logical_layer_count()
        for r in (a, b, c, d)
    )
    return {
        "ok": routing_complete and all(chk["ok"] for chk in inj_checks),
        "matched_inputs": matched,
        "conditions": {"A": a, "B": b, "C": c, "D": d},
        "clamp_coverage": coverage,
        "clamp_mode": clamp_mode,
        "injection_equation_checks": inj_checks,
        "estimands_available": ["B-A", "C-A", "B-C", "D-A", "(B-C)-(D-A)"],
    }


@torch.inference_mode()
def clamp_to_self_identity(
    model: HuginnMinimal,
    tokens: Tensor,
    *,
    intervention_iteration: int = 0,
    clamp_mode: ClampMode = "indices_and_weights",
) -> dict[str, Any]:
    """Baseline clamp-to-self: C with zero delta and A routing must match A."""
    zero = torch.zeros(model.cfg.model_dim, device=tokens.device, dtype=torch.float32)
    # Use model dtype
    zero = zero.to(next(model.parameters()).dtype)
    pack_a = run_causal_condition(
        model, tokens, condition="A", intervention_iteration=intervention_iteration
    )
    # C with zero intervention + clamp to A ≡ free A routing with unchanged state
    c = run_causal_condition(
        model,
        tokens,
        condition="C",
        intervention_iteration=intervention_iteration,
        representation_delta=zero,
        clamp_mode=clamp_mode,
        baseline_routing=snapshot_routing(pack_a.routing),
    )
    # Compare logits / end-of-core after last iter
    last = model.cfg.loop_times - 1
    state_err = float(
        (
            pack_a.end_of_core_states[last].float()
            - c.end_of_core_states[last].float()
        )
        .abs()
        .max()
        .item()
    )
    logits_err = float(
        (pack_a.logits.float() - c.logits.float()).abs().max().item()  # type: ignore[union-attr]
    )
    return {
        "ok": state_err == 0.0 and logits_err == 0.0,
        "state_max_abs_err": state_err,
        "logits_max_abs_err": logits_err,
        "clamp_mode": clamp_mode,
        "note": "zero-delta clamp-to-self identity",
    }


@torch.inference_mode()
def replay_to_self_identity(
    model: HuginnMinimal,
    tokens: Tensor,
    *,
    intervention_iteration: int = 0,
    clamp_mode: ClampMode = "indices_and_weights",
) -> dict[str, Any]:
    """Replay-to-self: D replaying A’s routing must match A."""
    a = run_causal_condition(
        model, tokens, condition="A", intervention_iteration=intervention_iteration
    )
    d = run_causal_condition(
        model,
        tokens,
        condition="D",
        intervention_iteration=intervention_iteration,
        clamp_mode=clamp_mode,
        replay_routing=snapshot_routing(a.routing),
    )
    last = model.cfg.loop_times - 1
    state_err = float(
        (
            a.end_of_core_states[last].float() - d.end_of_core_states[last].float()
        )
        .abs()
        .max()
        .item()
    )
    logits_err = float(
        (a.logits.float() - d.logits.float()).abs().max().item()  # type: ignore[union-attr]
    )
    return {
        "ok": state_err == 0.0 and logits_err == 0.0,
        "state_max_abs_err": state_err,
        "logits_max_abs_err": logits_err,
        "clamp_mode": clamp_mode,
        "note": "replay-to-self identity (D replays A)",
    }
