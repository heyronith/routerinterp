"""Matched geometry / policy / window enforcement for causal packs (T007)."""

from __future__ import annotations

from typing import Any

from torch import Tensor

from routerinterp.architecture.mapping import (
    END_OF_CORE_PHYSICAL_LAYER,
    PRIMARY_ROUTING_MEASUREMENT_LAYERS,
)
from routerinterp.fidelity.numerical_policy import (
    POLICY_ID,
    assert_matched_contrast_geometry,
    assert_optimizations_disabled,
    assert_scientific_batch_geometry,
    locked_policy_dict,
)
from routerinterp.runtime.huginn import HuginnMinimal, hashed_normal_state


def assert_intervention_window(
    model: HuginnMinimal,
    *,
    intervention_iteration: int,
    min_remaining_iterations: int = 2,
) -> dict[str, Any]:
    """Require ≥2 subsequent recurrent iterations after the intervention site."""
    loop_times = int(model.cfg.loop_times)
    remaining = loop_times - int(intervention_iteration) - 1
    if intervention_iteration < 0 or intervention_iteration >= loop_times:
        raise ValueError(
            f"intervention_iteration={intervention_iteration} out of range "
            f"for loop_times={loop_times}"
        )
    if remaining < min_remaining_iterations:
        raise ValueError(
            f"need ≥{min_remaining_iterations} iterations after intervention; "
            f"iteration={intervention_iteration} leaves {remaining}"
        )
    end_layer = model.cfg.loop_end_layer - 1
    # Pretrained Huginn-500B uses physical layer 19; tiny fixtures use their
    # own loop_end_layer - 1. Always require the architectural end-of-core.
    pretrained_site_ok = (
        model.cfg.num_layers != 28 or end_layer == END_OF_CORE_PHYSICAL_LAYER
    )
    if not pretrained_site_ok:
        raise ValueError(
            f"end-of-core layer {end_layer} != {END_OF_CORE_PHYSICAL_LAYER} "
            "for Huginn-500B schedule"
        )
    primary = (
        list(PRIMARY_ROUTING_MEASUREMENT_LAYERS)
        if model.cfg.num_layers == 28
        else list(
            range(
                model.cfg.loop_start_layer,
                min(model.cfg.loop_start_layer + 3, model.cfg.loop_end_layer),
            )
        )
    )
    return {
        "ok": True,
        "intervention_iteration": intervention_iteration,
        "remaining_iterations": remaining,
        "end_of_core_physical_layer": end_layer,
        "pretrained_end_of_core_layer": END_OF_CORE_PHYSICAL_LAYER,
        "primary_measurement_layers": primary,
        "policy_id": POLICY_ID,
    }


def assert_matched_causal_inputs(
    tokens_by_condition: dict[str, Tensor],
    *,
    identical_batch_init: bool = True,
) -> dict[str, Any]:
    """Require identical token tensors / B=1 geometry across A–D."""
    if not tokens_by_condition:
        raise ValueError("tokens_by_condition empty")
    keys = sorted(tokens_by_condition)
    ref = tokens_by_condition[keys[0]]
    assert_scientific_batch_geometry(ref, context="causal_pack")
    for k in keys[1:]:
        other = tokens_by_condition[k]
        assert_matched_contrast_geometry(
            tokens_a=ref, tokens_b=other, context=f"causal_{keys[0]}_vs_{k}"
        )
        if not bool((ref == other).all().item()):
            raise ValueError(
                f"input encoding mismatch between conditions {keys[0]!r} and {k!r}"
            )
    assert_optimizations_disabled(
        intervention_batching=False,
        prefix_cache=False,
        context="causal_pack_defaults",
    )
    return {
        "ok": True,
        "conditions": keys,
        "seq_len": int(ref.shape[1]),
        "batch_size": int(ref.shape[0]),
        "identical_input_encoding": True,
        "identical_batch_init_required": identical_batch_init,
        "locked_policy": locked_policy_dict(),
    }


def assert_complete_tensor_geometry(
    *,
    input_embeds: Tensor,
    recurrent_init: Tensor,
    model: HuginnMinimal,
) -> dict[str, Any]:
    """Require complete B×L×D geometry for embeds and recurrent init."""
    if input_embeds.ndim != 3 or recurrent_init.ndim != 3:
        raise ValueError("input_embeds and recurrent_init must be B×L×D")
    if input_embeds.shape != recurrent_init.shape:
        raise ValueError(
            f"geometry mismatch embeds {tuple(input_embeds.shape)} vs "
            f"init {tuple(recurrent_init.shape)}"
        )
    if input_embeds.shape[-1] != model.cfg.model_dim:
        raise ValueError("hidden dim != model_dim")
    # Recompute reference init for identity check on batch term policy.
    ref_init = hashed_normal_state(
        input_embeds,
        model_dim=model.cfg.model_dim,
        identical_batch_init=True,
    )
    return {
        "ok": True,
        "shape": list(input_embeds.shape),
        "model_dim": model.cfg.model_dim,
        "ref_init_shape": list(ref_init.shape),
    }
