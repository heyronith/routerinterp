"""Matched geometry / policy / window enforcement for causal packs (T007-R1)."""

from __future__ import annotations

from typing import Any, Literal

from torch import Tensor

from routerinterp.architecture.mapping import (
    END_OF_CORE_PHYSICAL_LAYER,
    PRIMARY_ROUTING_MEASUREMENT_LAYERS,
)
from routerinterp.fidelity.numerical_policy import (
    LOCKED_POLICY,
    POLICY_ID,
    NumericalPolicyMismatchError,
    assert_matched_contrast_geometry,
    assert_optimizations_disabled,
    assert_scientific_batch_geometry,
    locked_policy_dict,
)
from routerinterp.runtime.huginn import HuginnMinimal, hashed_normal_state

RuntimeMode = Literal["cpu_fixture", "pretrained_path_c"]


def is_cpu_fixture_model(model: HuginnMinimal) -> bool:
    """Tiny random-weight fixtures are explicitly not Path-C pretrained runs."""
    cfg = model.cfg
    return not (
        cfg.num_layers == 28
        and cfg.model_dim == 1536
        and cfg.huginn_prelude_layers == 8
        and cfg.huginn_recurrent_layers == 12
        and cfg.huginn_coda_layers == 8
    )


def assert_causal_runtime_policy(
    model: HuginnMinimal,
    *,
    allow_cpu_fixture: bool = True,
) -> dict[str, Any]:
    """Enforce locked Path-C for pretrained causal work; keep fixtures separate."""
    if is_cpu_fixture_model(model):
        if not allow_cpu_fixture:
            raise NumericalPolicyMismatchError(
                "cpu fixture model rejected (allow_cpu_fixture=False)"
            )
        return {
            "ok": True,
            "runtime_mode": "cpu_fixture",
            "path_c_enforced": False,
            "path_label": getattr(model.cfg, "path_label", None),
            "attention_backend": model.cfg.attention_backend,
            "policy_id": POLICY_ID,
            "note": (
                "CPU fixtures remain explicitly separate from pretrained "
                "Path-C causal executions."
            ),
        }

    # Pretrained Huginn-500B causal executions must use locked Path-C.
    if model.cfg.path_label != "C":
        raise NumericalPolicyMismatchError(
            f"pretrained causal execution requires path_label='C', "
            f"got {model.cfg.path_label!r}"
        )
    if model.cfg.attention_backend != LOCKED_POLICY.attention_backend:
        raise NumericalPolicyMismatchError(
            f"pretrained causal execution requires attention_backend="
            f"{LOCKED_POLICY.attention_backend!r}, got "
            f"{model.cfg.attention_backend!r}"
        )
    if model.cfg.rmsnorm_affine_gain_mode != LOCKED_POLICY.rmsnorm_affine_gain_mode:
        raise NumericalPolicyMismatchError(
            "pretrained causal execution requires "
            f"rmsnorm_affine_gain_mode={LOCKED_POLICY.rmsnorm_affine_gain_mode!r}"
        )
    return {
        "ok": True,
        "runtime_mode": "pretrained_path_c",
        "path_c_enforced": True,
        "path_label": model.cfg.path_label,
        "attention_backend": model.cfg.attention_backend,
        "rmsnorm_affine_gain_mode": model.cfg.rmsnorm_affine_gain_mode,
        "policy_id": POLICY_ID,
    }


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
    pretrained_site_ok = (
        is_cpu_fixture_model(model) or end_layer == END_OF_CORE_PHYSICAL_LAYER
    )
    if not pretrained_site_ok:
        raise ValueError(
            f"end-of-core layer {end_layer} != {END_OF_CORE_PHYSICAL_LAYER} "
            "for Huginn-500B schedule"
        )
    if is_cpu_fixture_model(model):
        primary = list(
            range(
                model.cfg.loop_start_layer,
                min(model.cfg.loop_start_layer + 3, model.cfg.loop_end_layer),
            )
        )
    else:
        primary = list(PRIMARY_ROUTING_MEASUREMENT_LAYERS)
    return {
        "ok": True,
        "intervention_iteration": intervention_iteration,
        "remaining_iterations": remaining,
        "end_of_core_physical_layer": end_layer,
        "pretrained_end_of_core_layer": END_OF_CORE_PHYSICAL_LAYER,
        "primary_measurement_layers": primary,
        "policy_id": POLICY_ID,
        "runtime_mode": (
            "cpu_fixture" if is_cpu_fixture_model(model) else "pretrained_path_c"
        ),
    }


def assert_matched_causal_inputs(
    tokens_by_condition: dict[str, Tensor],
    *,
    identical_batch_init: bool = True,
) -> dict[str, Any]:
    """Require B=1 / row 0 and identical token tensors across A–D."""
    if not tokens_by_condition:
        raise ValueError("tokens_by_condition empty")
    if not identical_batch_init:
        raise NumericalPolicyMismatchError(
            "identical_batch_init must be True for causal packs"
        )
    keys = sorted(tokens_by_condition)
    ref = tokens_by_condition[keys[0]]
    assert_scientific_batch_geometry(ref, context="causal_pack")
    for k in keys[1:]:
        other = tokens_by_condition[k]
        assert_matched_contrast_geometry(
            tokens_a=ref, tokens_b=other, context=f"causal_{keys[0]}_vs_{k}"
        )
        if ref.shape != other.shape:
            raise NumericalPolicyMismatchError(
                f"tensor-shape inequality between {keys[0]!r} and {k!r}: "
                f"{tuple(ref.shape)} vs {tuple(other.shape)}"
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
        "row_index": 0,
        "identical_input_encoding": True,
        "identical_batch_init_required": True,
        "complete_tensor_shape_equality": True,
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
    if input_embeds.shape[0] != 1:
        raise NumericalPolicyMismatchError(
            f"causal embeds batch {input_embeds.shape[0]} != 1"
        )
    if input_embeds.shape[-1] != model.cfg.model_dim:
        raise ValueError("hidden dim != model_dim")
    ref_init = hashed_normal_state(
        input_embeds,
        model_dim=model.cfg.model_dim,
        identical_batch_init=True,
    )
    if not bool((ref_init == recurrent_init).all().item()):
        raise NumericalPolicyMismatchError(
            "recurrent_init does not match hashed identical_batch_init reference"
        )
    return {
        "ok": True,
        "shape": list(input_embeds.shape),
        "model_dim": model.cfg.model_dim,
        "ref_init_shape": list(ref_init.shape),
        "exact_init_match_to_reference": True,
    }


def assert_abcd_shared_encoding(
    records: dict[str, Any],
) -> dict[str, Any]:
    """Exact equality of input embeds and recurrent init across A–D records."""
    keys = ["A", "B", "C", "D"]
    for k in keys:
        if k not in records:
            raise ValueError(f"missing condition record {k}")
    ref = records["A"]
    for k in keys[1:]:
        other = records[k]
        if ref.input_embeds.shape != other.input_embeds.shape:
            raise NumericalPolicyMismatchError(
                f"input_embeds shape mismatch A vs {k}"
            )
        if ref.recurrent_init.shape != other.recurrent_init.shape:
            raise NumericalPolicyMismatchError(
                f"recurrent_init shape mismatch A vs {k}"
            )
        if not bool((ref.input_embeds == other.input_embeds).all().item()):
            raise NumericalPolicyMismatchError(
                f"input_embeds not exactly equal across A and {k}"
            )
        if not bool((ref.recurrent_init == other.recurrent_init).all().item()):
            raise NumericalPolicyMismatchError(
                f"recurrent_init not exactly equal across A and {k}"
            )
    return {
        "ok": True,
        "identical_input_encoding": True,
        "exact_recurrent_init_equality": True,
        "batch_size": int(ref.input_embeds.shape[0]),
        "row_index": 0,
        "shape": list(ref.input_embeds.shape),
    }
