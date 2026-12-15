"""T007 causal instrumentation CPU fixture tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from routerinterp.architecture.mapping import END_OF_CORE_PHYSICAL_LAYER
from routerinterp.fidelity.numerical_policy import (
    NumericalPolicyMismatchError,
    assert_prefix_cache_config_allowed,
    locked_policy_dict,
)
from routerinterp.instrumentation.conditions import (
    clamp_to_self_identity,
    replay_to_self_identity,
    run_causal_condition,
    run_causal_pack,
)
from routerinterp.instrumentation.hooks import verify_injection_against_captured
from routerinterp.instrumentation.intervention import apply_end_of_core_intervention
from routerinterp.instrumentation.positive_control import (
    ENGINEERING_POSITIVE_CONTROL_ID,
    engineering_positive_control_spec,
    engineering_representation_delta,
)
from routerinterp.instrumentation.routing_override import recompute_tokens_per_expert
from routerinterp.runtime.config import tiny_fixture_config
from routerinterp.runtime.fixtures import build_tiny_huginn
from routerinterp.runtime.moe import topk_sigmoid_route


def _tiny(loop_times: int = 4):
    cfg = tiny_fixture_config(loop_times=loop_times)
    model = build_tiny_huginn(seed=0, cfg=cfg)
    tokens = torch.randint(0, model.cfg.vocab_size, (1, 5))
    return model, tokens


def test_hook_record_injection_and_routing() -> None:
    model, tokens = _tiny()
    delta = engineering_representation_delta(model, scale=0.05)
    rec = run_causal_condition(
        model,
        tokens,
        condition="B",
        intervention_iteration=0,
        representation_delta=delta,
        token_positions=[0, 1],
    )
    assert rec.intervention_applied
    assert rec.intervention_iteration == 0
    assert rec.extras["intervention_window"]["end_of_core_physical_layer"] == (
        model.cfg.loop_end_layer - 1
    )
    assert 0 in rec.end_of_core_states
    assert len(rec.injection_records) == model.cfg.loop_times
    assert rec.routing_key_count() == model.logical_layer_count()
    for inj in rec.injection_records:
        chk = verify_injection_against_captured(
            model, inj, rec.input_embeds, atol=1e-4
        )
        assert chk["ok"]
    # Router fields present
    any_tr = next(iter(rec.routing.values()))
    assert any_tr.router_logits is not None
    assert any_tr.indices is not None
    assert any_tr.scores is not None
    assert any_tr.tokens_per_expert is not None


def test_single_shot_intervention_semantics() -> None:
    model, tokens = _tiny()
    delta = engineering_representation_delta(model, scale=0.2)
    a = run_causal_condition(
        model, tokens, condition="A", intervention_iteration=0
    )
    b = run_causal_condition(
        model,
        tokens,
        condition="B",
        intervention_iteration=0,
        representation_delta=delta,
        token_positions=[2],
    )
    # State after iter 0 differs; intervention is single-shot.
    err0 = float(
        (a.end_of_core_states[0].float() - b.end_of_core_states[0].float())
        .abs()
        .max()
        .item()
    )
    assert err0 > 0
    assert b.extras["intervention_meta"]["single_shot"] is True


def test_clamp_to_self_and_replay_to_self() -> None:
    model, tokens = _tiny()
    for mode in ("indices_and_weights", "indices_only"):
        cself = clamp_to_self_identity(
            model, tokens, intervention_iteration=0, clamp_mode=mode
        )
        assert cself["ok"], cself
        rself = replay_to_self_identity(
            model, tokens, intervention_iteration=0, clamp_mode=mode
        )
        assert rself["ok"], rself


def test_causal_pack_abcd() -> None:
    model, tokens = _tiny()
    delta = engineering_representation_delta(model, scale=0.15)
    pack = run_causal_pack(
        model,
        tokens,
        intervention_iteration=0,
        representation_delta=delta,
        token_positions=[0, 1, 2],
        clamp_mode="indices_and_weights",
    )
    assert pack["ok"]
    assert set(pack["conditions"]) == {"A", "B", "C", "D"}
    assert pack["matched_inputs"]["identical_input_encoding"] is True
    assert all(chk["ok"] for chk in pack["injection_equation_checks"])


def test_tokens_per_expert_recomputed_on_override() -> None:
    x = torch.randn(1, 4, 8)
    weight = torch.randn(6, 8)
    natural = topk_sigmoid_route(x, weight, n_experts=6, topk=2)
    # Force different identities
    forced = torch.zeros_like(natural.indices)
    forced[..., 0] = 1
    forced[..., 1] = 2
    overridden = topk_sigmoid_route(
        x,
        weight,
        n_experts=6,
        topk=2,
        fixed_indices=forced,
        fixed_scores=natural.scores,
    )
    expected = recompute_tokens_per_expert(forced, 6)
    assert torch.equal(overridden.tokens_per_expert, expected)
    assert not torch.equal(overridden.tokens_per_expert, natural.tokens_per_expert)


def test_invalid_routing_override_rejected() -> None:
    x = torch.randn(1, 3, 8)
    weight = torch.randn(4, 8)
    with pytest.raises(ValueError, match="fixed_scores requires fixed_indices"):
        topk_sigmoid_route(
            x, weight, n_experts=4, topk=2, fixed_scores=torch.ones(1, 3, 2)
        )
    with pytest.raises(ValueError, match="fixed_indices must have shape"):
        topk_sigmoid_route(
            x,
            weight,
            n_experts=4,
            topk=2,
            fixed_indices=torch.zeros(1, 3, 3, dtype=torch.long),
        )


def test_mismatched_contrast_geometry_rejected() -> None:
    from routerinterp.instrumentation.geometry import assert_matched_causal_inputs

    a = torch.zeros(1, 4, dtype=torch.long)
    b = torch.zeros(1, 5, dtype=torch.long)
    with pytest.raises(Exception):
        assert_matched_causal_inputs({"A": a, "B": b})


def test_cache_isolation_and_validated_configs() -> None:
    policy = locked_policy_dict()
    assert policy["prefix_cache_optimization_allowed"] is False
    assert_prefix_cache_config_allowed(
        kind="h2_full_tail", completed_recurrences=4, seq_len=256
    )
    with pytest.raises(NumericalPolicyMismatchError):
        assert_prefix_cache_config_allowed(
            kind="h2_full_tail", completed_recurrences=3, seq_len=256
        )
    # Causal pack does not enable prefix cache
    model, tokens = _tiny()
    delta = engineering_representation_delta(model)
    pack = run_causal_pack(
        model, tokens, intervention_iteration=0, representation_delta=delta
    )
    assert pack["matched_inputs"]["ok"]


def test_end_of_core_intervention_applies() -> None:
    state = torch.zeros(1, 3, 8)
    delta = torch.ones(8)
    out, meta = apply_end_of_core_intervention(
        state, delta, token_positions=[1], physical_layer=END_OF_CORE_PHYSICAL_LAYER
    )
    assert meta["single_shot"] is True
    assert float(out[0, 1].sum().item()) == 8.0
    assert float(out[0, 0].sum().item()) == 0.0


def test_positive_control_prepared_not_executed() -> None:
    spec = engineering_positive_control_spec()
    assert spec["control_id"] == ENGINEERING_POSITIVE_CONTROL_ID
    assert spec["executed_in_t007"] is False
    assert spec["independent_of_scientific_dataset"] is True


def test_t006_diagonal_retention_vector_archived() -> None:
    path = Path("execution_records/t006/diagonal_retention_vector.json")
    assert path.is_file()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert len(data["D"]) == 1536
    assert data["n_dims"] == 1536
    assert abs(data["stats"]["D_mean"] - 0.3727618157863617) < 1e-5
