"""T007 / T007-R1 causal instrumentation CPU fixture tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from routerinterp.architecture.mapping import END_OF_CORE_PHYSICAL_LAYER
from routerinterp.architecture.reinjection import injection_operator_tensors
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
from routerinterp.instrumentation.geometry import (
    assert_causal_runtime_policy,
    assert_cfg_matches_actual_modules,
    assert_checkpoint_provenance,
    assert_matched_causal_inputs,
    assert_runtime_version_pin,
    is_cpu_fixture_model,
)
from routerinterp.instrumentation.hooks import verify_injection_against_captured
from routerinterp.instrumentation.intervention import apply_end_of_core_intervention
from routerinterp.instrumentation.positive_control import (
    ENGINEERING_POSITIVE_CONTROL_ID,
    T008_ACCEPTANCE_CRITERIA,
    engineering_positive_control_spec,
    engineering_representation_delta,
    run_engineering_positive_control,
)
from routerinterp.instrumentation.routing_override import (
    RoutingOverrideError,
    override_dicts_for_iteration,
    recompute_tokens_per_expert,
)
from routerinterp.runtime.attention import CausalAttention
from routerinterp.runtime.config import tiny_fixture_config
from routerinterp.runtime.fixtures import build_tiny_huginn
from routerinterp.runtime.moe import topk_sigmoid_route


def _tiny(loop_times: int = 4):
    cfg = tiny_fixture_config(loop_times=loop_times)
    model = build_tiny_huginn(seed=0, cfg=cfg)
    gen = torch.Generator().manual_seed(1)
    tokens = torch.randint(0, model.cfg.vocab_size, (1, 5), generator=gen)
    return model, tokens


def test_hook_record_injection_and_routing() -> None:
    model, tokens = _tiny()
    assert is_cpu_fixture_model(model)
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
    assert rec.extras["application_count"] == 1
    assert rec.extras["runtime_policy"]["runtime_mode"] == "cpu_fixture"
    assert rec.extras["intervention_window"]["end_of_core_physical_layer"] == (
        model.cfg.loop_end_layer - 1
    )
    assert 0 in rec.end_of_core_states
    assert 0 in rec.extras["end_of_core_pre_intervention"]
    assert len(rec.injection_records) == model.cfg.loop_times
    assert rec.routing_key_count() == model.logical_layer_count()
    for inj in rec.injection_records:
        chk = verify_injection_against_captured(
            model, inj, rec.input_embeds, atol=1e-4
        )
        assert chk["ok"]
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
    meta = b.extras["intervention_meta"]
    assert meta["single_shot"] is True
    assert meta["application_count"] == 1
    assert meta["selected_token_isolation"] is True
    assert b.extras["application_count"] == 1

    pre_a = a.extras["end_of_core_pre_intervention"][0]
    pre_b = b.extras["end_of_core_pre_intervention"][0]
    assert torch.equal(pre_a, pre_b)

    post = meta["post_intervention_state"]
    pre = meta["pre_intervention_state"]
    assert torch.equal(pre, pre_b)
    assert not torch.equal(post, pre)
    # Selected-token isolation: only position 2 differs from pre.
    assert torch.equal(post[:, 0, :], pre[:, 0, :])
    assert torch.equal(post[:, 1, :], pre[:, 1, :])
    assert torch.equal(post[:, 3, :], pre[:, 3, :])
    assert not torch.equal(post[:, 2, :], pre[:, 2, :])
    # Preserved in end_of_core maps.
    assert torch.equal(b.end_of_core_states[0], post)


def test_clamp_to_self_and_replay_to_self() -> None:
    model, tokens = _tiny()
    for mode in ("indices_and_weights", "indices_only"):
        cself = clamp_to_self_identity(
            model, tokens, intervention_iteration=0, clamp_mode=mode
        )
        assert cself["ok"], cself
        assert cself["routing"]["ok"]
        assert cself["end_of_core_states"]["ok"]
        assert cself["state_trajectory"]["ok"]
        rself = replay_to_self_identity(
            model, tokens, intervention_iteration=0, clamp_mode=mode
        )
        assert rself["ok"], rself
        assert rself["routing"]["ok"]
        assert rself["end_of_core_states"]["ok"]
        assert rself["state_trajectory"]["ok"]


def test_causal_pack_abcd_route_reproduction() -> None:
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
    assert pack["ok"], pack
    assert set(pack["conditions"]) == {"A", "B", "C", "D"}
    assert pack["matched_inputs"]["identical_input_encoding"] is True
    assert pack["shared_encoding"]["exact_recurrent_init_equality"] is True
    assert pack["route_reproduction"]["C_vs_A"]["ok"]
    assert pack["route_reproduction"]["D_vs_B"]["ok"]
    assert pack["untargeted_free"]["C"]["ok"]
    assert pack["untargeted_free"]["D"]["ok"]
    assert all(chk["ok"] for chk in pack["injection_equation_checks"])
    checks = pack["intervention_checks"]
    assert checks["application_count"]["ok"]
    assert checks["selected_token_isolation"]["ok"]
    assert checks["pre_intervention_equality"]["ok"]
    assert checks["injection_verification_all_conditions"]["ok"]
    assert checks["injection_verification_all_conditions"]["by_condition"] == {
        "A": True,
        "B": True,
        "C": True,
        "D": True,
    }


def test_tokens_per_expert_recomputed_on_override() -> None:
    x = torch.randn(1, 4, 8)
    weight = torch.randn(6, 8)
    natural = topk_sigmoid_route(x, weight, n_experts=6, topk=2)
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
    # Non-unique identities
    with pytest.raises(ValueError, match="unique"):
        topk_sigmoid_route(
            x,
            weight,
            n_experts=4,
            topk=2,
            fixed_indices=torch.zeros(1, 3, 2, dtype=torch.long),
        )
    # Non-integer dtype
    with pytest.raises(ValueError, match="integer"):
        topk_sigmoid_route(
            x,
            weight,
            n_experts=4,
            topk=2,
            fixed_indices=torch.zeros(1, 3, 2, dtype=torch.float32),
        )
    # Negative / non-finite scores
    bad_scores = torch.tensor([[[-0.1, 1.1]]]).expand(1, 3, 2).contiguous()
    idx = torch.tensor([[[0, 1]]]).expand(1, 3, 2).contiguous()
    with pytest.raises(ValueError, match="nonnegative|normalized"):
        topk_sigmoid_route(
            x, weight, n_experts=4, topk=2, fixed_indices=idx, fixed_scores=bad_scores
        )


def test_override_incomplete_coverage_fail_closed() -> None:
    model, tokens = _tiny()
    a = run_causal_condition(
        model, tokens, condition="A", intervention_iteration=0
    )
    with pytest.raises(RoutingOverrideError, match="incomplete source coverage"):
        override_dicts_for_iteration(
            a.routing,
            iteration=1,
            mode="indices_and_weights",
            layer_ids=[model.cfg.loop_start_layer, 999],
            n_experts=model.cfg.num_experts,
            topk=model.cfg.num_activated_experts,
        )
    with pytest.raises(RoutingOverrideError, match="explicit non-empty"):
        override_dicts_for_iteration(
            a.routing,
            iteration=1,
            mode="indices_and_weights",
            layer_ids=[],
            n_experts=model.cfg.num_experts,
            topk=model.cfg.num_activated_experts,
        )


def test_mismatched_contrast_geometry_rejected() -> None:
    a = torch.zeros(1, 4, dtype=torch.long)
    b = torch.zeros(1, 5, dtype=torch.long)
    with pytest.raises(Exception):
        assert_matched_causal_inputs({"A": a, "B": b})
    bad = {
        "A": torch.zeros(2, 4, dtype=torch.long),
        "B": torch.zeros(2, 4, dtype=torch.long),
    }
    with pytest.raises(NumericalPolicyMismatchError):
        assert_matched_causal_inputs(bad)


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
    assert meta["application_count"] == 1
    assert meta["selected_token_isolation"] is True
    assert float(out[0, 1].sum().item()) == 8.0
    assert float(out[0, 0].sum().item()) == 0.0
    assert torch.equal(meta["pre_intervention_state"], state)
    assert torch.equal(meta["post_intervention_state"], out)


def test_positive_control_executable_on_cpu_fixture() -> None:
    model, tokens = _tiny(loop_times=4)
    spec = engineering_positive_control_spec(model)
    assert spec["control_id"] == ENGINEERING_POSITIVE_CONTROL_ID
    assert spec["executable_in_t007_r1_cpu_fixture"] is True
    assert spec["executable_in_t007_r2_cpu_fixture"] is True
    assert spec["pretrained_t008_validation_executed"] is False
    assert spec["parameters"]["target_expert_id"] == 0
    assert spec["parameters"]["logit_bias"] == 5.0
    assert "t008_acceptance_criteria" in spec
    assert T008_ACCEPTANCE_CRITERIA["require_AC_hidden_state_identity"] is True
    result = run_engineering_positive_control(
        model, tokens, intervention_iteration=0, logit_bias=8.0
    )
    assert result["ok"], result
    assert result["computation_reproduction"]["A_C_clean"]["ok"]
    assert result["computation_reproduction"]["B_D_engineered"]["ok"]
    assert result["detection"]["BC_hidden"] is True
    assert result["detection"]["DA_hidden"] is True
    assert result["downstream_representation_effects"]["B_minus_C_hidden_max_abs"] > 0
    assert result["downstream_representation_effects"]["D_minus_A_hidden_max_abs"] > 0
    assert result["zero_bias_negative_control"] is not None
    assert result["zero_bias_negative_control"]["ok"]
    assert result["pretrained_t008_validation_executed"] is False
    assert result["cpu_fixture_executed"] is True


def test_fixture_runtime_policy_separate_from_path_c() -> None:
    model, _tokens = _tiny()
    meta = assert_causal_runtime_policy(model)
    assert meta["runtime_mode"] == "cpu_fixture"
    assert meta["path_c_enforced"] is False
    assert meta["module_inspection"]["ok"] is True
    assert_cfg_matches_actual_modules(model)


def test_cfg_module_backend_discrepancy_rejected() -> None:
    model, _ = _tiny()
    mutated = False
    for module in model.modules():
        if isinstance(module, CausalAttention):
            module.attention_backend = "sdpa_flash"
            mutated = True
            break
    assert mutated
    with pytest.raises(NumericalPolicyMismatchError, match="discrepancy"):
        assert_cfg_matches_actual_modules(model)


def test_pretrained_policy_rejects_fixture_backends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, _ = _tiny()
    monkeypatch.setattr(
        "routerinterp.instrumentation.geometry.is_cpu_fixture_model",
        lambda _m: False,
    )
    with pytest.raises(NumericalPolicyMismatchError, match="attention_backend"):
        assert_causal_runtime_policy(model, allow_cpu_fixture=False)


def test_checkpoint_provenance_and_version_gates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(NumericalPolicyMismatchError, match="provenance"):
        assert_checkpoint_provenance(None)
    with pytest.raises(NumericalPolicyMismatchError, match="manifest_sha256"):
        assert_checkpoint_provenance({"checkpoint_id": "x", "manifest_sha256": "abc"})
    ok = assert_checkpoint_provenance(
        {
            "checkpoint_id": "moe_huginn_f1321d5",
            "manifest_sha256": "a" * 64,
        }
    )
    assert ok["ok"] is True
    monkeypatch.setattr(torch, "__version__", "2.6.0+cu124")
    assert_runtime_version_pin(require_cuda_build=True)
    monkeypatch.setattr(torch, "__version__", "2.6.0+cpu")
    assert_runtime_version_pin(require_cuda_build=False)
    with pytest.raises(NumericalPolicyMismatchError, match="CUDA"):
        assert_runtime_version_pin(require_cuda_build=True)
    monkeypatch.setattr(torch, "__version__", "2.5.0+cu124")
    with pytest.raises(NumericalPolicyMismatchError, match="torch version"):
        assert_runtime_version_pin(require_cuda_build=False)


def test_t006_diagonal_retention_vector_archived_fp32_distinct_from_bf16() -> None:
    path = Path("execution_records/t006/diagonal_retention_vector.json")
    assert path.is_file()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert len(data["D"]) == 1536
    assert data["n_dims"] == 1536
    assert abs(data["stats"]["D_mean"] - 0.3727618157863617) < 1e-5
    assert data["dtype_compute"] == "float32"
    note = Path("execution_records/t007_r1/retention_dtype_note.json")
    assert note.is_file()
    meta = json.loads(note.read_text(encoding="utf-8"))
    assert meta["archived_vector_dtype"] == "float32"
    assert meta["runtime_operator_dtype"] == "bfloat16"
    assert meta["archived_equals_runtime_bf16"] is False


def test_historical_records_restored_byte_for_byte() -> None:
    """T007-R1 restores pre-T007 historical bytes; corrections live under t007_r1.

    Uses recorded SHA-256 digests (shallow CI clones may lack the 9d1fcc6 object).
    """
    import hashlib

    report = json.loads(
        Path("execution_records/t007_r1/historical_restore.json").read_text(
            encoding="utf-8"
        )
    )
    assert report["historical_byte_source"].startswith("9d1fcc6")
    expected = report["restored_sha256"]
    for rel, digest in expected.items():
        got = hashlib.sha256(Path(rel).read_bytes()).hexdigest()
        assert got == digest, rel
    # Live corrections are recorded separately, not by mutating history.
    corrected = Path(
        "execution_records/t007_r1/locked_numerical_policy_corrected.json"
    )
    assert corrected.is_file()
    live = json.loads(corrected.read_text(encoding="utf-8"))
    assert live["prefix_cache_optimization_allowed"] is False


def test_bf16_runtime_retention_operator_available() -> None:
    model, _ = _tiny()
    ops_fp32 = injection_operator_tensors(model.input_injection, dtype=torch.float32)
    ops_bf16 = injection_operator_tensors(model.input_injection, dtype=torch.bfloat16)
    assert ops_fp32["D"].dtype == torch.float32
    assert ops_bf16["D"].dtype == torch.bfloat16
    assert ops_fp32["D"].dtype != ops_bf16["D"].dtype
