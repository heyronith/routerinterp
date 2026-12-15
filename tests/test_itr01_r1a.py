"""ITR-01-R1-A — differential study execution readiness tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from modal_jobs.differential_runtime import (
    construct_differential_pipeline_locally,
    execute_l40s_differential_study,
)

from routerinterp.execution.budget import PreflightError
from routerinterp.fidelity.behavioral_carryover import (
    AGREEMENT_MIN,
    evaluate_carryover_agreement_gates,
    prediction_agreement_rate,
)
from routerinterp.fidelity.differential_harness import (
    EXPECTED_ROUTING_SITES,
    benign_floor_from_batch_pair,
    compare_path_outputs,
    enumerate_routing_sites,
    finite_value_check,
    gate_mass_distribution,
    output_distribution_kl,
    router_decision_margins,
)
from routerinterp.fidelity.differential_study import (
    PATHS,
    cost_envelope_differential_study,
    select_differential_prompts,
)
from routerinterp.fidelity.floor_acceptance import (
    aggregate_site_floor_results,
    site_floor_acceptance,
)
from routerinterp.fidelity.independent_forward import (
    independent_forward,
    weight_pack_from_module_state,
)
from routerinterp.fidelity.path_d import (
    investigate_stock_xllm_fa2_feasibility,
    path_d_eager_cpu_forward,
    path_d_independence_checks,
)
from routerinterp.fidelity.prepare_itr01_r1a import BASELINE_SHA
from routerinterp.runtime.attention import CausalAttention
from routerinterp.runtime.fixtures import build_tiny_huginn, expected_logical_layers
from routerinterp.runtime.flash_backend import (
    FlashAttentionUnavailableError,
    flash_attention_available,
    require_flash_attention_backend,
)


def test_baseline_sha() -> None:
    assert BASELINE_SHA == "355b9b2eee0f4e90f1311f5d4e29bcd9d7a5a690"


def test_path_d_not_path_c_reuse() -> None:
    ind = path_d_independence_checks()
    assert ind["ok"] is True
    assert ind["same_call_site"] is False
    assert ind["uses_huginn_minimal_causal_attention"] is False
    path_c = next(p for p in PATHS if p.path_id == "C")
    path_d = next(p for p in PATHS if p.path_id == "D")
    assert path_c.is_independent_comparator is False
    assert path_d.is_independent_comparator is True


def test_stock_xllm_feasibility_probe() -> None:
    report = investigate_stock_xllm_fa2_feasibility()
    assert report["ok"] is True
    assert report["fa3_restart_forbidden"] is True
    assert report["path_C_reuse_forbidden"] is True
    assert "selected_engine" in report


def test_path_c_flash_fail_closed_on_cpu() -> None:
    if flash_attention_available():
        pytest.skip("FLASH available on this host")
    with pytest.raises(FlashAttentionUnavailableError):
        require_flash_attention_backend(context="test_path_C")
    attn = CausalAttention(
        model_dim=16,
        num_heads=4,
        num_kv_heads=2,
        head_dim=4,
        rope_head_dim=4,
        rmsnorm_eps=1e-6,
        attention_backend="sdpa_flash",
    )
    x = torch.randn(1, 3, 16)
    # Minimal freqs: L x (D/2) complex
    freqs = torch.polar(torch.ones(3, 2), torch.zeros(3, 2))
    with pytest.raises(FlashAttentionUnavailableError):
        attn(x, freqs)


def test_enumerate_112_routing_sites() -> None:
    sites = enumerate_routing_sites()
    assert len(sites) == EXPECTED_ROUTING_SITES == 112
    assert sites[0] == ("prelude", 0, 0)
    assert any(s[0] == "recurrent" and s[1] == 7 for s in sites)
    assert sites[-1][0] == "coda"


def test_harness_metrics_on_tiny_fixture() -> None:
    model = build_tiny_huginn(seed=0)
    tokens = torch.randint(0, model.cfg.vocab_size, (1, 4))
    out_a = model(tokens, return_intermediates=True)
    assert isinstance(out_a, dict)
    # Independent path-D structure (eager on CPU).
    pack = weight_pack_from_module_state(model.state_dict(), model.cfg)
    out_d = path_d_eager_cpu_forward(tokens, pack)
    expected = expected_logical_layers(model.cfg)
    cmp = compare_path_outputs(
        out_a, out_d, n_experts=model.cfg.num_experts, expected_sites=expected
    )
    assert cmp["n_sites"] == expected
    assert cmp["all_finite"] is True
    # Decision margins / TVD helpers
    key = next(iter(out_a["routing"]))
    trace = out_a["routing"][key]
    margins = router_decision_margins(trace.router_logits, trace.indices)
    assert margins["n"] > 0
    mass = gate_mass_distribution(
        trace.scores, trace.indices, n_experts=model.cfg.num_experts
    )
    assert mass.shape == (model.cfg.num_experts,)
    kl = output_distribution_kl(out_a["logits"], out_d["logits"])
    assert kl >= 0.0
    fin = finite_value_check(out_a["logits"], out_d["logits"])
    assert fin["ok"] is True


def test_identical_batch_init_floor_constant() -> None:
    model = build_tiny_huginn(seed=1)
    row = torch.randint(0, model.cfg.vocab_size, (1, 3))
    tokens_b2 = row.repeat(2, 1)
    out_b1 = model(row, return_intermediates=True, identical_batch_init=True)
    out_b2 = model(tokens_b2, return_intermediates=True, identical_batch_init=True)
    assert isinstance(out_b1, dict) and isinstance(out_b2, dict)
    assert out_b1["identical_batch_init"] is True
    # Row-0 init path should match B=1 when identical_batch_init holds.
    floor = benign_floor_from_batch_pair(
        out_b1,
        out_b2,
        n_experts=model.cfg.num_experts,
        expected_sites=expected_logical_layers(model.cfg),
    )
    assert floor["ok"] is True
    assert floor["identical_batch_init_required"] is True


def test_floor_acceptance_positive_and_negative() -> None:
    # Zero floor → exact zero required (positive).
    pos0 = site_floor_acceptance(
        disagreement_rate=0.0, benign_floor_rate=0.0, n_tokens=8
    )
    assert pos0["passed"] is True
    # Zero floor → nonzero fails (negative).
    neg0 = site_floor_acceptance(
        disagreement_rate=1e-9, benign_floor_rate=0.0, n_tokens=8
    )
    assert neg0["passed"] is False
    # 2× rule positive / negative.
    pos = site_floor_acceptance(
        disagreement_rate=0.02, benign_floor_rate=0.01, n_tokens=8
    )
    neg = site_floor_acceptance(
        disagreement_rate=0.021, benign_floor_rate=0.01, n_tokens=8
    )
    assert pos["passed"] is True
    assert neg["passed"] is False
    # Inconclusive when floor undefined.
    inc = site_floor_acceptance(
        disagreement_rate=0.0, benign_floor_rate=None, n_tokens=8
    )
    assert inc["status"] == "inconclusive"
    assert inc["passed"] is False
    agg = aggregate_site_floor_results({"a": pos0, "b": pos})
    assert agg["ok"] is True
    agg_fail = aggregate_site_floor_results({"a": pos0, "b": neg0})
    assert agg_fail["ok"] is False


def test_carryover_separate_99_percent_gates() -> None:
    assert AGREEMENT_MIN == 0.99
    pos = evaluate_carryover_agreement_gates(
        hellaswag_preds_a=[0, 1, 2, 3],
        hellaswag_preds_b=[0, 1, 2, 3],
        arc_natural_preds_a=[1, 2],
        arc_natural_preds_b=[1, 2],
        arc_frozen_preds_a=[0, 0, 1],
        arc_frozen_preds_b=[0, 0, 1],
    )
    assert pos["ok"] is True
    assert all(g["ok"] for g in pos["gates"].values())
    # HS alone below 99% fails overall even if ARC passes.
    neg = evaluate_carryover_agreement_gates(
        hellaswag_preds_a=[0] * 100,
        hellaswag_preds_b=[0] * 98 + [1, 1],
        arc_natural_preds_a=[1] * 50,
        arc_natural_preds_b=[1] * 50,
        arc_frozen_preds_a=[2] * 50,
        arc_frozen_preds_b=[2] * 50,
    )
    assert neg["gates"]["hellaswag"]["ok"] is False
    assert neg["gates"]["arc_easy_natural"]["ok"] is True
    assert neg["ok"] is False
    rate = prediction_agreement_rate([0, 1], [0, 1])
    assert rate["rate"] == 1.0


def test_tokenizer_prompt_bins_include_256() -> None:
    prompts = select_differential_prompts()
    assert prompts["ok"] is True
    assert prompts["whitespace_heuristic_removed"] is True
    assert prompts["length_protocol"] == "pinned_tokenizer_exact_bin"
    assert prompts["all_bins_covered"] is True
    assert prompts["includes_256"] is True
    coverage = prompts["coverage_by_bin"]
    for b in (16, 32, 64, 128, 256):
        assert coverage[b] >= 1
    for p in prompts["prompts"]:
        assert p["n_tokens"] == p["seq_bin"]
        assert len(p["token_ids"]) == p["n_tokens"]


def test_cost_recalc_includes_protocols_and_reference() -> None:
    cost = cost_envelope_differential_study(n_prompts=64)
    fwd = cost["forward_counts"]
    assert fwd["includes_path_d_reference"] is True
    assert fwd["includes_both_scoring_protocols"] is True
    assert fwd["routing_sites_per_forward"] == 112
    assert fwd["behavioral_carryover"]["hellaswag_upstream_batched"] > 0
    assert fwd["behavioral_carryover"]["hellaswag_b1_per_choice"] > 0
    assert cost["startup_seconds"] > 0
    assert cost["authorized_to_spend"] is False
    assert cost["ok"] is True


def test_modal_prepare_refuses_proposed_launch() -> None:
    prep = construct_differential_pipeline_locally()
    assert prep["authorization_status"] in {"proposed", "active"}
    assert prep["authorized"] is False
    assert prep["paid_execution"] is False
    assert prep["no_T006"] is True
    assert prep["retries"] == 0
    assert prep["requires_verified_termination"] is True
    assert prep["durable_checkpoints"] is True
    with pytest.raises(PreflightError):
        execute_l40s_differential_study(authorization=None)


def test_preserved_f1_f5_not_overwritten() -> None:
    prior = Path("execution_records/itr01_r1")
    f1 = prior / "f1_rmsnorm_validation.json"
    f5 = prior / "f5_arc_normalization.json"
    assert f1.is_file() and f5.is_file()
    import json

    assert json.loads(f1.read_text())["ok"] is True
    assert json.loads(f5.read_text())["ok"] is True


def test_independent_forward_exposes_path_d_flags() -> None:
    model = build_tiny_huginn(seed=2)
    pack = weight_pack_from_module_state(model.state_dict(), model.cfg)
    tokens = torch.randint(0, model.cfg.vocab_size, (1, 3))
    out = independent_forward(tokens, pack, identical_batch_init=True)
    assert out["uses_path_c_causal_attention"] is False
    assert out["identical_batch_init"] is True
