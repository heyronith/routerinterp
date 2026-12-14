"""T005-M Part A: audit corrections for cost, cache kinds, power, budget."""

from __future__ import annotations

from pathlib import Path

import pytest

from routerinterp.models.compute_cost import (
    ContinuationKind,
    CostInputs,
    estimate_package_cost,
    load_lifetime_budget,
    planning_scenario_table,
    reconcile_resource_vs_personal,
)
from routerinterp.models.power_sim import run_power_report


def test_no_linear_batch_speedup_without_measured_seconds() -> None:
    with pytest.raises(ValueError, match="sec_per_batched_forward"):
        estimate_package_cost(
            CostInputs(n_full_forwards=8, batch_size=4, sec_per_full_forward_b1=0.5)
        )


def test_measured_batch_throughput_scenario() -> None:
    b1 = estimate_package_cost(
        CostInputs(n_full_forwards=8, batch_size=1, sec_per_full_forward_b1=0.5)
    )
    batched = estimate_package_cost(
        CostInputs(
            n_full_forwards=8,
            batch_size=4,
            sec_per_full_forward_b1=0.5,
            sec_per_batched_forward=0.8,  # scenario: not 0.5 and not 2.0
        )
    )
    assert b1.assumptions["linear_batch_speedup_assumed"] is False
    assert batched.assumptions["batching_model"] == "measured_or_scenario_call_seconds"
    assert batched.n_full_forward_calls == 2.0  # ceil(8/4)
    assert batched.assumptions["sec_per_batched_forward"] == 0.8


def test_fractional_batch_calls_use_ceil() -> None:
    # 5 examples / batch 4 → 2 calls, not 1.25
    breakdown = estimate_package_cost(
        CostInputs(
            n_full_forwards=5,
            n_cached_continuations=5,
            continuation_kind=ContinuationKind.H1_THREE_LAYER,
            batch_size=4,
            sec_per_batched_forward=1.0,
            startup_seconds=0.0,
        )
    )
    assert breakdown.n_full_forward_calls == 2.0
    assert breakdown.n_continuation_calls == 2.0


def test_invalid_cost_inputs_rejected() -> None:
    with pytest.raises(ValueError, match="batch_size"):
        estimate_package_cost(CostInputs(batch_size=0))
    with pytest.raises(ValueError, match="non-negative"):
        estimate_package_cost(CostInputs(n_full_forwards=-1))
    with pytest.raises(ValueError, match="sec_per_full_forward_b1"):
        estimate_package_cost(CostInputs(sec_per_full_forward_b1=0.0))
    with pytest.raises(ValueError, match="sec_per_batched_forward"):
        estimate_package_cost(
            CostInputs(batch_size=2, sec_per_batched_forward=-0.1)
        )


def test_h1_vs_h2_continuation_kinds_distinct() -> None:
    h1 = estimate_package_cost(
        CostInputs(
            n_full_forwards=10,
            n_cached_continuations=100,
            continuation_kind=ContinuationKind.H1_THREE_LAYER,
            tokens_per_sequence=200,
        )
    )
    h2 = estimate_package_cost(
        CostInputs(
            n_full_forwards=10,
            n_cached_continuations=100,
            continuation_kind=ContinuationKind.H2_FULL_TAIL,
            tokens_per_sequence=200,
        )
    )
    assert h1.assumptions["continuation_kind"] == "h1_three_layer"
    assert h2.assumptions["continuation_kind"] == "h2_full_tail"
    assert h1.assumptions["tokens_per_sequence_preserved"] == 200
    assert h2.assumptions["tokens_per_sequence_preserved"] == 200
    assert (
        h1.assumptions["continuation_cost_factor"]
        < h2.assumptions["continuation_cost_factor"]
    )
    assert h1.with_debug_usd < h2.with_debug_usd


def test_planning_scenarios_include_h1_h2_and_batched() -> None:
    table = planning_scenario_table(gpu="L40S")
    assert "h1_pilot_three_layer_cache" in table
    assert "h2_pilot_full_tail_cache" in table
    assert "batched_scenario_example" in table
    assert table["h1_pilot_three_layer_cache"].n_continuation_calls > 0


def test_budget_reconciliation_no_double_count() -> None:
    recon = reconcile_resource_vs_personal(
        gross_resource_usd=40.0, credits_applied_usd=30.0
    )
    assert recon["gross_resource_usd"] == 40.0
    assert recon["credits_applied_usd"] == 30.0
    assert recon["net_personal_expenditure_usd"] == 10.0
    assert recon["sum_check_usd"] == recon["gross_resource_usd"]
    # Credits cannot exceed gross.
    recon2 = reconcile_resource_vs_personal(
        gross_resource_usd=5.0, credits_applied_usd=30.0
    )
    assert recon2["credits_applied_usd"] == 5.0
    assert recon2["net_personal_expenditure_usd"] == 0.0


def test_lifetime_budget_target_not_auto_abandon() -> None:
    cfg = load_lifetime_budget()
    life = cfg["lifetime"]
    assert life["project_target_usd"] == 100.0
    assert life["overrun_requires_explicit_user_approval"] is True
    assert life["fail_closed_execution_authorizations"] is True
    gates = cfg["termination_gates"]
    assert gates["require_user_approval_if_project_target_exceeded"] is True
    assert gates["warn_if_project_target_ge_usd"] == 100.0
    assert gates["stop_if_personal_spent_ge_usd"] == 70.0
    phases = cfg["phase_ceilings"]
    total = (
        phases["historical_platform_counted_usd"]
        + phases["phase2_instrumentation_usd"]
        + phases["phase3_representations_usd"]
        + phases["phase4_causal_pilot_usd"]
        + phases["phase5_confirmatory_usd"]
        + phases["contingency_usd"]
    )
    assert abs(total - 55.0) < 1e-9
    assert cfg["historical"]["t005b_platform_billed_after_r4_usd"] == 5.06


def test_power_sims_labeled_preliminary() -> None:
    report = run_power_report()
    assert report["not_inferential_power"] is True
    assert "PRELIMINARY" in report["status"]
    assert "PRELIMINARY" in report["h1"]["notes"]
    assert "PRELIMINARY" in report["h2"]["notes"]
    assert report["calibrated_tests_required_before"] == "T017"


def test_docs_record_audit_corrections() -> None:
    budget = Path("docs/BUDGET_RECONCILIATION.md").read_text(encoding="utf-8")
    assert "gross = credits_applied + net_personal" in budget
    assert "explicit user approval" in budget.lower()
    compute = Path("docs/COMPUTE_FEASIBILITY.md").read_text(encoding="utf-8")
    assert "linear" in compute.lower()
    assert "H1 three-layer" in compute or "three-layer" in compute
    runtime = Path("docs/MINIMAL_PYTORCH_RUNTIME.md").read_text(encoding="utf-8")
    assert "H1_THREE_LAYER" in runtime or "three-layer" in runtime.lower()
    assert "sec_per_batched_forward" in runtime
    causal = Path("docs/CAUSAL_ESTIMAND_SPEC.md").read_text(encoding="utf-8")
    assert "preliminary effect-threshold" in causal.lower()
