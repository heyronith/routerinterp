"""T005-P-R1: budget-constrained redesign — local specification tests ($0)."""

from __future__ import annotations

import tomllib
from pathlib import Path

from routerinterp.models.compute_cost import (
    CostInputs,
    estimate_package_cost,
    load_lifetime_budget,
    planning_scenario_table,
)
from routerinterp.models.power_sim import (
    evaluate_test_cell_design,
    run_power_report,
    simulate_h1_power,
    simulate_h2_power,
)
from routerinterp.models.schedule import (
    HUGINN_500B_LOGICAL_LAYER_APPLICATIONS,
    build_huginn_execution_schedule,
    logical_layer_application_count,
)


def test_schedule_is_112() -> None:
    schedule = build_huginn_execution_schedule()
    assert len(schedule) == 112
    assert logical_layer_application_count(schedule) == 112
    assert HUGINN_500B_LOGICAL_LAYER_APPLICATIONS == 112
    assert schedule[:8] == tuple(range(8))
    assert schedule[8:20] == tuple(range(8, 20))
    assert schedule[-8:] == tuple(range(20, 28))
    # Eight recurrent passes.
    assert schedule.count(8) == 8
    assert schedule.count(19) == 8


def test_runtime_doc_says_112_not_104() -> None:
    text = Path("docs/MINIMAL_PYTORCH_RUNTIME.md").read_text(encoding="utf-8")
    assert "**112**" in text or "112**" in text
    lowered = text.lower()
    assert "104" not in text or "erratum" in lowered or "incorrectly" in lowered


def test_lifetime_budget_config() -> None:
    cfg = load_lifetime_budget()
    assert cfg["lifetime"]["lifetime_resource_budget_usd"] == 100.0
    assert cfg["lifetime"]["project_target_usd"] == 100.0
    assert cfg["lifetime"]["max_personal_expenditure_usd"] == 70.0
    assert cfg["lifetime"]["conservative_internal_cumulative_target_usd"] == 55.0
    assert cfg["lifetime"]["max_credits_toward_lifetime_usd"] == 30.0
    assert cfg["lifetime"]["overrun_requires_explicit_user_approval"] is True
    assert cfg["termination_gates"]["require_h1_before_h2_confirmatory"] is True
    assert cfg["termination_gates"]["h3_pre_registered_exploratory"] is True
    assert cfg["termination_gates"]["defer_replication"] is True


def test_compute_cost_calculator_l40s() -> None:
    breakdown = estimate_package_cost(
        CostInputs(n_full_forwards=100, gpu="L40S", sec_per_full_forward_b1=0.5)
    )
    assert breakdown.logical_layers_per_full_forward == 112
    assert breakdown.gpu_usd > 0
    assert breakdown.with_debug_usd >= breakdown.subtotal_usd
    table = planning_scenario_table(gpu="L40S", sec_per_full_forward_b1=0.5)
    assert "h1_pilot_three_layer_cache" in table
    assert table["h1_pilot_three_layer_cache"].n_continuation_calls > 0
    assert breakdown.assumptions["linear_batch_speedup_assumed"] is False


def test_power_sims_and_test_cell_without_sealed_access() -> None:
    from routerinterp.models.power_sim import H1SimConfig, H2SimConfig

    cell = evaluate_test_cell_design()
    assert cell["stories_per_topic_category_cell"] == 2
    assert cell["test_narratives_total"] == 280
    assert cell["sealed_test_accessed"] is False
    assert cell["repartition_without_approval"] is False
    h1_cfg = H1SimConfig(n_simulations=200, control_draws=8)
    h2_cfg = H2SimConfig(n_simulations=200)
    h1 = simulate_h1_power(h1_cfg)
    h2 = simulate_h2_power(h2_cfg)
    assert 0.0 <= h1.power <= 1.0
    assert 0.0 <= h2.power <= 1.0
    assert h1.n_simulations == 200
    assert "PRELIMINARY" in h1.notes
    report = run_power_report(h1=h1_cfg, h2=h2_cfg)
    assert report["not_inferential_power"] is True
    assert report["binding_decisions"]["h1"] == "confirmatory_subject_to_power"
    assert report["binding_decisions"]["h2"] == "confirmatory_gated_on_h1"
    assert report["binding_decisions"]["h3"] == "pre_registered_exploratory"


def test_docs_and_roadmap_amendments() -> None:
    for path in (
        "tasks/T005-P-R1.md",
        "docs/MODAL_WORKSPACE_MIGRATION.md",
        "docs/BUDGET_RECONCILIATION.md",
        "docs/VOLUNTEER_RATER_PROTOCOL.md",
        "docs/CAUSAL_ESTIMAND_SPEC.md",
        "docs/COMPUTE_FEASIBILITY.md",
        "ROADMAP.md",
    ):
        assert Path(path).is_file(), path
    causal = Path("docs/CAUSAL_ESTIMAND_SPEC.md").read_text(encoding="utf-8")
    assert "gated on H1" in causal or "gated_on_h1" in causal.lower()
    assert "B−C" in causal and "D−A" in causal
    roadmap = Path("ROADMAP.md").read_text(encoding="utf-8")
    assert "T005-P-R1" in roadmap
    assert "$100" in roadmap
    assert "L40S" in Path("docs/COMPUTE_FEASIBILITY.md").read_text(encoding="utf-8")


def test_model_and_compute_toml_l40s() -> None:
    with Path("configs/model.toml").open("rb") as handle:
        model = tomllib.load(handle)
    assert model["hardware"]["preferred_gpu"] == "L40S"
    assert model["hardware"]["feasibility_benchmark_gpu"] == "L40S"
    assert model["strategy"]["replication_deferred"] is True
    assert model["strategy"]["logical_layer_applications"] == 112
    with Path("configs/compute.toml").open("rb") as handle:
        compute = tomllib.load(handle)
    assert compute["limits"]["pilot_gpu_candidate"] == "L40S"


def test_pins_still_load_with_l40s_preferred() -> None:
    from routerinterp.models.pins import load_huginn_pins

    pins = load_huginn_pins()
    assert pins.preferred_gpu == "L40S"
    assert pins.hub_id == "IFM/LoopedLM-P1-moe-huginn-500b"
