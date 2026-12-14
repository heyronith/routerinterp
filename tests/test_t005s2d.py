"""T005-S2-D — Behavioral fidelity pilot preparation (local; $0)."""

from __future__ import annotations

from pathlib import Path

from routerinterp.execution.approvals import is_activatable, load_approvals
from routerinterp.execution.budget import PreflightError, function_kwargs_from_spec
from routerinterp.execution.campaign_monitor import default_operation_limits
from routerinterp.fidelity.cache_boundary import (
    BOUNDARY_COMPLETED_RECURRENCES,
    local_boundary4_smoke,
)
from routerinterp.fidelity.datasets import (
    PILOT_N,
    deterministic_sample_indices,
    pinned_benchmark_datasets,
)
from routerinterp.fidelity.pilot import (
    appendix_c_scoring_verification,
    behavioral_pilot_readiness_report,
    run_local_pilot_smoke,
)
from routerinterp.fidelity.prepare_s2d import build_s2d_report, write_s2d_artifacts
from routerinterp.fidelity.reporting import (
    paired_intervention_effects,
    wilson_score_interval,
)
from routerinterp.models.pilot_estimate import (
    PILOT_CEILING_USD,
    PILOT_RUN_ID,
    PILOT_TASK_ID,
    l40s_pilot_spec,
    pilot_cost_plan,
    proposed_pilot_authorization_row,
)
from routerinterp.models.s0_estimate import watchdog_seconds_for_spec


def test_deterministic_sample_selection_stable() -> None:
    a = deterministic_sample_indices(10042, 100, seed=20251214)
    b = deterministic_sample_indices(10042, 100, seed=20251214)
    assert a == b
    assert len(a) == 100
    assert a == sorted(a)
    assert len(set(a)) == 100
    c = deterministic_sample_indices(10042, 100, seed=1)
    assert c != a


def test_pinned_datasets_not_downloaded() -> None:
    pins = pinned_benchmark_datasets()
    assert pins["downloaded"] is False
    assert pins["pilot_n"] == PILOT_N == 100
    assert pins["not_full_benchmark_equivalence"] is True
    hs = pins["hellaswag"]
    arc = pins["arc_easy"]
    assert hs["hf_revision"]
    assert arc["hf_revision"]
    assert len(hs["indices"]) == 100
    assert len(arc["indices"]) == 100
    assert len(hs["selection_plan_sha256"]) == 64
    assert hs["dataset_bytes_hash_status"] == "deferred_until_download"


def test_appendix_c_scoring_verification() -> None:
    v = appendix_c_scoring_verification()
    assert v["ok"] is True
    ids = {c["id"] for c in v["checks"]}
    assert "iterations_2_8_frozen_identities_recomputed_scores" in ids
    assert "runtime_flag_wired" in ids


def test_wilson_and_paired_reporting() -> None:
    ci = wilson_score_interval(55, 100)
    assert 0.0 <= ci["ci_low_pp"] <= ci["acc_pp"] <= ci["ci_high_pp"] <= 100.0
    baseline = [{"acc": 100.0, "label": 0, "pred": 0} for _ in range(50)] + [
        {"acc": 0.0, "label": 0, "pred": 1} for _ in range(50)
    ]
    treatment = [{"acc": 100.0, "label": 0, "pred": 0} for _ in range(40)] + [
        {"acc": 0.0, "label": 0, "pred": 1} for _ in range(60)
    ]
    paired = paired_intervention_effects(baseline, treatment)
    assert paired["n"] == 100
    assert paired["delta_pp"] == -10.0
    assert "mcnemar" in paired
    assert "delta_ci_95_pp" in paired


def test_cache_boundary_four_and_routing_reference() -> None:
    assert BOUNDARY_COMPLETED_RECURRENCES == 4
    smoke = local_boundary4_smoke(seed=0)
    assert smoke["ok"] is True
    assert smoke["cache_boundary"]["completed_recurrences"] == 4
    assert smoke["cache_boundary"]["indices_exact"] is True
    assert smoke["h1_cache_boundary"]["ok"] is True
    assert smoke["h2_cache_boundary"]["ok"] is True
    assert smoke["routing_vs_reference"]["ok"] is True
    assert smoke["routing_vs_reference"]["activation_source"] == (
        "recurrent_core_post_attention"
    )
    assert smoke["paid_execution"] is False


def test_local_pilot_smoke_and_readiness() -> None:
    local = run_local_pilot_smoke()
    assert local["ok"] is True
    assert local["diagnostic_pilot_only"] is True
    # Historical S2-D pin-only readiness (R1 acquires separately).
    report = behavioral_pilot_readiness_report(acquire_datasets=False)
    assert report["ok"] is True
    assert report["authorization_usd"] == 0
    assert report["proposed_authorization"]["status"] == "proposed"
    assert report["datasets"]["downloaded"] is False
    assert report["not_full_benchmark_equivalence"] is True


def test_pilot_authorization_proposed_within_two_dollars() -> None:
    row = proposed_pilot_authorization_row()
    assert row["status"] == "proposed"
    assert row["max_budget_usd"] == PILOT_CEILING_USD == 2.0
    assert row["run_id"] == PILOT_RUN_ID
    assert row["task_id"] == PILOT_TASK_ID
    plan = pilot_cost_plan()
    assert plan["within_ceiling"] is True
    assert plan["measured_stages_within_ceiling"] is True
    assert plan["breakdown_usd"]["total"] <= 2.0 + 1e-9
    matches = [
        r
        for r in load_approvals()
        if r.task_id == PILOT_TASK_ID and r.run_id == PILOT_RUN_ID
    ]
    assert len(matches) == 1
    assert matches[0].status == "proposed"
    assert is_activatable(matches[0]) is False


def test_monitor_deadlines_align_with_aggregate_watchdog() -> None:
    spec = l40s_pilot_spec()
    watchdog = watchdog_seconds_for_spec(spec)
    limits = default_operation_limits()
    assert limits["behavioral_pilot"] == watchdog
    assert limits["hellaswag_n100"] == watchdog
    assert limits["arc_easy_n100"] == watchdog
    # Full sweeps remain longer / separately gated.
    assert limits["hellaswag"] > watchdog
    assert limits["arc_easy"] > watchdog


def test_pilot_entrypoint_blocked_while_proposed() -> None:
    from modal_jobs.pilot_runtime import (
        PILOT_KWARGS,
        PILOT_SPEC,
        construct_pilot_pipeline_locally,
        execute_l40s_behavioral_pilot,
        require_active_pilot_auth,
    )

    from routerinterp.execution.budget import Authorization

    local = construct_pilot_pipeline_locally()
    assert local["authorized"] is False
    assert local["status"] == "proposed"
    assert local["within_ceiling"] is True
    assert local["monitor_deadlines"]["aligned_with_aggregate_watchdog"] is True
    assert PILOT_KWARGS == function_kwargs_from_spec(PILOT_SPEC)
    try:
        require_active_pilot_auth()
        raised = False
    except PreflightError:
        raised = True
    assert raised is True
    try:
        execute_l40s_behavioral_pilot(
            Authorization(task_id=PILOT_TASK_ID, run_id=PILOT_RUN_ID)
        )
        exec_raised = False
    except PreflightError:
        exec_raised = True
    assert exec_raised is True


def test_s2d_report_and_artifacts(tmp_path: Path) -> None:
    report = build_s2d_report()
    assert report["authorization_usd"] == 0
    assert report["ok"] is True
    assert report["proposed_authorization"]["status"] == "proposed"
    out = write_s2d_artifacts(out_dir=tmp_path)
    assert (tmp_path / "SUMMARY.json").is_file()
    assert (tmp_path / "ARTIFACT_HASHES.json").is_file()
    assert (tmp_path / "datasets.json").is_file()
    assert (tmp_path / "appendix_c_verification.json").is_file()
    assert out["artifact_count"] >= 8
