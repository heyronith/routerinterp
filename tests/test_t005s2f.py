"""T005-S2-F — Independent pretrained numerical fidelity prepare ($0)."""

from __future__ import annotations

from pathlib import Path

import torch

from routerinterp.execution.approvals import is_activatable, load_approvals
from routerinterp.execution.campaign_monitor import default_operation_limits
from routerinterp.fidelity.independent_forward import (
    assert_independent_import_graph,
    independent_forward,
    weight_pack_from_state_dict,
)
from routerinterp.fidelity.monitored_launch import (
    monitored_launch_protocol,
    start_numerical_monitor,
    stop_numerical_monitor,
)
from routerinterp.fidelity.numerical_compare import short_prompt_comparison
from routerinterp.fidelity.prepare_s2f import build_s2f_report, write_s2f_artifacts
from routerinterp.fidelity.thresholds import fidelity_acceptance_thresholds
from routerinterp.fidelity.upstream_scoring import verify_upstream_scoring
from routerinterp.models.numerical_estimate import (
    NUMERICAL_CEILING_USD,
    NUMERICAL_RUN_ID,
    NUMERICAL_TASK_ID,
    numerical_cost_plan,
    proposed_numerical_authorization_row,
)
from routerinterp.runtime.fixtures import build_tiny_huginn


def test_proposed_authorization_within_two_dollars() -> None:
    row = proposed_numerical_authorization_row()
    assert row["status"] == "active"
    assert row["max_budget_usd"] == NUMERICAL_CEILING_USD == 2.0
    plan = numerical_cost_plan()
    assert plan["within_ceiling"] is True
    assert plan["status"] == "active"
    matches = [
        r
        for r in load_approvals()
        if r.task_id == NUMERICAL_TASK_ID and r.run_id == NUMERICAL_RUN_ID
    ]
    assert len(matches) == 1
    assert matches[0].status == "active"
    assert is_activatable(matches[0]) is True


def test_independent_forward_matches_primary_short_prompt() -> None:
    report = short_prompt_comparison(seed=1, seq_len=3)
    assert report["ok"] is True
    assert report["independent_of_primary_forward"] is True
    assert report["import_graph"]["ok"] is True
    assert set(report["coverage"]) >= {
        "attention",
        "rope",
        "normalization",
        "expert_computation",
        "routing",
        "input_injection",
        "recurrent_initialization",
        "output_logits",
    }
    assert report["errors"]["logits_max_abs_err"] <= 1e-5


def test_independent_forward_no_primary_kernel_imports() -> None:
    graph = assert_independent_import_graph()
    assert graph["ok"] is True
    assert graph["import_hits"] == []


def test_locked_thresholds_applied() -> None:
    thr = fidelity_acceptance_thresholds()
    assert thr["locked_before_execution"] is True
    assert "F3_router_indices_exact" in thr["numerical"]
    report = short_prompt_comparison(seed=2, seq_len=2)
    assert "F3_router_indices_exact" in report["threshold_checks"]
    assert report["threshold_checks"]["F3_router_indices_exact"]["ok"] is True


def test_upstream_scoring_verification() -> None:
    v = verify_upstream_scoring(fetch_remote=True)
    assert v["ok"] is True
    assert v["all_digests_match"] is True
    assert v["all_fetched"] is True
    ids = {c["id"] for c in v["semantic_checks"]}
    assert "hellaswag_preprocess_matches_upstream_algorithm" in ids
    assert "arc_context_matches_upstream_get_context" in ids


def test_full_eval_plans_from_pilot_costs() -> None:
    from routerinterp.fidelity.eval_plans import full_benchmark_evaluation_plans

    plans = full_benchmark_evaluation_plans()
    assert plans["ok"] is True
    assert plans["authorized_for_sweeps"] is False
    hs_full = plans["hellaswag"]["stages"][-1]
    assert hs_full["n_examples"] == 10042
    assert hs_full["projected_ledger_usd"] > 0
    arc_full = plans["arc_easy_paired"]["stages"][-1]
    assert arc_full["n_examples"] == 2376


def test_monitor_restoration_includes_numerical_deadline() -> None:
    limits = default_operation_limits()
    assert "numerical_fidelity" in limits
    assert limits["numerical_fidelity"] > 0
    proto = monitored_launch_protocol()
    assert proto["restored_independent_monitor"] is True
    assert proto["ok"] is True


def test_start_detached_monitor_smoke(tmp_path: Path) -> None:
    runtime = tmp_path / "runtime"
    final = tmp_path / "final"
    runtime.mkdir()
    meta = start_numerical_monitor(
        runtime_dir=runtime,
        final_dir=final,
        poll_seconds=0.2,
        heartbeat_seconds=0.5,
    )
    assert meta["detached"] is True
    assert (final / "monitor_launch.json").is_file()
    assert (final / "monitor_limits.json").is_file()
    stop_numerical_monitor(final)
    # Give the monitor a moment; do not fail the suite if it is slow to exit.
    import time

    time.sleep(0.5)


def test_independent_pack_roundtrip_logits() -> None:
    model = build_tiny_huginn(seed=4)
    pack = weight_pack_from_state_dict(
        {k: v.detach().clone() for k, v in model.state_dict().items()},
        model.cfg,
    )
    tokens = torch.randint(0, model.cfg.vocab_size, (1, 2))
    out = independent_forward(tokens, pack)
    primary = model.forward(tokens)
    assert torch.allclose(out["logits"], primary.float(), atol=1e-5)


def test_prepare_artifacts(tmp_path: Path) -> None:
    written = write_s2f_artifacts(out_dir=tmp_path)
    # Historical prepare ok-gate expected proposed; after S2-G activation the
    # live report is no longer "prepare-proposed", but artifacts still write.
    assert (tmp_path / "SUMMARY.json").is_file()
    assert (tmp_path / "ARTIFACT_HASHES.json").is_file()
    assert written["artifact_count"] >= 2
    report = build_s2f_report()
    assert report["baseline"] == "e2448339f6ff133eb002c5dc195386521d78fc6d"
    assert report["authorization_activatable"] is True
