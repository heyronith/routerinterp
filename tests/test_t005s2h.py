"""T005-S2-H — Full behavioral fidelity validation preparation ($0)."""

from __future__ import annotations

from pathlib import Path

from routerinterp.execution.approvals import is_activatable, load_approvals
from routerinterp.execution.campaign_monitor import default_operation_limits
from routerinterp.fidelity.datasets import ARC_EASY_N_FULL, HELLASWAG_N_FULL
from routerinterp.fidelity.item_checkpoint import local_checkpoint_smoke
from routerinterp.fidelity.pilot import appendix_c_scoring_verification
from routerinterp.fidelity.prepare_s2h import (
    BASELINE_SHA,
    build_s2h_report,
    write_s2h_artifacts,
)
from routerinterp.fidelity.thresholds import fidelity_acceptance_thresholds
from routerinterp.fidelity.upstream_scoring import verify_upstream_scoring
from routerinterp.models.full_sweep_estimate import (
    ARC_CEILING_USD,
    ARC_RUN_ID,
    HS_CEILING_USD,
    HS_RUN_ID,
    full_sweep_authorization_bundle,
    proposed_arc_easy_full_authorization_row,
    proposed_hellaswag_full_authorization_row,
)


def test_baseline_matches_s2g_evidence() -> None:
    assert BASELINE_SHA == "d5e7bb8dc2e321c629e1d5f4006ab010a9a00b7d"


def test_separate_proposed_authorizations() -> None:
    # Historical S2-H prepare expected proposed; after S2-I activation rows are active.
    hs = proposed_hellaswag_full_authorization_row()
    arc = proposed_arc_easy_full_authorization_row()
    assert hs["status"] == "active"
    assert arc["status"] == "active"
    assert hs["run_id"] == HS_RUN_ID
    assert arc["run_id"] == ARC_RUN_ID
    assert hs["max_budget_usd"] == HS_CEILING_USD == 8.0
    assert arc["max_budget_usd"] == ARC_CEILING_USD == 5.0
    assert hs["run_id"] != arc["run_id"]
    bundle = full_sweep_authorization_bundle()
    assert bundle["ok"] is True
    assert bundle["authorized"] is True
    rows = [
        r
        for r in load_approvals()
        if r.task_id == "T005-S2-H" and r.run_id in {HS_RUN_ID, ARC_RUN_ID}
    ]
    assert len(rows) == 2
    assert all(r.status == "active" for r in rows)
    assert all(is_activatable(r) is True for r in rows)


def test_locked_behavioral_thresholds_preserved() -> None:
    thr = fidelity_acceptance_thresholds()
    assert thr["locked_before_execution"] is True
    b = thr["behavioral"]
    assert float(b["B1_hellaswag_val_0shot_acc"]["published_target_pp"]) == 55.10
    assert float(b["B2_arc_easy_frozen_expert"]["published_delta_pp"]) == -9.6
    assert float(b["B1_hellaswag_val_0shot_acc"]["absolute_tolerance_pp"]) == 1.0
    assert float(b["B2_arc_easy_frozen_expert"]["absolute_tolerance_pp"]) == 1.5


def test_appendix_c_and_upstream_scoring() -> None:
    appendix = appendix_c_scoring_verification()
    assert appendix["ok"] is True
    ids = {c["id"] for c in appendix["checks"]}
    assert "primary_doc_appendix_c" in ids
    assert "runtime_flag_wired" in ids
    assert "published_delta_locked" in ids
    upstream = verify_upstream_scoring(fetch_remote=True)
    assert upstream["ok"] is True
    assert upstream["all_digests_match"] is True


def test_item_checkpoint_resume(tmp_path: Path) -> None:
    smoke = local_checkpoint_smoke(tmp_path)
    assert smoke["ok"] is True
    assert smoke["resumable"] is True
    assert smoke["coverage"]["complete_dataset_coverage"] is True


def test_monitor_deadlines_align_with_full_envelopes() -> None:
    limits = default_operation_limits()
    from routerinterp.models.full_sweep_estimate import (
        l40s_arc_easy_full_spec,
        l40s_hellaswag_full_spec,
    )
    from routerinterp.models.s0_estimate import watchdog_seconds_for_spec

    assert limits["hellaswag_full"] == watchdog_seconds_for_spec(
        l40s_hellaswag_full_spec()
    )
    assert limits["arc_easy_paired_full"] == watchdog_seconds_for_spec(
        l40s_arc_easy_full_spec()
    )


def test_prepare_artifacts(tmp_path: Path) -> None:
    written = write_s2h_artifacts(out_dir=tmp_path)
    assert written["ok"] is True
    assert (tmp_path / "SUMMARY.json").is_file()
    assert (tmp_path / "distributions.json").is_file()
    assert (tmp_path / "item_checkpointing.json").is_file()
    assert (tmp_path / "proposed_hellaswag_authorization.json").is_file()
    assert (tmp_path / "proposed_arc_easy_authorization.json").is_file()
    report = build_s2h_report(work_tmp=tmp_path / "work2")
    assert report["ok"] is True
    assert report["baseline"] == BASELINE_SHA
    assert report["hellaswag_full_plan"]["n_examples"] == HELLASWAG_N_FULL
    assert report["arc_easy_paired_full_plan"]["n_examples"] == ARC_EASY_N_FULL
    assert report["dataset_coverage"]["ok"] is True
    assert report["distributions"]["ok"] is True
    assert report["authorization_status"]["hellaswag_status"] == "active"
    assert report["authorization_status"]["arc_easy_status"] == "active"
    assert report["locked_behavioral_thresholds"]["preserved_unchanged"] is True
    mean = report["arc_easy_paired_full_plan"]["mean_choices_actual"]
    assert mean >= 3.0
    assert report["ok"] is True
