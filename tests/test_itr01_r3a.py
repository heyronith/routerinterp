"""ITR-01-R3-A behavioral completion: policy, preflight, campaign, prepare."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from routerinterp.fidelity.behavioral_carryover import AGREEMENT_MIN
from routerinterp.fidelity.behavioral_r3a_estimate import (
    CAMPAIGN_CEILING_USD,
    CPU_PREFLIGHT_CEILING_USD,
    CPU_PREFLIGHT_RUN_ID,
    GPU_CEILING_USD,
    GPU_RUN_ID,
    PINNED_TORCH_CUDA,
    TASK_ID,
    authorization_rows,
    campaign_cost_plan,
)
from routerinterp.fidelity.behavioral_r3a_job import _assert_choice_batch_geometry
from routerinterp.fidelity.behavioral_r3a_preflight import (
    build_cpu_preflight_report,
    finalize_preflight_report,
    verify_locked_policy_contract,
)
from routerinterp.fidelity.hellaswag import ChoiceTokens
from routerinterp.fidelity.numerical_policy import (
    SCIENTIFIC_BATCH_SIZE,
    SCIENTIFIC_ROW_INDEX,
    NumericalPolicyMismatchError,
    assert_matched_contrast_geometry,
    assert_scientific_batch_geometry,
    locked_policy_dict,
)
from routerinterp.fidelity.prepare_itr01_r3a import BASELINE_SHA, build_prepare_report

ROOT = Path(__file__).resolve().parents[1]


def test_campaign_cost_within_additional_three_dollars() -> None:
    plan = campaign_cost_plan()
    assert plan["campaign_ceiling_usd"] == CAMPAIGN_CEILING_USD == 3.0
    assert plan["within_campaign_ceiling"] is True
    assert plan["ok"] is True
    assert plan["sum_estimates_usd"] <= CAMPAIGN_CEILING_USD + 1e-9
    cpu = plan["cpu_preflight"]
    gpu = plan["gpu_behavioral"]
    assert cpu["run_id"] == CPU_PREFLIGHT_RUN_ID
    assert gpu["run_id"] == GPU_RUN_ID
    assert cpu["breakdown_usd"]["total"] <= CPU_PREFLIGHT_CEILING_USD + 1e-9
    assert gpu["breakdown_usd"]["total"] <= GPU_CEILING_USD + 1e-9
    assert cpu["resource_spec"]["gpu"] is None
    assert gpu["resource_spec"]["gpu"] == "L40S"
    assert cpu["no_automatic_retries"] is True
    assert gpu["no_T006"] is True
    assert gpu["pinned_torch_cuda"] == PINNED_TORCH_CUDA


def test_authorization_rows_proposed_split_ceilings() -> None:
    rows = authorization_rows(status="proposed")
    assert len(rows) == 2
    by_id = {r["run_id"]: r for r in rows}
    assert by_id[CPU_PREFLIGHT_RUN_ID]["max_budget_usd"] == CPU_PREFLIGHT_CEILING_USD
    assert by_id[GPU_RUN_ID]["max_budget_usd"] == GPU_CEILING_USD
    assert by_id[CPU_PREFLIGHT_RUN_ID].get("gpu") in (None, "")
    assert by_id[GPU_RUN_ID]["gpu"] == "L40S"
    assert all(r["status"] == "proposed" for r in rows)
    assert all(r["task_id"] == TASK_ID for r in rows)
    assert all(r["retries"] == 0 for r in rows)


def test_locked_policy_b1_row0_path_c() -> None:
    policy = verify_locked_policy_contract()
    assert policy["ok"] is True
    p = locked_policy_dict()
    assert p["scientific_batch_size"] == SCIENTIFIC_BATCH_SIZE == 1
    assert p["scientific_row_index"] == SCIENTIFIC_ROW_INDEX == 0
    assert p["path_id"] == "C"


def test_geometry_guards_reject_mismatched_shapes() -> None:
    a = torch.zeros(1, 8)
    b = torch.zeros(2, 8)
    with pytest.raises(NumericalPolicyMismatchError):
        assert_matched_contrast_geometry(tokens_a=a, tokens_b=b)
    with pytest.raises(NumericalPolicyMismatchError):
        assert_scientific_batch_geometry(torch.zeros(4, 16))


def test_choice_batch_geometry_enforces_b1() -> None:
    good = [
        ChoiceTokens(
            input_ids=[1, 2, 3],
            target_ids=[0, 2, 3],
            completion="a",
            full_text="x a",
        ),
        ChoiceTokens(
            input_ids=[4, 5],
            target_ids=[0, 5],
            completion="b",
            full_text="y b",
        ),
    ]
    _assert_choice_batch_geometry(good, device=torch.device("cpu"), context="test")
    # Empty choice list is a no-op (no shapes to assert).
    _assert_choice_batch_geometry([], device=torch.device("cpu"), context="empty")


def test_separate_99pct_agreement_gates_preserved() -> None:
    assert AGREEMENT_MIN == 0.99
    from routerinterp.fidelity.behavioral_carryover import (
        evaluate_carryover_agreement_gates,
    )

    pos = evaluate_carryover_agreement_gates(
        hellaswag_preds_a=[0] * 100,
        hellaswag_preds_b=[0] * 100,
        arc_natural_preds_a=[1] * 100,
        arc_natural_preds_b=[1] * 100,
        arc_frozen_preds_a=[2] * 100,
        arc_frozen_preds_b=[2] * 100,
    )
    assert pos["ok"] is True
    assert pos["enforce_separately"] is True
    assert set(pos["gates"]) == {
        "hellaswag",
        "arc_easy_natural",
        "arc_easy_frozen",
    }
    neg = evaluate_carryover_agreement_gates(
        hellaswag_preds_a=[0] * 100,
        hellaswag_preds_b=[1] * 100,
        arc_natural_preds_a=[1] * 100,
        arc_natural_preds_b=[1] * 100,
        arc_frozen_preds_a=[2] * 100,
        arc_frozen_preds_b=[2] * 100,
    )
    assert neg["ok"] is False
    assert neg["gates"]["hellaswag"]["ok"] is False
    assert neg["gates"]["arc_easy_natural"]["ok"] is True


def test_local_cpu_preflight_report() -> None:
    report = finalize_preflight_report(build_cpu_preflight_report())
    assert report["gpu_allocated"] is False
    assert report["ok"] is True
    assert report["report_sha256"]
    assert report["locked_policy"]["ok"] is True
    assert report["checkpoint_provenance_pins"]["ok"] is True
    assert report["subset"]["n_hellaswag"] == 350
    assert report["subset"]["n_arc_easy"] == 150


def test_authorizations_toml_contains_r3a_rows() -> None:
    from routerinterp.execution.approvals import load_approvals

    rows = [
        r
        for r in load_approvals()
        if r.task_id == TASK_ID
        and r.run_id in {CPU_PREFLIGHT_RUN_ID, GPU_RUN_ID}
    ]
    assert len(rows) == 2
    by_id = {r.run_id: r for r in rows}
    assert by_id[CPU_PREFLIGHT_RUN_ID].max_budget_usd == CPU_PREFLIGHT_CEILING_USD
    assert by_id[GPU_RUN_ID].max_budget_usd == GPU_CEILING_USD
    assert by_id[CPU_PREFLIGHT_RUN_ID].gpu is None
    assert by_id[GPU_RUN_ID].gpu == "L40S"
    assert by_id[CPU_PREFLIGHT_RUN_ID].status in {"proposed", "active"}
    assert by_id[GPU_RUN_ID].status in {"proposed", "active"}


def test_prepare_report_offline(tmp_path: Path) -> None:
    # Isolated root: do not overwrite archived execution_records/itr01_r3a.
    report = build_prepare_report(root=tmp_path)
    assert report["task_id"] == TASK_ID
    assert report["baseline_sha"] == BASELINE_SHA
    assert report["campaign_within_ceiling"] is True
    assert report["local_cpu_preflight_ok"] is True
    assert report["requires_cpu_preflight_before_gpu"] is True
    assert report["no_automatic_retries"] is True
    assert report["no_T006"] is True
    assert report["authorization_status"] == "proposed"
    assert report["ok"] is True
    evidence = tmp_path / "execution_records" / "itr01_r3a"
    assert (evidence / "SUMMARY.json").is_file()
    assert (evidence / "campaign_cost_plan.json").is_file()
    assert (evidence / "local_cpu_preflight.json").is_file()
    summary = json.loads((evidence / "SUMMARY.json").read_text(encoding="utf-8"))
    assert summary["ok"] is True
    # Archived originals remain present in the repo.
    archived = ROOT / "execution_records" / "itr01_r3a"
    assert (archived / "SUMMARY.json").is_file()


def test_runtime_refuses_gpu_without_cpu_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import modal_jobs.behavioral_r3a_runtime as rt

    from routerinterp.execution.budget import Authorization, PreflightError

    monkeypatch.setattr(rt, "_evidence_dir", lambda: tmp_path)
    with pytest.raises(PreflightError, match="CPU remote preflight"):
        rt.execute_gpu_behavioral(
            Authorization(task_id=TASK_ID, run_id=GPU_RUN_ID),
            require_cpu_preflight_ok=True,
        )
