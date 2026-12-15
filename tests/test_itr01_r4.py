"""ITR-01-R4 full Path-C behavioral revalidation prepare gates."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from routerinterp.fidelity.behavioral_acceptance import (
    evaluate_arc_easy_behavioral,
    evaluate_hellaswag_behavioral,
)
from routerinterp.fidelity.behavioral_r4_estimate import (
    CAMPAIGN_CEILING_USD,
    CPU_PREFLIGHT_CEILING_USD,
    CPU_PREFLIGHT_RUN_ID,
    GPU_CEILING_USD,
    GPU_RUN_ID,
    TASK_ID,
    authorization_rows,
    campaign_cost_plan,
)
from routerinterp.fidelity.numerical_policy import (
    POLICY_ID,
    SCIENTIFIC_BATCH_SIZE,
    SCIENTIFIC_ROW_INDEX,
    locked_policy_dict,
)
from routerinterp.fidelity.prepare_itr01_r4 import BASELINE_SHA, build_prepare_report

ROOT = Path(__file__).resolve().parents[1]


def test_campaign_cost_within_ten_dollars() -> None:
    plan = campaign_cost_plan()
    assert plan["campaign_ceiling_usd"] == CAMPAIGN_CEILING_USD == 10.0
    assert plan["within_campaign_ceiling"] is True
    assert plan["requires_expenditure_approval"] is False
    assert plan["ok"] is True
    assert plan["sum_estimates_usd"] <= CAMPAIGN_CEILING_USD + 1e-9
    assert (
        plan["authorization_ceilings_usd"]["sum"] <= CAMPAIGN_CEILING_USD + 1e-9
    )
    cpu = plan["cpu_preflight"]
    gpu = plan["gpu_full_behavioral"]
    assert cpu["run_id"] == CPU_PREFLIGHT_RUN_ID
    assert gpu["run_id"] == GPU_RUN_ID
    assert cpu["resource_spec"]["gpu"] is None
    assert gpu["resource_spec"]["gpu"] == "L40S"
    assert cpu["breakdown_usd"]["total"] <= CPU_PREFLIGHT_CEILING_USD + 1e-9
    assert gpu["breakdown_usd"]["total"] <= GPU_CEILING_USD + 1e-9
    assert gpu["n_hellaswag"] == 10042
    assert gpu["n_arc_easy"] == 2376
    assert gpu["no_threshold_relaxation"] is True
    assert gpu["no_T006"] is True


def test_authorization_rows_proposed() -> None:
    rows = authorization_rows(status="proposed")
    assert len(rows) == 2
    by_id = {r["run_id"]: r for r in rows}
    assert by_id[CPU_PREFLIGHT_RUN_ID]["max_budget_usd"] == CPU_PREFLIGHT_CEILING_USD
    assert by_id[GPU_RUN_ID]["max_budget_usd"] == GPU_CEILING_USD
    assert by_id[CPU_PREFLIGHT_RUN_ID].get("gpu") in (None, "")
    assert by_id[GPU_RUN_ID]["gpu"] == "L40S"
    assert all(r["retries"] == 0 for r in rows)
    assert all(r["task_id"] == TASK_ID for r in rows)


def test_authorizations_toml_contains_r4_rows() -> None:
    from routerinterp.execution.approvals import load_approvals

    rows = [
        r
        for r in load_approvals()
        if r.task_id == TASK_ID
        and r.run_id in {CPU_PREFLIGHT_RUN_ID, GPU_RUN_ID}
    ]
    assert len(rows) == 2
    by_id = {r.run_id: r for r in rows}
    assert by_id[CPU_PREFLIGHT_RUN_ID].status in {"proposed", "active"}
    assert by_id[GPU_RUN_ID].status in {"proposed", "active"}
    assert (
        by_id[CPU_PREFLIGHT_RUN_ID].max_budget_usd + by_id[GPU_RUN_ID].max_budget_usd
        <= CAMPAIGN_CEILING_USD + 1e-9
    )


def test_locked_path_c_policy() -> None:
    p = locked_policy_dict()
    assert p["policy_id"] == POLICY_ID
    assert p["path_id"] == "C"
    assert p["scientific_batch_size"] == SCIENTIFIC_BATCH_SIZE == 1
    assert p["scientific_row_index"] == SCIENTIFIC_ROW_INDEX == 0
    assert p["attention_backend"] == "sdpa_flash"
    assert p["rmsnorm_affine_gain_mode"] == "kernel_param_dtype"
    assert p["dtype_name"] == "bfloat16"


def test_s2i_acceptance_thresholds_preserved() -> None:
    hs = evaluate_hellaswag_behavioral(55.1)
    assert hs["acceptance_range_pp"] == [54.1, 56.1]
    assert hs["ok"] is True
    assert hs["thresholds_relaxed"] is False
    assert evaluate_hellaswag_behavioral(54.0)["ok"] is False
    assert evaluate_hellaswag_behavioral(56.2)["ok"] is False
    arc = evaluate_arc_easy_behavioral(-9.6)
    assert arc["acceptance_range_pp"] == [-11.1, -8.1]
    assert arc["ok"] is True
    assert evaluate_arc_easy_behavioral(-8.0)["ok"] is False
    assert evaluate_arc_easy_behavioral(-11.2)["ok"] is False
    assert evaluate_arc_easy_behavioral(1.0)["ok"] is False  # sign


def test_prepare_report_offline(tmp_path: Path) -> None:
    # Isolated root: do not overwrite archived execution_records/itr01_r4.
    report = build_prepare_report(root=tmp_path)
    assert report["task_id"] == TASK_ID
    assert report["baseline_sha"] == BASELINE_SHA
    assert report["campaign_within_ceiling"] is True
    assert report["requires_expenditure_approval"] is False
    assert report["local_cpu_preflight_ok"] is True
    assert report["acceptance_thresholds_ok"] is True
    assert report["reuses_s2i_full_benchmark_infrastructure"] is True
    assert report["no_automatic_retries"] is True
    assert report["no_T006"] is True
    assert report["authorization_status"] == "proposed"
    assert report["ok"] is True
    evidence = tmp_path / "execution_records" / "itr01_r4"
    assert (evidence / "SUMMARY.json").is_file()
    assert (evidence / "campaign_cost_plan.json").is_file()
    assert (evidence / "behavioral_acceptance_ranges.json").is_file()
    summary = json.loads((evidence / "SUMMARY.json").read_text(encoding="utf-8"))
    assert summary["ok"] is True
    archived = ROOT / "execution_records" / "itr01_r4"
    assert (archived / "SUMMARY.json").is_file()


def test_runtime_refuses_gpu_without_cpu_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import modal_jobs.behavioral_r4_runtime as rt

    from routerinterp.execution.budget import Authorization, PreflightError

    monkeypatch.setattr(rt, "_evidence_dir", lambda: tmp_path)
    with pytest.raises(PreflightError, match="CPU remote preflight"):
        rt.launch_detached_full_behavioral(
            Authorization(task_id=TASK_ID, run_id=GPU_RUN_ID),
            require_cpu_preflight_ok=True,
        )
