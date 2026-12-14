"""T005-S0 — Pretrained execution preparation (local only; no launch)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from routerinterp.execution.approvals import (
    is_activatable,
    load_approvals,
    lookup_approval,
)
from routerinterp.execution.budget import PreflightError, estimate_cost
from routerinterp.execution.t005s0_ops import (
    OPERATION_RUN_IDS,
    cmd_inventory,
    cmd_plan,
)
from routerinterp.execution.t005s0_ops import main as s0_main
from routerinterp.models.pytorch_smoke import run_pytorch_smoke
from routerinterp.models.s0_estimate import (
    CAMPAIGN_CAP_USD,
    checkpoint_download_spec,
    image_create_spec,
    l40s_smoke_spec,
    t005s0_cost_plan,
    volume_create_spec,
)
from routerinterp.runtime.fixtures import build_tiny_huginn


def _repo() -> Path:
    return Path(__file__).resolve().parents[1]


def test_authorizations_s0_proposed_not_activatable() -> None:
    rows = [r for r in load_approvals() if r.task_id == "T005-S0"]
    assert rows
    assert all(r.workspace_id == "ronithworks" for r in rows)
    assert all(r.status == "proposed" for r in rows)
    assert all(not is_activatable(r) for r in rows)
    for run_id in OPERATION_RUN_IDS.values():
        with pytest.raises(PreflightError, match="not active"):
            lookup_approval("T005-S0", run_id)


def test_fa3_authorizations_disabled_history_preserved() -> None:
    text = (_repo() / "configs" / "authorizations.toml").read_text(encoding="utf-8")
    assert "T005-B-total" in text
    assert "max_budget_usd = 18.0" in text
    assert "T005-B-image-build-R4" in text
    assert "4.25055" in text
    assert "T005-B-gpu-smoke" in text
    disabled = [
        r
        for r in load_approvals()
        if r.run_id
        in {
            "T005-B-image-build",
            "T005-B-image-build-R1",
            "T005-B-image-build-R2",
            "T005-B-image-build-R3",
            "T005-B-image-build-R4",
            "T005-B-gpu-smoke",
        }
    ]
    assert len(disabled) == 6
    assert all(r.disabled and r.status == "disabled" for r in disabled)
    assert all(not is_activatable(r) for r in disabled)
    # Historical non-FA3 rows remain loadable for ledger provenance.
    total = next(r for r in load_approvals() if r.run_id == "T005-B-total")
    assert is_activatable(total)
    assert total.max_budget_usd == 18.0


def test_cost_plan_within_five_dollar_envelope() -> None:
    plan = t005s0_cost_plan()
    assert plan["campaign_cap_usd"] == CAMPAIGN_CAP_USD == 5.0
    assert plan["within_campaign_cap"] is True
    assert plan["combined_maximum_estimated_usd"] <= 5.0
    assert plan["custom_cuda"] is False
    assert plan["fa3"] is False
    assert plan["activated"] is False
    assert plan["launched"] is False
    # Each op estimate must fit its proposed authorization budget.
    by_run = {
        "T005-S0-volume-create": estimate_cost(volume_create_spec()).total_usd,
        "T005-S0-image-create": estimate_cost(image_create_spec()).total_usd,
        "T005-S0-checkpoint-download": estimate_cost(
            checkpoint_download_spec()
        ).total_usd,
        "T005-S0-l40s-smoke": estimate_cost(l40s_smoke_spec()).total_usd,
    }
    approvals = {
        r.run_id: r for r in load_approvals() if r.task_id == "T005-S0"
    }
    for run_id, est in by_run.items():
        assert est <= approvals[run_id].max_budget_usd + 1e-9, run_id
    # Sum of per-op budgets ≤ campaign total.
    op_budget_sum = sum(
        approvals[rid].max_budget_usd for rid in by_run
    )
    assert op_budget_sum <= approvals["T005-S0-total"].max_budget_usd + 1e-9


def test_smoke_spec_enforceable_limits() -> None:
    spec = l40s_smoke_spec()
    assert spec.gpu == "L40S"
    assert spec.max_runtime_seconds == 900.0
    assert spec.startup_timeout_seconds == 300.0
    assert spec.retries == 0
    assert spec.max_containers == 1
    assert spec.min_containers == 0
    approval = next(
        r for r in load_approvals() if r.run_id == "T005-S0-l40s-smoke"
    )
    env = approval.resource_envelope()
    assert env == spec


def test_construct_local_registers_module_level_jobs() -> None:
    from routerinterp.execution.t005s0_ops import cmd_construct_local

    result = cmd_construct_local()
    assert result["remote_execution"] is False
    assert result["custom_cuda"] is False
    assert result["fa3"] is False
    assert result["download_function"] == "acquire_checkpoint_job"
    assert result["smoke_function"] == "l40s_smoke_job"
    assert result["image_function"] == "image_probe_job"
    assert result["smoke_kwargs"]["timeout"] == 900
    assert result["smoke_kwargs"]["retries"] == 0
    assert result["smoke_kwargs"]["max_containers"] == 1
    assert result["smoke_kwargs"]["gpu"] == "L40S"
    assert result["independent_app_lifecycles"] is True


def test_pipeline_inventory_no_launch() -> None:
    inv = cmd_inventory()
    assert inv["launched"] is False
    assert inv["authorizations_activated"] is False
    assert inv["workspace_id"] == "ronithworks"
    assert inv["custom_cuda"] is False
    assert inv["fa3"] is False
    assert inv["smoke_limits"]["timeout_seconds"] == 900
    assert inv["smoke_limits"]["retries"] == 0
    assert inv["smoke_limits"]["max_containers"] == 1
    assert inv["smoke_limits"]["gpu"] == "L40S"
    assert inv["apps"]["independent_lifecycles"] is True
    assert inv["cost_plan"]["within_campaign_cap"] is True


def test_plan_command_and_blocked_launches(capsys: pytest.CaptureFixture[str]) -> None:
    plan = cmd_plan()
    assert plan["stop_for_independent_audit"] is True
    assert plan["any_s0_activatable"] is False
    assert plan["authorizations_activated"] is False
    assert plan["workspace_id"] == "ronithworks"
    assert all(not row["is_activatable"] for row in plan["proposed_authorizations"])
    assert all(
        not row["is_activatable"] for row in plan["disabled_fa3_authorizations"]
    )
    assert len(plan["proposed_launch_sequence"]) == 4

    for cmd in (
        "volume-create",
        "image-create",
        "checkpoint-download",
        "l40s-smoke",
    ):
        rc = s0_main([cmd])
        assert rc == 1
        err = capsys.readouterr().err
        assert "not active" in err or "prepare-only" in err


def test_pytorch_smoke_on_tiny_fixture_records_metrics() -> None:
    model = build_tiny_huginn(seed=11)
    device = torch.device("cpu")
    result = run_pytorch_smoke(
        model,
        device=device,
        dtype=torch.float32,
        expect_logical_layers=model.logical_layer_count(),
    )
    assert result.passed, result.errors
    assert result.checks["finite_logits"] is True
    assert result.checks["logical_layer_executions"] is True
    assert result.checks["routing_traces_present"] is True
    assert result.checks["b1_repeatability"] is True
    assert result.checks["cached_continuation_equivalence"] is True
    assert result.checks["precision"] is True
    assert result.measurements["parameter_count"] > 0
    assert result.measurements["actual_device_type"] == "cpu"
    assert result.measurements["throughput_tokens_per_s"] is not None
    assert result.measurements["peak_gpu_memory_bytes"] is None


def test_execution_record_artifacts_exist() -> None:
    root = _repo() / "execution_records" / "migration"
    cost = root / "t005s0_cost_plan.json"
    inv = root / "t005s0_pipeline_inventory.json"
    assert cost.is_file()
    assert inv.is_file()
    cost_data = json.loads(cost.read_text(encoding="utf-8"))
    assert cost_data["within_campaign_cap"] is True
    assert cost_data["combined_maximum_estimated_usd"] <= 5.0
    inv_data = json.loads(inv.read_text(encoding="utf-8"))
    assert inv_data["launched"] is False


def test_task_doc_and_roadmap() -> None:
    task = (_repo() / "tasks" / "T005-S0.md").read_text(encoding="utf-8")
    assert "317bf4503740f62e51f870d34bda93a044fb49f8" in task
    assert "$0" in task or "$0.00" in task
    assert "ronithworks" in task
    assert "independent audit" in task.lower()
    roadmap = (_repo() / "ROADMAP.md").read_text(encoding="utf-8")
    assert "T005-S0" in roadmap
