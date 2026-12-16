"""T010-R2 additional smoke authorization and ledger preservation."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import pytest

from routerinterp.execution.approvals import is_activatable, load_approvals
from routerinterp.execution.budget import PreflightError
from routerinterp.representations import execute_t010_smoke
from routerinterp.representations.authorization import (
    budget_status,
    require_pretrained_extraction_authorization,
)
from routerinterp.representations.job import (
    dry_run_modal_extraction,
    launch_modal_pretrained_extraction,
    smoke_resource_envelope,
    spec_for_run,
)
from routerinterp.representations.spec import (
    AUTHORIZED_EXPENDITURE_USD,
    BASELINE,
    CUMULATIVE_CEILING_USD,
    FAILED_T010_APP_ID,
    FULL_RUN_DISABLED,
    FULL_RUN_ID,
    PROPOSED_SMOKE_CEILING_USD,
    R2_SMOKE_RUN_ID,
    SMOKE_PRIMARY_CATEGORIES,
    SMOKE_RUN_ID,
    T010_R1_BASELINE,
    T010_R2_BASELINE,
    TASK_ID,
)


def test_r2_baseline_cumulative_ceiling_and_additional_smoke_row() -> None:
    assert T010_R1_BASELINE == "070a0ed51b59178b313fbe15ac1a2e43daf333ac"
    assert T010_R2_BASELINE == "dd217055ca3926253c2fdc03d7b08cd13fa9b6a7"
    assert BASELINE == "09cbb25b59ab5394b0dd0c3e4a4fc2f55ad701d5"
    assert AUTHORIZED_EXPENDITURE_USD == 2.00
    assert CUMULATIVE_CEILING_USD == 2.00
    assert PROPOSED_SMOKE_CEILING_USD == 1.00
    assert FULL_RUN_DISABLED is True
    assert FAILED_T010_APP_ID == "ap-6QgHwZbZK9Nlpm9n4zxAhA"
    assert R2_SMOKE_RUN_ID != SMOKE_RUN_ID
    assert SMOKE_PRIMARY_CATEGORIES == (
        "desperation",
        "relaxation",
        "calmness",
        "anxiety",
    )
    envelope = smoke_resource_envelope()
    assert envelope["total_usd"] <= PROPOSED_SMOKE_CEILING_USD
    spec_for_run(R2_SMOKE_RUN_ID)
    rows = {(row.task_id, row.run_id): row for row in load_approvals()}
    original = rows[(TASK_ID, SMOKE_RUN_ID)]
    r2 = rows[(TASK_ID, R2_SMOKE_RUN_ID)]
    full = rows[(TASK_ID, FULL_RUN_ID)]
    assert is_activatable(original) is True
    assert float(original.max_budget_usd) == 1.00
    assert is_activatable(r2) is True
    assert float(r2.max_budget_usd) == 2.00
    assert int(r2.retries) == 0
    assert is_activatable(full) is False
    status = budget_status()
    assert status["pretrained_extraction_authorized"] is False
    assert status["r2_smoke_authorized"] is True
    assert status["full_run_authorized"] is False
    require_pretrained_extraction_authorization(R2_SMOKE_RUN_ID)
    with pytest.raises(PreflightError):
        require_pretrained_extraction_authorization(FULL_RUN_ID)
    with pytest.raises(PreflightError, match="ROUTERINTERP_T010_EXECUTE"):
        launch_modal_pretrained_extraction(R2_SMOKE_RUN_ID)


def test_r2_dry_run_does_not_contact_modal() -> None:
    report = dry_run_modal_extraction(R2_SMOKE_RUN_ID)
    assert report["run_id"] == R2_SMOKE_RUN_ID
    assert report["would_contact_modal"] is False
    assert report["gpu_jobs_executed"] is False


def test_execute_preserves_prior_ledger_and_uses_r2_run_id() -> None:
    source = inspect.getsource(execute_t010_smoke.execute)
    preflight_source = inspect.getsource(execute_t010_smoke.preflight)
    assert "consumed.pop" not in source
    assert "preflight_ledger_restore" not in source
    assert "R2_SMOKE_RUN_ID" in source
    assert 'EVIDENCE_DIRNAME = "t010_r2"' in inspect.getsource(execute_t010_smoke)
    assert "already consumed" in preflight_source
    assert "previous T010 smoke ledger consumption is missing" in preflight_source
    assert "tempfile.gettempdir()" in inspect.getsource(execute_t010_smoke)


def test_r2_failed_execution_evidence_is_archived() -> None:
    root = Path("execution_records/t010_r2")
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    assert summary["ok"] is False
    assert summary["app_id"] is None
    assert summary["n_activation_vectors"] == 0
    assert summary["automatic_retry"] is False
    assert summary["scientific_acceptance_met"] is False
    assert Path("execution_records/t010/summary.json").is_file()
    assert Path("execution_records/t010_r1/summary.json").is_file()
