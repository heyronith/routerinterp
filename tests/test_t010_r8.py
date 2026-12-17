"""T010-R8 pretrained smoke authorization. No GPU in pytest."""

from __future__ import annotations

import inspect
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
    run_pretrained_extraction_body,
    smoke_resource_envelope,
    spec_for_run,
)
from routerinterp.representations.readiness import (
    evidence_dir_for_attempt,
    inspect_production_launch_path,
    new_attempt_id,
)
from routerinterp.representations.remote_fs import (
    ATTACHED_CONFIG_FILES,
    FORBIDDEN_REMOTE_PATHS,
)
from routerinterp.representations.spec import (
    AUTHORIZED_EXPENDITURE_USD,
    BASELINE,
    CUMULATIVE_CEILING_USD,
    FAILED_R6_APP_ID,
    FULL_RUN_DISABLED,
    FULL_RUN_ID,
    PROPOSED_SMOKE_CEILING_USD,
    R2_SMOKE_RUN_ID,
    R4_SMOKE_RUN_ID,
    R6_SMOKE_RUN_ID,
    R8_SMOKE_RUN_ID,
    SMOKE_RUN_ID,
    T010_R7_ARCHIVE_COMMIT,
    T010_R7_GPU_PAID_EXECUTION_AUTHORIZED,
    T010_R8_PAID_EXECUTION_AUTHORIZED,
    TASK_ID,
)


def test_r8_baseline_budget_and_fresh_authorization() -> None:
    assert T010_R7_ARCHIVE_COMMIT == "cae56dce60ebb18e4cdf1051fbfcaf474dd0ae63"
    assert BASELINE == "cae56dce60ebb18e4cdf1051fbfcaf474dd0ae63"
    assert T010_R7_GPU_PAID_EXECUTION_AUTHORIZED is False
    assert T010_R8_PAID_EXECUTION_AUTHORIZED is True
    assert AUTHORIZED_EXPENDITURE_USD == 5.00
    assert CUMULATIVE_CEILING_USD == 5.00
    assert PROPOSED_SMOKE_CEILING_USD == 1.00
    assert FULL_RUN_DISABLED is True
    assert FAILED_R6_APP_ID == "ap-kyhW5hqIvsQQmbOKYSwY43"
    assert R8_SMOKE_RUN_ID != SMOKE_RUN_ID
    assert R8_SMOKE_RUN_ID != R2_SMOKE_RUN_ID
    assert R8_SMOKE_RUN_ID != R4_SMOKE_RUN_ID
    assert R8_SMOKE_RUN_ID != R6_SMOKE_RUN_ID
    envelope = smoke_resource_envelope()
    assert envelope["total_usd"] <= PROPOSED_SMOKE_CEILING_USD
    spec_for_run(R8_SMOKE_RUN_ID)
    rows = {(row.task_id, row.run_id): row for row in load_approvals()}
    original = rows[(TASK_ID, SMOKE_RUN_ID)]
    r2 = rows[(TASK_ID, R2_SMOKE_RUN_ID)]
    r4 = rows[(TASK_ID, R4_SMOKE_RUN_ID)]
    r6 = rows[(TASK_ID, R6_SMOKE_RUN_ID)]
    r8 = rows[(TASK_ID, R8_SMOKE_RUN_ID)]
    full = rows[(TASK_ID, FULL_RUN_ID)]
    assert is_activatable(original) is True
    assert is_activatable(r2) is True
    assert is_activatable(r4) is True
    assert is_activatable(r6) is True
    assert is_activatable(r8) is True
    assert float(original.max_budget_usd) == 1.00
    assert float(r2.max_budget_usd) == 2.00
    assert float(r4.max_budget_usd) == 3.00
    assert float(r6.max_budget_usd) == 4.00
    assert float(r8.max_budget_usd) == 5.00
    assert int(r8.retries) == 0
    assert r8.gpu == "L40S"
    assert is_activatable(full) is False
    status = budget_status()
    assert status["r8_smoke_authorized"] is True
    assert status["r8_paid_execution_authorized"] is True
    assert status["gpu_jobs_authorized"] is True
    assert status["additional_paid_execution_authorized"] is True
    assert status["r7_gpu_paid_execution_authorized"] is False
    assert status["full_run_authorized"] is False
    require_pretrained_extraction_authorization(R8_SMOKE_RUN_ID)
    with pytest.raises(PreflightError):
        require_pretrained_extraction_authorization(FULL_RUN_ID)
    with pytest.raises(PreflightError, match="ROUTERINTERP_T010_EXECUTE"):
        launch_modal_pretrained_extraction(R8_SMOKE_RUN_ID)


def test_r8_execute_preserves_historical_ledger_and_reuses_r7_layout() -> None:
    source = inspect.getsource(execute_t010_smoke.execute)
    preflight_source = inspect.getsource(execute_t010_smoke.preflight)
    module_source = inspect.getsource(execute_t010_smoke)
    assert "consumed.pop" not in source
    assert "preflight_ledger_restore" not in source
    assert "R8_SMOKE_RUN_ID" in source
    assert 'EVIDENCE_DIRNAME = "t010_r8"' in module_source
    assert "verify_fixture_artifact_retrieval" in source
    assert "already consumed" in preflight_source
    assert "previous T010 smoke ledger consumption is missing" in preflight_source
    assert "previous T010-R2 smoke ledger consumption is missing" in preflight_source
    assert "previous T010-R4 smoke ledger consumption is missing" in preflight_source
    assert "previous T010-R6 smoke ledger consumption is missing" in preflight_source
    assert "bind_verified_checkpoint_provenance" in inspect.getsource(
        run_pretrained_extraction_body
    )
    path = inspect_production_launch_path()
    assert path["ok"] is True
    assert path["attempt_isolated_evidence"] is True
    report = dry_run_modal_extraction(R8_SMOKE_RUN_ID)
    assert report["run_id"] == R8_SMOKE_RUN_ID
    assert report["would_contact_modal"] is False
    assert report["gpu_jobs_executed"] is False
    attempt = new_attempt_id()
    evidence = evidence_dir_for_attempt(attempt, root=Path("/tmp"))
    assert evidence == Path("/tmp") / "execution_records" / "t010_r8" / attempt
    assert "configs/dataset_qc.toml" in ATTACHED_CONFIG_FILES
    for rel in FORBIDDEN_REMOTE_PATHS:
        assert rel not in ATTACHED_CONFIG_FILES


def test_historical_r6_and_r7_evidence_preserved() -> None:
    assert Path("execution_records/t010_r6/summary.json").is_file()
    assert Path("execution_records/t010_r6/report.md").is_file()
    assert Path("execution_records/t010_r7/report.md").is_file()
    assert Path("execution_records/t010_r7/cpu/summary.json").is_file()
    assert Path("execution_records/t010_r7/gpu/gate.json").is_file()
