"""T010-R4 pretrained smoke authorization and retrieval gates. No GPU in pytest."""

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
    smoke_resource_envelope,
    spec_for_run,
)
from routerinterp.representations.readiness import (
    evidence_dir_for_attempt,
    monitor_root_for_attempt,
    new_attempt_id,
    volume_output_subdir_for_attempt,
    volume_retrieval_subdir_for_attempt,
)
from routerinterp.representations.spec import (
    AUTHORIZED_EXPENDITURE_USD,
    BASELINE,
    CUMULATIVE_CEILING_USD,
    FULL_RUN_DISABLED,
    FULL_RUN_ID,
    PROPOSED_SMOKE_CEILING_USD,
    R2_SMOKE_RUN_ID,
    R4_SMOKE_RUN_ID,
    SMOKE_RUN_ID,
    T010_R3_ARCHIVE_COMMIT,
    T010_R4_PAID_EXECUTION_AUTHORIZED,
    TASK_ID,
)


def test_r4_baseline_budget_and_fresh_authorization() -> None:
    assert T010_R3_ARCHIVE_COMMIT == "526e20848e1d935da33d30d19393807f3215a33b"
    assert BASELINE == "924f0fe7fe19e0ccd9018b3b18bbf54d5e5c5e5d"
    assert T010_R4_PAID_EXECUTION_AUTHORIZED is True
    assert AUTHORIZED_EXPENDITURE_USD == 4.00
    assert CUMULATIVE_CEILING_USD == 4.00
    assert PROPOSED_SMOKE_CEILING_USD == 1.00
    assert FULL_RUN_DISABLED is True
    assert R4_SMOKE_RUN_ID != SMOKE_RUN_ID
    assert R4_SMOKE_RUN_ID != R2_SMOKE_RUN_ID
    envelope = smoke_resource_envelope()
    assert envelope["total_usd"] <= PROPOSED_SMOKE_CEILING_USD
    spec_for_run(R4_SMOKE_RUN_ID)
    rows = {(row.task_id, row.run_id): row for row in load_approvals()}
    original = rows[(TASK_ID, SMOKE_RUN_ID)]
    r2 = rows[(TASK_ID, R2_SMOKE_RUN_ID)]
    r4 = rows[(TASK_ID, R4_SMOKE_RUN_ID)]
    full = rows[(TASK_ID, FULL_RUN_ID)]
    assert is_activatable(original) is True
    assert is_activatable(r2) is True
    assert is_activatable(r4) is True
    assert float(r4.max_budget_usd) == 3.00
    assert int(r4.retries) == 0
    assert r4.gpu == "L40S"
    assert is_activatable(full) is False
    status = budget_status()
    assert status["r4_smoke_authorized"] is True
    assert status["gpu_jobs_authorized"] is False
    assert status["additional_paid_execution_authorized"] is False
    assert status["full_run_authorized"] is False
    require_pretrained_extraction_authorization(R4_SMOKE_RUN_ID)
    with pytest.raises(PreflightError):
        require_pretrained_extraction_authorization(FULL_RUN_ID)
    with pytest.raises(PreflightError, match="ROUTERINTERP_T010_EXECUTE"):
        launch_modal_pretrained_extraction(R4_SMOKE_RUN_ID)


def test_r4_execute_uses_attempt_specific_paths_and_preserves_ledger() -> None:
    source = inspect.getsource(execute_t010_smoke.execute)
    preflight_source = inspect.getsource(execute_t010_smoke.preflight)
    module_source = inspect.getsource(execute_t010_smoke)
    assert "consumed.pop" not in source
    assert "preflight_ledger_restore" not in source
    assert "R6_SMOKE_RUN_ID" in source
    assert 'EVIDENCE_DIRNAME = "t010_r6"' in module_source
    assert "verify_fixture_artifact_retrieval" in source
    assert "already consumed" in preflight_source
    assert "previous T010-R2 smoke ledger consumption is missing" in preflight_source
    assert "volume_output_subdir_for_attempt" in module_source
    assert "t010/extraction" not in inspect.getsource(
        execute_t010_smoke._download_volume_artifacts
    )
    get_source = inspect.getsource(execute_t010_smoke._modal_volume_get_directory)
    assert "mkdir" in get_source
    assert "_modal_volume_get_directory" in inspect.getsource(
        execute_t010_smoke.verify_fixture_artifact_retrieval
    )
    assert "_modal_volume_get_directory" in inspect.getsource(
        execute_t010_smoke._download_volume_artifacts
    )
    report = dry_run_modal_extraction(R4_SMOKE_RUN_ID)
    assert report["run_id"] == R4_SMOKE_RUN_ID
    assert report["would_contact_modal"] is False
    assert report["gpu_jobs_executed"] is False


def test_fixture_retrieval_round_trip_without_modal(tmp_path: Path) -> None:
    attempt = new_attempt_id()
    report = execute_t010_smoke.verify_fixture_artifact_retrieval(
        attempt_id=attempt,
        dest=tmp_path / "retrieval",
        contact_modal=False,
    )
    assert report["ok"] is True
    assert report["checksums_matched"] is True
    assert report["gpu_jobs_executed"] is False
    assert report["contact_modal"] is False
    assert volume_output_subdir_for_attempt(attempt) == (
        f"t010/attempts/{attempt}/extraction"
    )
    assert volume_retrieval_subdir_for_attempt(attempt) == (
        f"t010/attempts/{attempt}/retrieval_fixture"
    )
    assert monitor_root_for_attempt(attempt) != monitor_root_for_attempt(
        new_attempt_id()
    )
    evidence = evidence_dir_for_attempt(attempt, root=tmp_path)
    assert evidence == tmp_path / "execution_records" / "t010_r6" / attempt


def test_historical_t010_evidence_preserved() -> None:
    assert Path("execution_records/t010/summary.json").is_file()
    assert Path("execution_records/t010_r1/summary.json").is_file()
    assert Path("execution_records/t010_r2/summary.json").is_file()
    assert Path("execution_records/t010_r3/summary.json").is_file()
