"""T010-B full discovery extraction authorization. No GPU in pytest."""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest
from modal_jobs import t010_runtime

from routerinterp.datasets.isolation import denoising_path, development_path
from routerinterp.execution.approvals import is_activatable, load_approvals
from routerinterp.execution.budget import PreflightError, function_kwargs_from_spec
from routerinterp.representations import execute_t010_b
from routerinterp.representations.authorization import (
    budget_status,
    require_pretrained_extraction_authorization,
)
from routerinterp.representations.catalog import load_extraction_catalogs
from routerinterp.representations.job import (
    dry_run_modal_extraction,
    extraction_watchdog,
    full_resource_envelope,
    full_resource_spec,
    launch_modal_pretrained_extraction,
    spec_for_run,
)
from routerinterp.representations.readiness import (
    evidence_dir_for_attempt,
    inspect_production_launch_path,
    new_attempt_id,
)
from routerinterp.representations.spec import (
    AUTHORIZED_EXPENDITURE_USD,
    BASELINE,
    CUMULATIVE_CEILING_USD,
    DENOISING_POOL,
    FULL_AGGREGATE_WATCHDOG_SECONDS,
    FULL_MAX_RUNTIME_SECONDS,
    FULL_RUN_DISABLED,
    FULL_RUN_ID,
    N_ACTIVATION_VALUES_FULL,
    N_ACTIVATION_VECTORS_FULL,
    N_DENOISING_NEUTRALS,
    N_EXTRACT_TOTAL,
    N_PRIMARY_DISCOVERY,
    PRIMARY_POOL,
    T010_B_PAID_EXECUTION_AUTHORIZED,
    T010_R8_ARCHIVE_COMMIT,
    TASK_ID,
)


def test_t010_b_baseline_budget_and_full_run_authorization() -> None:
    assert T010_R8_ARCHIVE_COMMIT == "a3c6a683d94af9c55ab1402b307c7ece729250e1"
    assert BASELINE == "a702058328c6b1e47325adbc477249584db101fa"
    assert T010_B_PAID_EXECUTION_AUTHORIZED is True
    assert AUTHORIZED_EXPENDITURE_USD == 7.00
    assert CUMULATIVE_CEILING_USD == 16.00
    assert FULL_RUN_DISABLED is False
    assert FULL_MAX_RUNTIME_SECONDS == 7200.0
    assert FULL_AGGREGATE_WATCHDOG_SECONDS == 7510.0
    assert N_PRIMARY_DISCOVERY == 840
    assert N_DENOISING_NEUTRALS == 120
    assert N_EXTRACT_TOTAL == 960
    assert N_ACTIVATION_VECTORS_FULL == 7680
    assert N_ACTIVATION_VALUES_FULL == 11_796_480
    envelope = full_resource_envelope()
    assert envelope["watchdog_seconds"] == FULL_AGGREGATE_WATCHDOG_SECONDS
    assert envelope["function_runtime_seconds"] == 7200.0
    assert envelope["retries"] == 0
    assert envelope["gpu"] == "L40S"
    assert envelope["total_usd"] <= AUTHORIZED_EXPENDITURE_USD
    spec = spec_for_run(FULL_RUN_ID)
    kwargs = function_kwargs_from_spec(spec)
    assert kwargs["timeout"] == 7200
    assert kwargs["retries"] == 0
    assert kwargs["startup_timeout"] == 300
    assert spec.startup_overhead_seconds == 300.0
    rows = {(row.task_id, row.run_id): row for row in load_approvals()}
    full = rows[(TASK_ID, FULL_RUN_ID)]
    assert is_activatable(full) is True
    assert float(full.max_budget_usd) == 7.00
    assert float(full.max_runtime_seconds) == 7200.0
    assert int(full.retries) == 0
    assert full.gpu == "L40S"
    status = budget_status()
    assert status["full_run_authorized"] is True
    assert status["t010_b_paid_execution_authorized"] is True
    assert status["gpu_jobs_authorized"] is True
    require_pretrained_extraction_authorization(FULL_RUN_ID)
    with pytest.raises(PreflightError, match="ROUTERINTERP_T010_EXECUTE"):
        launch_modal_pretrained_extraction(FULL_RUN_ID)
    watchdog = extraction_watchdog(full_resource_spec(), stop_fn=lambda: None)
    assert watchdog.limit_seconds == 7510.0
    path = inspect_production_launch_path()
    assert path["ok"] is True
    assert path["attempt_isolated_evidence"] is True
    report = dry_run_modal_extraction(FULL_RUN_ID)
    assert report["run_id"] == FULL_RUN_ID
    assert report["would_contact_modal"] is False
    attempt = new_attempt_id()
    evidence = evidence_dir_for_attempt(attempt, root=Path("/tmp"))
    assert evidence == Path("/tmp") / "execution_records" / "t010_b_r1" / attempt


def test_t010_b_catalogs_hashes_and_launcher_use_full_spec() -> None:
    if development_path().is_file() and denoising_path().is_file():
        hashes = execute_t010_b.verify_frozen_discovery_hashes()
        assert hashes["ok"] is True
        assert hashes["test_narratives_accessed"] is False
        assert hashes["validation_narratives_extracted"] is False
        catalogs = load_extraction_catalogs(require_full_count=True)
        assert len(catalogs[PRIMARY_POOL]) == 840
        assert len(catalogs[DENOISING_POOL]) == 120
    projection = execute_t010_b.r8_throughput_projection()
    assert projection["fits_function_runtime"] is True
    assert projection["function_runtime_seconds"] == 7200.0
    runtime_source = inspect.getsource(t010_runtime.get_gpu_runtime)
    create_source = inspect.getsource(t010_runtime.create_detached_app)
    assert "spec_for_run(run_id)" in runtime_source
    assert "full_resource_spec" in inspect.getsource(t010_runtime)
    assert "FULL_AGGREGATE_WATCHDOG_SECONDS" in create_source
    assert "7200" in inspect.getsource(execute_t010_b.preflight)
    module_source = inspect.getsource(execute_t010_b)
    assert 'EVIDENCE_DIRNAME = "t010_b"' in module_source
    assert "consumed.pop" not in inspect.getsource(execute_t010_b.execute)
    assert "already consumed" in inspect.getsource(execute_t010_b.preflight)
    assert "7200" in inspect.getsource(execute_t010_b.preflight)
    assert "7510" in inspect.getsource(execute_t010_b.preflight)
    assert "R8_SMOKE_RUN_ID" in inspect.getsource(execute_t010_b.preflight)


def test_historical_r8_evidence_preserved() -> None:
    assert Path("execution_records/t010_r8/summary.json").is_file()
    assert Path("execution_records/t010_r8/report.md").is_file()
    assert Path("execution_records/t010_r7/report.md").is_file()
    assert Path("execution_records/t010/report.md").is_file()
