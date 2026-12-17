"""T010-B-R1 resume extraction. No GPU in pytest."""

from __future__ import annotations

import inspect
import json
import time
from pathlib import Path

import pytest
from modal_jobs import t010_runtime

from routerinterp.datasets.isolation import denoising_path, development_path
from routerinterp.execution.approvals import is_activatable, load_approvals
from routerinterp.execution.budget import PreflightError, function_kwargs_from_spec
from routerinterp.execution.campaign_monitor import (
    default_operation_limits,
    start_detached,
)
from routerinterp.fidelity.monitored_launch import stop_numerical_monitor
from routerinterp.representations import execute_t010_b_r1
from routerinterp.representations.authorization import (
    budget_status,
    require_pretrained_extraction_authorization,
)
from routerinterp.representations.catalog import load_extraction_catalogs
from routerinterp.representations.job import (
    IndependentExtractionMonitor,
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
    MONITOR_OPERATION,
    N_ACTIVATION_VALUES_FULL,
    N_ACTIVATION_VECTORS_FULL,
    N_DENOISING_NEUTRALS,
    N_EXTRACT_TOTAL,
    N_PRIMARY_DISCOVERY,
    PRIMARY_POOL,
    R1_RECOVERY_RUN_ID,
    SMOKE_AGGREGATE_WATCHDOG_SECONDS,
    T010_B_ARCHIVE_COMMIT,
    T010_B_R1_PAID_EXECUTION_AUTHORIZED,
    TASK_ID,
)


def test_t010_b_r1_baseline_budget_and_recovery_authorization() -> None:
    assert T010_B_ARCHIVE_COMMIT == "a702058328c6b1e47325adbc477249584db101fa"
    assert BASELINE == "a702058328c6b1e47325adbc477249584db101fa"
    assert T010_B_R1_PAID_EXECUTION_AUTHORIZED is True
    assert AUTHORIZED_EXPENDITURE_USD == 7.00
    assert CUMULATIVE_CEILING_USD == 16.00
    assert FULL_RUN_DISABLED is False
    assert FULL_MAX_RUNTIME_SECONDS == 7200.0
    assert FULL_AGGREGATE_WATCHDOG_SECONDS == 7510.0
    assert R1_RECOVERY_RUN_ID == "T010-B-R1-pretrained-extraction-resume"
    envelope = full_resource_envelope()
    assert envelope["watchdog_seconds"] == FULL_AGGREGATE_WATCHDOG_SECONDS
    assert envelope["function_runtime_seconds"] == 7200.0
    assert envelope["retries"] == 0
    spec = spec_for_run(R1_RECOVERY_RUN_ID)
    kwargs = function_kwargs_from_spec(spec)
    assert kwargs["timeout"] == 7200
    assert kwargs["retries"] == 0
    rows = {(row.task_id, row.run_id): row for row in load_approvals()}
    recovery = rows[(TASK_ID, R1_RECOVERY_RUN_ID)]
    original = rows[(TASK_ID, FULL_RUN_ID)]
    assert is_activatable(recovery) is True
    assert is_activatable(original) is True
    assert float(recovery.max_budget_usd) == 7.00
    assert float(recovery.max_runtime_seconds) == 7200.0
    status = budget_status()
    assert status["t010_b_r1_paid_execution_authorized"] is True
    assert status["gpu_jobs_authorized"] is True
    require_pretrained_extraction_authorization(R1_RECOVERY_RUN_ID)
    with pytest.raises(PreflightError, match="ROUTERINTERP_T010_EXECUTE"):
        launch_modal_pretrained_extraction(R1_RECOVERY_RUN_ID)
    watchdog = extraction_watchdog(full_resource_spec(), stop_fn=lambda: None)
    assert watchdog.limit_seconds == 7510.0
    path = inspect_production_launch_path()
    assert path["ok"] is True
    assert path["attempt_isolated_evidence"] is True
    report = dry_run_modal_extraction(R1_RECOVERY_RUN_ID)
    assert report["run_id"] == R1_RECOVERY_RUN_ID
    attempt = new_attempt_id()
    evidence = evidence_dir_for_attempt(attempt, root=Path("/tmp"))
    assert evidence == Path("/tmp") / "execution_records" / "t010_b_r1" / attempt


def test_start_detached_passes_7510_limits_into_live_subprocess(
    tmp_path: Path,
) -> None:
    runtime = tmp_path / "runtime"
    final = tmp_path / "final"
    runtime.mkdir()
    final.mkdir()
    limits = execute_t010_b_r1.intended_full_run_monitor_limits()
    meta = start_detached(
        runtime_dir=runtime,
        final_dir=final,
        poll_seconds=0.2,
        heartbeat_seconds=0.4,
        limits=limits,
    )
    state_path = final / "monitor_state.json"
    deadline = time.time() + 10.0
    state: dict[str, object] = {}
    try:
        while time.time() < deadline:
            if state_path.is_file():
                state = json.loads(state_path.read_text(encoding="utf-8"))
                if dict(state.get("limits") or {}).get(MONITOR_OPERATION) is not None:
                    break
            time.sleep(0.1)
        observed = dict(state.get("limits") or {})
        assert meta["limits_passed_to_subprocess"] is True
        assert observed[MONITOR_OPERATION] == 7510.0
        assert observed["pretrained_extraction_smoke"] == 7510.0
        assert observed["pretrained_extraction_full"] == 7510.0
        assert observed[MONITOR_OPERATION] != SMOKE_AGGREGATE_WATCHDOG_SECONDS
        live = execute_t010_b_r1.verify_live_monitor_subprocess()
        assert live["ok"] is True
        assert live["mocked"] is False
        assert live["observed_seconds"] == 7510.0
        monitor = IndependentExtractionMonitor(
            runtime_dir=tmp_path / "job_runtime",
            final_dir=tmp_path / "job_final",
            mocked=False,
            watchdog_seconds=7510.0,
        )
        monitor.start()
        heartbeat = monitor.wait_for_heartbeats()
        assert heartbeat["ok"] is True
        live_job = monitor.require_live_watchdog_limit()
        assert live_job["ok"] is True
        assert live_job["observed_seconds"] == 7510.0
        monitor_stop = tmp_path / "job_final"
        stop_numerical_monitor(monitor_stop)
    finally:
        stop_numerical_monitor(final)
        time.sleep(0.4)


def test_recovered_artifacts_and_launcher_use_full_spec() -> None:
    if not (development_path().is_file() and denoising_path().is_file()):
        pytest.skip("local discovery records are absent")
    recovered = execute_t010_b_r1.verify_recovered_primary_artifacts()
    assert recovered["ok"] is True
    assert recovered["n_recovered_primary"] == 590
    assert recovered["n_remaining_primary"] == 250
    assert recovered["n_remaining_denoising"] == 120
    assert recovered["n_nonfinite_values"] == 0
    checkpoint = Path(
        "execution_records/t010_b/artifacts/extraction/primary/checkpoint.json"
    )
    assert checkpoint.is_file()
    if development_path().is_file() and denoising_path().is_file():
        hashes = execute_t010_b_r1.verify_frozen_discovery_hashes()
        assert hashes["ok"] is True
        catalogs = load_extraction_catalogs(require_full_count=True)
        assert len(catalogs[PRIMARY_POOL]) == N_PRIMARY_DISCOVERY
        assert len(catalogs[DENOISING_POOL]) == N_DENOISING_NEUTRALS
        assert recovered["next_unfinished_primary_record_id"] == str(
            catalogs[PRIMARY_POOL][590]["record_id"]
        )
    projection = execute_t010_b_r1.remaining_work_projection(recovered)
    assert projection["fits_function_runtime"] is True
    source = inspect.getsource(execute_t010_b_r1)
    assert 'EVIDENCE_DIRNAME = "t010_b_r1"' in source
    assert "consumed.pop" not in inspect.getsource(execute_t010_b_r1.execute)
    assert "already consumed" in inspect.getsource(execute_t010_b_r1.preflight)
    assert "7510" in inspect.getsource(execute_t010_b_r1.preflight)
    assert "verify_live_monitor_subprocess" in inspect.getsource(
        execute_t010_b_r1.preflight
    )
    assert "stage_recovered_primary_on_volume" in inspect.getsource(
        execute_t010_b_r1.execute
    )
    assert "FULL_AGGREGATE_WATCHDOG_SECONDS" in inspect.getsource(
        t010_runtime.create_detached_app
    )
    assert default_operation_limits()[MONITOR_OPERATION] == 910.0
    assert N_ACTIVATION_VECTORS_FULL == 7680
    assert N_ACTIVATION_VALUES_FULL == 11_796_480
    assert N_EXTRACT_TOTAL == 960


def test_historical_t010_b_evidence_preserved() -> None:
    assert Path("execution_records/t010_b/summary.json").is_file()
    assert Path("execution_records/t010_b/report.md").is_file()
    assert Path("execution_records/t010_b/failure_cause.json").is_file()
    summary = json.loads(
        Path("execution_records/t010_b/summary.json").read_text(encoding="utf-8")
    )
    assert summary["ok"] is False
    assert summary["scientific_acceptance_met"] is False
    assert Path("execution_records/t010_r8/summary.json").is_file()
