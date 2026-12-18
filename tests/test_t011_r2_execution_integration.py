"""T011-R2 execution integration tests ($0; no GPU). Updated for IER-01."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from routerinterp.datasets.paths import repo_root
from routerinterp.execution.budget import PreflightError
from routerinterp.representations.t011_r2.command import (
    cmd_analyze,
    cmd_launch,
    cmd_monitor,
    cmd_retrieve,
    run_full_command_path,
)
from routerinterp.representations.t011_r2.execute_modal import (
    expected_runtime_identity,
    picklable_mock_extract_factory,
    run_paired_sessions,
)
from routerinterp.representations.t011_r2.lifecycle import (
    MockExternalBackend,
    analyze_retrieved_activations,
    monitor_until_termination,
    retrieve_activations_from_volume,
)
from routerinterp.representations.t011_r2.pilot_catalog import (
    load_pilot_extraction_rows,
)
from routerinterp.representations.t011_r2.safeguards import (
    estimate_pilot_expenditure,
    verify_checkpoint_integrity,
)
from routerinterp.representations.t011_r2.spec import (
    HISTORICAL_PLANNING_CEILING_USD,
    N_BOOTSTRAP,
    PILOT_N_RECORDS,
    PILOT_PLANNING_CEILING_USD,
    PROPOSED_SESSION_A,
    PROPOSED_SESSION_B,
    TASK_ID,
)
from routerinterp.representations.t011_r2.t010_reuse import (
    MODELS_VOLUME,
    resolve_model_artifact_dir,
    worker_environment,
)


def _completed_payload() -> dict:
    return {
        "status": "completed",
        "n_records": PILOT_N_RECORDS,
        "checkpoint_integrity": {"ok": True},
        "observed_runtime": {"ok": True},
    }


def test_spec_task_and_ceiling() -> None:
    assert TASK_ID == "T011-R2-A-R5"
    assert PILOT_PLANNING_CEILING_USD == 15.0
    assert HISTORICAL_PLANNING_CEILING_USD == 1.69
    assert N_BOOTSTRAP == 2000
    est = estimate_pilot_expenditure()
    assert est["paired_sessions_envelope_usd"] < PILOT_PLANNING_CEILING_USD
    assert est["within_retained_ceiling"] is True


def test_t010_reuse_artifact_and_worker_env() -> None:
    env = worker_environment(
        session_id=PROPOSED_SESSION_A, auth_token="b" * 64
    )
    assert env["T011_R2_SESSION_ID"] == PROPOSED_SESSION_A
    assert env["ROUTERINTERP_REQUIRE_REMOTE_LAYOUT"] == "1"
    assert env["T011_R2_AUTH_TOKEN"] == "b" * 64
    path = resolve_model_artifact_dir(
        None, volume_mount="/models", require_exists=False
    )
    assert path == Path("/models/moe_huginn/500b")
    assert MODELS_VOLUME == "routerinterp-models"


def test_monitor_keeps_watchdogs_and_verifies_termination() -> None:
    backend = MockExternalBackend(
        call_results={
            "fc-a": _completed_payload(),
            "fc-b": _completed_payload(),
        }
    )
    result = monitor_until_termination(
        app_id="ap-test",
        sessions_spawned={
            PROPOSED_SESSION_A: {"function_call_id": "fc-a"},
            PROPOSED_SESSION_B: {"function_call_id": "fc-b"},
        },
        backend=backend,
        projected_envelope_usd=3.0,
    )
    assert result["ok"] is True
    assert result["verified_termination"] is True
    assert backend.poll_log == ["fc-a", "fc-b"]
    assert backend.stopped == ["ap-test"]
    stages = [s["stage"] for s in result["watchdog_stages"]]
    assert "monitor_start" in stages
    assert "sessions_terminated" in stages
    assert "app_stop_verified" in stages
    assert result["contacted_modal"] is False


def test_retrieve_and_analyze_refuse_mock_as_genuine(tmp_path: Path) -> None:
    rows = load_pilot_extraction_rows(repo_root())
    mirror = tmp_path / "mirror"
    run_paired_sessions(
        records=rows,
        extract_factory=picklable_mock_extract_factory,
        runtime_identity=expected_runtime_identity(),
        output_root=mirror,
        require_independent_processes=True,
        execution_sha="integ-sha",
    )
    assert len(rows) == PILOT_N_RECORDS
    integrity = verify_checkpoint_integrity(
        mirror / PROPOSED_SESSION_A,
        expected_execution_sha="integ-sha",
        require_complete=True,
    )
    assert integrity["ok"] is True

    backend = MockExternalBackend(
        volume_trees={
            f"t011_r2/{PROPOSED_SESSION_A}": mirror / PROPOSED_SESSION_A,
            f"t011_r2/{PROPOSED_SESSION_B}": mirror / PROPOSED_SESSION_B,
        }
    )
    retrieved = tmp_path / "retrieved"
    with pytest.raises(PreflightError, match="extractor_kind|refused|MOCK"):
        retrieve_activations_from_volume(
            dest_root=retrieved,
            backend=backend,
            expected_execution_sha="integ-sha",
            allow_mock_artifacts=False,
        )

    # Explicit test-only path still works for orchestration smoke.
    retrieve = retrieve_activations_from_volume(
        dest_root=retrieved,
        backend=backend,
        expected_execution_sha="integ-sha",
        allow_mock_artifacts=True,
    )
    assert retrieve["ok"] is True
    assert retrieve["synthetic"] is True
    assert retrieve["genuine_artifacts"] is False

    analyze = analyze_retrieved_activations(
        repo_root(),
        activations_root=retrieved,
        n_bootstrap=8,
        expected_execution_sha="integ-sha",
        allow_mock_artifacts=True,
        allow_test_bootstrap=True,
    )
    assert analyze["ok"] is True
    assert analyze["synthetic"] is True
    assert analyze["n_bootstrap"] == 8

    with pytest.raises(PreflightError, match="refuses allow_synthetic"):
        analyze_retrieved_activations(
            repo_root(),
            activations_root=retrieved,
            allow_synthetic=True,
            expected_execution_sha="integ-sha",
            allow_mock_artifacts=True,
            allow_test_bootstrap=True,
        )


def test_cmd_analyze_requires_retrieved_root(tmp_path: Path) -> None:
    with pytest.raises(PreflightError, match="execution-sha|execution_sha"):
        cmd_analyze(repo_root(), output_root=tmp_path / "missing")


def test_launch_refused_and_full_command_path(tmp_path: Path) -> None:
    launch = cmd_launch(repo_root(), already_spent_usd=0.0)
    assert launch["refused"] is True
    payload = run_full_command_path(
        repo_root(), tmp_output=tmp_path, n_bootstrap=8
    )
    assert payload["launch"]["refused"] is True
    assert payload["monitor"]["ok"] is True
    assert payload["monitor"]["verified_termination"] is True
    assert payload["mock_production_refused"]["ok"] is True
    assert payload["retrieve"]["synthetic"] is True
    assert payload["retrieve"]["genuine_artifacts"] is False
    assert payload["analyze"]["synthetic"] is True
    assert payload["analyze"]["n_bootstrap"] == 8
    assert payload["external_only_mocked"] is True
    assert payload["orchestration_and_analysis_real"] is True
    assert payload["closeout"]["stop_for_independent_audit"] is True
    assert payload["closeout"]["n_bootstrap"] == 8


def test_cmd_monitor_and_retrieve_local_only(tmp_path: Path) -> None:
    rows = load_pilot_extraction_rows(repo_root())
    run_paired_sessions(
        records=rows,
        extract_factory=picklable_mock_extract_factory,
        runtime_identity=expected_runtime_identity(),
        output_root=tmp_path,
        require_independent_processes=True,
        execution_sha="local-only",
    )
    backend = MockExternalBackend(
        call_results={
            "x": _completed_payload(),
            "y": _completed_payload(),
        }
    )
    monitor = cmd_monitor(
        app_id="ap-local",
        sessions_spawned={
            PROPOSED_SESSION_A: {"function_call_id": "x"},
            PROPOSED_SESSION_B: {"function_call_id": "y"},
        },
        backend=backend,
        projected_envelope_usd=1.0,
        already_spent_usd=0.0,
    )
    assert monitor["ok"] is True
    with pytest.raises(PreflightError, match="extractor_kind|refused|MOCK"):
        cmd_retrieve(
            output_root=tmp_path,
            local_only=True,
            expected_execution_sha="local-only",
            allow_mock_artifacts=False,
        )
    retrieve = cmd_retrieve(
        output_root=tmp_path,
        local_only=True,
        expected_execution_sha="local-only",
        allow_mock_artifacts=True,
    )
    assert retrieve["ok"] is True
    assert retrieve["synthetic"] is True
    ckpt = json.loads(
        (tmp_path / PROPOSED_SESSION_A / "checkpoint.json").read_text()
    )
    assert ckpt["binding"]["execution_sha"] == "local-only"
    assert ckpt["binding"]["extractor_kind"] == "mock"
