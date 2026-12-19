"""T011-R2-D-R2 execution-gate amendment ($0; mocked Modal/billing)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.t011_r2.authorization import (
    build_auth_payload,
    verify_worker_authorization,
)
from routerinterp.representations.t011_r2.execute_cpu_analysis import (
    apply_production_cpu_worker_environment,
    build_remote_analysis_payload,
    monitor_cpu_analysis_until_termination,
    packaging_manifest,
    path_c_volume_paths,
    persist_cpu_analysis_launch_state,
    production_cpu_worker_environment,
    require_accepted_cpu_analysis_result,
    run_authorized_branch_isolated,
    run_remote_cpu_analysis_body,
    verify_retrieved_output_hashes,
)
from routerinterp.representations.t011_r2.expenditure import (
    measure_app_billing,
    refresh_expenditure_snapshot,
)
from routerinterp.representations.t011_r2.spec import (
    ANALYSIS_CPU_OUTPUT_MOUNT,
    ANALYSIS_CPU_RUN_ID,
    AUTH_PROPAGATION_ENV,
    BASELINE,
    CPU_ANALYSIS_EXECUTE_ENV,
    EXECUTION_SHA_T011_R2_B,
    N_BOOTSTRAP,
    PATH_C_ACTIVATIONS_MOUNT_ROOT,
    PATH_C_EXTRACTION_APP_ID,
    TASK_ID,
)


def test_baseline_and_task() -> None:
    assert TASK_ID == "T011-R2-D-R2"
    assert BASELINE.startswith("6c72d9e")


def test_explicit_remote_volume_paths_not_local() -> None:
    volumes = path_c_volume_paths()
    assert volumes["path_c_extraction_app_id"] == PATH_C_EXTRACTION_APP_ID
    assert volumes["activations_mount_root"] == PATH_C_ACTIVATIONS_MOUNT_ROOT
    assert volumes["activations_mount_root"].startswith("/models/")
    assert volumes["analysis_output_mount"] == ANALYSIS_CPU_OUTPUT_MOUNT
    for meta in volumes["sessions"].values():
        assert meta["volume_remote"].startswith("t011_r2/ap-")
        assert meta["output_dir"].startswith("/models/t011_r2/ap-")
        assert "/Users/" not in meta["output_dir"]
    packaging = packaging_manifest()
    assert packaging["historical_activations_packaged"] is True


def test_production_worker_env_binds_auth_without_empty_injection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "routerinterp.representations.t011_r2.authorization.CPU_ANALYSIS_AUTHORIZED",
        True,
    )
    monkeypatch.setenv(AUTH_PROPAGATION_ENV, "")  # poisoned empty injection
    # Keep ROUTERINTERP_ROOT on the real repo for subsequent local tests.
    monkeypatch.setenv("ROUTERINTERP_ROOT", str(Path.cwd()))
    applied = apply_production_cpu_worker_environment()
    expected = dict(production_cpu_worker_environment())
    expected["ROUTERINTERP_ROOT"] = "/root"
    assert applied == expected
    # Re-assert production mapping then restore local root for the rest of the suite.
    assert AUTH_PROPAGATION_ENV not in applied
    assert AUTH_PROPAGATION_ENV not in os.environ
    assert os.environ.get(CPU_ANALYSIS_EXECUTE_ENV) == "1"
    monkeypatch.setenv("ROUTERINTERP_ROOT", str(Path.cwd()))

    auth = build_auth_payload(
        git_commit_sha="a" * 40,
        run_id=ANALYSIS_CPU_RUN_ID,
        paid_execution_authorized=True,
        cpu_analysis=True,
    )
    verified = verify_worker_authorization(auth)
    assert verified["ok"] is True
    assert os.environ.get(AUTH_PROPAGATION_ENV) == auth["auth_token"]
    os.environ.pop(AUTH_PROPAGATION_ENV, None)
    os.environ.pop(CPU_ANALYSIS_EXECUTE_ENV, None)


def test_empty_auth_env_does_not_block_when_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "routerinterp.representations.t011_r2.authorization.CPU_ANALYSIS_AUTHORIZED",
        True,
    )
    monkeypatch.setenv(AUTH_PROPAGATION_ENV, "")
    monkeypatch.setenv(CPU_ANALYSIS_EXECUTE_ENV, "1")
    auth = build_auth_payload(
        git_commit_sha="d" * 40,
        run_id=ANALYSIS_CPU_RUN_ID,
        paid_execution_authorized=True,
        cpu_analysis=True,
    )
    # Empty string must be treated as unset (amendment #1).
    assert verify_worker_authorization(auth)["ok"] is True
    os.environ.pop(AUTH_PROPAGATION_ENV, None)
    os.environ.pop(CPU_ANALYSIS_EXECUTE_ENV, None)


def test_measure_app_billing_refuses_missing_and_accepts_object_rows() -> None:
    unique = {
        "ap-REAL": {
            "object_id": "ap-REAL",
            "cost_usd": 1.25,
            "descriptions": ["routerinterp-t011-r2-cpu-analysis"],
            "resources": ["CPU"],
            "profiles": ["ronithworks"],
        }
    }
    measured = measure_app_billing("ap-REAL", billing_unique=unique)
    assert measured["measured_usd"] == pytest.approx(1.25)
    with pytest.raises(PreflightError, match="no Modal billing rows"):
        measure_app_billing("ap-MISSING", billing_unique=unique)


def test_refresh_expenditure_snapshot_uses_billing_unique(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from routerinterp.execution.approvals import Ledger

    ledger = tmp_path / "ledger.json"
    Ledger(reserved={}, consumed={}, source_path=ledger).save()
    monkeypatch.setattr(
        "routerinterp.execution.approvals.ledger_path",
        lambda: ledger,
    )
    monkeypatch.setenv("ROUTERINTERP_ROOT", str(Path.cwd()))
    unique = {
        "ap-1": {
            "object_id": "ap-1",
            "cost_usd": 0.5,
            "descriptions": ["t011_r2 extraction"],
            "resources": ["L40S"],
            "profiles": ["ronithworks"],
        }
    }
    snap = refresh_expenditure_snapshot(billing_unique=unique)
    assert snap["ok"] is True
    assert snap["t011_r2_already_spent_usd"] >= 0.5


def test_acceptance_requires_genuine_dual_sha_and_bootstrap() -> None:
    good = {
        "ok": True,
        "synthetic": False,
        "genuine_retrieved_activations": True,
        "execution_sha": EXECUTION_SHA_T011_R2_B,
        "analysis_implementation_sha": "b" * 40,
        "n_bootstrap": N_BOOTSTRAP,
    }
    assert require_accepted_cpu_analysis_result(
        good,
        expected_execution_sha=EXECUTION_SHA_T011_R2_B,
        expected_analysis_implementation_sha="b" * 40,
    )["ok"] is True
    with pytest.raises(PreflightError, match="synthetic"):
        require_accepted_cpu_analysis_result(
            {**good, "synthetic": True},
            expected_execution_sha=EXECUTION_SHA_T011_R2_B,
            expected_analysis_implementation_sha="b" * 40,
        )
    with pytest.raises(PreflightError, match="n_bootstrap"):
        require_accepted_cpu_analysis_result(
            {**good, "n_bootstrap": 16},
            expected_execution_sha=EXECUTION_SHA_T011_R2_B,
            expected_analysis_implementation_sha="b" * 40,
        )
    with pytest.raises(PreflightError, match="must differ"):
        require_accepted_cpu_analysis_result(
            {
                **good,
                "analysis_implementation_sha": EXECUTION_SHA_T011_R2_B,
            },
            expected_execution_sha=EXECUTION_SHA_T011_R2_B,
            expected_analysis_implementation_sha=EXECUTION_SHA_T011_R2_B,
        )


def test_retrieved_output_hash_gate(tmp_path: Path) -> None:
    from routerinterp.representations.t011_r2.closeout import write_stage_artifact

    payload = {
        "ok": True,
        "synthetic": False,
        "genuine_retrieved_activations": True,
        "execution_sha": EXECUTION_SHA_T011_R2_B,
        "analysis_implementation_sha": "b" * 40,
        "n_bootstrap": N_BOOTSTRAP,
    }
    seal = write_stage_artifact(tmp_path, "analyze", payload)
    payload["stage_seal"] = {
        "stage": "analyze",
        "sha256": seal["sha256"],
        "path": seal["path"],
    }
    assert verify_retrieved_output_hashes(tmp_path, call_result=payload)["ok"] is True
    (tmp_path / "analyze.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(PreflightError, match="hash mismatch"):
        verify_retrieved_output_hashes(tmp_path, call_result=payload)


def test_verify_retrieved_hashes_accepts_nested_run_id_dir(tmp_path: Path) -> None:
    from routerinterp.representations.t011_r2.closeout import write_stage_artifact
    from routerinterp.representations.t011_r2.execute_cpu_analysis import (
        verify_retrieved_output_hashes,
    )
    from routerinterp.representations.t011_r2.spec import ANALYSIS_CPU_RUN_ID

    nested = tmp_path / "retrieve" / ANALYSIS_CPU_RUN_ID
    nested.mkdir(parents=True)
    payload = {
        "ok": True,
        "synthetic": False,
        "genuine_retrieved_activations": True,
        "execution_sha": EXECUTION_SHA_T011_R2_B,
        "analysis_implementation_sha": "b" * 40,
        "n_bootstrap": N_BOOTSTRAP,
    }
    seal = write_stage_artifact(nested, "analyze", payload)
    payload["stage_seal"] = {
        "stage": "analyze",
        "sha256": seal["sha256"],
        "path": seal["path"],
    }
    gate = verify_retrieved_output_hashes(tmp_path / "retrieve", call_result=payload)
    assert gate["ok"] is True
    assert gate["matched"] is True


def test_launch_state_persist_and_load(tmp_path: Path) -> None:
    from routerinterp.representations.t011_r2.execute_cpu_analysis import (
        load_cpu_analysis_launch_state,
    )

    state = persist_cpu_analysis_launch_state(
        tmp_path / "launch_state.json",
        {
            "app_id": "ap-X",
            "function_call_id": "fc-Y",
            "git_commit_sha": "a" * 40,
            "launched_at_unix": 1.0,
            "preflight": {"t011_r2_already_spent_usd": 0.2},
        },
    )
    assert state["app_id"] == "ap-X"
    loaded = load_cpu_analysis_launch_state(tmp_path / "launch_state.json")
    assert loaded["function_call_id"] == "fc-Y"


def test_remote_body_requires_launcher_provenance_sha(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "routerinterp.representations.t011_r2.authorization.CPU_ANALYSIS_AUTHORIZED",
        True,
    )
    auth = build_auth_payload(
        git_commit_sha="b" * 40,
        run_id=ANALYSIS_CPU_RUN_ID,
        paid_execution_authorized=True,
        cpu_analysis=True,
    )
    payload = build_remote_analysis_payload(
        git_commit_sha="b" * 40,
        auth=auth,
        allow_synthetic_fixture=True,
        n_bootstrap=16,
        allow_test_bootstrap=True,
        activations_mount_root=str(tmp_path / "acts"),
        artifact_mount_dir=str(tmp_path / "out"),
        repo_root_remote=str(Path.cwd()),
    )
    del payload["analysis_implementation_sha"]
    del payload["git_commit_sha"]
    with pytest.raises(PreflightError, match="analysis_implementation_sha"):
        run_remote_cpu_analysis_body(payload)


def test_monitor_requires_completion_and_matching_app_id() -> None:
    app_id = "ap-MATCH"
    good = monitor_cpu_analysis_until_termination(
        app_id=app_id,
        function_call_id="fc-1",
        projected_envelope_usd=2.5,
        already_spent_usd=0.0,
        stop_fn=lambda aid: {"app_id": aid, "state": "STOPPED", "verified": True},
        poll_call_fn=lambda _cid, timeout_seconds=None: {
            "status": "completed",
            "app_id": app_id,
        },
        max_polls=2,
        poll_sleep_seconds=0.0,
    )
    assert good["ok"] is True
    assert good["completion_verified"] is True
    assert good["app_id_matched"] is True

    mismatched = monitor_cpu_analysis_until_termination(
        app_id=app_id,
        function_call_id="fc-2",
        projected_envelope_usd=2.5,
        already_spent_usd=0.0,
        stop_fn=lambda _aid: {
            "app_id": "ap-OTHER",
            "state": "STOPPED",
            "verified": True,
        },
        poll_call_fn=lambda _cid, timeout_seconds=None: {
            "status": "completed",
            "app_id": app_id,
        },
        max_polls=2,
        poll_sleep_seconds=0.0,
    )
    assert mismatched["ok"] is False
    assert mismatched["app_id_matched"] is False


def test_authorized_branch_isolated_remote_equivalent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "routerinterp.representations.t011_r2.spec.CPU_ANALYSIS_AUTHORIZED",
        True,
    )
    monkeypatch.setattr(
        "routerinterp.representations.t011_r2.execute_cpu_analysis.CPU_ANALYSIS_AUTHORIZED",
        True,
    )
    monkeypatch.setattr(
        "routerinterp.representations.t011_r2.authorization.CPU_ANALYSIS_AUTHORIZED",
        True,
    )
    monkeypatch.setenv(CPU_ANALYSIS_EXECUTE_ENV, "1")

    result = run_authorized_branch_isolated(tmp_root=tmp_path)
    assert result["ok"] is True
    assert result["paid_modal_execution"] is False
    assert result["genuine_analysis_executed"] is True
    workflow = result["workflow"]
    assert workflow["ok"] is True
    assert workflow["reservation_usd"] == pytest.approx(2.5)
    assert workflow["expenditure_refreshed"] is True
    assert workflow["monitor_ok"] is True
    assert workflow["completion_verified"] is True
    assert workflow["app_id_matched"] is True
    assert workflow["verified_termination"] is True
    assert workflow["billing_measured_usd"] == pytest.approx(0.42)
    assert workflow["billing_caller_supplied_estimate"] is False
    assert workflow["acceptance_ok"] is True
    assert workflow["hash_gate_ok"] is True
    assert workflow["n_bootstrap"] == N_BOOTSTRAP
    assert workflow["launch_state_persisted"] is True
    assert workflow["launch_state_app_id"] == workflow["app_id"]
    resume = result["resume_without_relaunch"]
    assert resume["ok"] is True
    assert resume["relaunched"] is False
    assert resume["acceptance_ok"] is True
    assert (tmp_path / "retrieve_local" / "analyze.json").is_file()


def test_modal_job_does_not_inject_empty_auth() -> None:
    from modal_jobs.t011_r2_cpu_analysis import preparation_summary

    summary = preparation_summary()
    assert summary["auth_propagation_injected_at_build"] is False
    assert AUTH_PROPAGATION_ENV not in summary["worker_env_keys"]
    assert CPU_ANALYSIS_EXECUTE_ENV in summary["worker_env_keys"]


def test_modal_cpu_analysis_image_pins_cpu_torch() -> None:
    """Worker imports pull torch via representations package init; image must pin it."""
    from routerinterp.datasets.paths import repo_root

    source = (repo_root() / "modal_jobs" / "t011_r2_cpu_analysis.py").read_text(
        encoding="utf-8"
    )
    assert "torch==2.6.0" in source
    assert "download.pytorch.org/whl/cpu" in source
