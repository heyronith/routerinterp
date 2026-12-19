"""T011-R2-D-R2: remote execution integration blockers ($0; mocked Modal)."""

from __future__ import annotations

from pathlib import Path

import pytest

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.t011_r2.authorization import (
    build_auth_payload,
    verify_worker_authorization,
)
from routerinterp.representations.t011_r2.execute_cpu_analysis import (
    build_remote_analysis_payload,
    monitor_cpu_analysis_until_termination,
    packaging_manifest,
    path_c_volume_paths,
    run_authorized_branch_isolated,
    run_remote_cpu_analysis_body,
)
from routerinterp.representations.t011_r2.spec import (
    ANALYSIS_CPU_OUTPUT_MOUNT,
    ANALYSIS_CPU_RUN_ID,
    BASELINE,
    CPU_ANALYSIS_EXECUTE_ENV,
    PATH_C_ACTIVATIONS_MOUNT_ROOT,
    PATH_C_EXTRACTION_APP_ID,
    TASK_ID,
)


def test_baseline_and_task() -> None:
    assert TASK_ID == "T011-R2-D-R2"
    assert BASELINE.startswith("31b8ea3")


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
    assert packaging["volume_inputs"]["activations_mount_root"].startswith("/models/")


def test_cpu_worker_auth_propagates_execute_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os

    from routerinterp.representations.t011_r2.spec import AUTH_PROPAGATION_ENV

    monkeypatch.setattr(
        "routerinterp.representations.t011_r2.authorization.CPU_ANALYSIS_AUTHORIZED",
        True,
    )
    monkeypatch.delenv(CPU_ANALYSIS_EXECUTE_ENV, raising=False)
    monkeypatch.delenv(AUTH_PROPAGATION_ENV, raising=False)
    auth = build_auth_payload(
        git_commit_sha="a" * 40,
        run_id=ANALYSIS_CPU_RUN_ID,
        paid_execution_authorized=True,
        cpu_analysis=True,
    )
    # Env not set yet — prior chicken-egg would refuse before propagation.
    verified = verify_worker_authorization(auth)
    assert verified["ok"] is True
    assert verified["auth_env_propagated"] is True
    assert os.environ.get(CPU_ANALYSIS_EXECUTE_ENV) == "1"
    # Drop worker-propagated env so later tests do not see a stale token.
    os.environ.pop(AUTH_PROPAGATION_ENV, None)
    os.environ.pop(CPU_ANALYSIS_EXECUTE_ENV, None)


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
    assert result["genuine_analysis_executed"] is False
    assert result["isolated_remote_equivalent"] is True
    workflow = result["workflow"]
    assert workflow["ok"] is True
    assert workflow["reservation_usd"] == pytest.approx(2.5)
    assert workflow["monitor_ok"] is True
    assert workflow["completion_verified"] is True
    assert workflow["app_id_matched"] is True
    assert workflow["verified_termination"] is True
    assert workflow["retrieve_remote"].startswith("t011_r2/cpu_analysis/outputs/")
    assert workflow["payload_volume_paths"]["activations_root"].startswith(
        "/models/"
    ) or "ap-LsK2EjM5lqXNLPb3Jz3zK1" in workflow["payload_volume_paths"][
        "activations_root"
    ]
    assert workflow["polls"] >= 1
    assert (tmp_path / "retrieve_local").is_dir()
