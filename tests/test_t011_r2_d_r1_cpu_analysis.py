"""T011-R2 CPU analysis executable path ($0; auth gate; packaging)."""

from __future__ import annotations

from pathlib import Path

import pytest

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.t011_r2.closeout import verify_closeout_artifact_seals
from routerinterp.representations.t011_r2.execute_cpu_analysis import (
    launch_detached_cpu_analysis,
    packaging_manifest,
    path_c_volume_paths,
    preflight_cpu_analysis,
    require_cpu_analysis_authorization,
    run_synthetic_cpu_analysis_path,
    stage_cpu_analysis_artifacts,
)
from routerinterp.representations.t011_r2.spec import (
    ANALYSIS_CPU_PROJECTED_ENVELOPE_USD,
    CPU_ANALYSIS_AUTHORIZED,
    GPU_EXECUTION_AUTHORIZED,
    HISTORICAL_ACTIVATIONS_IMAGE_RELPATH,
    N_BOOTSTRAP,
    PATH_C_ACTIVATIONS_MOUNT_ROOT,
    PATH_C_EXTRACTION_APP_ID,
    TASK_ID,
)


def test_task_and_auth_gates(monkeypatch: pytest.MonkeyPatch) -> None:
    assert TASK_ID == "T011-R2-D-R2"
    assert GPU_EXECUTION_AUTHORIZED is False
    if not CPU_ANALYSIS_AUTHORIZED:
        with pytest.raises(PreflightError, match="not authorized"):
            require_cpu_analysis_authorization()
    else:
        monkeypatch.delenv("T011_R2_CPU_ANALYSIS_EXECUTE", raising=False)
        with pytest.raises(PreflightError, match="T011_R2_CPU_ANALYSIS_EXECUTE"):
            require_cpu_analysis_authorization()


def test_packaging_and_preflight() -> None:
    packaging = packaging_manifest()
    assert packaging["ok"] is True
    assert packaging["missing"] == []
    assert packaging["historical_activations_packaged"] is True
    assert HISTORICAL_ACTIVATIONS_IMAGE_RELPATH in " ".join(
        packaging["image_dependencies"]
    )
    volumes = packaging["volume_inputs"]
    assert volumes["path_c_extraction_app_id"] == PATH_C_EXTRACTION_APP_ID
    assert volumes["activations_mount_root"] == PATH_C_ACTIVATIONS_MOUNT_ROOT
    assert volumes["activations_volume_remote"].startswith("t011_r2/")
    assert not volumes["activations_mount_root"].startswith("/Users/")
    preflight = preflight_cpu_analysis()
    assert preflight["ok"] is True
    assert preflight["projected_envelope_usd"] == pytest.approx(
        ANALYSIS_CPU_PROJECTED_ENVELOPE_USD
    )
    assert preflight["stop_at_authorization_gate"] is (not CPU_ANALYSIS_AUTHORIZED)
    assert preflight["n_bootstrap"] == N_BOOTSTRAP
    assert path_c_volume_paths()["path_c_extraction_app_id"] == PATH_C_EXTRACTION_APP_ID


def test_stage_binds_530dab1(tmp_path: Path) -> None:
    staged = stage_cpu_analysis_artifacts(tmp_path / "arts")
    assert staged["ok"] is True
    assert staged["extraction_seal"]["matched"] is True


def test_committed_seal_required_refuses_fallback(tmp_path: Path) -> None:
    from routerinterp.representations.t011_r2.closeout import write_stage_artifact

    arts = tmp_path / "arts"
    for stage in ("launch", "monitor", "retrieve", "analyze"):
        write_stage_artifact(arts, stage, {"ok": True, "synthetic": True})
    with pytest.raises(PreflightError, match="530dab1|prohibited"):
        verify_closeout_artifact_seals(
            arts, require_committed_extraction_seal=True
        )


def test_synthetic_production_path_smoke(tmp_path: Path) -> None:
    result = run_synthetic_cpu_analysis_path(
        tmp_root=tmp_path, n_bootstrap=16
    )
    assert result["ok"] is True
    assert result["paid_modal_execution"] is False
    assert result["genuine_analysis_executed"] is False
    assert result["preflight"]["packaging_ok"] is True
    assert result["preflight"]["historical_activations_packaged"] is True
    assert result["staged_extraction"]["seal_matched"] is True
    assert result["mocked_monitor"]["verified_termination"] is True
    assert result["mocked_monitor"]["completion_verified"] is True
    assert result["mocked_monitor"]["app_id_matched"] is True
    assert result["remote_body_local"]["ok"] is True
    assert result["remote_body_local"]["synthetic"] is True
    assert result["remote_body_local"]["has_execution_sha"] is True
    assert result["remote_body_local"]["has_analysis_implementation_sha"] is True
    assert result["committed_seal_gate"]["ok"] is True
    assert result["committed_seal_gate"]["mode"] == (
        "git_committed_extraction_plus_runtime_analyze"
    )
    assert result["committed_seal_gate"]["fallback_reseal_refused"] is True
    # Smoke never sets execute env, so paid launch remains blocked.
    assert result["authorization_gate"]["launch_blocked"] is True
    assert result["frozen_protocol"]["envelope_usd"] == pytest.approx(2.5)


def test_launch_refuses_without_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    if CPU_ANALYSIS_AUTHORIZED:
        monkeypatch.setattr(
            "routerinterp.representations.t011_r2.execute_cpu_analysis.CPU_ANALYSIS_AUTHORIZED",
            False,
        )
        monkeypatch.setattr(
            "routerinterp.representations.t011_r2.spec.CPU_ANALYSIS_AUTHORIZED",
            False,
        )
    with pytest.raises(PreflightError, match="not authorized"):
        launch_detached_cpu_analysis()


def test_modal_job_summary() -> None:
    from modal_jobs.t011_r2_cpu_analysis import preparation_summary

    summary = preparation_summary()
    assert summary["entrypoint_executable"] is True
    assert summary["launch_refused_until_authorized"] is (
        not CPU_ANALYSIS_AUTHORIZED
    )
    assert summary["gpu"] is None
    assert summary["historical_activations_packaged"].endswith("t010_b_r1/artifacts")
    assert "T011_R2_CPU_ANALYSIS_EXECUTE" in summary["worker_env_keys"]
    assert summary.get("auth_propagation_injected_at_build") is False
