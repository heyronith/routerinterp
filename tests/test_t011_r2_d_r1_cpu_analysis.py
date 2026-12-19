"""T011-R2-D-R1: executable Modal CPU analysis path ($0; auth gate)."""

from __future__ import annotations

from pathlib import Path

import pytest

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.t011_r2.closeout import verify_closeout_artifact_seals
from routerinterp.representations.t011_r2.execute_cpu_analysis import (
    launch_detached_cpu_analysis,
    packaging_manifest,
    preflight_cpu_analysis,
    require_cpu_analysis_authorization,
    run_synthetic_cpu_analysis_path,
    stage_cpu_analysis_artifacts,
)
from routerinterp.representations.t011_r2.spec import (
    ANALYSIS_CPU_PROJECTED_ENVELOPE_USD,
    CPU_ANALYSIS_AUTHORIZED,
    GPU_EXECUTION_AUTHORIZED,
    N_BOOTSTRAP,
    TASK_ID,
)


def test_task_and_auth_gates() -> None:
    assert TASK_ID == "T011-R2-D-R1"
    assert GPU_EXECUTION_AUTHORIZED is False
    assert CPU_ANALYSIS_AUTHORIZED is False
    with pytest.raises(PreflightError, match="not authorized"):
        require_cpu_analysis_authorization()


def test_packaging_and_preflight() -> None:
    packaging = packaging_manifest()
    assert packaging["ok"] is True
    assert packaging["missing"] == []
    preflight = preflight_cpu_analysis()
    assert preflight["ok"] is True
    assert preflight["projected_envelope_usd"] == pytest.approx(
        ANALYSIS_CPU_PROJECTED_ENVELOPE_USD
    )
    assert preflight["stop_at_authorization_gate"] is True
    assert preflight["n_bootstrap"] == N_BOOTSTRAP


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
    assert result["staged_extraction"]["seal_matched"] is True
    assert result["mocked_monitor"]["verified_termination"] is True
    assert result["remote_body_local"]["ok"] is True
    assert result["remote_body_local"]["synthetic"] is True
    assert result["remote_body_local"]["has_execution_sha"] is True
    assert result["remote_body_local"]["has_analysis_implementation_sha"] is True
    assert result["committed_seal_gate"]["ok"] is True
    assert result["committed_seal_gate"]["mode"] == (
        "git_committed_extraction_plus_runtime_analyze"
    )
    assert result["committed_seal_gate"]["fallback_reseal_refused"] is True
    assert result["authorization_gate"]["launch_blocked"] is True
    assert result["frozen_protocol"]["envelope_usd"] == pytest.approx(2.5)


def test_launch_refuses_without_auth(tmp_path: Path) -> None:
    with pytest.raises(PreflightError, match="not authorized"):
        launch_detached_cpu_analysis(
            activations_root=tmp_path / "acts",
            artifact_dir=tmp_path / "arts",
        )


def test_modal_job_summary() -> None:
    from modal_jobs.t011_r2_cpu_analysis import preparation_summary

    summary = preparation_summary()
    assert summary["entrypoint_executable"] is True
    assert summary["launch_refused_until_authorized"] is True
    assert summary["gpu"] is None
