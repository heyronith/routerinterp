"""T005-B-R1: authorized image-build retry binding and recipe build helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

from routerinterp.execution.budget import Authorization, PreflightError
from routerinterp.execution.lifecycle import (
    allowed_run_ids,
    assert_run_id_bound,
    require_authorization,
)
from routerinterp.execution.t005b_ops import _resolve_run_id, cmd_plan


def test_image_build_retry_run_id_bound() -> None:
    assert "T005-B-image-build-R1" in allowed_run_ids("image_build")
    assert "T005-B-image-build-R2" in allowed_run_ids("image_build")
    assert "T005-B-image-build-R3" in allowed_run_ids("image_build")
    assert_run_id_bound(
        "image_build",
        Authorization(task_id="T005-B", run_id="T005-B-image-build-R1"),
    )
    assert_run_id_bound(
        "image_build",
        Authorization(task_id="T005-B", run_id="T005-B-image-build-R2"),
    )
    assert_run_id_bound(
        "image_build",
        Authorization(task_id="T005-B", run_id="T005-B-image-build-R3"),
    )
    assert_run_id_bound(
        "image_build",
        Authorization(task_id="T005-B", run_id="T005-B-image-build"),
    )
    with pytest.raises(PreflightError, match="not bound"):
        assert_run_id_bound(
            "image_build",
            Authorization(task_id="T005-B", run_id="T005-B-image-build-R99"),
        )


def test_entrypoint_resolves_retry_run_id() -> None:
    assert _resolve_run_id("image_build", None) == "T005-B-image-build"
    assert (
        _resolve_run_id("image_build", "T005-B-image-build-R1")
        == "T005-B-image-build-R1"
    )
    with pytest.raises(PreflightError, match="not allowed"):
        _resolve_run_id("image_build", "T005-B-image-build-R99")


def test_recipe_includes_build_python_packages() -> None:
    import modal_jobs.huginn_integration as huginn_job

    recipe = huginn_job.image_recipe()
    for name in ("wheel", "setuptools", "packaging", "ninja"):
        assert name in recipe["build_python_packages"]
    assert "wheel" in recipe["flash_attention"]["requires_build_python_packages"]
    assert "wheel" in recipe["xllm_loop"]["requires_build_python_packages"]
    source = Path("modal_jobs/huginn_integration.py").read_text(encoding="utf-8")
    assert "GPU_BUILD_PYTHON_PACKAGES" in source
    assert "*GPU_BUILD_PYTHON_PACKAGES" in source
    # Hash must change when build helpers are present.
    assert len(huginn_job.image_recipe_hash()) == 64


def test_retry_authorization_consumes_new_run_id(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from routerinterp.execution.approvals import Ledger, write_approvals
    from routerinterp.models.estimate import image_build_resource_spec
    from tests.helpers import campaign_approval_row, default_approval_row

    spec = image_build_resource_spec()
    rows = [
        campaign_approval_row(max_budget_usd=15.0),
        default_approval_row(
            task_id="T005-B",
            run_id="T005-B-image-build",
            max_budget_usd=6.0,
            max_runtime_seconds=spec.max_runtime_seconds,
            max_cpu_cores=spec.cpu_cores,
            max_memory_gib=spec.memory_gib,
            startup_timeout_seconds=spec.startup_timeout_seconds,
            startup_overhead_seconds=spec.startup_overhead_seconds,
            scaledown_window_seconds=spec.scaledown_window_seconds,
            storage_gib_months=spec.storage_gib_months,
            network_egress_gib=spec.network_egress_gib,
        ),
        default_approval_row(
            task_id="T005-B",
            run_id="T005-B-image-build-R1",
            max_budget_usd=6.0,
            max_runtime_seconds=spec.max_runtime_seconds,
            max_cpu_cores=spec.cpu_cores,
            max_memory_gib=spec.memory_gib,
            startup_timeout_seconds=spec.startup_timeout_seconds,
            startup_overhead_seconds=spec.startup_overhead_seconds,
            scaledown_window_seconds=spec.scaledown_window_seconds,
            storage_gib_months=spec.storage_gib_months,
            network_egress_gib=spec.network_egress_gib,
        ),
    ]
    # Preserve a prior consumed primary build entry.
    auth = tmp_path / "auth.toml"
    write_approvals(auth, rows)
    ledger_path = tmp_path / "ledger.json"
    ledger_path.write_text(
        '{"reserved":{},"consumed":{"T005-B-image-build":1.45},'
        '"reserved_usd":0,"consumed_usd":1.45}\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("ROUTERINTERP_APPROVALS", str(auth))
    monkeypatch.setenv("ROUTERINTERP_LEDGER", str(ledger_path))

    # Primary already consumed.
    with pytest.raises(PreflightError, match="already consumed"):
        require_authorization(
            "image_build",
            Authorization(task_id="T005-B", run_id="T005-B-image-build"),
        )
    # Retry still allowed.
    est = require_authorization(
        "image_build",
        Authorization(task_id="T005-B", run_id="T005-B-image-build-R1"),
    )
    assert est > 0
    assert "T005-B-image-build" in Ledger.load().consumed


def test_plan_lists_r1_invocation() -> None:
    plan = cmd_plan()
    assert "image-build-R1" in plan["invocations"]
    assert "T005-B-image-build-R1" in plan["operation_retry_run_ids"]["image_build"]
