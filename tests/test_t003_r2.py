"""T003-R2 regression tests for remaining authorization and provenance defects."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from routerinterp.execution.approvals import (
    Ledger,
    load_approvals,
    write_approvals,
)
from routerinterp.execution.budget import (
    Authorization,
    PreflightError,
    ResourceSpec,
    default_resource_spec,
    estimate_cost,
    guarded_remote,
    validate_preflight,
)
from routerinterp.execution.provenance import (
    NOT_APPLICABLE,
    STAGE_ANALYSIS,
    STAGE_PRE,
    ManifestError,
    configuration_hash,
    validate_manifest,
)
from tests.helpers import default_approval_row
from tests.test_provenance import _completed, _valid


def test_approval_rejects_nonfinite_budget(isolated_auth: Path) -> None:
    write_approvals(
        isolated_auth,
        [default_approval_row(max_budget_usd=float("nan"))],
    )
    with pytest.raises(PreflightError, match="Non-finite"):
        load_approvals()


def test_approval_rejects_missing_approver(isolated_auth: Path) -> None:
    row = default_approval_row()
    del row["approved_by"]
    write_approvals(isolated_auth, [row])
    with pytest.raises(PreflightError, match="approver identity"):
        load_approvals()


def test_approval_rejects_duplicate_identifiers(isolated_auth: Path) -> None:
    write_approvals(
        isolated_auth,
        [default_approval_row(), default_approval_row()],
    )
    with pytest.raises(PreflightError, match="Duplicate approval"):
        load_approvals()


def test_approval_rejects_invalid_expiry(isolated_auth: Path) -> None:
    write_approvals(
        isolated_auth,
        [default_approval_row(expires_at="not-a-timestamp")],
    )
    with pytest.raises(PreflightError, match="Invalid expiry"):
        load_approvals()


def test_concurrent_submissions_consume_authorization_once(isolated_auth: Path) -> None:
    write_approvals(isolated_auth, [default_approval_row()])
    spec = default_resource_spec()
    approvals = load_approvals()
    results: list[str] = []
    errors: list[str] = []

    def _launch() -> None:
        try:
            guarded_remote(
                lambda: "ok",
                Authorization(
                    task_id="T999",
                    run_id="run-approved",
                    authorized_budget_usd=1.0,
                    remaining_budget_usd=1.0,
                ),
                spec,
                application_spec=spec,
                approvals=approvals,
            )
            results.append("ok")
        except PreflightError as exc:
            errors.append(str(exc))

    threads = [threading.Thread(target=_launch) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results.count("ok") == 1
    assert any("consumed" in message or "reserved" in message for message in errors)


def test_cost_accounts_for_containers_and_retries() -> None:
    spec = default_resource_spec()
    base = estimate_cost(spec)
    scaled = estimate_cost(
        ResourceSpec(**{**spec.__dict__, "max_containers": 2, "retries": 1})
    )
    assert scaled.billable_seconds == pytest.approx(base.billable_seconds * 4)
    assert scaled.total_usd == pytest.approx(base.total_usd * 4)


def test_application_spec_uses_constructed_snapshot() -> None:
    import modal_jobs.app as modal_app

    captured = modal_app.CONSTRUCTED_SPEC
    assert modal_app.resource_spec_from_app() is captured
    assert modal_app.FUNCTION_KWARGS["cpu"] == captured.cpu_cores


def test_analysis_ready_rejects_mutable_revision() -> None:
    cfg = {"intervention": {"condition": "A"}}
    with pytest.raises(ManifestError, match="commit SHA or cryptographic"):
        validate_manifest(
            _completed(
                manifest_stage=STAGE_ANALYSIS,
                measured_cost_usd=0.02,
                model_id="lee-looped-moe",
                model_revision="latest",
                hardware="cpu",
                precision="fp32",
                working_tree_status="clean",
                configuration=cfg,
                configuration_hash=configuration_hash(cfg),
                resource_settings={"cpu_cores": 1.0},
                python_version="3.12.0",
                dependency_versions={"routerinterp": "0.1.0"},
                random_seeds={"numpy": 0},
            )
        )


def test_analysis_ready_requires_seeds_or_justification() -> None:
    cfg = {"intervention": {"condition": "A"}}
    with pytest.raises(ManifestError, match="random seeds"):
        validate_manifest(
            _completed(
                manifest_stage=STAGE_ANALYSIS,
                measured_cost_usd=0.02,
                model_id="lee-looped-moe",
                model_revision="b" * 40,
                hardware="cpu",
                precision="fp32",
                working_tree_status="clean",
                configuration=cfg,
                configuration_hash=configuration_hash(cfg),
                resource_settings={"cpu_cores": 1.0},
                python_version="3.12.0",
                dependency_versions={"routerinterp": "0.1.0"},
                random_seeds={},
                deterministic_execution_justification=NOT_APPLICABLE,
            )
        )


def test_status_inconsistent_with_stage_rejected() -> None:
    with pytest.raises(ManifestError, match="inconsistent"):
        validate_manifest(
            _valid(execution_status="succeeded", manifest_stage=STAGE_PRE)
        )


def test_constructed_mismatch_still_blocks(approved_default: Path) -> None:
    import modal_jobs.app as modal_app

    with pytest.raises(PreflightError, match="Mismatched application resources"):
        validate_preflight(
            Authorization(
                task_id="T999",
                run_id="run-approved",
                authorized_budget_usd=1.0,
                remaining_budget_usd=1.0,
            ),
            default_resource_spec(),
            application_spec=ResourceSpec(
                **{**modal_app.CONSTRUCTED_SPEC.__dict__, "memory_gib": 99.0}
            ),
            approvals=load_approvals(),
            ledger=Ledger.load(),
        )
