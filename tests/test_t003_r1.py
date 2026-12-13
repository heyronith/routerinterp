"""T003-R1 regression tests for authorization, resources, and launch paths."""

from __future__ import annotations

import copy

import pytest

from routerinterp.execution.approvals import Ledger, load_approvals, write_approvals
from routerinterp.execution.budget import (
    Authorization,
    PreflightError,
    ResourceSpec,
    default_resource_spec,
    estimate_cost,
    guarded_remote,
    load_compute_config,
    validate_preflight,
)
from tests.helpers import default_approval_row


def _auth(**overrides: object) -> Authorization:
    values: dict[str, object] = {
        "task_id": "T999",
        "run_id": "run-approved",
        "authorized_budget_usd": 1.0,
        "remaining_budget_usd": 1.0,
    }
    values.update(overrides)
    return Authorization(**values)  # type: ignore[arg-type]


def test_f01_unknown_task_identifier(isolated_auth: object) -> None:
    write_approvals(isolated_auth, [default_approval_row()])  # type: ignore[arg-type]
    with pytest.raises(PreflightError, match="Unknown task"):
        validate_preflight(
            _auth(task_id="T-UNKNOWN"),
            default_resource_spec(),
            approvals=load_approvals(),
            ledger=Ledger.load(),
        )


def test_f01_unapproved_and_reused_run_identifiers(isolated_auth: object) -> None:
    write_approvals(isolated_auth, [default_approval_row()])  # type: ignore[arg-type]
    spec = default_resource_spec()
    approvals = load_approvals()
    ledger = Ledger.load()
    with pytest.raises(PreflightError, match="Unapproved run"):
        validate_preflight(
            _auth(run_id="run-other"),
            spec,
            approvals=approvals,
            ledger=ledger,
        )

    def _ok() -> str:
        return "launched"

    guarded_remote(
        _ok,
        _auth(),
        spec,
        application_spec=spec,
        approvals=approvals,
        ledger=ledger,
    )
    with pytest.raises(PreflightError, match="already consumed"):
        guarded_remote(
            _ok,
            _auth(),
            spec,
            application_spec=spec,
            approvals=approvals,
            ledger=ledger,
        )


def test_f01_caller_budget_exceeds_recorded_authorization(
    isolated_auth: object,
) -> None:
    write_approvals(
        isolated_auth,  # type: ignore[arg-type]
        [default_approval_row(max_budget_usd=0.50)],
    )
    with pytest.raises(PreflightError, match="exceeds recorded authorization"):
        validate_preflight(
            _auth(authorized_budget_usd=9.99, remaining_budget_usd=9.99),
            default_resource_spec(),
            approvals=load_approvals(),
            ledger=Ledger.load(),
        )


def test_f02_runtime_cpu_memory_exceed_approved_limits(isolated_auth: object) -> None:
    write_approvals(isolated_auth, [default_approval_row()])  # type: ignore[arg-type]
    spec = default_resource_spec()
    auth = _auth()
    approvals = load_approvals()
    ledger = Ledger.load()
    too_long = ResourceSpec(**{**spec.__dict__, "max_runtime_seconds": 10_000})
    too_cpu = ResourceSpec(**{**spec.__dict__, "cpu_cores": 32.0})
    too_mem = ResourceSpec(**{**spec.__dict__, "memory_gib": 256.0})
    with pytest.raises(PreflightError, match="max_runtime_seconds"):
        validate_preflight(auth, too_long, approvals=approvals, ledger=ledger)
    with pytest.raises(PreflightError, match="cpu_cores"):
        validate_preflight(auth, too_cpu, approvals=approvals, ledger=ledger)
    with pytest.raises(PreflightError, match="memory_gib"):
        validate_preflight(auth, too_mem, approvals=approvals, ledger=ledger)


def test_f02_invalid_pricing_and_nonfinite_costs() -> None:
    cfg = load_compute_config()
    bad = copy.deepcopy(cfg)
    bad["pricing"]["cpu_usd_per_core_per_sec"] = float("nan")
    with pytest.raises(PreflightError, match="Non-finite"):
        estimate_cost(default_resource_spec(), bad)
    missing = copy.deepcopy(cfg)
    del missing["pricing"]["network_egress_usd_per_gib"]
    with pytest.raises(PreflightError, match="Malformed pricing"):
        estimate_cost(default_resource_spec(), missing)
    neg = copy.deepcopy(cfg)
    neg["pricing"]["gpu_usd_per_sec"]["L4"] = -1
    with pytest.raises(PreflightError, match="Negative"):
        estimate_cost(
            ResourceSpec(**{**default_resource_spec().__dict__, "gpu": "L4"}),
            neg,
        )


def test_f02_mismatched_application_resources(approved_default: object) -> None:
    spec = default_resource_spec()
    other = ResourceSpec(**{**spec.__dict__, "memory_gib": spec.memory_gib + 1})
    with pytest.raises(PreflightError, match="Mismatched application resources"):
        validate_preflight(
            _auth(),
            spec,
            application_spec=other,
            approvals=load_approvals(),
            ledger=Ledger.load(),
        )


def test_f01_expired_authorization(isolated_auth: object) -> None:
    write_approvals(
        isolated_auth,  # type: ignore[arg-type]
        [default_approval_row(expires_at="2000-01-01T00:00:00+00:00")],
    )
    with pytest.raises(PreflightError, match="Expired"):
        validate_preflight(
            _auth(),
            default_resource_spec(),
            approvals=load_approvals(),
            ledger=Ledger.load(),
        )


def test_f02_unbudgeted_storage_and_network_rejected(approved_default: object) -> None:
    spec = default_resource_spec()
    with pytest.raises(PreflightError, match="storage"):
        validate_preflight(
            _auth(),
            ResourceSpec(**{**spec.__dict__, "storage_gib_months": 10.0}),
            approvals=load_approvals(),
            ledger=Ledger.load(),
        )
    with pytest.raises(PreflightError, match="network"):
        validate_preflight(
            _auth(),
            ResourceSpec(**{**spec.__dict__, "network_egress_gib": 5.0}),
            approvals=load_approvals(),
            ledger=Ledger.load(),
        )


def test_f01_unauthorized_remote_submission_launch_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import modal_jobs.app as modal_app

    def boom(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("remote must not be called")

    monkeypatch.setattr(
        modal_app, "smoke_test", type("F", (), {"remote": staticmethod(boom)})
    )
    with pytest.raises(PreflightError):
        modal_app.submit_smoke_test(
            Authorization(task_id="T003", run_id="nope", authorized_budget_usd=50.0)
        )


def test_approved_larger_resources_are_not_hardcoded_away(
    isolated_auth: object,
) -> None:
    write_approvals(
        isolated_auth,  # type: ignore[arg-type]
        [
            default_approval_row(
                max_budget_usd=25.0,
                max_runtime_seconds=7200,
                max_cpu_cores=4.0,
                max_memory_gib=16.0,
                gpu="A10",
            )
        ],
    )
    spec = ResourceSpec(
        cpu_cores=4.0,
        memory_gib=16.0,
        gpu="A10",
        max_runtime_seconds=7200,
        startup_overhead_seconds=default_resource_spec().startup_overhead_seconds,
        startup_timeout_seconds=default_resource_spec().startup_timeout_seconds,
        scaledown_window_seconds=default_resource_spec().scaledown_window_seconds,
        max_containers=1,
        min_containers=0,
        retries=0,
    )
    estimate = validate_preflight(
        _auth(authorized_budget_usd=25.0, remaining_budget_usd=25.0),
        spec,
        application_spec=spec,
        approvals=load_approvals(),
        ledger=Ledger.load(),
    )
    assert estimate.gpu_usd > 0
    assert spec.gpu == "A10"
