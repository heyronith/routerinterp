"""Fail-closed budget preflight and dry-run behavior."""

from __future__ import annotations

import math

import pytest

from routerinterp.execution.approvals import Ledger, load_approvals, write_approvals
from routerinterp.execution.budget import (
    Authorization,
    PreflightError,
    ResourceSpec,
    clear_remote_contact_hooks,
    default_resource_spec,
    dry_run,
    estimate_cost,
    guarded_remote,
    register_remote_contact_hook,
    validate_preflight,
)
from tests.helpers import default_approval_row


def _auth(**overrides: object) -> Authorization:
    values: dict[str, object] = {
        "task_id": "T999",
        "run_id": "run-approved",
        "authorized_budget_usd": 0.0,
        "remaining_budget_usd": 0.0,
        "gpu_authorized": False,
    }
    values.update(overrides)
    return Authorization(**values)  # type: ignore[arg-type]


def _spec(**overrides: object) -> ResourceSpec:
    spec = default_resource_spec()
    data = spec.__dict__.copy()
    data.update(overrides)
    return ResourceSpec(**data)


def test_zero_authorization_blocks_remote_submission(isolated_auth: object) -> None:
    write_approvals(
        isolated_auth,  # type: ignore[arg-type]
        [default_approval_row(max_budget_usd=0.0)],
    )
    with pytest.raises(PreflightError, match="Zero authorization"):
        validate_preflight(
            _auth(authorized_budget_usd=0.0, remaining_budget_usd=0.0),
            default_resource_spec(),
            approvals=load_approvals(),
            ledger=Ledger.load(),
        )


def test_missing_authorization_blocks_submission() -> None:
    with pytest.raises(PreflightError, match="Missing authorization"):
        validate_preflight(None, default_resource_spec())


@pytest.mark.parametrize(
    "field,value",
    [
        ("authorized_budget_usd", -1.0),
        ("remaining_budget_usd", float("nan")),
        ("authorized_budget_usd", float("inf")),
        ("task_id", ""),
        ("run_id", "   "),
    ],
)
def test_invalid_authorization_rejected(
    field: str, value: object, approved_default: object
) -> None:
    with pytest.raises(PreflightError):
        validate_preflight(
            _auth(**{field: value}),
            default_resource_spec(),
            approvals=load_approvals(),
            ledger=Ledger.load(),
        )


@pytest.mark.parametrize("runtime", [0, -5, float("nan"), float("inf")])
def test_invalid_runtime_rejected(runtime: float) -> None:
    spec = _spec(max_runtime_seconds=runtime)
    auth = _auth(authorized_budget_usd=10.0, remaining_budget_usd=10.0)
    with pytest.raises(PreflightError):
        validate_preflight(auth, spec)


def test_estimate_exceeding_budget_rejected(isolated_auth: object) -> None:
    write_approvals(
        isolated_auth,  # type: ignore[arg-type]
        [
            default_approval_row(
                gpu="L4",
                max_budget_usd=0.01,
                max_runtime_seconds=3600,
            )
        ],
    )
    spec = _spec(gpu="L4", max_runtime_seconds=3600)
    auth = _auth(
        authorized_budget_usd=0.01,
        remaining_budget_usd=0.01,
        gpu_authorized=True,
    )
    estimate = estimate_cost(spec)
    assert estimate.total_usd > 0.01
    with pytest.raises(PreflightError, match="exceeds"):
        validate_preflight(
            auth,
            spec,
            approvals=load_approvals(),
            ledger=Ledger.load(),
        )


def test_dry_run_makes_no_remote_calls() -> None:
    contacts: list[str] = []
    register_remote_contact_hook(lambda: contacts.append("remote"))
    try:
        report = dry_run(_auth(), default_resource_spec())
        assert report["would_contact_modal"] is False
        assert report["submission_allowed"] is False
        assert contacts == []
        assert math.isfinite(report["estimate_usd"])
    finally:
        clear_remote_contact_hooks()


def test_guarded_remote_does_not_call_when_blocked() -> None:
    called: list[str] = []
    register_remote_contact_hook(lambda: called.append("contact"))
    try:
        with pytest.raises(PreflightError):
            guarded_remote(
                lambda: called.append("fn"), _auth(), default_resource_spec()
            )
        assert called == []
    finally:
        clear_remote_contact_hooks()


def test_resource_limits_enforced(approved_default: object) -> None:
    auth = _auth(authorized_budget_usd=1.0, remaining_budget_usd=1.0)
    approvals = load_approvals()
    ledger = Ledger.load()
    with pytest.raises(PreflightError, match="max_containers"):
        validate_preflight(
            auth, _spec(max_containers=2), approvals=approvals, ledger=ledger
        )
    with pytest.raises(PreflightError, match="min_containers"):
        validate_preflight(
            auth, _spec(min_containers=1), approvals=approvals, ledger=ledger
        )
    with pytest.raises(PreflightError, match="retries"):
        validate_preflight(auth, _spec(retries=3), approvals=approvals, ledger=ledger)
    with pytest.raises(PreflightError, match="GPU"):
        validate_preflight(auth, _spec(gpu="L4"), approvals=approvals, ledger=ledger)


def test_cpu_estimate_positive_and_uses_published_pricing() -> None:
    estimate = estimate_cost(default_resource_spec())
    assert estimate.total_usd > 0
    assert estimate.gpu_usd == 0.0
    assert estimate.network_usd == 0.0
    assert estimate.pricing_source_url == "https://modal.com/pricing"
    assert estimate.pricing_retrieved_date == "2026-12-13"
    spec = default_resource_spec()
    assert estimate.billable_seconds >= (
        spec.max_runtime_seconds + 60 + spec.scaledown_window_seconds
    )
