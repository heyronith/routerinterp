"""Guarded Modal lifecycle entrypoints for T005-B operations.

Validates authorization and consumes the run reservation **before** entering any
billable Modal application lifecycle (image build, volume create, remote
function call). Production ``configs/authorizations.toml`` remains empty until
explicit approval.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from routerinterp.execution.budget import (
    Authorization,
    PreflightError,
    ResourceSpec,
    estimate_cost,
    guarded_remote,
    validate_preflight,
)
from routerinterp.models.estimate import (
    download_resource_spec,
    image_build_resource_spec,
    smoke_resource_spec,
    t005b_cost_plan,
    volume_create_resource_spec,
)

OperationName = Literal[
    "image_build",
    "volume_create",
    "checkpoint_download",
    "gpu_smoke",
]

OPERATION_SPECS: dict[OperationName, Callable[[], ResourceSpec]] = {
    "image_build": image_build_resource_spec,
    "volume_create": volume_create_resource_spec,
    "checkpoint_download": download_resource_spec,
    "gpu_smoke": smoke_resource_spec,
}


def resource_spec_for(operation: OperationName) -> ResourceSpec:
    try:
        factory = OPERATION_SPECS[operation]
    except KeyError as exc:
        raise PreflightError(f"Unknown lifecycle operation: {operation}") from exc
    return factory()


def require_authorization(
    operation: OperationName,
    authorization: Authorization,
    *,
    application_spec: ResourceSpec | None = None,
    **kwargs: Any,
) -> float:
    """Fail closed. Returns the estimated USD if submission would be allowed."""
    spec = application_spec or resource_spec_for(operation)
    estimate = validate_preflight(
        authorization,
        spec,
        application_spec=spec,
        **kwargs,
    )
    return float(estimate.total_usd)


def run_authorized(
    operation: OperationName,
    authorization: Authorization,
    remote_call: Callable[..., Any],
    *args: Any,
    application_spec: ResourceSpec | None = None,
    **kwargs: Any,
) -> Any:
    """Consume the approval, then invoke ``remote_call`` (billable boundary)."""
    spec = application_spec or resource_spec_for(operation)
    return guarded_remote(
        remote_call,
        authorization,
        spec,
        *args,
        application_spec=spec,
        **kwargs,
    )


def unauthorized_blocked_summary() -> dict[str, Any]:
    """Local evidence that empty authorizations block every operation."""
    auth = Authorization(
        task_id="T005-B",
        run_id="blocked",
        authorized_budget_usd=0.0,
        remaining_budget_usd=0.0,
    )
    blocked: dict[str, str] = {}
    for name in OPERATION_SPECS:
        try:
            require_authorization(name, auth)
            blocked[name] = "UNEXPECTED_ALLOWED"
        except PreflightError as exc:
            blocked[name] = str(exc)
    return {
        "authorizations_empty_expected": True,
        "blocked": blocked,
        "cost_plan": t005b_cost_plan(),
        "would_contact_modal": False,
    }


def operation_estimate(operation: OperationName) -> dict[str, Any]:
    spec = resource_spec_for(operation)
    estimate = estimate_cost(spec)
    return {
        "operation": operation,
        "resource": spec.__dict__,
        "total_usd": estimate.total_usd,
        "billable_seconds": estimate.billable_seconds,
    }
