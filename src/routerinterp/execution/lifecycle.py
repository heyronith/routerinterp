"""Guarded Modal lifecycle entrypoints for T005-B operations.

Authorization is validated and the run reservation consumed **before** entering
``app.run()``, building images, or provisioning volumes. Production
``configs/authorizations.toml`` remains empty until explicit approval.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

from routerinterp.execution.approvals import Ledger, exclusive_ledger, ledger_path
from routerinterp.execution.budget import (
    Authorization,
    PreflightError,
    ResourceSpec,
    estimate_cost,
    load_approvals,
    lookup_approval,
    validate_preflight,
)
from routerinterp.execution.budget_types import repo_root
from routerinterp.models.estimate import (
    PROPOSED_T005B_BUDGET_USD,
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

# Bind each operation to its corresponding approved run identifier.
OPERATION_RUN_IDS: dict[OperationName, str] = {
    "image_build": "T005-B-image-build",
    "volume_create": "T005-B-volume-create",
    "checkpoint_download": "T005-B-checkpoint-download",
    "gpu_smoke": "T005-B-gpu-smoke",
}

CAMPAIGN_RUN_ID = "T005-B-total"
CAMPAIGN_PREFIX = "T005-B-"
IMAGE_ID_STORE = "results/t005b_image_ids.json"

# Image-builder application estimates are planning figures, not Modal billing caps.
IMAGE_BUILD_ESTIMATE_ONLY = True


def resource_spec_for(operation: OperationName) -> ResourceSpec:
    try:
        factory = OPERATION_SPECS[operation]
    except KeyError as exc:
        raise PreflightError(f"Unknown lifecycle operation: {operation}") from exc
    return factory()


def expected_run_id(operation: OperationName) -> str:
    return OPERATION_RUN_IDS[operation]


def assert_run_id_bound(operation: OperationName, authorization: Authorization) -> None:
    expected = expected_run_id(operation)
    if authorization.run_id != expected:
        raise PreflightError(
            f"run_id {authorization.run_id!r} is not bound to operation "
            f"{operation!r} (expected {expected!r})"
        )


def constructed_spec_or_reject(
    operation: OperationName,
    requested: ResourceSpec | None,
) -> ResourceSpec:
    """Always use the function's constructed spec; reject cheaper caller overrides."""
    constructed = resource_spec_for(operation)
    if requested is not None and requested != constructed:
        raise PreflightError(
            "caller-supplied resource specification does not match the "
            f"constructed {operation} specification; refusing substitution"
        )
    return constructed


def campaign_consumed_usd(ledger: Ledger) -> float:
    total = 0.0
    for run_id, amount in ledger.consumed.items():
        if str(run_id).startswith(CAMPAIGN_PREFIX) and str(run_id) != CAMPAIGN_RUN_ID:
            total += float(amount)
    for run_id, amount in ledger.reserved.items():
        if str(run_id).startswith(CAMPAIGN_PREFIX) and str(run_id) != CAMPAIGN_RUN_ID:
            total += float(amount)
    return total


def authorized_campaign_cap_usd(
    *,
    approvals: list[Any] | None = None,
) -> float | None:
    """Return the explicitly authorized T005-B total, if recorded."""
    records = approvals if approvals is not None else load_approvals()
    matches = [
        row
        for row in records
        if row.task_id == "T005-B" and row.run_id == CAMPAIGN_RUN_ID
    ]
    if not matches:
        return None
    return float(matches[0].max_budget_usd)


def assert_within_campaign_total(
    ledger: Ledger,
    additional_usd: float,
    *,
    approvals: list[Any] | None = None,
) -> None:
    cap = authorized_campaign_cap_usd(approvals=approvals)
    if cap is None:
        # No campaign authorization yet — per-operation approvals still required.
        return
    projected = campaign_consumed_usd(ledger) + float(additional_usd)
    if projected > cap + 1e-9:
        raise PreflightError(
            f"cumulative T005-B allocation ${projected:.6f} would exceed "
            f"authorized total ${cap:.6f}"
        )


def require_authorization(
    operation: OperationName,
    authorization: Authorization,
    *,
    requested_spec: ResourceSpec | None = None,
    **kwargs: Any,
) -> float:
    """Fail closed. Returns estimated USD if submission would be allowed."""
    assert_run_id_bound(operation, authorization)
    spec = constructed_spec_or_reject(operation, requested_spec)
    estimate = validate_preflight(
        authorization,
        spec,
        application_spec=spec,
        **kwargs,
    )
    ledger = kwargs.get("ledger") or Ledger.load()
    assert_within_campaign_total(
        ledger,
        float(estimate.total_usd),
        approvals=kwargs.get("approvals"),
    )
    return float(estimate.total_usd)


def consume_authorization(
    operation: OperationName,
    authorization: Authorization,
    *,
    requested_spec: ResourceSpec | None = None,
    approvals: list[Any] | None = None,
    ledger: Ledger | None = None,
) -> tuple[ResourceSpec, float]:
    """Validate + consume before any billable Modal lifecycle action."""
    assert_run_id_bound(operation, authorization)
    spec = constructed_spec_or_reject(operation, requested_spec)
    path = ledger_path()
    records = approvals if approvals is not None else load_approvals()
    with exclusive_ledger(path):
        active = ledger if ledger is not None else Ledger.load(path)
        estimate = validate_preflight(
            authorization,
            spec,
            application_spec=spec,
            approvals=records,
            ledger=active,
        )
        assert_within_campaign_total(
            active, float(estimate.total_usd), approvals=records
        )
        record = lookup_approval(authorization.task_id, authorization.run_id, records)
        # Image-build estimates are not enforceable Modal billing limits; still
        # consume the planning estimate against the local ledger for accounting.
        active.consume(record, float(estimate.total_usd))
    return spec, float(estimate.total_usd)


@contextmanager
def authorized_app_run(
    operation: OperationName,
    authorization: Authorization,
    app: Any,
    *,
    requested_spec: ResourceSpec | None = None,
    approvals: list[Any] | None = None,
) -> Iterator[dict[str, Any]]:
    """Consume authorization, then enter ``app.run()``; always shut down."""
    spec, estimated = consume_authorization(
        operation,
        authorization,
        requested_spec=requested_spec,
        approvals=approvals,
    )
    ctx = {
        "operation": operation,
        "resource_spec": spec,
        "estimated_cost_usd": estimated,
        "run_id": authorization.run_id,
        "image_build_estimate_only": (
            IMAGE_BUILD_ESTIMATE_ONLY if operation == "image_build" else False
        ),
    }
    # Enter application context only after consumption.
    with app.run():
        try:
            yield ctx
        finally:
            # Context manager exit shuts the app down on success and failure.
            pass


def run_authorized(
    operation: OperationName,
    authorization: Authorization,
    remote_call: Callable[..., Any],
    *args: Any,
    requested_spec: ResourceSpec | None = None,
    application_spec: ResourceSpec | None = None,
    **kwargs: Any,
) -> Any:
    """Back-compat helper: consume then invoke a callable (no app context).

    Prefer ``authorized_app_run`` for Modal function remotes.
    ``application_spec`` is accepted only when it matches the constructed spec.
    """
    requested = requested_spec if requested_spec is not None else application_spec
    spec, _estimated = consume_authorization(
        operation,
        authorization,
        requested_spec=requested,
        approvals=kwargs.get("approvals"),
        ledger=kwargs.get("ledger"),
    )
    _ = spec
    return remote_call(*args, **{
        k: v for k, v in kwargs.items() if k not in {"approvals", "ledger"}
    })


def unauthorized_blocked_summary() -> dict[str, Any]:
    auth = Authorization(
        task_id="T005-B",
        run_id="blocked",
        authorized_budget_usd=0.0,
        remaining_budget_usd=0.0,
    )
    blocked: dict[str, str] = {}
    for name in OPERATION_SPECS:
        try:
            # Wrong run_id also blocks.
            require_authorization(name, auth)
            blocked[name] = "UNEXPECTED_ALLOWED"
        except PreflightError as exc:
            blocked[name] = str(exc)
    return {
        "authorizations_empty_expected": True,
        "blocked": blocked,
        "cost_plan": t005b_cost_plan(),
        "would_contact_modal": False,
        "proposed_cumulative_budget_usd": PROPOSED_T005B_BUDGET_USD,
    }


def operation_estimate(operation: OperationName) -> dict[str, Any]:
    spec = resource_spec_for(operation)
    estimate = estimate_cost(spec)
    return {
        "operation": operation,
        "run_id": expected_run_id(operation),
        "resource": spec.__dict__,
        "total_usd": estimate.total_usd,
        "billable_seconds": estimate.billable_seconds,
        "estimate_only": operation == "image_build",
    }


def image_id_store_path() -> Path:
    return repo_root() / IMAGE_ID_STORE


def save_image_id(which: str, image_id: str) -> Path:
    path = image_id_store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {}
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
    data[which] = image_id
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def load_image_id(which: str) -> str | None:
    path = image_id_store_path()
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    value = data.get(which)
    return str(value) if value else None
