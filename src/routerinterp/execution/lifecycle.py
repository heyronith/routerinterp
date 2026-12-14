"""Guarded Modal lifecycle entrypoints for T005-B operations.

Authorization is validated and the run reservation consumed **before** entering
``app.run()``, building images, or provisioning volumes. Production
``configs/authorizations.toml`` remains empty until explicit approval.

Every T005-B operation requires a valid, unexpired ``T005-B-total`` campaign
authorization in addition to the per-operation approval.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

from routerinterp.execution.approvals import (
    ApprovalRecord,
    Ledger,
    exclusive_ledger,
    is_expired,
    ledger_path,
)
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

# Explicitly authorized one-shot retries (must also appear in authorizations.toml).
# Arbitrary run IDs are rejected; only listed retries bind to the operation.
OPERATION_RETRY_RUN_IDS: dict[OperationName, frozenset[str]] = {
    "image_build": frozenset(
        {
            "T005-B-image-build-R1",
            "T005-B-image-build-R2",
            "T005-B-image-build-R3",
            "T005-B-image-build-R4",
        }
    ),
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


def allowed_run_ids(operation: OperationName) -> frozenset[str]:
    """Primary run id plus any explicitly authorized retries for the operation."""
    retries = OPERATION_RETRY_RUN_IDS.get(operation, frozenset())
    return frozenset({OPERATION_RUN_IDS[operation]}) | retries


def assert_run_id_bound(operation: OperationName, authorization: Authorization) -> None:
    allowed = allowed_run_ids(operation)
    if authorization.run_id not in allowed:
        raise PreflightError(
            f"run_id {authorization.run_id!r} is not bound to operation "
            f"{operation!r} (allowed {sorted(allowed)!r})"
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


def lookup_campaign_authorization(
    *,
    approvals: list[Any] | None = None,
) -> ApprovalRecord:
    """Return the T005-B campaign approval or fail closed."""
    records = approvals if approvals is not None else load_approvals()
    matches = [
        row
        for row in records
        if row.task_id == "T005-B" and row.run_id == CAMPAIGN_RUN_ID
    ]
    if not matches:
        raise PreflightError(
            "Missing T005-B campaign authorization "
            f"(required run_id={CAMPAIGN_RUN_ID})"
        )
    record = matches[0]
    if is_expired(record):
        raise PreflightError(
            f"Expired T005-B campaign authorization: {CAMPAIGN_RUN_ID}"
        )
    if float(record.max_budget_usd) <= 0:
        raise PreflightError(
            "Zero T005-B campaign authorization blocks all operations"
        )
    return record


def authorized_campaign_cap_usd(
    *,
    approvals: list[Any] | None = None,
) -> float:
    """Return the explicitly authorized T005-B total (required)."""
    return float(lookup_campaign_authorization(approvals=approvals).max_budget_usd)


def assert_within_campaign_total(
    ledger: Ledger,
    additional_usd: float,
    *,
    approvals: list[Any] | None = None,
    protect_smoke_reserve: bool = True,
) -> None:
    """Fail closed unless a valid campaign authorization exists and headroom remains.

    Enforces the hard campaign cap, the conservative R3 platform-overage holdback,
    and (by default) the $4 smoke reserve. Smoke operations pass
    ``protect_smoke_reserve=False`` so they may consume the reserved smoke budget
    while still respecting the holdback.
    """
    from routerinterp.execution.campaign_guards import (
        R3_PLATFORM_OVERAGE_HOLDBACK_USD,
        SMOKE_RESERVE_USD,
        assert_smoke_reserve_intact,
    )

    cap = authorized_campaign_cap_usd(approvals=approvals)
    consumed = campaign_consumed_usd(ledger)
    additional = float(additional_usd)
    projected = consumed + additional
    if projected > cap + 1e-9:
        raise PreflightError(
            f"cumulative T005-B allocation ${projected:.6f} would exceed "
            f"authorized total ${cap:.6f}"
        )
    remaining_after_holdback = (
        cap - consumed - additional - R3_PLATFORM_OVERAGE_HOLDBACK_USD
    )
    if remaining_after_holdback < -1e-9:
        holdback = R3_PLATFORM_OVERAGE_HOLDBACK_USD
        before_holdback = cap - consumed - additional
        raise PreflightError(
            f"budget rejected after R3 holdback ${holdback:.6f}: "
            f"projected ${projected:.6f} leaves ${before_holdback:.6f} "
            f"before holdback under cap ${cap:.6f}"
        )
    if protect_smoke_reserve:
        assert_smoke_reserve_intact(
            campaign_consumed_usd=consumed,
            pending_usd=additional,
            campaign_cap_usd=cap,
            holdback_usd=R3_PLATFORM_OVERAGE_HOLDBACK_USD,
            smoke_reserve_usd=SMOKE_RESERVE_USD,
        )


def _ledger_amount_for_operation(
    operation: OperationName, estimate_total_usd: float
) -> float:
    """Bind recovery image builds to the agreed recovery authorization amount."""
    if operation != "image_build":
        return float(estimate_total_usd)
    from routerinterp.models.bounded_compile import recovery_authorization_usd

    # Ledger/authorization boundary uses the agreed recovery cost plan amount,
    # never a lower legacy image-build estimate that understates recovery.
    return float(recovery_authorization_usd())


def require_authorization(
    operation: OperationName,
    authorization: Authorization,
    *,
    requested_spec: ResourceSpec | None = None,
    **kwargs: Any,
) -> float:
    """Fail closed. Returns estimated USD if submission would be allowed."""
    assert_run_id_bound(operation, authorization)
    # Campaign authorization is mandatory for every T005-B operation.
    lookup_campaign_authorization(approvals=kwargs.get("approvals"))
    spec = constructed_spec_or_reject(operation, requested_spec)
    estimate = validate_preflight(
        authorization,
        spec,
        application_spec=spec,
        **kwargs,
    )
    ledger = kwargs.get("ledger") or Ledger.load()
    amount = _ledger_amount_for_operation(operation, float(estimate.total_usd))
    assert_within_campaign_total(
        ledger,
        amount,
        approvals=kwargs.get("approvals"),
        protect_smoke_reserve=operation != "gpu_smoke",
    )
    return amount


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
    lookup_campaign_authorization(approvals=approvals)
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
        amount = _ledger_amount_for_operation(operation, float(estimate.total_usd))
        assert_within_campaign_total(
            active,
            amount,
            approvals=records,
            protect_smoke_reserve=operation != "gpu_smoke",
        )
        record = lookup_approval(authorization.task_id, authorization.run_id, records)
        # Image-build / recovery amounts are planning figures, not Modal billing
        # caps; still consume against the local ledger for accounting.
        active.consume(record, amount)
    return spec, amount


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


def save_image_record(which: str, record: dict[str, Any]) -> Path:
    """Persist image ID bound to recipe and configuration hashes."""
    path = image_id_store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {}
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
    required = {"image_id", "recipe_hash", "config_hashes"}
    missing = required - set(record)
    if missing:
        raise PreflightError(f"image record missing fields: {sorted(missing)}")
    data[which] = record
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def load_image_record(which: str) -> dict[str, Any] | None:
    path = image_id_store_path()
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    value = data.get(which)
    if not value:
        return None
    if isinstance(value, str):
        # Legacy R2 format: bare image id string — treat as unbound/unusable.
        return None
    if not isinstance(value, dict) or not value.get("image_id"):
        return None
    return dict(value)


def save_image_id(which: str, image_id: str) -> Path:
    """Backward-compatible wrapper; prefers save_image_record for new writes."""
    existing = load_image_record(which) or {}
    record = {
        "image_id": image_id,
        "recipe_hash": existing.get("recipe_hash", ""),
        "config_hashes": existing.get("config_hashes", {}),
    }
    return save_image_record(which, record)


def load_image_id(which: str) -> str | None:
    record = load_image_record(which)
    if record is None:
        return None
    return str(record["image_id"])
