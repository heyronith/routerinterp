"""Guarded lifecycle for T005-S0 operations (ronithworks, $5 aggregate).

Authorization is validated and the run reservation consumed **before** entering
``app.run()``, building images, or provisioning volumes. Production
``configs/authorizations.toml`` T005-S0 rows remain ``proposed`` until activation.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Callable
from typing import Any, Literal

from routerinterp.execution.approvals import (
    ApprovalRecord,
    Ledger,
    exclusive_ledger,
    is_activatable,
    is_expired,
    ledger_path,
    load_approvals,
    lookup_approval,
)
from routerinterp.execution.budget import (
    Authorization,
    PreflightError,
    ResourceSpec,
    estimate_cost,
    validate_preflight,
)
from routerinterp.execution.s0_records import assert_verified_checkpoint_record
from routerinterp.models.s0_estimate import (
    CAMPAIGN_CAP_USD,
    checkpoint_download_spec,
    image_create_spec,
    l40s_smoke_spec,
    volume_create_spec,
)

OperationName = Literal[
    "volume_create",
    "image_create",
    "checkpoint_download",
    "l40s_smoke",
]

TASK_ID = "T005-S0"
CAMPAIGN_RUN_ID = "T005-S0-total"
CAMPAIGN_PREFIX = "T005-S0-"
REQUIRED_WORKSPACE_ID = "ronithworks"

OPERATION_SPECS: dict[OperationName, Callable[[], ResourceSpec]] = {
    "volume_create": volume_create_spec,
    "image_create": image_create_spec,
    "checkpoint_download": checkpoint_download_spec,
    "l40s_smoke": l40s_smoke_spec,
}

OPERATION_RUN_IDS: dict[OperationName, str] = {
    "volume_create": "T005-S0-volume-create",
    "image_create": "T005-S0-image-create",
    "checkpoint_download": "T005-S0-checkpoint-download",
    "l40s_smoke": "T005-S0-l40s-smoke",
}


def resource_spec_for(operation: OperationName) -> ResourceSpec:
    try:
        factory = OPERATION_SPECS[operation]
    except KeyError as exc:
        raise PreflightError(f"Unknown T005-S0 operation: {operation}") from exc
    return factory()


def expected_run_id(operation: OperationName) -> str:
    return OPERATION_RUN_IDS[operation]


def assert_run_id_bound(operation: OperationName, authorization: Authorization) -> None:
    expected = OPERATION_RUN_IDS[operation]
    if authorization.run_id != expected:
        raise PreflightError(
            f"run_id {authorization.run_id!r} is not bound to operation "
            f"{operation!r} (expected {expected!r})"
        )
    if authorization.task_id != TASK_ID:
        raise PreflightError(
            f"task_id {authorization.task_id!r} is not {TASK_ID}"
        )


def constructed_spec_or_reject(
    operation: OperationName,
    requested: ResourceSpec | None,
) -> ResourceSpec:
    constructed = resource_spec_for(operation)
    if requested is not None and requested != constructed:
        raise PreflightError(
            "caller-supplied resource specification does not match the "
            f"constructed {operation} specification; refusing substitution"
        )
    return constructed


def aggregate_watchdog_seconds(spec: ResourceSpec) -> float:
    """Watchdog wall-clock equals estimate_cost billable seconds (reconciled).

    No unpaid +60s buffer: the aggregate limit must not exceed the maximum
    cost estimate that authorizations are checked against.
    """
    return float(estimate_cost(spec).billable_seconds)


def credential_profile_overrides() -> dict[str, Any]:
    """Inspect credential/profile overrides without logging secret values."""
    profile_env = os.environ.get("MODAL_PROFILE")
    token_id = os.environ.get("MODAL_TOKEN_ID")
    token_secret = os.environ.get("MODAL_TOKEN_SECRET")
    return {
        "MODAL_PROFILE": profile_env,
        "MODAL_TOKEN_ID_present": bool(token_id and str(token_id).strip()),
        "MODAL_TOKEN_SECRET_present": bool(
            token_secret and str(token_secret).strip()
        ),
        # Never include token values.
    }


def assert_no_conflicting_credential_overrides(
    *,
    expected: str = REQUIRED_WORKSPACE_ID,
    live_identity: str | None = None,
) -> dict[str, Any]:
    """Reject incomplete or conflicting Modal credential/profile overrides."""
    overrides = credential_profile_overrides()
    tid = bool(overrides["MODAL_TOKEN_ID_present"])
    tsec = bool(overrides["MODAL_TOKEN_SECRET_present"])
    if tid != tsec:
        raise PreflightError(
            "conflicting Modal credential overrides: MODAL_TOKEN_ID and "
            "MODAL_TOKEN_SECRET must both be set or both unset"
        )
    profile_env = overrides.get("MODAL_PROFILE")
    profile = (
        str(profile_env).strip()
        if isinstance(profile_env, str) and str(profile_env).strip()
        else None
    )
    if profile is not None and profile != expected:
        raise PreflightError(
            f"conflicting MODAL_PROFILE override {profile!r} does not match "
            f"required workspace {expected!r}"
        )
    if (
        live_identity is not None
        and profile is not None
        and profile != live_identity
    ):
        raise PreflightError(
            f"conflicting Modal credential overrides: MODAL_PROFILE "
            f"{profile!r} disagrees with live identity {live_identity!r}"
        )
    if live_identity is not None and live_identity != expected:
        raise PreflightError(
            f"live workspace identity {live_identity!r} does not match "
            f"required {expected!r}"
        )
    return overrides


def read_live_workspace_identity() -> str:
    """Return the authenticated Modal profile name (profile CLI only)."""
    assert_no_conflicting_credential_overrides()
    try:
        out = subprocess.check_output(
            ["modal", "profile", "current"],
            text=True,
            stderr=subprocess.STDOUT,
        )
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        raise PreflightError(
            f"unable to read live Modal workspace identity: {exc}"
        ) from exc
    identity = out.strip().splitlines()[-1].strip() if out.strip() else ""
    if not identity:
        raise PreflightError("empty Modal workspace identity from profile current")
    assert_no_conflicting_credential_overrides(live_identity=identity)
    return identity


def assert_live_workspace(
    *,
    expected: str = REQUIRED_WORKSPACE_ID,
    identity_fn: Callable[[], str] | None = None,
) -> str:
    """Verify live identity and reject conflicting credential overrides."""
    assert_no_conflicting_credential_overrides(expected=expected)
    reader = identity_fn or read_live_workspace_identity
    identity = reader()
    assert_no_conflicting_credential_overrides(
        expected=expected, live_identity=identity
    )
    if identity != expected:
        raise PreflightError(
            f"live workspace identity {identity!r} does not match "
            f"required {expected!r}"
        )
    return identity


def assert_authorization_workspace(record: ApprovalRecord) -> None:
    if record.workspace_id != REQUIRED_WORKSPACE_ID:
        raise PreflightError(
            f"authorization workspace_id {record.workspace_id!r} does not "
            f"match required {REQUIRED_WORKSPACE_ID!r}"
        )


def campaign_consumed_usd(ledger: Ledger) -> float:
    """Sum T005-S0 operation spend (exclude the campaign total row itself)."""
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
    approvals: list[ApprovalRecord] | None = None,
) -> ApprovalRecord:
    records = approvals if approvals is not None else load_approvals()
    matches = [
        row
        for row in records
        if row.task_id == TASK_ID and row.run_id == CAMPAIGN_RUN_ID
    ]
    if not matches:
        raise PreflightError(
            f"Missing {TASK_ID} campaign authorization "
            f"(required run_id={CAMPAIGN_RUN_ID})"
        )
    record = matches[0]
    if not is_activatable(record):
        raise PreflightError(
            f"Campaign authorization not active "
            f"(status={record.status!r}, disabled={record.disabled}): "
            f"{CAMPAIGN_RUN_ID}"
        )
    if is_expired(record):
        raise PreflightError(
            f"Expired {TASK_ID} campaign authorization: {CAMPAIGN_RUN_ID}"
        )
    assert_authorization_workspace(record)
    if float(record.max_budget_usd) <= 0:
        raise PreflightError(
            f"Zero {TASK_ID} campaign authorization blocks all operations"
        )
    # Soft-check against documented planning cap.
    if float(record.max_budget_usd) > CAMPAIGN_CAP_USD + 1e-9:
        raise PreflightError(
            f"campaign max_budget_usd {record.max_budget_usd} exceeds "
            f"documented envelope ${CAMPAIGN_CAP_USD}"
        )
    return record


def assert_within_campaign_total(
    ledger: Ledger,
    additional_usd: float,
    *,
    approvals: list[ApprovalRecord] | None = None,
) -> None:
    campaign = lookup_campaign_authorization(approvals=approvals)
    cap = float(campaign.max_budget_usd)
    consumed = campaign_consumed_usd(ledger)
    projected = consumed + float(additional_usd)
    if projected > cap + 1e-9:
        raise PreflightError(
            f"cumulative {TASK_ID} allocation ${projected:.6f} would exceed "
            f"authorized total ${cap:.6f}"
        )


def assert_checkpoint_acquired(
    *,
    ledger: Ledger | None = None,
) -> dict[str, Any]:
    """Refuse smoke unless a verified checkpoint success record exists.

    Consumed authorization alone is insufficient — the durable success
    record must show manifest verification.
    """
    active = ledger if ledger is not None else Ledger.load()
    run_id = OPERATION_RUN_IDS["checkpoint_download"]
    # Ledger consume is still expected after a real download, but is not enough.
    _ = active.consumed.get(run_id)
    return assert_verified_checkpoint_record()


def consume_authorization(
    operation: OperationName,
    authorization: Authorization,
    *,
    requested_spec: ResourceSpec | None = None,
    approvals: list[ApprovalRecord] | None = None,
    ledger: Ledger | None = None,
    identity_fn: Callable[[], str] | None = None,
) -> tuple[ResourceSpec, float, str]:
    """Validate workspace + campaign + preflight, then consume once.

    Returns ``(spec, estimated_usd, live_workspace_id)``.
    """
    assert_run_id_bound(operation, authorization)
    live_ws = assert_live_workspace(identity_fn=identity_fn)
    records = approvals if approvals is not None else load_approvals()
    lookup_campaign_authorization(approvals=records)
    spec = constructed_spec_or_reject(operation, requested_spec)
    path = ledger_path()
    with exclusive_ledger(path):
        active = ledger if ledger is not None else Ledger.load(path)
        # Fail closed on expiry / inactive / envelope before consumption.
        estimate = validate_preflight(
            authorization,
            spec,
            application_spec=spec,
            approvals=records,
            ledger=active,
        )
        record = lookup_approval(
            authorization.task_id, authorization.run_id, records
        )
        if is_expired(record):
            raise PreflightError(f"Expired run authorization: {record.run_id}")
        assert_authorization_workspace(record)
        amount = float(estimate.total_usd)
        assert_within_campaign_total(active, amount, approvals=records)
        active.consume(record, amount)
    return spec, amount, live_ws


def operation_estimate(operation: OperationName) -> dict[str, Any]:
    spec = resource_spec_for(operation)
    est = estimate_cost(spec)
    return {
        "operation": operation,
        "run_id": OPERATION_RUN_IDS[operation],
        "resource": spec.__dict__,
        "total_usd": est.total_usd,
        "billable_seconds": est.billable_seconds,
        "aggregate_watchdog_seconds": aggregate_watchdog_seconds(spec),
    }
