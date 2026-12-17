"""Fail-closed T010-A expenditure authorization and termination controls."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from routerinterp.execution.approvals import (
    ApprovalRecord,
    is_activatable,
    load_approvals,
    lookup_approval,
)
from routerinterp.execution.budget import PreflightError
from routerinterp.representations.spec import (
    AUTHORIZED_EXPENDITURE_USD,
    EXECUTE_ENV,
    FULL_RUN_DISABLED,
    FULL_RUN_ID,
    PROPOSED_SMOKE_CEILING_USD,
    R1_RECOVERY_RUN_ID,
    R2_SMOKE_RUN_ID,
    R4_SMOKE_RUN_ID,
    R6_SMOKE_RUN_ID,
    R8_SMOKE_RUN_ID,
    SMOKE_MAX_RUNTIME_SECONDS,
    SMOKE_RUN_ID,
    SMOKE_RUN_IDS,
    SMOKE_STORAGE_GIB_MONTHS,
    T010_B_PAID_EXECUTION_AUTHORIZED,
    T010_B_R1_PAID_EXECUTION_AUTHORIZED,
    T010_R4_PAID_EXECUTION_AUTHORIZED,
    T010_R5_PAID_EXECUTION_AUTHORIZED,
    T010_R6_PAID_EXECUTION_AUTHORIZED,
    T010_R7_GPU_PAID_EXECUTION_AUTHORIZED,
    T010_R8_PAID_EXECUTION_AUTHORIZED,
    TASK_ID,
    TASK_LABEL,
)

PRETRAINED_RUN_IDS = frozenset({*SMOKE_RUN_IDS, FULL_RUN_ID, R1_RECOVERY_RUN_ID})


@dataclass(frozen=True)
class ExtractionGate:
    """Authorization envelope for one extraction lifecycle."""

    authorized_usd: float
    approvals: tuple[ApprovalRecord, ...] | None = None
    gpu_authorized: bool = False
    consume_ledger: bool = True
    ledger_path: Path | None = None
    allow_modal_contact: bool = False


def production_extraction_gate() -> ExtractionGate:
    paid_authorized = bool(
        T010_B_R1_PAID_EXECUTION_AUTHORIZED and AUTHORIZED_EXPENDITURE_USD > 0.0
    )
    return ExtractionGate(
        authorized_usd=AUTHORIZED_EXPENDITURE_USD,
        approvals=None,
        gpu_authorized=paid_authorized,
        consume_ledger=True,
        allow_modal_contact=paid_authorized,
    )


def require_explicit_t010_execute() -> None:
    """Keep pytest and accidental imports from launching the paid smoke job."""
    if os.environ.get(EXECUTE_ENV) != "1":
        raise PreflightError(
            "T010 GPU launch requires ROUTERINTERP_T010_EXECUTE=1"
        )


def synthetic_smoke_approval() -> ApprovalRecord:
    """Active smoke approval used only by mocked authorized-branch tests."""
    return ApprovalRecord(
        task_id=TASK_ID,
        run_id=SMOKE_RUN_ID,
        approved_by="mocked-authorized-branch",
        max_budget_usd=PROPOSED_SMOKE_CEILING_USD,
        max_runtime_seconds=SMOKE_MAX_RUNTIME_SECONDS,
        max_cpu_cores=8.0,
        max_memory_gib=48.0,
        gpu="L40S",
        max_containers=1,
        min_containers=0,
        retries=0,
        scaledown_window_seconds=10.0,
        startup_timeout_seconds=300.0,
        startup_overhead_seconds=300.0,
        storage_gib_months=SMOKE_STORAGE_GIB_MONTHS,
        network_egress_gib=0.5,
        expires_at="2026-12-31T23:59:59+00:00",
        workspace_id="ronithworks",
        disabled=False,
        status="active",
    )


def mocked_authorized_gate(*, ledger_path: Path) -> ExtractionGate:
    return ExtractionGate(
        authorized_usd=PROPOSED_SMOKE_CEILING_USD,
        approvals=(synthetic_smoke_approval(),),
        gpu_authorized=True,
        consume_ledger=True,
        ledger_path=ledger_path,
        allow_modal_contact=False,
    )


def budget_status() -> dict[str, Any]:
    rows = load_approvals()
    t010 = [
        {
            "task_id": row.task_id,
            "run_id": row.run_id,
            "max_budget_usd": row.max_budget_usd,
            "status": row.status,
            "disabled": row.disabled,
            "activatable": is_activatable(row),
        }
        for row in rows
        if row.task_id == TASK_ID
    ]
    r2_active = any(
        row["run_id"] == R2_SMOKE_RUN_ID and row["activatable"] for row in t010
    )
    r4_active = any(
        row["run_id"] == R4_SMOKE_RUN_ID and row["activatable"] for row in t010
    )
    r6_active = any(
        row["run_id"] == R6_SMOKE_RUN_ID and row["activatable"] for row in t010
    )
    r8_active = any(
        row["run_id"] == R8_SMOKE_RUN_ID and row["activatable"] for row in t010
    )
    full_active = any(
        row["run_id"] == FULL_RUN_ID and row["activatable"] for row in t010
    )
    r1_active = any(
        row["run_id"] == R1_RECOVERY_RUN_ID and row["activatable"] for row in t010
    )
    full_paid = bool(T010_B_R1_PAID_EXECUTION_AUTHORIZED and r1_active)
    return {
        "task": TASK_LABEL,
        "authorized_expenditure_usd": AUTHORIZED_EXPENDITURE_USD,
        "gpu_jobs_authorized": full_paid,
        "pretrained_extraction_authorized": full_paid,
        "additional_paid_execution_authorized": full_paid,
        "r2_smoke_authorized": bool(r2_active),
        "r4_smoke_authorized": bool(r4_active),
        "r6_smoke_authorized": bool(r6_active),
        "r8_smoke_authorized": bool(r8_active),
        "r4_paid_execution_authorized": bool(T010_R4_PAID_EXECUTION_AUTHORIZED),
        "r5_paid_execution_authorized": bool(T010_R5_PAID_EXECUTION_AUTHORIZED),
        "r6_paid_execution_authorized": bool(T010_R6_PAID_EXECUTION_AUTHORIZED),
        "r7_gpu_paid_execution_authorized": bool(
            T010_R7_GPU_PAID_EXECUTION_AUTHORIZED
        ),
        "r8_paid_execution_authorized": bool(T010_R8_PAID_EXECUTION_AUTHORIZED),
        "t010_b_paid_execution_authorized": bool(T010_B_PAID_EXECUTION_AUTHORIZED),
        "t010_b_r1_paid_execution_authorized": bool(
            T010_B_R1_PAID_EXECUTION_AUTHORIZED
        ),
        "r1_recovery_authorized": bool(r1_active),
        "original_smoke_authorized": bool(
            any(
                row["run_id"] == SMOKE_RUN_ID and row["activatable"]
                for row in t010
            )
        ),
        "full_run_authorized": bool(full_active),
        "cumulative_ceiling_usd": AUTHORIZED_EXPENDITURE_USD,
        "full_run_disabled": FULL_RUN_DISABLED,
        "fail_closed": True,
        "execute_env": EXECUTE_ENV,
        "t010_authorization_rows": t010,
        "any_activatable_t010_row": any(row["activatable"] for row in t010),
    }


def require_pretrained_extraction_authorization(
    run_id: str,
    *,
    requested_usd: float = 0.0,
    gate: ExtractionGate | None = None,
) -> None:
    """Refuse pretrained extraction unless a positive spend grant is active."""
    active = gate or production_extraction_gate()
    if run_id not in PRETRAINED_RUN_IDS:
        raise PreflightError(f"Unapproved T010 run identifier: {run_id}")
    if run_id == FULL_RUN_ID and FULL_RUN_DISABLED:
        raise PreflightError("T010 full pretrained extraction remains disabled")
    if active.authorized_usd <= 0.0:
        raise PreflightError(
            "T010-A authorized expenditure is $0; pretrained extraction "
            "and GPU jobs are refused"
        )
    if requested_usd > active.authorized_usd:
        raise PreflightError(
            "requested expenditure exceeds T010-A authorization"
        )
    records = (
        list(active.approvals) if active.approvals is not None else load_approvals()
    )
    record = lookup_approval(TASK_ID, run_id, records)
    if not is_activatable(record):
        raise PreflightError(
            f"T010 run authorization is not active: {run_id}"
        )
    if float(record.max_budget_usd) <= 0.0:
        raise PreflightError("Zero authorization blocks remote submission")


def launch_pretrained_extraction(
    run_id: str,
    *,
    gate: ExtractionGate | None = None,
    backend: Any | None = None,
    primary_rows: list[dict[str, Any]] | None = None,
    denoising_rows: list[dict[str, Any]] | None = None,
    output_dir: Path | None = None,
    git_commit_sha: str | None = None,
) -> dict[str, Any]:
    """GPU/pretrained launch entry. Production $0 remains fail-closed."""
    require_pretrained_extraction_authorization(run_id, gate=gate)
    from routerinterp.representations.job import launch_modal_pretrained_extraction

    return launch_modal_pretrained_extraction(
        run_id,
        gate=gate,
        backend=backend,
        primary_rows=primary_rows,
        denoising_rows=denoising_rows,
        output_dir=output_dir,
        git_commit_sha=git_commit_sha,
    )


def terminate_reason_or_none(
    *,
    spent_usd: float,
    wall_seconds: float,
    max_wall_seconds: float | None,
    stop_requested: bool,
    authorized_usd: float | None = None,
) -> str | None:
    cap = (
        AUTHORIZED_EXPENDITURE_USD if authorized_usd is None else float(authorized_usd)
    )
    if stop_requested:
        return "stop_requested"
    if spent_usd > cap:
        return "expenditure_exceeded"
    if max_wall_seconds is not None and wall_seconds > max_wall_seconds:
        return "runtime_exceeded"
    return None
