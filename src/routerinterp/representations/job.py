"""Modal pretrained extraction runner. Prepared only; $0 fail-closed."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import (
    Authorization,
    PreflightError,
    ResourceSpec,
    dry_run,
    estimate_cost,
)
from routerinterp.execution.modal_cancel import stop_and_verify_by_app_id
from routerinterp.execution.watchdog import AggregateWatchdog
from routerinterp.models.s0_estimate import watchdog_seconds_for_spec
from routerinterp.representations.authorization import (
    require_pretrained_extraction_authorization,
)
from routerinterp.representations.spec import (
    AUTHORIZED_EXPENDITURE_USD,
    FULL_RUN_DISABLED,
    FULL_RUN_ID,
    PINNED_IMAGE_ID,
    PINNED_TORCH_CUDA,
    SMOKE_RUN_ID,
    TASK_ID,
    TASK_LABEL,
)

WORKSPACE_ID = "ronithworks"
SMOKE_STORAGE_GIB_MONTHS = 1.0
FULL_STORAGE_GIB_MONTHS = 1.0
SMOKE_MAX_RUNTIME_SECONDS = 1800.0
FULL_MAX_RUNTIME_SECONDS = 3600.0


def _spec(
    *,
    max_runtime_seconds: float,
    storage_gib_months: float,
) -> ResourceSpec:
    return ResourceSpec(
        cpu_cores=8.0,
        memory_gib=48.0,
        gpu="L40S",
        max_runtime_seconds=float(max_runtime_seconds),
        startup_overhead_seconds=300.0,
        scaledown_window_seconds=10.0,
        startup_timeout_seconds=300.0,
        storage_gib_months=float(storage_gib_months),
        network_egress_gib=0.5,
        max_containers=1,
        min_containers=0,
        retries=0,
    )


def smoke_resource_spec() -> ResourceSpec:
    return _spec(
        max_runtime_seconds=SMOKE_MAX_RUNTIME_SECONDS,
        storage_gib_months=SMOKE_STORAGE_GIB_MONTHS,
    )


def full_resource_spec() -> ResourceSpec:
    return _spec(
        max_runtime_seconds=FULL_MAX_RUNTIME_SECONDS,
        storage_gib_months=FULL_STORAGE_GIB_MONTHS,
    )


def resource_envelope(spec: ResourceSpec) -> dict[str, Any]:
    estimate = estimate_cost(spec)
    watchdog = watchdog_seconds_for_spec(spec)
    return {
        "resource_spec": spec.__dict__,
        "billable_seconds": estimate.billable_seconds,
        "watchdog_seconds": watchdog,
        "startup_included": True,
        "cpu_usd": estimate.cpu_usd,
        "memory_usd": estimate.memory_usd,
        "gpu_usd": estimate.gpu_usd,
        "storage_usd": estimate.storage_usd,
        "network_usd": estimate.network_usd,
        "total_usd": estimate.total_usd,
        "pricing_retrieved_date": estimate.pricing_retrieved_date,
        "pricing_source_url": estimate.pricing_source_url,
        "gpu": spec.gpu,
        "cpu_cores": spec.cpu_cores,
        "memory_gib": spec.memory_gib,
        "storage_gib_months": spec.storage_gib_months,
        "startup_overhead_seconds": spec.startup_overhead_seconds,
        "startup_timeout_seconds": spec.startup_timeout_seconds,
        "scaledown_window_seconds": spec.scaledown_window_seconds,
        "pinned_image_id": PINNED_IMAGE_ID,
        "pinned_torch_cuda": PINNED_TORCH_CUDA,
        "retries": spec.retries,
    }


def smoke_resource_envelope() -> dict[str, Any]:
    envelope = resource_envelope(smoke_resource_spec())
    envelope.update(
        {
            "run_id": SMOKE_RUN_ID,
            "scope": "pretrained_extraction_smoke",
            "executed": False,
            "gpu_jobs_executed": False,
            "full_run_disabled": FULL_RUN_DISABLED,
        }
    )
    return envelope


def full_resource_envelope() -> dict[str, Any]:
    envelope = resource_envelope(full_resource_spec())
    envelope.update(
        {
            "run_id": FULL_RUN_ID,
            "scope": "pretrained_extraction_full",
            "executed": False,
            "gpu_jobs_executed": False,
            "full_run_disabled": True,
            "disabled_reason": "T010-A-R1 keeps the full extraction run disabled",
        }
    )
    return envelope


def spec_for_run(run_id: str) -> ResourceSpec:
    if run_id == SMOKE_RUN_ID:
        return smoke_resource_spec()
    if run_id == FULL_RUN_ID:
        return full_resource_spec()
    raise PreflightError(f"Unapproved T010 run identifier: {run_id}")


def dry_run_modal_extraction(run_id: str) -> dict[str, Any]:
    spec = spec_for_run(run_id)
    authorization = Authorization(
        task_id=TASK_ID,
        run_id=run_id,
        authorized_budget_usd=AUTHORIZED_EXPENDITURE_USD,
        gpu_authorized=False,
    )
    report = dry_run(authorization, spec)
    envelope = resource_envelope(spec)
    return {
        "task": TASK_LABEL,
        "run_id": run_id,
        "dry_run": report,
        "envelope": envelope,
        "would_contact_modal": False,
        "submission_allowed": False,
        "gpu_jobs_executed": False,
        "authorized_expenditure_usd": AUTHORIZED_EXPENDITURE_USD,
        "full_run_disabled": FULL_RUN_DISABLED if run_id == FULL_RUN_ID else False,
    }


def measured_expenditure_log(
    *,
    run_id: str,
    estimated: dict[str, Any],
    measured_usd: float = 0.0,
    wall_seconds: float = 0.0,
    gpu_jobs_executed: bool = False,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "estimated_total_usd": estimated.get("total_usd"),
        "measured_usd": float(measured_usd),
        "wall_seconds": float(wall_seconds),
        "gpu_jobs_executed": bool(gpu_jobs_executed),
        "authorized_expenditure_usd": AUTHORIZED_EXPENDITURE_USD,
        "cpu_usd_estimated": estimated.get("cpu_usd"),
        "memory_usd_estimated": estimated.get("memory_usd"),
        "gpu_usd_estimated": estimated.get("gpu_usd"),
        "storage_usd_estimated": estimated.get("storage_usd"),
        "startup_included": True,
    }


def cancel_extraction_run(
    *,
    app_id: str | None,
    stop_fn: Callable[[], Any] | None = None,
    reason: str,
) -> dict[str, Any]:
    if stop_fn is not None:
        result = stop_fn()
        verified = bool(result.get("verified")) if isinstance(result, dict) else False
        return {
            "cancelled": True,
            "reason": reason,
            "verified": verified,
            "result": result,
            "gpu_jobs_executed": False,
        }
    if not app_id:
        return {
            "cancelled": False,
            "reason": reason,
            "verified": True,
            "note": "no remote app was launched",
            "gpu_jobs_executed": False,
        }
    evidence = stop_and_verify_by_app_id(app_id)
    return {
        "cancelled": True,
        "reason": reason,
        "verified": bool(evidence.get("verified") or evidence.get("ok")),
        "result": evidence,
        "gpu_jobs_executed": False,
    }


def extraction_watchdog(
    spec: ResourceSpec,
    *,
    stop_fn: Callable[[], Any],
) -> AggregateWatchdog:
    return AggregateWatchdog(
        limit_seconds=watchdog_seconds_for_spec(spec),
        stop_fn=stop_fn,
    )


def launch_modal_pretrained_extraction(run_id: str) -> dict[str, Any]:
    """Refuse Modal contact unless a later task grants positive spend."""
    if run_id == FULL_RUN_ID and FULL_RUN_DISABLED:
        raise PreflightError(
            "T010 full pretrained extraction remains disabled"
        )
    require_pretrained_extraction_authorization(run_id)
    dry = dry_run_modal_extraction(run_id)
    raise PreflightError(
        "T010-A-R1 does not launch GPU jobs; "
        f"dry_run_blocked={dry['dry_run'].get('blocked_reason')!r}"
    )


def run_pretrained_extraction_body(
    *,
    run_id: str,
    artifact_dir: Path,
    output_dir: Path,
    git_commit_sha: str,
    paid_execution_authorized: bool = False,
) -> dict[str, Any]:
    """Remote extraction body. Refuses unless paid execution is authorized."""
    del artifact_dir, output_dir
    if not git_commit_sha or git_commit_sha in {"None", "unknown"}:
        raise RuntimeError("execution_git_sha must be passed explicitly")
    if not paid_execution_authorized or AUTHORIZED_EXPENDITURE_USD <= 0.0:
        raise PreflightError(
            "pretrained extraction body is fail-closed without paid authorization"
        )
    if run_id == FULL_RUN_ID and FULL_RUN_DISABLED:
        raise PreflightError("full extraction run is disabled")
    require_pretrained_extraction_authorization(run_id)
    started = time.monotonic()
    raise PreflightError(
        "T010-A-R1 prepared the Modal runner and did not execute it; "
        f"elapsed={time.monotonic() - started:.6f}"
    )


def write_runner_plan(path: Path) -> dict[str, Any]:
    payload = {
        "task": TASK_LABEL,
        "smoke": dry_run_modal_extraction(SMOKE_RUN_ID),
        "full": dry_run_modal_extraction(FULL_RUN_ID),
        "smoke_envelope": smoke_resource_envelope(),
        "full_envelope": full_resource_envelope(),
        "measured_expenditure": measured_expenditure_log(
            run_id=SMOKE_RUN_ID,
            estimated=smoke_resource_envelope(),
            measured_usd=0.0,
            gpu_jobs_executed=False,
        ),
        "gpu_jobs_executed": False,
        "full_run_disabled": True,
        "authorized_expenditure_usd": AUTHORIZED_EXPENDITURE_USD,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return payload
