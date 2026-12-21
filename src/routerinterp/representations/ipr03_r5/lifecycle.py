"""R5 lifecycle settlement checks layered on the R4.2-D lifecycle."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r4.lifecycle import (
    ProductionModalBackend,
    execute_lifecycle,
    measure_benchmark_billing,
)

LIFECYCLE_PATH = "R4.2-D launch, monitoring, termination and nested retrieval"


def mark_initial_billing_provisional(lifecycle_dir: Path) -> dict[str, Any]:
    lifecycle_dir = Path(lifecycle_dir)
    path = lifecycle_dir / "billing.json"
    if not path.is_file():
        raise PreflightError("lifecycle billing record is missing")
    billing = json.loads(path.read_text(encoding="utf-8"))
    record = {
        "status": "provisional",
        "initial_measured_usd": billing.get(
            "measured_usd_decimal", billing.get("measured_usd")
        ),
        "app_id": billing.get("app_id"),
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "final_reconciliation_allowed": False,
        "reason": (
            "The first billing observation can precede settlement of all resource rows."
        ),
    }
    (lifecycle_dir / "billing_provisional.json").write_text(
        json.dumps(record, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    return record


def settlement_recheck(
    app_id: str,
    lifecycle_dir: Path,
    *,
    observations: list[dict[str, Any]] | None = None,
    n_rechecks: int = 3,
    wait_seconds: float = 60.0,
) -> dict[str, Any]:
    """Require repeated, agreeing billing observations before reconciliation."""
    lifecycle_dir = Path(lifecycle_dir)
    provisional_path = lifecycle_dir / "billing_provisional.json"
    if not provisional_path.is_file():
        raise PreflightError(
            "settlement recheck requires the initial billing observation "
            "to be recorded as provisional"
        )
    provisional = json.loads(provisional_path.read_text(encoding="utf-8"))
    if observations is None:
        observations = []
        for index in range(max(int(n_rechecks), 2)):
            if index:
                time.sleep(wait_seconds)
            measured = measure_benchmark_billing(app_id)
            observations.append(
                {
                    **measured,
                    "queried_at_utc": datetime.now(UTC).isoformat(),
                }
            )
    if len(observations) < 2:
        raise PreflightError("settlement recheck requires at least two observations")
    amounts = []
    archived = []
    for index, observation in enumerate(observations, start=1):
        if str(observation.get("app_id") or app_id) != str(app_id):
            raise PreflightError("settlement observation belongs to another app")
        if observation.get("measured_usd") is None:
            raise PreflightError("settlement observation lacks measured expenditure")
        amount = Decimal(
            str(observation.get("measured_usd_decimal", observation["measured_usd"]))
        )
        amounts.append(amount)
        name = f"billing_settlement_recheck_{index}.json"
        (lifecycle_dir / name).write_text(
            json.dumps(observation, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
        archived.append(name)
    stable = len(set(amounts[-2:])) == 1 and amounts[-1] >= amounts[0]
    result = {
        "app_id": app_id,
        "provisional_measured_usd": provisional.get("initial_measured_usd"),
        "settlement_observations_usd": [format(amount, "f") for amount in amounts],
        "settled": stable,
        "settled_measured_usd": format(amounts[-1], "f") if stable else None,
        "archive": archived,
        "final_reconciliation_allowed": stable,
        "checked_at_utc": datetime.now(UTC).isoformat(),
    }
    (lifecycle_dir / "billing_settlement.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    if not stable:
        raise PreflightError(
            "billing settlement recheck is unstable; final expenditure "
            "reconciliation is refused"
        )
    return result


def verify_retrieved_stage_artifacts(
    retrieve_dir: Path,
    *,
    run_id: str,
    remote_volume_path: str,
    campaign_id: str | None = None,
) -> dict[str, Any]:
    from routerinterp.representations.ipr03_r4.benchmark import (
        resolve_retrieved_benchmark_directory,
        verify_artifact_seal,
    )

    resolution = resolve_retrieved_benchmark_directory(
        Path(retrieve_dir), remote_volume_path=remote_volume_path
    )
    directory = Path(resolution["directory"])
    seal = verify_artifact_seal(directory)
    candidates = [
        directory / name
        for name in (
            "summary.json",
            "chunk_progress.json",
            "routing_trace_audit.json",
            "production_statistics_calibration.json",
        )
        if (directory / name).is_file()
    ]
    if len(candidates) != 1:
        failure = directory / "failures" / "worker_failure.json"
        if failure.is_file() and not candidates:
            return {
                **seal,
                "ok": False,
                "resolved_directory": str(directory),
                "layout": resolution["layout"],
                "worker_failure": json.loads(failure.read_text(encoding="utf-8")),
            }
        raise PreflightError(
            "retrieved stage output does not contain exactly one run record"
        )
    record = json.loads(candidates[0].read_text(encoding="utf-8"))
    expected_identity = campaign_id if campaign_id is not None else run_id
    if campaign_id is not None and record.get("campaign_id") != campaign_id:
        raise PreflightError(
            f"retrieved campaign_id {record.get('campaign_id')!r} != "
            f"campaign {campaign_id!r}"
        )
    if record.get("run_id") != expected_identity:
        raise PreflightError(
            f"retrieved run_id {record.get('run_id')!r} != "
            f"expected identity {expected_identity!r}"
        )
    identity_path = directory / "campaign_identity.json"
    if campaign_id is not None:
        if not identity_path.is_file():
            raise PreflightError("retrieved campaign output lacks campaign identity")
        identity = json.loads(identity_path.read_text(encoding="utf-8"))
        if identity.get("campaign_id") != campaign_id:
            raise PreflightError(
                "retrieved checkpoint identity belongs to another campaign"
            )
    invocation_ids = (
        sorted(path.stem for path in (directory / "invocations").glob("*.json"))
        if (directory / "invocations").is_dir()
        else []
    )
    if campaign_id is not None and run_id not in invocation_ids:
        raise PreflightError(
            f"retrieved campaign output does not record invocation {run_id!r}"
        )
    if record.get("output_path") != remote_volume_path:
        raise PreflightError(
            f"retrieved output_path {record.get('output_path')!r} != "
            f"expected {remote_volume_path!r}"
        )
    return {
        **seal,
        "resolved_directory": str(directory),
        "layout": resolution["layout"],
        "run_identity": {
            "ok": True,
            "record": candidates[0].name,
            "run_id": run_id,
            "campaign_id": campaign_id,
            "invocation_ids": invocation_ids,
            "complete": record.get("complete", True),
            "output_path": remote_volume_path,
        },
        "final_artifacts": sorted(
            str(path.relative_to(directory))
            for path in directory.rglob("*")
            if path.is_file()
        ),
    }


def execute_r5_lifecycle(**kwargs: Any) -> dict[str, Any]:
    """Run the successful R4.2-D lifecycle and retain its billing as provisional."""
    output_dir = Path(kwargs["output_dir"])
    kwargs["require_artifact_seal"] = False
    if kwargs.get("backend") is None:
        raise PreflightError("R5 lifecycle requires the production Modal backend")
    summary: dict[str, Any]
    try:
        summary = execute_lifecycle(**kwargs)
    finally:
        if (output_dir / "billing.json").is_file():
            mark_initial_billing_provisional(output_dir)
    stage_verification = verify_retrieved_stage_artifacts(
        output_dir / "retrieved",
        run_id=str(kwargs.get("run_id") or kwargs["payload"].get("run_id") or ""),
        remote_volume_path=str(kwargs.get("remote_volume_path")),
        campaign_id=kwargs["payload"].get("campaign_id"),
    )
    (output_dir / "stage_artifact_verification.json").write_text(
        json.dumps(stage_verification, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    if not stage_verification.get("ok"):
        raise PreflightError("retrieved stage artifacts failed verification")
    summary = {
        **summary,
        "stage_artifact_verification": stage_verification,
        "lifecycle_path": LIFECYCLE_PATH,
        "billing_status": "provisional",
        "settlement_recheck_required": True,
    }
    (output_dir / "r5_lifecycle_status.json").write_text(
        json.dumps(
            {
                "lifecycle_path": LIFECYCLE_PATH,
                "billing_status": "provisional",
                "settlement_recheck_required": True,
                "app_id": summary.get("app_id"),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return summary


__all__ = [
    "ProductionModalBackend",
    "execute_r5_lifecycle",
    "mark_initial_billing_provisional",
    "settlement_recheck",
]
