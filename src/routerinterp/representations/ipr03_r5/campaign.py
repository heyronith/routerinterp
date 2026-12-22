"""Campaign identity, cumulative stage budgets and checkpoint persistence."""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
from collections.abc import Iterator
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_r4.benchmark import (
    CPU_HOURLY_USD,
    GPU_HOURLY_USD,
)
from routerinterp.representations.ipr03_r4.spec import (
    CPU_TIMEOUT_SECONDS,
    GPU_TIMEOUT_SECONDS,
)

CAMPAIGN_ROOT = "ipr03_r5_1"
LEDGER_DIR = Path("execution_records/ipr_03_r5_1/stage_budgets")
ROUTING_AUDIT_TIMEOUT_SECONDS = 1800
ROUTING_AUDIT_CEILING_USD = 0.63
CALIBRATION_TIMEOUT_SECONDS = 1800
CALIBRATION_CEILING_USD = 0.50
REEXTRACTION_TIMEOUT_SECONDS = 1900
REEXTRACTION_CEILING_USD = 1.39


def stage_limits() -> dict[str, dict[str, Any]]:
    from routerinterp.representations.ipr03_r5.planning import (
        cpu_analysis_envelope,
        gpu_engineering_envelope,
    )

    return {
        "cpu_statistical_analysis": {
            "timeout_seconds": int(CPU_TIMEOUT_SECONDS),
            "ceiling_usd": float(cpu_analysis_envelope()["proposed_ceiling_usd"]),
            "hourly_usd": CPU_HOURLY_USD,
            "resource": "cpu",
            "cpu_cores": 8,
            "memory_gib": 32,
        },
        "gpu_engineering_validation": {
            "timeout_seconds": int(GPU_TIMEOUT_SECONDS),
            "ceiling_usd": float(gpu_engineering_envelope()["proposed_ceiling_usd"]),
            "hourly_usd": GPU_HOURLY_USD,
            "resource": "gpu",
            "gpu": "L40S",
        },
        "routing_trace_audit": {
            "timeout_seconds": ROUTING_AUDIT_TIMEOUT_SECONDS,
            "ceiling_usd": ROUTING_AUDIT_CEILING_USD,
            "hourly_usd": CPU_HOURLY_USD,
            "resource": "cpu",
            "cpu_cores": 8,
            "memory_gib": 32,
        },
        "cpu_production_statistics_calibration": {
            "timeout_seconds": CALIBRATION_TIMEOUT_SECONDS,
            "ceiling_usd": CALIBRATION_CEILING_USD,
            "hourly_usd": CPU_HOURLY_USD,
            "resource": "cpu",
            "cpu_cores": 8,
            "memory_gib": 32,
        },
        "routing_reextraction": {
            "timeout_seconds": REEXTRACTION_TIMEOUT_SECONDS,
            "ceiling_usd": REEXTRACTION_CEILING_USD,
            "hourly_usd": GPU_HOURLY_USD,
            "resource": "gpu",
            "gpu": "L40S",
        },
    }


def safe_identity(value: str) -> str:
    text = str(value or "")
    if not text or any(not (ch.isalnum() or ch in "-_") for ch in text):
        raise PreflightError(f"invalid campaign or invocation identity: {value!r}")
    return text


def campaign_output_path(stage: str, campaign_id: str) -> str:
    if stage not in stage_limits():
        raise PreflightError(f"unknown stage: {stage}")
    return f"{CAMPAIGN_ROOT}/{stage}/{safe_identity(campaign_id)}"


def timeout_cost_usd(stage: str) -> float:
    limits = stage_limits()[stage]
    return float(limits["timeout_seconds"]) / 3600.0 * float(limits["hourly_usd"])


def invocation_reservation(
    stage: str,
    requested_usd: float | None,
    *,
    limits: dict[str, Any] | None = None,
) -> float:
    limits = limits or stage_limits()[stage]
    timeout_cost = (
        float(limits["timeout_seconds"]) / 3600.0 * float(limits["hourly_usd"])
    )
    maximum = min(float(limits["ceiling_usd"]), timeout_cost)
    if stage == "routing_trace_audit":
        maximum = float(limits["ceiling_usd"])
    if requested_usd is None:
        if stage == "gpu_engineering_validation":
            from routerinterp.representations.ipr03_r5.costs import (
                measured_gpu_engineering_cost,
            )

            estimate = measured_gpu_engineering_cost()
            per_invocation = (
                float(estimate["projected_usd"])
                / int(estimate["projected_invocations"])
                * 1.25
            )
            return min(maximum, math.ceil(per_invocation * 100) / 100)
        if stage == "cpu_statistical_analysis":
            return min(maximum, math.ceil(maximum / 4 * 100) / 100)
        return maximum
    value = float(requested_usd)
    if not math.isfinite(value) or value <= 0:
        raise PreflightError("reservation must be positive and finite")
    if value > maximum + 1e-12:
        raise PreflightError(
            f"reservation ${value:.4f} exceeds {stage} invocation limit ${maximum:.4f}"
        )
    return value


@contextmanager
def _locked(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_suffix(path.suffix + ".lock")
    with lock.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _ledger_path(stage: str, ledger_dir: Path | None) -> Path:
    base = Path(ledger_dir) if ledger_dir is not None else repo_root() / LEDGER_DIR
    return base / f"{stage}.json"


def _load_ledger(path: Path, stage: str) -> dict[str, Any]:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        "stage": stage,
        "ceiling_usd": stage_limits()[stage]["ceiling_usd"],
        "campaigns": {},
    }


def reserve_invocation(
    stage: str,
    *,
    campaign_id: str,
    invocation_id: str,
    reservation_usd: float,
    ledger_dir: Path | None = None,
    ceiling_usd: float | None = None,
    limits: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Reserve one invocation against the cumulative stage ceiling."""
    campaign_id = safe_identity(campaign_id)
    invocation_id = safe_identity(invocation_id)
    amount = Decimal(str(invocation_reservation(stage, reservation_usd, limits=limits)))
    path = _ledger_path(stage, ledger_dir)
    with _locked(path):
        ledger = _load_ledger(path, stage)
        ceiling = Decimal(
            str(
                ceiling_usd
                if ceiling_usd is not None
                else stage_limits()[stage]["ceiling_usd"]
            )
        )
        ledger["ceiling_usd"] = format(ceiling, "f")
        committed = Decimal("0")
        for campaign in ledger["campaigns"].values():
            for invocation in campaign["invocations"].values():
                if invocation.get("settled_usd") is not None:
                    committed += Decimal(str(invocation["settled_usd"]))
                else:
                    committed += Decimal(str(invocation["reserved_usd"]))
        campaign = ledger["campaigns"].setdefault(
            campaign_id,
            {
                "invocations": {},
                "output_path": campaign_output_path(stage, campaign_id),
            },
        )
        if invocation_id in campaign["invocations"]:
            raise PreflightError(
                f"invocation {invocation_id} already exists in campaign {campaign_id}"
            )
        for other_id, other in ledger["campaigns"].items():
            if other_id != campaign_id and invocation_id in other["invocations"]:
                raise PreflightError(
                    f"invocation {invocation_id} belongs to campaign {other_id}"
                )
        if committed + amount > ceiling:
            raise PreflightError(
                f"cumulative {stage} commitment ${committed + amount} exceeds "
                f"stage ceiling ${ceiling}"
            )
        campaign["invocations"][invocation_id] = {
            "reserved_usd": format(amount, "f"),
            "settled_usd": None,
            "status": "reserved",
        }
        ledger["committed_usd"] = format(committed + amount, "f")
        path.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n")
        return {
            "stage": stage,
            "campaign_id": campaign_id,
            "invocation_id": invocation_id,
            "reserved_usd": format(amount, "f"),
            "committed_usd": ledger["committed_usd"],
            "ceiling_usd": format(ceiling, "f"),
            "output_path": campaign["output_path"],
            "ledger": str(path),
        }


def reserve_parallel_campaign(
    *,
    campaign_id: str,
    invocation_id: str,
    reservation_usd: float,
    campaign_ceiling_usd: float,
    ledger_dir: Path | None = None,
) -> dict[str, Any]:
    """Reserve a multi-container campaign within its ceiling and the stage ceiling.

    The single-container invocation limit does not apply to a campaign that
    runs several containers and orchestrator generations. The cumulative
    stage ceiling and the campaign ceiling both remain enforced.
    """
    stage = "cpu_statistical_analysis"
    campaign_id = safe_identity(campaign_id)
    invocation_id = safe_identity(invocation_id)
    amount = Decimal(str(reservation_usd))
    if not amount.is_finite() or amount <= 0:
        raise PreflightError("reservation must be positive and finite")
    if amount > Decimal(str(campaign_ceiling_usd)):
        raise PreflightError(
            f"reservation ${amount} exceeds campaign ceiling ${campaign_ceiling_usd}"
        )
    path = _ledger_path(stage, ledger_dir)
    with _locked(path):
        ledger = _load_ledger(path, stage)
        ceiling = Decimal(str(stage_limits()[stage]["ceiling_usd"]))
        committed = Decimal("0")
        for campaign in ledger["campaigns"].values():
            for invocation in campaign["invocations"].values():
                if invocation.get("settled_usd") is not None:
                    committed += Decimal(str(invocation["settled_usd"]))
                else:
                    committed += Decimal(str(invocation["reserved_usd"]))
                if invocation_id in campaign["invocations"]:
                    raise PreflightError(
                        f"invocation {invocation_id} already exists in the stage ledger"
                    )
        if committed + amount > ceiling:
            raise PreflightError(
                f"cumulative {stage} commitment ${committed + amount} exceeds "
                f"stage ceiling ${ceiling}"
            )
        campaign = ledger["campaigns"].setdefault(
            campaign_id,
            {
                "invocations": {},
                "output_path": f"ipr03_r5_5/{stage}/{campaign_id}",
            },
        )
        campaign["invocations"][invocation_id] = {
            "reserved_usd": format(amount, "f"),
            "settled_usd": None,
            "status": "reserved",
        }
        ledger["committed_usd"] = format(committed + amount, "f")
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n")
        temporary.replace(path)
        return {
            "stage": stage,
            "campaign_id": campaign_id,
            "invocation_id": invocation_id,
            "reserved_usd": format(amount, "f"),
            "committed_usd": ledger["committed_usd"],
            "ceiling_usd": format(ceiling, "f"),
            "campaign_ceiling_usd": format(Decimal(str(campaign_ceiling_usd)), "f"),
            "ledger": str(path),
        }


def settle_invocation(
    stage: str,
    *,
    campaign_id: str,
    invocation_id: str,
    settled_usd: float,
    ledger_dir: Path | None = None,
) -> dict[str, Any]:
    path = _ledger_path(stage, ledger_dir)
    with _locked(path):
        ledger = _load_ledger(path, stage)
        try:
            invocation = ledger["campaigns"][campaign_id]["invocations"][invocation_id]
        except KeyError as exc:
            raise PreflightError("settlement refers to an unknown invocation") from exc
        amount = Decimal(str(settled_usd))
        if not amount.is_finite() or amount < 0:
            raise PreflightError("settled expenditure must be finite and nonnegative")
        invocation["settled_usd"] = format(amount, "f")
        invocation["status"] = "settled"
        committed = Decimal("0")
        for campaign in ledger["campaigns"].values():
            for row in campaign["invocations"].values():
                if row.get("settled_usd") is not None:
                    committed += Decimal(str(row["settled_usd"]))
                else:
                    committed += Decimal(str(row["reserved_usd"]))
        ledger["committed_usd"] = format(committed, "f")
        path.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n")
    return {**invocation, "committed_usd": ledger["committed_usd"]}


def checkpoint_identity(
    *,
    stage: str,
    campaign_id: str,
    scientific_binding: dict[str, Any] | None = None,
) -> dict[str, Any]:
    body = {
        "stage": stage,
        "campaign_id": safe_identity(campaign_id),
        "scientific_binding": scientific_binding or {},
    }
    digest = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()
    return {**body, "identity_sha256": digest}


def bind_campaign_checkpoints(
    output_dir: Path,
    *,
    stage: str,
    campaign_id: str,
    invocation_id: str,
    resume: bool,
    scientific_binding: dict[str, Any] | None = None,
    continuation: bool = False,
) -> dict[str, Any]:
    """Bind checkpoints to the campaign and record each invocation separately."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    identity = checkpoint_identity(
        stage=stage,
        campaign_id=campaign_id,
        scientific_binding=scientific_binding,
    )
    path = output_dir / "campaign_identity.json"
    if path.is_file():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous.get("identity_sha256") != identity["identity_sha256"]:
            raise PreflightError(
                "checkpoint resume identity differs from the campaign that wrote it"
            )
        if not resume and (output_dir / "checkpoints").exists():
            raise PreflightError(
                "campaign checkpoints exist; resume authorization required"
            )
    path.write_text(json.dumps(identity, indent=2, sort_keys=True) + "\n")
    invocations = output_dir / "invocations"
    invocations.mkdir(exist_ok=True)
    record = {
        "campaign_id": campaign_id,
        "invocation_id": safe_identity(invocation_id),
        "stage": stage,
        "resume": bool(resume),
        "checkpoint_identity_sha256": identity["identity_sha256"],
    }
    if scientific_binding and scientific_binding.get("execution_git_sha"):
        record["execution_git_sha"] = scientific_binding["execution_git_sha"]
    (invocations / f"{record['invocation_id']}.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n"
    )
    return record


def volume_reload() -> None:
    try:
        import modal

        modal.Volume.from_name("routerinterp-models").reload()
    except Exception:  # noqa: BLE001
        return


def volume_commit() -> None:
    import modal

    modal.Volume.from_name("routerinterp-models").commit()


def persist_if_volume(output_dir: Path) -> bool:
    if str(output_dir).startswith("/models/"):
        volume_commit()
        return True
    return False
