"""Explicit run approvals and a local reserved/consumed budget ledger.

Production `configs/authorizations.toml` is empty. Tests inject synthetic files.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import tomllib
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from routerinterp.execution.budget_types import PreflightError, ResourceSpec, repo_root


def approvals_path() -> Path:
    env = os.environ.get("ROUTERINTERP_APPROVALS")
    if env:
        return Path(env)
    return repo_root() / "configs" / "authorizations.toml"


def ledger_path() -> Path:
    env = os.environ.get("ROUTERINTERP_LEDGER")
    if env:
        return Path(env)
    return repo_root() / "results" / "budget_ledger.json"


@dataclass(frozen=True)
class ApprovalRecord:
    task_id: str
    run_id: str
    approved_by: str
    max_budget_usd: float
    max_runtime_seconds: float
    max_cpu_cores: float
    max_memory_gib: float
    gpu: str | None
    max_containers: int
    min_containers: int
    retries: int
    scaledown_window_seconds: float
    startup_timeout_seconds: float
    startup_overhead_seconds: float
    storage_gib_months: float
    network_egress_gib: float
    expires_at: str | None = None
    # T005-S0: workspace binding + disable/proposed without deleting history.
    workspace_id: str | None = None
    disabled: bool = False
    status: str = "active"  # active | proposed | disabled

    def resource_envelope(self) -> ResourceSpec:
        return ResourceSpec(
            cpu_cores=self.max_cpu_cores,
            memory_gib=self.max_memory_gib,
            gpu=self.gpu,
            max_runtime_seconds=self.max_runtime_seconds,
            startup_overhead_seconds=self.startup_overhead_seconds,
            startup_timeout_seconds=self.startup_timeout_seconds,
            scaledown_window_seconds=self.scaledown_window_seconds,
            storage_gib_months=self.storage_gib_months,
            network_egress_gib=self.network_egress_gib,
            max_containers=self.max_containers,
            min_containers=self.min_containers,
            retries=self.retries,
        )


def _parse_gpu(value: Any) -> str | None:
    if value in (None, "", "none", "None"):
        return None
    return str(value)


def _finite_non_negative(name: str, value: Any, *, positive: bool = False) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise PreflightError(f"Invalid approval field {name}: {value!r}") from exc
    if not math.isfinite(number):
        raise PreflightError(f"Non-finite approval field {name}: {value!r}")
    if number < 0:
        raise PreflightError(f"Negative approval field {name}: {number}")
    if positive and number <= 0:
        raise PreflightError(f"Approval field {name} must be positive")
    return number


def _whole_number(name: str, value: Any, *, minimum: int) -> int:
    number = _finite_non_negative(name, value)
    if float(number) != int(number):
        raise PreflightError(f"Approval field {name} must be an integer")
    integer = int(number)
    if integer < minimum:
        raise PreflightError(f"Approval field {name} must be >= {minimum}")
    return integer


def _required_identity(name: str, value: Any) -> str:
    if value is None:
        raise PreflightError(f"Missing approver identity: {name}")
    text = str(value).strip()
    if not text:
        raise PreflightError(f"Missing approver identity: {name}")
    return text


def parse_expiry(value: Any) -> str | None:
    if value in (None, ""):
        return None
    text = str(value).strip()
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise PreflightError(f"Invalid expiry timestamp: {value!r}") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.isoformat()


@contextmanager
def exclusive_ledger(path: Path | None = None) -> Iterator[None]:
    """Simple exclusive local lock. Not a distributed authorization system."""
    target = path or ledger_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    lock_path = target.with_name(target.name + ".lock")
    with lock_path.open("a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def load_approvals(path: Path | None = None) -> list[ApprovalRecord]:
    target = path or approvals_path()
    with target.open("rb") as handle:
        data = tomllib.load(handle)
    rows = data.get("approvals") or []
    records: list[ApprovalRecord] = []
    seen: set[tuple[str, str]] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise PreflightError("Malformed approval record")
        task_id = str(row.get("task_id", "")).strip()
        run_id = str(row.get("run_id", "")).strip()
        if not task_id or not run_id:
            raise PreflightError("Approval record missing task_id or run_id")
        key = (task_id, run_id)
        if key in seen:
            raise PreflightError(f"Duplicate approval identifier: {task_id}/{run_id}")
        seen.add(key)
        max_containers = _whole_number(
            "max_containers", row["max_containers"], minimum=1
        )
        min_containers = _whole_number(
            "min_containers", row["min_containers"], minimum=0
        )
        if min_containers > max_containers:
            raise PreflightError("min_containers exceeds max_containers")
        records.append(
            ApprovalRecord(
                task_id=task_id,
                run_id=run_id,
                approved_by=_required_identity("approved_by", row.get("approved_by")),
                max_budget_usd=_finite_non_negative(
                    "max_budget_usd", row["max_budget_usd"]
                ),
                max_runtime_seconds=_finite_non_negative(
                    "max_runtime_seconds", row["max_runtime_seconds"], positive=True
                ),
                max_cpu_cores=_finite_non_negative(
                    "max_cpu_cores", row["max_cpu_cores"], positive=True
                ),
                max_memory_gib=_finite_non_negative(
                    "max_memory_gib", row["max_memory_gib"], positive=True
                ),
                gpu=_parse_gpu(row.get("gpu")),
                max_containers=max_containers,
                min_containers=min_containers,
                retries=_whole_number("retries", row.get("retries", 0), minimum=0),
                scaledown_window_seconds=_finite_non_negative(
                    "scaledown_window_seconds", row["scaledown_window_seconds"]
                ),
                startup_timeout_seconds=_finite_non_negative(
                    "startup_timeout_seconds",
                    row["startup_timeout_seconds"],
                    positive=True,
                ),
                startup_overhead_seconds=_finite_non_negative(
                    "startup_overhead_seconds", row["startup_overhead_seconds"]
                ),
                storage_gib_months=_finite_non_negative(
                    "storage_gib_months", row.get("storage_gib_months", 0.0)
                ),
                network_egress_gib=_finite_non_negative(
                    "network_egress_gib", row.get("network_egress_gib", 0.0)
                ),
                expires_at=parse_expiry(row.get("expires_at")),
                workspace_id=(
                    str(row["workspace_id"]).strip()
                    if row.get("workspace_id") not in (None, "")
                    else None
                ),
                disabled=bool(row.get("disabled", False)),
                status=str(row.get("status", "active")).strip() or "active",
            )
        )
    return records


def is_activatable(record: ApprovalRecord) -> bool:
    """False for disabled / proposed rows (cannot consume or launch)."""
    if record.disabled or record.status in {"disabled", "proposed"}:
        return False
    return record.status == "active"


def lookup_approval(
    task_id: str,
    run_id: str,
    records: list[ApprovalRecord] | None = None,
) -> ApprovalRecord:
    rows = records if records is not None else load_approvals()
    tasks = {row.task_id for row in rows}
    if task_id not in tasks:
        raise PreflightError(f"Unknown task identifier: {task_id}")
    matches = [row for row in rows if row.task_id == task_id and row.run_id == run_id]
    if not matches:
        raise PreflightError(f"Unapproved run identifier: {run_id}")
    record = matches[0]
    if not is_activatable(record):
        raise PreflightError(
            f"Run authorization not active "
            f"(status={record.status!r}, disabled={record.disabled}): {run_id}"
        )
    return record


def is_expired(record: ApprovalRecord, now: datetime | None = None) -> bool:
    if not record.expires_at:
        return False
    current = now or datetime.now(UTC)
    expires = datetime.fromisoformat(record.expires_at.replace("Z", "+00:00"))
    if expires.tzinfo is None:
        expires = expires.replace(tzinfo=UTC)
    return current >= expires


@dataclass
class Ledger:
    reserved: dict[str, float]
    consumed: dict[str, float]
    source_path: Path | None = field(default=None, repr=False, compare=False)

    @classmethod
    def load(cls, path: Path | None = None) -> Ledger:
        target = path or ledger_path()
        if not target.exists():
            return cls(reserved={}, consumed={}, source_path=target)
        data = json.loads(target.read_text())
        return cls(
            reserved={str(k): float(v) for k, v in data.get("reserved", {}).items()},
            consumed={str(k): float(v) for k, v in data.get("consumed", {}).items()},
            source_path=target,
        )

    def save(self, path: Path | None = None) -> None:
        target = path or self.source_path or ledger_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "reserved": self.reserved,
            "consumed": self.consumed,
            "reserved_usd": sum(self.reserved.values()),
            "consumed_usd": sum(self.consumed.values()),
        }
        target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")

    def remaining(self, record: ApprovalRecord) -> float:
        used = self.reserved.get(record.run_id, 0.0) + self.consumed.get(
            record.run_id, 0.0
        )
        return record.max_budget_usd - used

    def assert_available(self, record: ApprovalRecord) -> None:
        if record.run_id in self.consumed:
            raise PreflightError(
                f"Run authorization already consumed: {record.run_id}"
            )
        if record.run_id in self.reserved:
            raise PreflightError(
                f"Run authorization already reserved: {record.run_id}"
            )

    def consume(self, record: ApprovalRecord, amount_usd: float) -> None:
        self.assert_available(record)
        self.reserved.pop(record.run_id, None)
        self.consumed[record.run_id] = amount_usd
        self.save()

    @classmethod
    def consume_locked(
        cls, record: ApprovalRecord, amount_usd: float, path: Path | None = None
    ) -> Ledger:
        target = path or ledger_path()
        with exclusive_ledger(target):
            ledger = cls.load(target)
            ledger.consume(record, amount_usd)
            return ledger


def write_approvals(path: Path, records: list[dict[str, Any]]) -> None:
    """Test helper: write a synthetic approvals TOML file."""
    lines = ["approvals = [\n"]
    for row in records:
        lines.append("    {")
        parts = []
        for key, value in row.items():
            if isinstance(value, str):
                parts.append(f'{key} = "{value}"')
            elif isinstance(value, bool):
                parts.append(f"{key} = {str(value).lower()}")
            elif value is None:
                continue
            else:
                parts.append(f"{key} = {value}")
        lines.append(" " + ", ".join(parts) + " },\n")
    lines.append("]\n")
    path.write_text("".join(lines))


def approval_to_dict(record: ApprovalRecord) -> dict[str, Any]:
    return asdict(record)
