"""Explicit run approvals and a local reserved/consumed budget ledger.

Production `configs/authorizations.toml` is empty. Tests inject synthetic files.
"""

from __future__ import annotations

import json
import os
import tomllib
from dataclasses import asdict, dataclass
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


def load_approvals(path: Path | None = None) -> list[ApprovalRecord]:
    target = path or approvals_path()
    with target.open("rb") as handle:
        data = tomllib.load(handle)
    rows = data.get("approvals") or []
    records: list[ApprovalRecord] = []
    for row in rows:
        records.append(
            ApprovalRecord(
                task_id=str(row["task_id"]),
                run_id=str(row["run_id"]),
                approved_by=str(row["approved_by"]),
                max_budget_usd=float(row["max_budget_usd"]),
                max_runtime_seconds=float(row["max_runtime_seconds"]),
                max_cpu_cores=float(row["max_cpu_cores"]),
                max_memory_gib=float(row["max_memory_gib"]),
                gpu=_parse_gpu(row.get("gpu")),
                max_containers=int(row["max_containers"]),
                min_containers=int(row["min_containers"]),
                retries=int(row.get("retries", 0)),
                scaledown_window_seconds=float(row["scaledown_window_seconds"]),
                startup_timeout_seconds=float(row["startup_timeout_seconds"]),
                startup_overhead_seconds=float(row["startup_overhead_seconds"]),
                storage_gib_months=float(row.get("storage_gib_months", 0.0)),
                network_egress_gib=float(row.get("network_egress_gib", 0.0)),
                expires_at=row.get("expires_at"),
            )
        )
    return records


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
    return matches[0]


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

    @classmethod
    def load(cls, path: Path | None = None) -> Ledger:
        target = path or ledger_path()
        if not target.exists():
            return cls(reserved={}, consumed={})
        data = json.loads(target.read_text())
        return cls(
            reserved={str(k): float(v) for k, v in data.get("reserved", {}).items()},
            consumed={str(k): float(v) for k, v in data.get("consumed", {}).items()},
        )

    def save(self, path: Path | None = None) -> None:
        target = path or ledger_path()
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
