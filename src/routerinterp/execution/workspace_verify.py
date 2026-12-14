"""Read-only Modal workspace identity / credit / billing verification (T005-M-R2).

Prepares and optionally executes **non-billable** checks for the new workspace.
Does **not** launch jobs, create volumes, or start GPUs.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from typing import Any

READONLY_COMMANDS = (
    ("profile_current", ["modal", "profile", "current"]),
    ("billing_summary", ["modal", "billing", "summary"]),
    ("billing_rates", ["modal", "billing", "rates"]),
    ("app_list", ["modal", "app", "list"]),
    ("volume_list", ["modal", "volume", "list"]),
)


@dataclass
class WorkspaceVerifyReport:
    modal_cli_available: bool
    executed: bool
    launched_jobs: bool = False
    checks: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def modal_cli_available() -> bool:
    return shutil.which("modal") is not None


def prepare_workspace_verification_plan() -> dict[str, Any]:
    """Return the read-only verification plan (no subprocess execution)."""
    return {
        "purpose": "new_modal_workspace_readonly_identity_credit_billing",
        "billable": False,
        "launches_jobs": False,
        "commands": [
            {"name": name, "argv": list(argv), "billable": False}
            for name, argv in READONLY_COMMANDS
        ],
        "checklist": [
            "New workspace identity string recorded from `modal profile current`",
            "Credits balance observed (≤$30 toward $100 project target)",
            "Billing summary inspected; no GPU/app start",
            "Volume/app lists read-only; no deletion",
            "treat_credits_as_authorization=false remains enforced",
            "fail_closed_execution_authorizations preserved",
        ],
        "prohibitions": [
            "Do not launch Modal functions / GPU jobs",
            "Do not delete volumes",
            "Do not download pretrained weights in this verification",
        ],
    }


def _run_readonly(argv: list[str], *, timeout_s: float = 60.0) -> dict[str, Any]:
    try:
        proc = subprocess.run(
            argv,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {
            "ok": False,
            "argv": argv,
            "error": str(exc),
            "billable": False,
        }
    return {
        "ok": proc.returncode == 0,
        "argv": argv,
        "returncode": proc.returncode,
        "stdout": proc.stdout[-4000:],
        "stderr": proc.stderr[-2000:],
        "billable": False,
    }


def verify_workspace_readonly(
    *,
    execute: bool = False,
) -> WorkspaceVerifyReport:
    """Prepare (default) or execute read-only Modal workspace checks.

    ``execute=False`` (default): returns the plan only — safe for CI/$0 tasks.
    ``execute=True``: runs CLI read-only commands when ``modal`` is installed;
    still never launches jobs.
    """
    plan = prepare_workspace_verification_plan()
    report = WorkspaceVerifyReport(
        modal_cli_available=modal_cli_available(),
        executed=False,
        launched_jobs=False,
        checks={"plan": plan},
        notes=[
            "T005-M-R2: verification prep only unless execute=True",
            "No jobs launched",
        ],
    )
    if not execute:
        report.notes.append("execute=False; subprocess checks not run")
        return report
    if not report.modal_cli_available:
        report.notes.append("modal CLI not found on PATH")
        return report
    report.executed = True
    for name, argv in READONLY_COMMANDS:
        report.checks[name] = _run_readonly(list(argv))
    report.launched_jobs = False
    return report
