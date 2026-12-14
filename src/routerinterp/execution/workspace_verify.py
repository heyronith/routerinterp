"""Read-only Modal workspace identity / credit / billing verification.

Executes **non-billable** checks only. Does **not** launch jobs, create or
delete volumes, or start GPUs. Credentials in CLI output are redacted.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

READONLY_COMMANDS = (
    ("profile_current", ["modal", "profile", "current"]),
    ("billing_summary", ["modal", "billing", "summary"]),
    ("billing_rates", ["modal", "billing", "rates"]),
    ("app_list", ["modal", "app", "list"]),
    ("volume_list", ["modal", "volume", "list"]),
)

_SECRET_PATTERNS = (
    re.compile(r"(ak-[A-Za-z0-9]+)"),
    re.compile(r"(as-[A-Za-z0-9]+)"),
    re.compile(r"(?i)(token_secret[\"']?\s*[:=]\s*[\"']?)([^\"'\s,]+)"),
    re.compile(r"(?i)(token_id[\"']?\s*[:=]\s*[\"']?)([^\"'\s,]+)"),
    re.compile(r"(?i)(api[_-]?key[\"']?\s*[:=]\s*[\"']?)([^\"'\s,]+)"),
    re.compile(r"(?i)(secret[\"']?\s*[:=]\s*[\"']?)([^\"'\s,]+)"),
)


def redact_secrets(text: str) -> str:
    """Redact Modal token ids/secrets and similar credentials from text."""
    out = text
    for pat in _SECRET_PATTERNS:
        if pat.groups == 2:
            out = pat.sub(r"\1***REDACTED***", out)
        else:
            out = pat.sub("***REDACTED***", out)
    return out


@dataclass
class WorkspaceVerifyReport:
    modal_cli_available: bool
    executed: bool
    launched_jobs: bool = False
    workspace_identity: str | None = None
    checks: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    recorded_at_utc: str | None = None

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
            "Credits / billed cost observed (credits ≤$30 toward $100 target)",
            "Billing summary inspected; no GPU/app start",
            "Volume/app lists read-only; no creation/deletion",
            "Credentials redacted in recorded artifacts",
            "treat_credits_as_authorization=false remains enforced",
            "fail_closed_execution_authorizations preserved",
        ],
        "prohibitions": [
            "Do not launch Modal functions / GPU jobs",
            "Do not create or delete volumes",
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
            "error": redact_secrets(str(exc)),
            "billable": False,
        }
    return {
        "ok": proc.returncode == 0,
        "argv": argv,
        "returncode": proc.returncode,
        "stdout": redact_secrets(proc.stdout[-8000:]),
        "stderr": redact_secrets(proc.stderr[-2000:]),
        "billable": False,
    }


def verify_workspace_readonly(
    *,
    execute: bool = False,
) -> WorkspaceVerifyReport:
    """Prepare or execute read-only Modal workspace checks (never launches jobs)."""
    plan = prepare_workspace_verification_plan()
    report = WorkspaceVerifyReport(
        modal_cli_available=modal_cli_available(),
        executed=False,
        launched_jobs=False,
        checks={"plan": plan},
        notes=[
            "Read-only workspace verification; credentials redacted",
            "No jobs launched; no volume create/delete",
        ],
        recorded_at_utc=datetime.now(UTC).isoformat(),
    )
    if not execute:
        report.notes.append("execute=False; subprocess checks not run")
        return report
    if not report.modal_cli_available:
        report.notes.append("modal CLI not found on PATH")
        return report
    report.executed = True
    for name, argv in READONLY_COMMANDS:
        result = _run_readonly(list(argv))
        report.checks[name] = result
        if name == "profile_current" and result.get("ok"):
            identity = (result.get("stdout") or "").strip().splitlines()
            report.workspace_identity = identity[0].strip() if identity else None
    report.launched_jobs = False
    return report


def write_workspace_verify_record(
    report: WorkspaceVerifyReport,
    path: str | Path,
) -> Path:
    """Write a redacted JSON record for audit."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = report.as_dict()
    # Extra pass: redact any nested strings.
    text = redact_secrets(json.dumps(payload, indent=2, sort_keys=True))
    out.write_text(text + "\n", encoding="utf-8")
    return out
