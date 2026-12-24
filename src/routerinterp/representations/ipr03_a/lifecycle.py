"""Durable supervision locks for a later authorized exploratory launch."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_a.authorization import (
    refuse_paid_execution,
    refuse_sealed_test,
)
from routerinterp.representations.ipr03_a.costs import exploratory_cost_estimate
from routerinterp.representations.ipr03_a.packaging import verify_isolated_replica
from routerinterp.representations.ipr03_a.spec import (
    CAMPAIGN_ID,
    PAID_EXECUTION_AUTHORIZED,
    SEALED_TEST_ACCESSED,
)


class PilotBackend(Protocol):
    contacted_modal: bool

    def spawn(self, payload: dict[str, Any]) -> dict[str, Any]: ...


class RefusingPilotBackend:
    contacted_modal = False

    def spawn(self, payload: dict[str, Any]) -> dict[str, Any]:
        del payload
        refuse_paid_execution()
        raise PreflightError("unreachable")


def supervise_pilot_launch(
    *,
    payload: dict[str, Any],
    backend: PilotBackend,
    output_dir: Path,
    require_paid_authorization: bool = True,
) -> dict[str, Any]:
    if payload.get("sealed_test") or SEALED_TEST_ACCESSED:
        refuse_sealed_test()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cost = exploratory_cost_estimate()
    replica = verify_isolated_replica()
    intent = {
        "campaign_id": CAMPAIGN_ID,
        "invocation_id": payload.get("invocation_id"),
        "git_commit_sha": payload.get("git_commit_sha"),
        "paid_execution_authorized": PAID_EXECUTION_AUTHORIZED,
        "cost": {
            "projected_usd_total": cost["projected_usd_total"],
            "sequential_peak_usd": cost["sequential_peak_usd"],
        },
        "replica_ok": replica["ok"],
        "automatic_relaunch": False,
    }
    (output_dir / "launch_intent.json").write_text(
        json.dumps(intent, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if require_paid_authorization or not PAID_EXECUTION_AUTHORIZED:
        failure = {
            "ok": False,
            "refused": True,
            "reason": "IPR-03-A paid execution is not authorized",
            "contacted_modal": bool(backend.contacted_modal),
            "automatic_relaunch": False,
        }
        (output_dir / "launch_refused.json").write_text(
            json.dumps(failure, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        refuse_paid_execution()
    spawned = backend.spawn(payload)
    return {"ok": True, "spawned": spawned, "automatic_relaunch": False}


def recover_without_relaunch(output_dir: Path) -> dict[str, Any]:
    output_dir = Path(output_dir)
    intent_path = output_dir / "launch_intent.json"
    if not intent_path.is_file():
        raise PreflightError("recovery requires a durable launch intent")
    return {
        "ok": True,
        "relaunch": False,
        "intent": json.loads(intent_path.read_text(encoding="utf-8")),
        "reason": "recovery preserves evidence and does not relaunch",
    }
