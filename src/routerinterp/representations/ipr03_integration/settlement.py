"""Lifecycle billing settlement for campaign state and both expenditure ledgers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from routerinterp.execution.approvals import ledger_path
from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r5.campaign import settle_invocation
from routerinterp.representations.ipr03_r5.lifecycle import settlement_recheck
from routerinterp.representations.t011_r2.closeout import append_measured_cost_to_ledger


def measured_billing_usd(billing: dict[str, Any] | None) -> float:
    """Return measured billing. Missing billing is never treated as zero."""
    if not isinstance(billing, dict):
        raise PreflightError("lifecycle billing is missing; refusing zero settlement")
    measured = billing.get("measured_usd")
    if measured is None:
        measured = billing.get("settled_usd")
    if measured is None and isinstance(billing.get("reconciliation"), dict):
        measured = billing["reconciliation"].get("measured_usd")
    if measured is None:
        raise PreflightError("lifecycle billing is missing; refusing zero settlement")
    amount = float(measured)
    if amount != amount or amount < 0:  # NaN or negative
        raise PreflightError("lifecycle billing is not a finite nonnegative amount")
    return amount


def settle_lifecycle_billing(
    *,
    stage: str,
    campaign_id: str,
    invocation_id: str,
    lifecycle_dir: Path,
    backend: Any,
    app_id: str,
    ledger_dir: Path | None = None,
    project_ledger: Path | None = None,
    observations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    lifecycle_dir = Path(lifecycle_dir)
    billing_path = lifecycle_dir / "billing.json"
    if not billing_path.is_file():
        raise PreflightError("lifecycle billing is missing; refusing zero settlement")
    billing = json.loads(billing_path.read_text(encoding="utf-8"))
    measured_billing_usd(billing)
    if observations is None:
        observations = []
        for _ in range(2):
            observations.append(backend.capture_billing(app_id))
    for observation in observations:
        measured_billing_usd(observation)
    settlement = settlement_recheck(
        app_id,
        lifecycle_dir,
        observations=observations,
        wait_seconds=0.0,
    )
    settled = measured_billing_usd(
        {"measured_usd": settlement.get("settled_measured_usd")}
    )
    stage_settlement = settle_invocation(
        stage,
        campaign_id=campaign_id,
        invocation_id=invocation_id,
        settled_usd=settled,
        ledger_dir=ledger_dir,
    )
    project_settlement = append_measured_cost_to_ledger(
        run_id=invocation_id,
        amount_usd=settled,
        path=project_ledger or ledger_path(),
    )
    return {
        "ok": True,
        "measured_usd": settled,
        "missing_billing_interpreted_as_zero": False,
        "stage_ledger": stage_settlement,
        "project_ledger": project_settlement,
        "billing_settlement": settlement,
    }
