"""Mocked remote launcher that still uses production reservation and settlement."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_integration.budget import (
    integration_stage_limits,
)
from routerinterp.representations.ipr03_integration.workload import (
    engineering_unit_ids,
    reextraction_workload,
)
from routerinterp.representations.ipr03_prelaunch.spec import ENGINEERING_DOSE_GRID
from routerinterp.representations.ipr03_r5.campaign import (
    reserve_invocation,
    settle_invocation,
)


class MockRemoteLauncher:
    """Same call shape as `launch_stage`, with mocked remote execution."""

    def __init__(
        self,
        ledger_dir: Path,
        *,
        gates_passed: bool = True,
        fail_invocation: str | None = None,
        monitor_error: str | None = None,
        ceiling_override: dict[str, float] | None = None,
        settled_usd: float = 0.01,
    ) -> None:
        self.ledger_dir = Path(ledger_dir)
        self.gates_passed = gates_passed
        self.fail_invocation = fail_invocation
        self.monitor_error = monitor_error
        self.ceiling_override = ceiling_override or {}
        self.settled_usd = float(settled_usd)
        self.launched: list[str] = []
        self.terminated: list[str] = []
        self.payloads: list[dict[str, Any]] = []

    def __call__(
        self,
        stage: str,
        *,
        run_id: str,
        campaign_id: str,
        payload: dict[str, Any],
        reservation_usd: float,
    ) -> dict[str, Any]:
        limits = dict(integration_stage_limits()[stage])
        if stage in self.ceiling_override:
            limits["ceiling_usd"] = float(self.ceiling_override[stage])
        if run_id in self.launched:
            raise PreflightError(
                f"{stage} invocation is already recorded; "
                "recover without launching a duplicate worker"
            )
        reservation = reserve_invocation(
            stage,
            campaign_id=campaign_id,
            invocation_id=run_id,
            reservation_usd=reservation_usd,
            ledger_dir=self.ledger_dir,
            ceiling_usd=float(limits["ceiling_usd"]),
            limits=limits,
        )
        self.launched.append(run_id)
        self.payloads.append({"stage": stage, "run_id": run_id, **payload})
        settled = False
        try:
            if self.monitor_error:
                raise RuntimeError(self.monitor_error)
            self._validate_payload(stage, payload)
            if self.fail_invocation == run_id:
                raise PreflightError(f"injected invocation failure: {run_id}")
            result = {
                "ok": True,
                "stage": stage,
                "invocation_id": run_id,
                "campaign_id": campaign_id,
                "reservation": reservation,
                "settled_usd": self.settled_usd,
                "scientific_gates_passed": self.gates_passed,
                "mocked_remote": True,
            }
            settle_invocation(
                stage,
                campaign_id=campaign_id,
                invocation_id=run_id,
                settled_usd=self.settled_usd,
                ledger_dir=self.ledger_dir,
            )
            settled = True
            return result
        except Exception:
            self.terminated.append(run_id)
            if not settled:
                settle_invocation(
                    stage,
                    campaign_id=campaign_id,
                    invocation_id=run_id,
                    settled_usd=float(reservation["reserved_usd"]),
                    ledger_dir=self.ledger_dir,
                )
            raise

    def _validate_payload(self, stage: str, payload: dict[str, Any]) -> None:
        plan = payload.get("chunk_plan")
        if not isinstance(plan, list) or not plan:
            raise PreflightError("worker payload requires a chunk_plan list")
        assigned = str(payload.get("assigned_chunk") or "")
        selected = [chunk for chunk in plan if chunk.get("chunk_id") == assigned]
        if len(selected) != 1:
            raise PreflightError(f"assigned chunk {assigned!r} is not in plan")
        if stage == "routing_reextraction":
            authenticated = set(reextraction_workload()["record_ids"])
            record_ids = [str(item) for item in payload.get("record_ids") or []]
            if not record_ids or set(record_ids) - authenticated:
                raise PreflightError(
                    "re-extraction payload lacks authenticated record IDs"
                )
            if record_ids != list(selected[0]["unit_ids"]):
                raise PreflightError("re-extraction record IDs differ from the chunk")
            return
        doses = [float(x) for x in payload.get("doses") or []]
        if doses != list(ENGINEERING_DOSE_GRID):
            raise PreflightError("GPU payload dose grid is not the production grid")
        if int(payload.get("n_controls") or 0) != 32:
            raise PreflightError("GPU payload control count is not 32")
        expected = set(engineering_unit_ids())
        covered = [unit for chunk in plan for unit in chunk["unit_ids"]]
        if set(covered) != expected or len(covered) != len(set(covered)):
            raise PreflightError("GPU chunk plan does not cover each dose/prompt once")
        for unit_id in selected[0]["unit_ids"]:
            parts = str(unit_id).split("_")
            if len(parts) != 4 or parts[0] != "dose" or parts[2] != "prompt":
                raise PreflightError(f"GPU unit is not worker-compatible: {unit_id}")
            int(parts[1])
            int(parts[3])
