"""Durable monitoring, checkpoint resume and billing reconciliation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_calibration.authorization import (
    refuse_prospective_evaluation,
    require_calibration_authorized,
)
from routerinterp.representations.ipr03_calibration.costs import (
    calibration_cost_estimate,
)
from routerinterp.representations.ipr03_calibration.spec import CAMPAIGN_ID
from routerinterp.representations.ipr03_integration.settlement import (
    measured_billing_usd,
)


class CalibrationBackend(Protocol):
    contacted_modal: bool

    def spawn(self, payload: dict[str, Any]) -> dict[str, Any]: ...

    def poll_call(self, function_call_id: str) -> Any: ...

    def stop_app(self, app_id: str) -> dict[str, Any]: ...

    def capture_billing(self, app_id: str) -> dict[str, Any]: ...


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _load_state(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def launch_calibration_campaign(
    *,
    payload: dict[str, Any],
    backend: CalibrationBackend,
    output_dir: Path,
    require_paid_authorization: bool = True,
) -> dict[str, Any]:
    if payload.get("stage") == "prospective_positive_control":
        refuse_prospective_evaluation()
    if payload.get("t013") or payload.get("sealed_test"):
        raise PreflightError("calibration campaign refuses T013 and sealed-test access")
    if require_paid_authorization:
        require_calibration_authorized()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    state_path = output_dir / "campaign_state.json"
    prior = _load_state(state_path)
    resume = bool(payload.get("resume_authorized"))
    if prior and prior.get("status") == "complete" and "measured_usd" in prior:
        if not resume:
            raise PreflightError(
                "calibration campaign already complete; resume must be explicit"
            )
        return {
            "ok": True,
            "app_id": prior.get("app_id"),
            "measured_usd": prior["measured_usd"],
            "prospective_evaluation_locked": True,
            "result": prior.get("result"),
            "resumed": True,
        }
    if prior and prior.get("status") == "running" and not resume:
        raise PreflightError(
            "calibration campaign is already running; resume must be explicit"
        )
    cost = calibration_cost_estimate()
    if prior and prior.get("status") == "running" and resume:
        app_id = str(prior.get("app_id") or "")
        call_id = str(prior.get("function_call_id") or "")
        if not app_id or not call_id:
            raise PreflightError("resume state lacks app_id or function_call_id")
        state = dict(prior)
        state["monitor"] = {"heartbeat": "resume"}
        _write(state_path, state)
        spawned = False
    else:
        state = {
            "campaign_id": CAMPAIGN_ID,
            "status": "launching",
            "paid_execution_authorized": False,
            "prospective_evaluation_locked": True,
            "cost": cost,
            "monitor": {"heartbeat": "launch"},
        }
        _write(state_path, state)
        launch = backend.spawn(payload)
        app_id = str(launch.get("app_id") or "")
        call_id = str(launch.get("function_call_id") or "")
        if not app_id or not call_id:
            raise PreflightError("calibration launch lacks app_id or function_call_id")
        state["status"] = "running"
        state["app_id"] = app_id
        state["function_call_id"] = call_id
        state["monitor"] = {"heartbeat": "running"}
        _write(state_path, state)
        spawned = True
    result = backend.poll_call(call_id)
    state["monitor"] = {"heartbeat": "polled"}
    _write(state_path, state)
    stop = backend.stop_app(app_id)
    if not stop.get("verified", True) and stop.get("ok") is False:
        raise PreflightError("calibration app termination was not verified")
    billing = backend.capture_billing(app_id)
    measured = measured_billing_usd(billing)
    _write(output_dir / "billing.json", {**billing, "measured_usd": measured})
    state["status"] = "complete"
    state["measured_usd"] = measured
    state["monitor"] = {"heartbeat": "complete"}
    state["result"] = result
    _write(state_path, state)
    return {
        "ok": True,
        "app_id": app_id,
        "measured_usd": measured,
        "prospective_evaluation_locked": True,
        "result": result,
        "stop": stop,
        "spawned": spawned,
        "resumed": not spawned,
    }
