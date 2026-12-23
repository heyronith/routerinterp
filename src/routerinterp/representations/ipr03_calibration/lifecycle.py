"""Production calibration lifecycle: identity, recovery, retrieval, ledgers."""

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
from routerinterp.representations.ipr03_r5.lifecycle import (
    mark_initial_billing_provisional,
    settlement_recheck,
)
from routerinterp.representations.t011_r2.closeout import append_measured_cost_to_ledger
from routerinterp.representations.t011_r2.t010_reuse import (
    modal_volume_get_directory,
    poll_function_call,
    stop_and_verify_app,
)


class CalibrationBackend(Protocol):
    contacted_modal: bool

    def spawn(self, payload: dict[str, Any]) -> dict[str, Any]: ...

    def poll_call(self, function_call_id: str) -> Any: ...

    def volume_get(self, remote: str, dest: Path) -> dict[str, Any]: ...

    def stop_app(self, app_id: str) -> dict[str, Any]: ...

    def capture_billing(self, app_id: str) -> dict[str, Any]: ...


class ProductionCalibrationBackend:
    """Live Modal backend. Paid execution remains disabled in prep."""

    contacted_modal = True

    def __init__(self, spawn_fn: Any | None = None) -> None:
        self.spawn_fn = spawn_fn

    def spawn(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.spawn_fn is None:
            from modal_jobs.ipr03_calibration_gpu import launch_detached_gpu_calibration

            self.spawn_fn = launch_detached_gpu_calibration
        return self.spawn_fn(payload)

    def poll_call(self, function_call_id: str) -> Any:
        return poll_function_call(function_call_id)

    def volume_get(self, remote: str, dest: Path) -> dict[str, Any]:
        result = modal_volume_get_directory(remote, dest)
        if int(result.get("returncode") or 0) != 0:
            raise PreflightError(f"volume get failed: {result}")
        return result

    def stop_app(self, app_id: str) -> dict[str, Any]:
        return stop_and_verify_app(app_id)

    def capture_billing(self, app_id: str) -> dict[str, Any]:
        from routerinterp.representations.t011_r2.expenditure import (
            measure_app_billing,
        )

        return measure_app_billing(app_id)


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


def _reserve_stage_ledger(
    ledger_path: Path,
    *,
    campaign_id: str,
    invocation_id: str,
    reserved_usd: float,
    ceiling_usd: float,
) -> dict[str, Any]:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    if ledger_path.is_file():
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    else:
        ledger = {"campaigns": {}, "committed_usd": 0.0, "ceiling_usd": ceiling_usd}
    campaign = ledger["campaigns"].setdefault(campaign_id, {"invocations": {}})
    if invocation_id in campaign["invocations"]:
        existing = campaign["invocations"][invocation_id]
        return {**existing, "already_reserved": True}
    campaign["invocations"][invocation_id] = {
        "reserved_usd": float(reserved_usd),
        "settled_usd": None,
        "status": "reserved",
    }
    committed = 0.0
    for camp in ledger["campaigns"].values():
        for row in camp["invocations"].values():
            committed += float(
                row["settled_usd"]
                if row.get("settled_usd") is not None
                else row["reserved_usd"]
            )
    if committed > float(ceiling_usd) + 1e-12:
        raise PreflightError("calibration reservation exceeds the proposed ceiling")
    ledger["committed_usd"] = committed
    _write(ledger_path, ledger)
    return {
        "ok": True,
        "reserved_usd": float(reserved_usd),
        "committed_usd": committed,
        "ceiling_usd": float(ceiling_usd),
    }


def _settle_stage_ledger(
    ledger_path: Path,
    *,
    campaign_id: str,
    invocation_id: str,
    settled_usd: float,
) -> dict[str, Any]:
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    invocation = ledger["campaigns"][campaign_id]["invocations"][invocation_id]
    invocation["settled_usd"] = float(settled_usd)
    invocation["status"] = "settled"
    committed = 0.0
    for camp in ledger["campaigns"].values():
        for row in camp["invocations"].values():
            committed += float(
                row["settled_usd"]
                if row.get("settled_usd") is not None
                else row["reserved_usd"]
            )
    ledger["committed_usd"] = committed
    _write(ledger_path, ledger)
    return {**invocation, "committed_usd": committed}


def launch_calibration_campaign(
    *,
    payload: dict[str, Any],
    backend: CalibrationBackend,
    output_dir: Path,
    require_paid_authorization: bool = True,
    stage_ledger: Path | None = None,
    project_ledger: Path | None = None,
    remote_volume_path: str = "ipr03_calibration/outputs",
) -> dict[str, Any]:
    if payload.get("stage") == "prospective_positive_control":
        refuse_prospective_evaluation()
    if payload.get("t013") or payload.get("sealed_test"):
        raise PreflightError("calibration campaign refuses T013 and sealed-test access")
    if require_paid_authorization:
        require_calibration_authorized()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cost = calibration_cost_estimate()
    if not cost["ceiling_covers_timeout_reservation"]:
        raise PreflightError("proposed ceiling does not cover the timeout reservation")
    reservation_usd = float(cost["timeout_reservation_usd_total"])
    ceiling_usd = float(cost["proposed_ceiling_usd"])
    invocation_id = str(payload.get("invocation_id") or f"{CAMPAIGN_ID}-gpu")
    stage_ledger = Path(stage_ledger or (output_dir / "stage_ledger.json"))
    project_ledger = Path(project_ledger or (output_dir / "project_ledger.json"))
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
    if prior and prior.get("status") in {"running", "launching"} and not resume:
        raise PreflightError(
            "calibration campaign is already running; resume must be explicit"
        )
    reservation = _reserve_stage_ledger(
        stage_ledger,
        campaign_id=CAMPAIGN_ID,
        invocation_id=invocation_id,
        reserved_usd=reservation_usd,
        ceiling_usd=ceiling_usd,
    )
    _write(
        output_dir / "launch_intent.json",
        {
            "campaign_id": CAMPAIGN_ID,
            "invocation_id": invocation_id,
            "reservation_usd": reservation_usd,
            "ceiling_usd": ceiling_usd,
            "timeout_reservation_source": cost["timeout_reservation_source"],
        },
    )
    if prior and prior.get("status") in {"running", "launching"} and resume:
        identity = _load_state(output_dir / "launch_identity.json") or prior
        app_id = str(identity.get("app_id") or "")
        call_id = str(identity.get("function_call_id") or "")
        if not app_id or not call_id:
            raise PreflightError("resume state lacks app_id or function_call_id")
        spawned = False
        state = dict(prior)
        state["monitor"] = {"heartbeat": "resume"}
        _write(state_path, state)
    else:
        state = {
            "campaign_id": CAMPAIGN_ID,
            "status": "launching",
            "paid_execution_authorized": False,
            "prospective_evaluation_locked": True,
            "cost": cost,
            "reservation": reservation,
            "monitor": {"heartbeat": "launch"},
        }
        _write(state_path, state)
        launch = backend.spawn(payload)
        app_id = str(launch.get("app_id") or "")
        call_id = str(launch.get("function_call_id") or "")
        identity = {
            "app_id": app_id,
            "function_call_id": call_id,
            "invocation_id": invocation_id,
            "campaign_id": CAMPAIGN_ID,
            "persisted_before_monitoring": True,
        }
        _write(output_dir / "launch_identity.json", identity)
        _write(output_dir / "app_identity.json", identity)
        if not app_id or not call_id:
            if app_id:
                backend.stop_app(app_id)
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
    verified = bool(stop.get("verified") or stop.get("verified_termination"))
    _write(output_dir / "stop_and_verify.json", stop)
    if not verified:
        raise PreflightError("calibration app termination was not verified")
    retrieve_dir = output_dir / "retrieved"
    retrieve = backend.volume_get(remote_volume_path, retrieve_dir)
    retrieve_ok = int(retrieve.get("returncode") or 0) == 0
    retrieved_files = [
        str(path.relative_to(retrieve_dir))
        for path in sorted(retrieve_dir.rglob("*"))
        if path.is_file()
    ]
    retrieve = {**retrieve, "n_files": len(retrieved_files), "files": retrieved_files}
    _write(output_dir / "retrieve.json", retrieve)
    if not retrieve_ok:
        raise PreflightError("calibration artifact retrieval failed")
    if not retrieved_files:
        raise PreflightError("calibration artifact retrieval returned no files")
    result_candidates = list(retrieve_dir.rglob("result.json"))
    if result_candidates:
        retrieved_result = json.loads(result_candidates[0].read_text(encoding="utf-8"))
        if retrieved_result.get("prospective_evaluation_executed"):
            raise PreflightError("retrieved artifacts show prospective evaluation")
    billing = backend.capture_billing(app_id)
    measured_billing_usd(billing)
    _write(output_dir / "billing.json", billing)
    mark_initial_billing_provisional(output_dir)
    observations = [backend.capture_billing(app_id), backend.capture_billing(app_id)]
    settlement = settlement_recheck(
        app_id,
        output_dir,
        observations=observations,
        wait_seconds=0.0,
    )
    settled = measured_billing_usd(
        {"measured_usd": settlement.get("settled_measured_usd")}
    )
    if settled > reservation_usd + 1e-9:
        raise PreflightError("measured billing exceeds the timeout reservation")
    stage_settlement = _settle_stage_ledger(
        stage_ledger,
        campaign_id=CAMPAIGN_ID,
        invocation_id=invocation_id,
        settled_usd=settled,
    )
    project_settlement = append_measured_cost_to_ledger(
        run_id=invocation_id,
        amount_usd=settled,
        path=project_ledger,
    )
    _write(
        output_dir / "billing.json",
        {**billing, "measured_usd": settled, "reconciliation": settlement},
    )
    state["status"] = "complete"
    state["measured_usd"] = settled
    state["monitor"] = {"heartbeat": "complete"}
    state["result"] = result
    state["stage_ledger"] = stage_settlement
    state["project_ledger"] = project_settlement
    _write(state_path, state)
    return {
        "ok": True,
        "app_id": app_id,
        "measured_usd": settled,
        "prospective_evaluation_locked": True,
        "result": result,
        "stop": stop,
        "retrieve": retrieve,
        "spawned": spawned,
        "resumed": not spawned,
        "reservation_usd": reservation_usd,
        "stage_ledger": stage_settlement,
        "project_ledger": project_settlement,
        "identity_persisted_before_monitoring": True,
    }
