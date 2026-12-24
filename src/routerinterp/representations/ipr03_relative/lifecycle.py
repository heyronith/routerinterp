"""Relative-dose lifecycle: identity, recovery, retrieval, ledgers."""

from __future__ import annotations

import json
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from routerinterp.execution.approvals import Ledger, exclusive_ledger, ledger_path
from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_integration.settlement import (
    measured_billing_usd,
)
from routerinterp.representations.ipr03_r5.lifecycle import (
    mark_initial_billing_provisional,
    settlement_recheck,
)
from routerinterp.representations.ipr03_relative.authorization import (
    require_relative_authorized,
)
from routerinterp.representations.ipr03_relative.costs import (
    relative_cost_estimate,
)
from routerinterp.representations.ipr03_relative.spec import (
    CAMPAIGN_ID,
    EVALUATION_STAGE,
    GPU_SCALEDOWN_WINDOW_SECONDS,
    GPU_STARTUP_OVERHEAD_SECONDS,
    GPU_TIMEOUT_SECONDS,
    PREFLIGHT_STAGE,
    SETTLEMENT_WAIT_SECONDS,
)
from routerinterp.representations.t011_r2.closeout import append_measured_cost_to_ledger
from routerinterp.representations.t011_r2.t010_reuse import (
    modal_volume_get_directory,
    poll_function_call,
    stop_and_verify_app,
)


class RelativeBackend(Protocol):
    contacted_modal: bool

    def spawn(self, payload: dict[str, Any]) -> dict[str, Any]: ...

    def poll_call(
        self, function_call_id: str, *, timeout_seconds: float | None = None
    ) -> Any: ...

    def volume_get(self, remote: str, dest: Path) -> dict[str, Any]: ...

    def volume_commit(self) -> dict[str, Any]: ...

    def stop_app(self, app_id: str) -> dict[str, Any]: ...

    def capture_billing(self, app_id: str) -> dict[str, Any]: ...


class ProductionRelativeBackend:
    """Live Modal backend. Paid execution remains disabled in prep."""

    contacted_modal = True

    def __init__(self, spawn_fn: Any | None = None) -> None:
        self.spawn_fn = spawn_fn

    def spawn(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.spawn_fn is None:
            from modal_jobs.ipr03_relative_gpu import launch_detached_gpu_relative

            self.spawn_fn = launch_detached_gpu_relative
        return self.spawn_fn(payload)

    def poll_call(
        self, function_call_id: str, *, timeout_seconds: float | None = None
    ) -> Any:
        return poll_function_call(function_call_id, timeout_seconds=timeout_seconds)

    def volume_get(self, remote: str, dest: Path) -> dict[str, Any]:
        result = modal_volume_get_directory(remote, dest)
        if int(result.get("returncode") or 0) != 0:
            raise PreflightError(f"volume get failed: {result}")
        return result

    def volume_commit(self) -> dict[str, Any]:
        import modal

        from routerinterp.representations.ipr03_relative.spec import (
            MODAL_VOLUME_NAME,
        )

        volume = modal.Volume.from_name(MODAL_VOLUME_NAME, create_if_missing=False)
        volume.commit()
        return {"ok": True, "committed": True, "volume": MODAL_VOLUME_NAME}

    def stop_app(self, app_id: str) -> dict[str, Any]:
        return stop_and_verify_app(app_id)

    def capture_billing(self, app_id: str) -> dict[str, Any]:
        from datetime import timedelta

        from routerinterp.representations.t011_r2.expenditure import (
            fetch_all_workspace_billing,
            flatten_billing_rows,
            measure_app_billing,
            unique_billing_by_object,
        )

        end = (datetime.now(UTC) + timedelta(days=1)).strftime("%Y-%m-%d")
        payload = fetch_all_workspace_billing(
            start="2026-12-22",
            end=end,
            resolution="h",
        )
        unique = unique_billing_by_object(flatten_billing_rows(payload))
        measured = measure_app_billing(
            app_id,
            fetch_payload=payload,
            billing_unique=unique,
        )
        measured["billing_window_start"] = "2026-12-22"
        measured["billing_window_end"] = end
        measured["billing_resolution"] = "h"
        return measured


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
    resume: bool = False,
) -> dict[str, Any]:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    if ledger_path.is_file():
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    else:
        ledger = {"campaigns": {}, "committed_usd": 0.0, "ceiling_usd": ceiling_usd}
    campaign = ledger["campaigns"].setdefault(campaign_id, {"invocations": {}})
    existing = campaign["invocations"].get(invocation_id)
    if existing and existing.get("status") == "settled":
        raise PreflightError(
            "relative-dose invocation identifier was already settled; reuse is refused"
        )
    if existing and existing.get("status") == "reserved" and not resume:
        raise PreflightError(
            "relative-dose invocation identifier is already reserved; "
            "duplicate launch is refused"
        )
    if not existing:
        campaign["invocations"][invocation_id] = {
            "reserved_usd": float(reserved_usd),
            "settled_usd": None,
            "status": "reserved",
        }
    committed = 0.0
    outstanding = 0.0
    for camp in ledger["campaigns"].values():
        for row in camp["invocations"].values():
            amount = float(
                row["settled_usd"]
                if row.get("settled_usd") is not None
                else row["reserved_usd"]
            )
            committed += amount
            if row.get("settled_usd") is None:
                outstanding += float(row["reserved_usd"])
    if committed > float(ceiling_usd) + 1e-12:
        raise PreflightError("relative-dose reservation exceeds the proposed ceiling")
    if outstanding > float(ceiling_usd) + 1e-12:
        raise PreflightError(
            "outstanding relative-dose reservations exceed the proposed ceiling"
        )
    ledger["committed_usd"] = committed
    ledger["outstanding_reserved_usd"] = outstanding
    _write(ledger_path, ledger)
    return {
        "ok": True,
        "reserved_usd": float(reserved_usd),
        "committed_usd": committed,
        "outstanding_reserved_usd": outstanding,
        "ceiling_usd": float(ceiling_usd),
        "already_reserved": bool(existing),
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


def _reserve_project_ledger(
    path: Path,
    *,
    invocation_id: str,
    reserved_usd: float,
    ceiling_usd: float,
    resume: bool = False,
) -> dict[str, Any]:
    with exclusive_ledger(path):
        ledger = Ledger.load(path)
        if invocation_id in ledger.consumed and not resume:
            raise PreflightError(
                "project ledger already consumed this invocation identifier"
            )
        if invocation_id in ledger.reserved and not resume:
            raise PreflightError(
                "project ledger already reserved this invocation identifier"
            )
        outstanding = sum(
            float(amount)
            for run_id, amount in ledger.reserved.items()
            if str(run_id).startswith(CAMPAIGN_ID) and run_id != invocation_id
        )
        campaign_consumed = sum(
            float(amount)
            for run_id, amount in ledger.consumed.items()
            if str(run_id).startswith(CAMPAIGN_ID) and run_id != invocation_id
        )
        projected = outstanding + campaign_consumed + float(reserved_usd)
        if projected > float(ceiling_usd) + 1e-12:
            raise PreflightError(
                "complete relative-dose workload plus outstanding reservations "
                "exceeds the proposed ceiling"
            )
        if invocation_id not in ledger.consumed:
            ledger.reserved[invocation_id] = float(reserved_usd)
            ledger.save(path)
        return {
            "ok": True,
            "ledger_path": str(path),
            "reserved_usd": float(reserved_usd),
            "outstanding_reserved_usd": outstanding,
            "campaign_consumed_usd": campaign_consumed,
            "projected_usd": projected,
            "ceiling_usd": float(ceiling_usd),
            "authoritative": True,
        }


def _required_success_artifacts(retrieve_dir: Path) -> list[str]:
    required = [
        "result.json",
        "evidence_hashes.json",
        "monitor.json",
        "checkpoints/checkpoint_manifest.json",
    ]
    result_files = list(retrieve_dir.rglob("result.json"))
    if result_files:
        retrieved_result = json.loads(result_files[0].read_text(encoding="utf-8"))
        if retrieved_result.get("stage") == PREFLIGHT_STAGE:
            required.extend(["carried_states.json", "preflight_archive.json"])
    missing = []
    files = [
        str(path.relative_to(retrieve_dir))
        for path in retrieve_dir.rglob("*")
        if path.is_file()
    ]
    for name in required:
        if not any(item.endswith(name) or item == name for item in files):
            missing.append(name)
    return missing


def launch_relative_campaign(
    *,
    payload: dict[str, Any],
    backend: RelativeBackend,
    output_dir: Path,
    require_paid_authorization: bool = True,
    stage_ledger: Path | None = None,
    project_ledger: Path | None = None,
    remote_volume_path: str = "ipr03_relative/outputs",
    settlement_wait_seconds: float | None = None,
) -> dict[str, Any]:
    if payload.get("stage") not in {PREFLIGHT_STAGE, EVALUATION_STAGE}:
        raise PreflightError(
            "relative-dose campaign requires the preflight or evaluation stage"
        )
    if payload.get("t013") or payload.get("sealed_test"):
        raise PreflightError(
            "relative-dose campaign refuses T013 and sealed-test access"
        )
    if require_paid_authorization:
        require_relative_authorized()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cost = relative_cost_estimate()
    if not cost["ceiling_covers_sequential_peak"]:
        raise PreflightError(
            "proposed ceiling does not cover the sequential invocation peak"
        )
    reservation_usd = float(cost["per_invocation_timeout_reservation_usd"])
    ceiling_usd = float(cost["proposed_ceiling_usd"])
    invocation_id = str(payload.get("invocation_id") or f"{CAMPAIGN_ID}-gpu")
    stage_ledger = Path(stage_ledger or (output_dir / "stage_ledger.json"))
    project_ledger = Path(project_ledger or ledger_path())
    if settlement_wait_seconds is None:
        wait_seconds = (
            float(SETTLEMENT_WAIT_SECONDS)
            if backend.contacted_modal
            else 0.0
        )
    else:
        wait_seconds = float(settlement_wait_seconds)
    state_path = output_dir / "campaign_state.json"
    prior = _load_state(state_path)
    resume = bool(payload.get("resume_authorized"))
    if prior and prior.get("status") == "complete" and "measured_usd" in prior:
        if not resume:
            raise PreflightError(
                "relative-dose campaign already complete; resume must be explicit"
            )
        return {
            "ok": True,
            "app_id": prior.get("app_id"),
            "measured_usd": prior["measured_usd"],
            "relative_evaluation_locked": True,
            "result": prior.get("result"),
            "resumed": True,
        }
    if prior and prior.get("status") in {"running", "launching"} and not resume:
        raise PreflightError(
            "relative-dose campaign is already running; resume must be explicit"
        )
    reservation = _reserve_stage_ledger(
        stage_ledger,
        campaign_id=CAMPAIGN_ID,
        invocation_id=invocation_id,
        reserved_usd=reservation_usd,
        ceiling_usd=ceiling_usd,
        resume=resume,
    )
    project_reservation = _reserve_project_ledger(
        project_ledger,
        invocation_id=invocation_id,
        reserved_usd=reservation_usd,
        ceiling_usd=ceiling_usd,
        resume=resume,
    )
    _write(
        output_dir / "launch_intent.json",
        {
            "campaign_id": CAMPAIGN_ID,
            "invocation_id": invocation_id,
            "reservation_usd": reservation_usd,
            "ceiling_usd": ceiling_usd,
            "timeout_reservation_source": cost["timeout_reservation_source"],
            "project_ledger": str(project_ledger),
            "project_reservation": project_reservation,
            "complete_workload_reserved": True,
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
            "relative_evaluation_locked": True,
            "cost": cost,
            "reservation": reservation,
            "monitor": {"heartbeat": "launch"},
        }
        _write(state_path, state)
        try:
            launch = backend.spawn(payload)
        except Exception as exc:
            state["status"] = "failed"
            state["monitor"] = {"heartbeat": "spawn_failed"}
            state["error"] = {"type": type(exc).__name__, "message": str(exc)}
            _write(state_path, state)
            _write(
                output_dir / "failures" / "launch_failure.json",
                {
                    "ok": False,
                    "error": {"type": type(exc).__name__, "message": str(exc)},
                    "invocation_id": invocation_id,
                    "reservation_retained": True,
                },
            )
            raise
        app_id = str(launch.get("app_id") or "")
        call_id = str(launch.get("function_call_id") or "")
        identity = {
            "app_id": app_id,
            "function_call_id": call_id,
            "invocation_id": invocation_id,
            "campaign_id": CAMPAIGN_ID,
            "persisted_before_monitoring": True,
        }
        try:
            _write(output_dir / "launch_identity.json", identity)
            _write(output_dir / "app_identity.json", identity)
        except Exception:
            if app_id:
                backend.stop_app(app_id)
            raise
        if not app_id or not call_id:
            if app_id:
                backend.stop_app(app_id)
            raise PreflightError(
                "relative-dose launch lacks app_id or function_call_id"
            )
        state["status"] = "running"
        state["app_id"] = app_id
        state["function_call_id"] = call_id
        state["monitor"] = {"heartbeat": "running"}
        _write(state_path, state)
        spawned = True
    timeout_seconds = (
        float(GPU_TIMEOUT_SECONDS)
        + float(GPU_STARTUP_OVERHEAD_SECONDS)
        + float(GPU_SCALEDOWN_WINDOW_SECONDS)
    )
    monitor_error: BaseException | None = None
    result: Any = None
    try:
        result = backend.poll_call(call_id, timeout_seconds=timeout_seconds)
        state["monitor"] = {"heartbeat": "polled"}
        _write(state_path, state)
        if isinstance(result, dict) and result.get("ok") is False:
            raise PreflightError("relative-dose scientific gate failed")
    except BaseException as exc:  # noqa: BLE001
        monitor_error = exc
        _write(
            output_dir / "failures" / "monitor_failure.json",
            {
                "ok": False,
                "app_id": app_id,
                "function_call_id": call_id,
                "error": {"type": type(exc).__name__, "message": str(exc)},
                "traceback": traceback.format_exc(),
            },
        )
        state["monitor"] = {"heartbeat": "failed"}
        state["status"] = "failed"
        _write(state_path, state)
    cleanup = _finalize_relative_lifecycle(
        backend=backend,
        app_id=app_id,
        output_dir=output_dir,
        remote_volume_path=remote_volume_path,
        reservation_usd=reservation_usd,
        invocation_id=invocation_id,
        stage_ledger=stage_ledger,
        project_ledger=project_ledger,
        state=state,
        state_path=state_path,
        result=result,
        monitor_error=monitor_error,
        settlement_wait_seconds=wait_seconds,
    )
    if monitor_error is not None:
        raise PreflightError(
            "relative-dose lifecycle failed during monitoring: "
            f"{type(monitor_error).__name__}: {monitor_error}"
        ) from monitor_error
    if cleanup.get("scientific_gate_failed"):
        raise PreflightError("relative-dose scientific gate failed")
    return {
        "ok": True,
        "app_id": app_id,
        "measured_usd": cleanup["measured_usd"],
        "relative_evaluation_locked": True,
        "result": result,
        "stop": cleanup["stop"],
        "retrieve": cleanup["retrieve"],
        "spawned": spawned,
        "resumed": not spawned,
        "reservation_usd": reservation_usd,
        "stage_ledger": cleanup["stage_ledger"],
        "project_ledger": cleanup["project_ledger"],
        "identity_persisted_before_monitoring": True,
    }


def _finalize_relative_lifecycle(
    *,
    backend: RelativeBackend,
    app_id: str,
    output_dir: Path,
    remote_volume_path: str,
    reservation_usd: float,
    invocation_id: str,
    stage_ledger: Path,
    project_ledger: Path,
    state: dict[str, Any],
    state_path: Path,
    result: Any,
    monitor_error: BaseException | None,
    settlement_wait_seconds: float,
) -> dict[str, Any]:
    try:
        volume_commit = backend.volume_commit()
    except Exception as exc:  # noqa: BLE001
        volume_commit = {
            "ok": False,
            "committed": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
    _write(output_dir / "volume_commit.json", volume_commit)
    stop: dict[str, Any]
    try:
        stop = backend.stop_app(app_id)
    except Exception as exc:  # noqa: BLE001
        stop = {
            "ok": False,
            "verified": False,
            "app_id": app_id,
            "error": f"{type(exc).__name__}: {exc}",
        }
    verified = bool(stop.get("verified") or stop.get("verified_termination"))
    _write(output_dir / "stop_and_verify.json", stop)
    retrieve_dir = output_dir / "retrieved"
    try:
        retrieve = backend.volume_get(remote_volume_path, retrieve_dir)
    except Exception as exc:  # noqa: BLE001
        retrieve = {"returncode": 1, "error": f"{type(exc).__name__}: {exc}"}
    retrieved_files = [
        str(path.relative_to(retrieve_dir))
        for path in sorted(retrieve_dir.rglob("*"))
        if path.is_file()
    ]
    retrieve = {**retrieve, "n_files": len(retrieved_files), "files": retrieved_files}
    _write(output_dir / "retrieve.json", retrieve)
    retrieve_ok = int(retrieve.get("returncode") or 0) == 0
    scientific_gate_failed = False
    failure_candidates = list(retrieve_dir.rglob("worker_failure.json"))
    result_candidates = list(retrieve_dir.rglob("result.json"))
    if result_candidates:
        retrieved_result = json.loads(result_candidates[0].read_text(encoding="utf-8"))
        if retrieved_result.get("ok") is False:
            scientific_gate_failed = True
        if retrieved_result.get("t013_started") or retrieved_result.get(
            "sealed_test_accessed"
        ):
            scientific_gate_failed = True
        p2f2 = retrieved_result.get("p2f2") or {}
        realizations = list(p2f2.get("realizations") or [])
        if realizations and not all(
            bool(item.get("accepted_dose")) for item in realizations
        ):
            scientific_gate_failed = True
    if failure_candidates:
        scientific_gate_failed = True
    billing: dict[str, Any]
    try:
        billing = backend.capture_billing(app_id)
        measured_billing_usd(billing)
    except Exception as exc:  # noqa: BLE001
        billing = {
            "ok": False,
            "app_id": app_id,
            "measured_usd": None,
            "error": f"{type(exc).__name__}: {exc}",
        }
        _write(output_dir / "billing.json", billing)
        state["status"] = "failed"
        state["cleanup"] = {
            "verified_termination": verified,
            "retrieve_ok": retrieve_ok,
            "billing_ok": False,
        }
        _write(state_path, state)
        if monitor_error is None:
            raise
        return {
            "measured_usd": None,
            "stop": stop,
            "retrieve": retrieve,
            "scientific_gate_failed": scientific_gate_failed,
        }
    _write(output_dir / "billing.json", billing)
    mark_initial_billing_provisional(output_dir)
    observations = []
    for index in range(3):
        if index:
            time.sleep(float(settlement_wait_seconds))
        observations.append(
            {
                **backend.capture_billing(app_id),
                "queried_at_utc": datetime.now(UTC).isoformat(),
            }
        )
    settlement = settlement_recheck(
        app_id,
        output_dir,
        observations=observations,
        wait_seconds=float(settlement_wait_seconds),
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
    if monitor_error is None and not verified:
        raise PreflightError("relative-dose app termination was not verified")
    if monitor_error is None and not retrieve_ok:
        raise PreflightError("relative-dose artifact retrieval failed")
    if monitor_error is None and not retrieved_files:
        raise PreflightError("relative-dose artifact retrieval returned no files")
    if monitor_error is None and not bool(volume_commit.get("committed")):
        raise PreflightError("relative-dose volume commit was not durable")
    missing_artifacts = []
    if monitor_error is None and not scientific_gate_failed:
        missing_artifacts = _required_success_artifacts(retrieve_dir)
        if missing_artifacts:
            raise PreflightError(
                "relative-dose artifact retrieval is incomplete: "
                + ", ".join(missing_artifacts)
            )
    if monitor_error is None and scientific_gate_failed:
        state["status"] = "failed"
        state["measured_usd"] = settled
        state["stage_ledger"] = stage_settlement
        state["project_ledger"] = project_settlement
        _write(state_path, state)
        return {
            "measured_usd": settled,
            "stop": stop,
            "retrieve": retrieve,
            "stage_ledger": stage_settlement,
            "project_ledger": project_settlement,
            "scientific_gate_failed": True,
        }
    if monitor_error is None:
        state["status"] = "complete"
        state["measured_usd"] = settled
        state["monitor"] = {"heartbeat": "complete"}
        state["result"] = result
        state["stage_ledger"] = stage_settlement
        state["project_ledger"] = project_settlement
        _write(state_path, state)
    else:
        state["status"] = "failed"
        state["measured_usd"] = settled
        state["stage_ledger"] = stage_settlement
        state["project_ledger"] = project_settlement
        state["cleanup"] = {
            "verified_termination": verified,
            "retrieve_ok": retrieve_ok,
            "billing_ok": True,
        }
        _write(state_path, state)
    return {
        "measured_usd": settled,
        "stop": stop,
        "retrieve": retrieve,
        "stage_ledger": stage_settlement,
        "project_ledger": project_settlement,
        "scientific_gate_failed": scientific_gate_failed,
        "volume_commit": volume_commit,
        "missing_artifacts": missing_artifacts,
    }
