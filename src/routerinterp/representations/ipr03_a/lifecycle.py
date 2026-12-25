"""Durable exploratory-pilot lifecycle: identity, recovery, retrieval, ledgers."""

from __future__ import annotations

import json
import time
import traceback
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Protocol

from routerinterp.execution.approvals import Ledger, exclusive_ledger, ledger_path
from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_a.authorization import (
    refuse_paid_execution,
    refuse_sealed_test,
    require_paid_authorized,
)
from routerinterp.representations.ipr03_a.costs import exploratory_cost_estimate
from routerinterp.representations.ipr03_a.identity import (
    bind_committed_provenance,
    require_canonical_invocation,
)
from routerinterp.representations.ipr03_a.packaging import verify_isolated_replica
from routerinterp.representations.ipr03_a.spec import (
    AUTHORIZED_CEILING_USD,
    CAMPAIGN_ID,
    GPU_SCALEDOWN_WINDOW_SECONDS,
    GPU_STARTUP_OVERHEAD_SECONDS,
    PAID_EXECUTION_AUTHORIZED,
    PROPOSED_FUNCTION_TIMEOUT_SECONDS,
    SEALED_TEST_ACCESSED,
    SETTLEMENT_MAX_RECHECKS,
    SETTLEMENT_MIN_RECHECKS,
    SETTLEMENT_WAIT_SECONDS,
)
from routerinterp.representations.ipr03_integration.settlement import (
    measured_billing_usd,
)
from routerinterp.representations.ipr03_r5.lifecycle import (
    mark_initial_billing_provisional,
)
from routerinterp.representations.t011_r2.closeout import append_measured_cost_to_ledger
from routerinterp.representations.t011_r2.t010_reuse import (
    modal_volume_get_directory,
    poll_function_call,
    stop_and_verify_app,
)


class PilotBackend(Protocol):
    contacted_modal: bool

    def spawn(self, payload: dict[str, Any]) -> dict[str, Any]: ...

    def poll_call(
        self, function_call_id: str, *, timeout_seconds: float | None = None
    ) -> Any: ...

    def volume_get(self, remote: str, dest: Path) -> dict[str, Any]: ...

    def volume_commit(self) -> dict[str, Any]: ...

    def stop_app(self, app_id: str) -> dict[str, Any]: ...

    def capture_billing(self, app_id: str) -> dict[str, Any]: ...


class RefusingPilotBackend:
    contacted_modal = False

    def spawn(self, payload: dict[str, Any]) -> dict[str, Any]:
        del payload
        refuse_paid_execution()
        raise PreflightError("unreachable")

    def poll_call(
        self, function_call_id: str, *, timeout_seconds: float | None = None
    ) -> Any:
        del function_call_id, timeout_seconds
        refuse_paid_execution()
        raise PreflightError("unreachable")

    def volume_get(self, remote: str, dest: Path) -> dict[str, Any]:
        del remote, dest
        refuse_paid_execution()
        raise PreflightError("unreachable")

    def volume_commit(self) -> dict[str, Any]:
        refuse_paid_execution()
        raise PreflightError("unreachable")

    def stop_app(self, app_id: str) -> dict[str, Any]:
        del app_id
        refuse_paid_execution()
        raise PreflightError("unreachable")

    def capture_billing(self, app_id: str) -> dict[str, Any]:
        del app_id
        refuse_paid_execution()
        raise PreflightError("unreachable")


class ProductionPilotBackend:
    """Live Modal backend for the authorized exploratory campaign."""

    contacted_modal = True

    def __init__(self, spawn_fn: Any | None = None) -> None:
        self.spawn_fn = spawn_fn

    def spawn(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.spawn_fn is None:
            from modal_jobs.ipr03_a_gpu import launch_detached_gpu_pilot

            self.spawn_fn = launch_detached_gpu_pilot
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

        from routerinterp.representations.ipr03_a.spec import MODAL_VOLUME_NAME

        volume = modal.Volume.from_name(MODAL_VOLUME_NAME, create_if_missing=False)
        try:
            volume.commit()
            return {
                "ok": True,
                "committed": True,
                "volume": MODAL_VOLUME_NAME,
                "local_commit_called": True,
            }
        except RuntimeError as exc:
            if "mounted volume inside a container" not in str(exc):
                raise
            volume.reload()
            return {
                "ok": True,
                "committed": True,
                "volume": MODAL_VOLUME_NAME,
                "local_commit_called": False,
                "remote_worker_commit_required": True,
                "durability_verified_by": "volume_reload_and_artifact_retrieval",
                "local_commit_error": str(exc),
            }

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
    ledger_file: Path,
    *,
    campaign_id: str,
    invocation_id: str,
    reserved_usd: float,
    ceiling_usd: float,
    resume: bool = False,
) -> dict[str, Any]:
    ledger_file.parent.mkdir(parents=True, exist_ok=True)
    if ledger_file.is_file():
        ledger = json.loads(ledger_file.read_text(encoding="utf-8"))
    else:
        ledger = {"campaigns": {}, "committed_usd": 0.0, "ceiling_usd": ceiling_usd}
    campaign = ledger["campaigns"].setdefault(campaign_id, {"invocations": {}})
    existing = campaign["invocations"].get(invocation_id)
    if existing and existing.get("status") == "settled":
        raise PreflightError(
            "exploratory invocation identifier was already settled; reuse is refused"
        )
    if existing and existing.get("status") == "reserved" and not resume:
        raise PreflightError(
            "exploratory invocation identifier is already reserved; "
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
        raise PreflightError(
            "exploratory reservation exceeds the authorized ceiling"
        )
    if outstanding > float(ceiling_usd) + 1e-12:
        raise PreflightError(
            "outstanding exploratory reservations exceed the authorized ceiling"
        )
    ledger["committed_usd"] = committed
    ledger["outstanding_reserved_usd"] = outstanding
    _write(ledger_file, ledger)
    return {
        "ok": True,
        "reserved_usd": float(reserved_usd),
        "committed_usd": committed,
        "outstanding_reserved_usd": outstanding,
        "ceiling_usd": float(ceiling_usd),
        "already_reserved": bool(existing),
    }


def _settle_stage_ledger(
    ledger_file: Path,
    *,
    campaign_id: str,
    invocation_id: str,
    settled_usd: float,
) -> dict[str, Any]:
    ledger = json.loads(ledger_file.read_text(encoding="utf-8"))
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
    outstanding = 0.0
    for camp in ledger["campaigns"].values():
        for row in camp["invocations"].values():
            if row.get("settled_usd") is None:
                outstanding += float(row["reserved_usd"])
    ledger["committed_usd"] = committed
    ledger["outstanding_reserved_usd"] = outstanding
    _write(ledger_file, ledger)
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
                "complete exploratory workload plus outstanding reservations "
                "exceeds the $5 authorized ceiling"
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


def _observation_amount(observation: dict[str, Any]) -> Decimal:
    if observation.get("measured_usd") is None:
        raise PreflightError("settlement observation lacks measured expenditure")
    return Decimal(
        str(observation.get("measured_usd_decimal", observation["measured_usd"]))
    )


def _billing_observations_stable(amounts: list[Decimal]) -> bool:
    if len(amounts) < int(SETTLEMENT_MIN_RECHECKS):
        return False
    return amounts[-1] == amounts[-2] and amounts[-1] >= amounts[0]


def bounded_settlement_recheck(
    *,
    backend: PilotBackend,
    app_id: str,
    output_dir: Path,
    wait_seconds: float,
    max_rechecks: int = SETTLEMENT_MAX_RECHECKS,
) -> dict[str, Any]:
    """Recheck billing without restarting the GPU. Unstable results stay on hold."""
    output_dir = Path(output_dir)
    observations: list[dict[str, Any]] = []
    amounts: list[Decimal] = []
    archived: list[str] = []
    limit = max(int(max_rechecks), int(SETTLEMENT_MIN_RECHECKS))
    for index in range(limit):
        if index:
            time.sleep(float(wait_seconds))
        observation = {
            **backend.capture_billing(app_id),
            "queried_at_utc": datetime.now(UTC).isoformat(),
        }
        if str(observation.get("app_id") or app_id) != str(app_id):
            raise PreflightError("settlement observation belongs to another app")
        observations.append(observation)
        amounts.append(_observation_amount(observation))
        name = f"billing_settlement_recheck_{index + 1}.json"
        _write(output_dir / name, observation)
        archived.append(name)
        if _billing_observations_stable(amounts):
            break
    stable = _billing_observations_stable(amounts)
    result = {
        "app_id": app_id,
        "settlement_observations_usd": [format(amount, "f") for amount in amounts],
        "settled": stable,
        "settled_measured_usd": format(amounts[-1], "f") if stable else None,
        "archive": archived,
        "final_reconciliation_allowed": stable,
        "settlement_hold": not stable,
        "gpu_restarted": False,
        "n_rechecks": len(observations),
        "max_rechecks": limit,
        "checked_at_utc": datetime.now(UTC).isoformat(),
    }
    _write(output_dir / "billing_settlement.json", result)
    if not stable:
        hold = {
            **result,
            "ok": False,
            "reservation_retained": True,
            "scientific_failure": False,
            "automatic_relaunch": False,
            "reason": (
                "billing observations remain unstable; settlement is on hold "
                "until repeated observations agree"
            ),
        }
        _write(output_dir / "settlement_hold.json", hold)
        raise PreflightError(
            "billing settlement is on hold; outstanding reservation is retained"
        )
    return result


def _required_success_artifacts(retrieve_dir: Path) -> list[str]:
    required = [
        "result.json",
        "evidence_hashes.json",
        "monitor.json",
        "checkpoints/checkpoint_manifest.json",
        "raw_measurements.json",
    ]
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


def launch_pilot_campaign(
    *,
    payload: dict[str, Any],
    backend: PilotBackend,
    output_dir: Path,
    require_paid_authorization: bool = True,
    require_clean_provenance: bool = True,
    stage_ledger: Path | None = None,
    project_ledger: Path | None = None,
    remote_volume_path: str | None = None,
    settlement_wait_seconds: float | None = None,
) -> dict[str, Any]:
    if payload.get("sealed_test") or SEALED_TEST_ACCESSED:
        refuse_sealed_test()
    if require_paid_authorization:
        require_paid_authorized()
    invocation = require_canonical_invocation(payload)
    provenance = None
    if require_clean_provenance or payload.get("git_commit_sha"):
        provenance = bind_committed_provenance(
            payload,
            require_clean=require_clean_provenance,
            require_fully_clean=False,
        )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cost = exploratory_cost_estimate()
    if not cost["ceiling_covers_proposed_timeout_sequential_peak"]:
        raise PreflightError(
            "proposed ceiling does not cover the sequential invocation peak"
        )
    if not cost["sequential_execution_required"]:
        raise PreflightError("exploratory campaign must remain sequentially reserved")
    reservation_usd = float(cost["per_invocation_timeout_reservation_usd"])
    ceiling_usd = float(AUTHORIZED_CEILING_USD)
    invocation_id = str(invocation["invocation_id"])
    if remote_volume_path is None:
        remote_volume_path = f"ipr03_a/outputs/{invocation_id}"
    if remote_volume_path.rstrip("/") == "ipr03_a/outputs":
        raise PreflightError(
            "artifact retrieval must be scoped to the individual invocation"
        )
    if not str(remote_volume_path).endswith(invocation_id):
        raise PreflightError(
            "artifact retrieval path does not match the invocation identity"
        )
    stage_ledger = Path(stage_ledger or (output_dir / "stage_ledger.json"))
    project_ledger = Path(project_ledger or ledger_path())
    if settlement_wait_seconds is None:
        wait_seconds = (
            float(SETTLEMENT_WAIT_SECONDS) if backend.contacted_modal else 0.0
        )
    else:
        wait_seconds = float(settlement_wait_seconds)
    state_path = output_dir / "campaign_state.json"
    prior = _load_state(state_path)
    resume = bool(payload.get("resume_authorized"))
    if prior and prior.get("status") == "complete" and "measured_usd" in prior:
        if not resume:
            raise PreflightError(
                "exploratory campaign already complete; resume must be explicit"
            )
        return {
            "ok": True,
            "app_id": prior.get("app_id"),
            "measured_usd": prior["measured_usd"],
            "result": prior.get("result"),
            "resumed": True,
            "automatic_relaunch": False,
        }
    if prior and prior.get("status") in {"running", "launching"} and not resume:
        raise PreflightError(
            "exploratory campaign is already running; resume must be explicit"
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
            "remote_volume_path": remote_volume_path,
            "timeout_seconds": PROPOSED_FUNCTION_TIMEOUT_SECONDS,
            "project_ledger": str(project_ledger),
            "project_reservation": project_reservation,
            "complete_workload_reserved": True,
            "prompt_start": invocation["prompt_start"],
            "prompt_count": invocation["prompt_count"],
            "provenance": provenance,
            "automatic_relaunch": False,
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
            "paid_execution_authorized": PAID_EXECUTION_AUTHORIZED,
            "cost": {
                "projected_usd_total": cost["projected_usd_total"],
                "sequential_peak_usd": cost["sequential_peak_usd"],
            },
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
                    "automatic_relaunch": False,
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
            "git_commit_sha": payload.get("git_commit_sha"),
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
                "exploratory launch lacks app_id or function_call_id"
            )
        state["status"] = "running"
        state["app_id"] = app_id
        state["function_call_id"] = call_id
        state["git_commit_sha"] = payload.get("git_commit_sha")
        state["monitor"] = {"heartbeat": "running"}
        _write(state_path, state)
        spawned = True
    timeout_seconds = (
        float(PROPOSED_FUNCTION_TIMEOUT_SECONDS)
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
            raise PreflightError("exploratory scientific gate failed")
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
    cleanup = _finalize_pilot_lifecycle(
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
            "exploratory lifecycle failed during monitoring: "
            f"{type(monitor_error).__name__}: {monitor_error}"
        ) from monitor_error
    if cleanup.get("scientific_gate_failed"):
        raise PreflightError("exploratory scientific gate failed")
    return {
        "ok": True,
        "app_id": app_id,
        "measured_usd": cleanup["measured_usd"],
        "result": result,
        "stop": cleanup["stop"],
        "retrieve": cleanup["retrieve"],
        "spawned": spawned,
        "resumed": not spawned,
        "reservation_usd": reservation_usd,
        "stage_ledger": cleanup["stage_ledger"],
        "project_ledger": cleanup["project_ledger"],
        "identity_persisted_before_monitoring": True,
        "automatic_relaunch": False,
    }


def _finalize_pilot_lifecycle(
    *,
    backend: PilotBackend,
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
    if failure_candidates:
        scientific_gate_failed = True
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
    if monitor_error is None and not verified:
        raise PreflightError("exploratory app termination was not verified")
    if monitor_error is None and not retrieve_ok:
        raise PreflightError("exploratory artifact retrieval failed")
    if monitor_error is None and not retrieved_files:
        raise PreflightError("exploratory artifact retrieval returned no files")
    try:
        settlement = bounded_settlement_recheck(
            backend=backend,
            app_id=app_id,
            output_dir=output_dir,
            wait_seconds=float(settlement_wait_seconds),
        )
    except PreflightError as exc:
        if "settlement is on hold" not in str(exc):
            raise
        state["status"] = "settlement_hold"
        state["scientific_ok"] = not scientific_gate_failed
        state["settlement_hold"] = True
        state["reservation_retained"] = True
        state["automatic_relaunch"] = False
        state["cleanup"] = {
            "verified_termination": verified,
            "retrieve_ok": retrieve_ok,
            "billing_ok": False,
            "settlement_hold": True,
        }
        _write(state_path, state)
        raise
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
    if monitor_error is None and not bool(volume_commit.get("committed")):
        raise PreflightError("exploratory volume commit was not durable")
    missing_artifacts = []
    if monitor_error is None and not scientific_gate_failed:
        missing_artifacts = _required_success_artifacts(retrieve_dir)
        if missing_artifacts:
            raise PreflightError(
                "exploratory artifact retrieval is incomplete: "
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


def supervise_pilot_launch(
    *,
    payload: dict[str, Any],
    backend: PilotBackend,
    output_dir: Path,
    require_paid_authorization: bool = True,
    stage_ledger: Path | None = None,
    project_ledger: Path | None = None,
) -> dict[str, Any]:
    if payload.get("sealed_test") or SEALED_TEST_ACCESSED:
        refuse_sealed_test()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    invocation = require_canonical_invocation(payload)
    paid_ok = True
    if require_paid_authorization:
        try:
            require_paid_authorized()
        except PreflightError:
            paid_ok = False
    provenance = None
    if paid_ok and payload.get("git_commit_sha"):
        provenance = bind_committed_provenance(
            payload, require_clean=True, require_fully_clean=False
        )
    cost = exploratory_cost_estimate()
    replica = verify_isolated_replica()
    intent = {
        "campaign_id": CAMPAIGN_ID,
        "invocation_id": invocation["invocation_id"],
        "prompt_start": invocation["prompt_start"],
        "prompt_count": invocation["prompt_count"],
        "git_commit_sha": payload.get("git_commit_sha"),
        "provenance": provenance,
        "paid_execution_authorized": PAID_EXECUTION_AUTHORIZED,
        "cost": {
            "projected_usd_total": cost["projected_usd_total"],
            "sequential_peak_usd": cost["sequential_peak_usd"],
        },
        "replica_ok": replica["ok"],
        "replica_executed_dependency_loading": replica[
            "executed_dependency_loading"
        ],
        "automatic_relaunch": False,
    }
    _write(output_dir / "launch_intent.json", intent)
    if not paid_ok:
        failure = {
            "ok": False,
            "refused": True,
            "reason": "IPR-03-A paid execution is not authorized",
            "contacted_modal": bool(backend.contacted_modal),
            "automatic_relaunch": False,
        }
        _write(output_dir / "launch_refused.json", failure)
        require_paid_authorized()
    return launch_pilot_campaign(
        payload=payload,
        backend=backend,
        output_dir=output_dir,
        require_paid_authorization=require_paid_authorization,
        require_clean_provenance=bool(payload.get("git_commit_sha")),
        stage_ledger=stage_ledger,
        project_ledger=project_ledger,
    )


def resume_monitor_without_relaunch(
    *,
    payload: dict[str, Any],
    backend: PilotBackend,
    output_dir: Path,
    require_paid_authorization: bool = True,
    require_clean_provenance: bool = True,
    stage_ledger: Path | None = None,
    project_ledger: Path | None = None,
    remote_volume_path: str | None = None,
    settlement_wait_seconds: float | None = None,
) -> dict[str, Any]:
    """Resume monitoring of a persisted invocation. Never spawn a replacement."""
    output_dir = Path(output_dir)
    identity = _load_state(output_dir / "launch_identity.json")
    state = _load_state(output_dir / "campaign_state.json")
    if (
        not identity
        or not identity.get("app_id")
        or not identity.get("function_call_id")
    ):
        raise PreflightError("monitor resume requires a persisted launch identity")
    if not state or state.get("status") not in {"running", "launching"}:
        raise PreflightError("monitor resume requires a running durable campaign state")
    persisted_sha = str(
        identity.get("git_commit_sha") or state.get("git_commit_sha") or ""
    )
    if len(persisted_sha) != 40:
        raise PreflightError("monitor resume requires the persisted execution SHA")
    supplied_sha = str(payload.get("git_commit_sha") or "")
    if supplied_sha and supplied_sha != persisted_sha:
        raise PreflightError(
            "monitor resume SHA does not match the persisted execution SHA"
        )
    resumed = dict(payload)
    resumed["resume_authorized"] = True
    resumed["git_commit_sha"] = persisted_sha
    result = launch_pilot_campaign(
        payload=resumed,
        backend=backend,
        output_dir=output_dir,
        require_paid_authorization=require_paid_authorization,
        require_clean_provenance=require_clean_provenance,
        stage_ledger=stage_ledger,
        project_ledger=project_ledger,
        remote_volume_path=remote_volume_path,
        settlement_wait_seconds=settlement_wait_seconds,
    )
    if result.get("spawned"):
        raise PreflightError("monitor resume spawned a replacement invocation")
    return {
        **result,
        "monitor_resumed": True,
        "automatic_relaunch": False,
        "relaunch": False,
    }


def recover_without_relaunch(output_dir: Path) -> dict[str, Any]:
    output_dir = Path(output_dir)
    intent_path = output_dir / "launch_intent.json"
    if not intent_path.is_file():
        raise PreflightError("recovery requires a durable launch intent")
    identity = _load_state(output_dir / "launch_identity.json")
    return {
        "ok": True,
        "relaunch": False,
        "intent": json.loads(intent_path.read_text(encoding="utf-8")),
        "identity": identity,
        "reason": "recovery preserves evidence and does not relaunch",
        "automatic_relaunch": False,
    }
