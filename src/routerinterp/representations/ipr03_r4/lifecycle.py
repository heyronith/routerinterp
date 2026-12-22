"""IPR-03-R4 launch → monitor → stop_and_verify → billing → retrieve.

Reuses T011-R2 reservation, watchdog, termination, billing and retrieval
components. Tests may mock only the external Modal surface.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.watchdog import AggregateWatchdog
from routerinterp.representations.ipr03_r2.authorization import (
    require_benchmark_authorized,
    require_cpu_authorized,
    require_gpu_authorized,
)
from routerinterp.representations.ipr03_r4.spec import PAID_EXECUTE_ENV, TASK_ID
from routerinterp.representations.t011_r2.expenditure import (
    measure_app_billing,
    reserve_t011_r2_launch,
)
from routerinterp.representations.t011_r2.safeguards import ExpenditureWatchdog
from routerinterp.representations.t011_r2.t010_reuse import (
    modal_volume_get_directory,
    poll_function_call,
    stop_and_verify_app,
)


class ExternalModalBackend(Protocol):
    contacted_modal: bool

    def spawn(self, payload: dict[str, Any]) -> dict[str, Any]: ...

    def poll_call(
        self, function_call_id: str, *, timeout_seconds: float | None = None
    ) -> Any: ...

    def volume_get(self, remote: str, dest: Path) -> dict[str, Any]: ...

    def stop_app(self, app_id: str) -> dict[str, Any]: ...

    def capture_billing(self, app_id: str) -> dict[str, Any]: ...


@dataclass
class MockExternalBackend:
    """Mock ONLY Modal spawn/poll/volume/stop/billing."""

    contacted_modal: bool = False
    spawn_result: dict[str, Any] = field(
        default_factory=lambda: {
            "app_id": "ap-mock-ipr03-r4",
            "function_call_id": "fc-mock-ipr03-r4",
        }
    )
    call_results: dict[str, Any] = field(default_factory=dict)
    volume_trees: dict[str, Path] = field(default_factory=dict)
    stopped: list[str] = field(default_factory=list)
    billing_log: list[str] = field(default_factory=list)
    poll_error: Exception | None = None
    stop_verified: bool = True

    def spawn(self, payload: dict[str, Any]) -> dict[str, Any]:
        del payload
        return dict(self.spawn_result)

    def poll_call(
        self, function_call_id: str, *, timeout_seconds: float | None = None
    ) -> Any:
        del timeout_seconds
        if self.poll_error is not None:
            raise self.poll_error
        if function_call_id not in self.call_results:
            raise PreflightError(
                f"mocked backend missing result for {function_call_id}"
            )
        return self.call_results[function_call_id]

    def volume_get(self, remote: str, dest: Path) -> dict[str, Any]:
        src = self.volume_trees.get(remote)
        if src is None:
            raise PreflightError(f"mocked volume missing tree for {remote}")
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        for path in Path(src).rglob("*"):
            if path.is_file():
                target = dest / path.relative_to(src)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(path.read_bytes())
        return {"returncode": 0, "remote": remote, "dest": str(dest)}

    def stop_app(self, app_id: str) -> dict[str, Any]:
        self.stopped.append(app_id)
        return {
            "ok": self.stop_verified,
            "app_id": app_id,
            "verified": self.stop_verified,
            "verified_termination": self.stop_verified,
        }

    def capture_billing(self, app_id: str) -> dict[str, Any]:
        self.billing_log.append(app_id)
        return measure_app_billing(
            app_id,
            billing_unique={app_id: {"cost_usd": 0.0, "object_id": app_id}},
        )


@dataclass
class ProductionModalBackend:
    """Live Modal backend — contacts Modal (not used under $0 prep)."""

    contacted_modal: bool = True
    spawn_fn: Any = None
    billing_unique: dict[str, dict[str, Any]] | None = None
    last_app_id: str = ""

    def spawn(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.spawn_fn is None:
            raise PreflightError("ProductionModalBackend.spawn_fn not configured")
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

    def stop_app(self, app_id: str) -> dict[str, Any]:
        return stop_and_verify_app(app_id)

    def capture_billing(self, app_id: str) -> dict[str, Any]:
        if self.billing_unique is not None:
            return measure_app_billing(app_id, billing_unique=self.billing_unique)
        return measure_benchmark_billing(app_id)


HOURLY_BILLING_COMMAND = (
    "billing",
    "report",
    "--for",
    "today",
    "--resolution",
    "h",
    "--show-resources",
    "--json",
)


def fetch_today_hourly_billing() -> dict[str, Any]:
    """Run the hourly billing query that returned the archived benchmark rows."""
    import subprocess

    from routerinterp.representations.t011_r2.expenditure import _modal_bin

    cmd = [_modal_bin(), *HOURLY_BILLING_COMMAND]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    rows: list[dict[str, Any]] = []
    parse_error = None
    if proc.returncode == 0:
        try:
            parsed = json.loads(proc.stdout or "[]")
            if isinstance(parsed, list):
                rows = [row for row in parsed if isinstance(row, dict)]
            else:
                parse_error = f"unexpected JSON type {type(parsed).__name__}"
        except json.JSONDecodeError as exc:
            parse_error = f"{type(exc).__name__}: {exc}"
    return {
        "ok": proc.returncode == 0 and parse_error is None,
        "cmd": cmd,
        "returncode": int(proc.returncode),
        "stderr": (proc.stderr or "")[-4000:],
        "rows": rows,
        "parse_error": parse_error,
        "query": (
            "modal billing report --for today --resolution h --show-resources --json"
        ),
    }


def deduplicate_resource_rows(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Keep one row per object, interval, resource, and environment.

    Repeated copies of the same charge are collapsed. Copies that disagree on
    cost are rejected.
    """
    from decimal import Decimal, InvalidOperation

    unique: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for row in rows:
        key = (
            str(row.get("object_id") or ""),
            str(row.get("interval_start") or ""),
            str(row.get("resource") or ""),
            str(row.get("environment") or ""),
        )
        try:
            cost = Decimal(str(row.get("cost")))
        except (InvalidOperation, ValueError) as exc:
            raise PreflightError(f"billing row has invalid cost: {row}") from exc
        if not cost.is_finite() or cost < 0:
            raise PreflightError(f"billing row has invalid cost: {row}")
        previous = unique.get(key)
        if previous is not None and Decimal(str(previous.get("cost"))) != cost:
            raise PreflightError(
                f"duplicate billing rows disagree on cost for {key}: "
                f"{previous.get('cost')} != {row.get('cost')}"
            )
        unique[key] = dict(row)
    return list(unique.values())


def measure_benchmark_billing(
    app_id: str,
    *,
    report: dict[str, Any] | None = None,
    attempts: int = 6,
    wait_seconds: float = 10.0,
) -> dict[str, Any]:
    """Measure one app's expenditure from the hourly resource billing report."""
    from decimal import Decimal

    app_id = str(app_id)
    if not app_id:
        raise PreflightError("measure_benchmark_billing requires app_id")
    attempts = max(int(attempts), 1)
    last: dict[str, Any] = {}
    for attempt in range(1, attempts + 1):
        fetched = report if report is not None else fetch_today_hourly_billing()
        last = fetched
        if not fetched.get("ok"):
            raise PreflightError(
                f"Modal hourly billing fetch failed for app_id={app_id}: "
                f"returncode={fetched.get('returncode')}, "
                f"parse_error={fetched.get('parse_error')}"
            )
        rows = deduplicate_resource_rows(
            [row for row in fetched.get("rows") or [] if isinstance(row, dict)]
        )
        selected = [row for row in rows if str(row.get("object_id") or "") == app_id]
        if selected:
            measured = sum((Decimal(str(row["cost"])) for row in selected), Decimal(0))
            return {
                "ok": True,
                "app_id": app_id,
                "measured_usd": float(measured),
                "measured_usd_decimal": format(measured, "f"),
                "present": True,
                "rows": selected,
                "n_resource_rows": len(selected),
                "source": "modal_billing_report_for_today_hourly_resources",
                "query": fetched.get(
                    "query",
                    "modal billing report --for today --resolution h "
                    "--show-resources --json",
                ),
                "attempt": attempt,
                "uncertain": False,
            }
        if report is not None or attempt == attempts:
            break
        time.sleep(wait_seconds)
    raise PreflightError(
        f"no Modal billing rows for app_id={app_id}; "
        "refusing caller-supplied expenditure substitute; "
        f"query={last.get('query')}"
    )


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def _termination_verified(stop: dict[str, Any], app_id: str) -> bool:
    if not isinstance(stop, dict):
        return False
    verified = stop.get("verified")
    if verified is None:
        verified = stop.get("verified_termination")
    if verified is not True:
        return False
    observed = stop.get("app_id")
    return observed is None or str(observed) == str(app_id)


def artifact_integrity(directory: Path) -> dict[str, Any]:
    directory = Path(directory)
    hashes = {}
    if directory.is_dir():
        for path in sorted(directory.rglob("*")):
            if path.is_file():
                hashes[str(path.relative_to(directory))] = hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
    return {
        "ok": bool(hashes),
        "n_files": len(hashes),
        "sha256": hashes,
    }


def _authorize(kind: str) -> None:
    if kind == "cpu":
        from routerinterp.representations.ipr03_r5.production_authorization import (
            AUTHORIZED_INVOCATION_ID,
            FIRST_PRODUCTION_CHUNK_AUTHORIZED,
            FIRST_PRODUCTION_CHUNK_PAID_EXECUTION_AUTHORIZED,
            PRODUCTION_EXECUTE_ENV,
            PRODUCTION_INVOCATION_ENV,
        )

        restricted = (
            FIRST_PRODUCTION_CHUNK_AUTHORIZED
            and FIRST_PRODUCTION_CHUNK_PAID_EXECUTION_AUTHORIZED
            and os.environ.get(PAID_EXECUTE_ENV) == "1"
            and os.environ.get(PRODUCTION_EXECUTE_ENV) == "1"
            and os.environ.get(PRODUCTION_INVOCATION_ENV) == AUTHORIZED_INVOCATION_ID
        )
        if restricted:
            return
        require_cpu_authorized()
    elif kind == "gpu":
        require_gpu_authorized()
    elif kind in {"cpu_benchmark", "gpu_benchmark"}:
        require_benchmark_authorized()
    elif kind == "routing_audit":
        from routerinterp.representations.ipr03_r5.audit_authorization import (
            require_routing_audit_authorized,
        )

        require_routing_audit_authorized(require_invocation=False)
    elif kind == "durable_completion_reconciliation":
        from routerinterp.representations.ipr03_r5.durable_authorization import (
            require_recovery_authorized,
        )
        from routerinterp.representations.ipr03_r5.durable_reconciliation import (
            INVOCATION_ID as RECONCILIATION_INVOCATION_ID,
        )
        from routerinterp.representations.ipr03_r5.parallel_campaign import (
            CAMPAIGN_ID as RECONCILIATION_CAMPAIGN_ID,
        )

        require_recovery_authorized(
            {
                "campaign_id": RECONCILIATION_CAMPAIGN_ID,
                "invocation_id": RECONCILIATION_INVOCATION_ID,
            }
        )
    elif kind == "preemption_recovery":
        from routerinterp.representations.ipr03_r5.parallel_campaign import (
            CAMPAIGN_ID as RECOVERY_CAMPAIGN_ID,
        )
        from routerinterp.representations.ipr03_r5.preemption_authorization import (
            require_recovery_authorized,
        )
        from routerinterp.representations.ipr03_r5.preemption_recovery import (
            INVOCATION_ID as RECOVERY_INVOCATION_ID,
        )

        require_recovery_authorized(
            {
                "campaign_id": RECOVERY_CAMPAIGN_ID,
                "invocation_id": RECOVERY_INVOCATION_ID,
            }
        )
    elif kind == "parallel_campaign":
        from routerinterp.representations.ipr03_r5.parallel_authorization import (
            require_parallel_campaign_authorized,
        )
        from routerinterp.representations.ipr03_r5.parallel_campaign import (
            CAMPAIGN_ID,
            INVOCATION_ID,
        )

        require_parallel_campaign_authorized(
            {"campaign_id": CAMPAIGN_ID, "invocation_id": INVOCATION_ID}
        )
    elif kind == "calibration":
        from routerinterp.representations.ipr03_r5.calibration import (
            calibration_permitted,
        )

        if not calibration_permitted():
            raise PreflightError(
                "production-statistics calibration refused: "
                "separate authorization required"
            )
    elif kind == "routing_reextraction":
        from routerinterp.representations.ipr03_r5.reextraction import (
            reextraction_permitted,
        )

        if not reextraction_permitted():
            raise PreflightError(
                "targeted routing re-extraction refused: "
                "separate authorization required"
            )
    else:
        raise PreflightError(f"unknown lifecycle kind: {kind}")


def execute_lifecycle(
    *,
    kind: str,
    payload: dict[str, Any],
    backend: ExternalModalBackend,
    output_dir: Path,
    poll_timeout_seconds: float = 30.0,
    remote_volume_path: str = "ipr03_r4/outputs",
    reservation_usd: float = 0.0,
    run_id: str | None = None,
    reserve: bool = True,
    require_artifact_seal: bool = False,
    hourly_usd: float = 0.0,
) -> dict[str, Any]:
    """Full orchestration boundary used in production and mocked tests."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _authorize(kind)

    reservation: dict[str, Any] = {"reserved": False}
    if reserve:
        reservation = reserve_t011_r2_launch(
            run_id=run_id or f"IPR-03-R4.1-{kind}-{int(time.time() * 1000)}",
            amount_usd=float(reservation_usd),
        )
        reservation["reserved"] = True
    _write(output_dir / "reservation.json", reservation)

    try:
        launch = backend.spawn(payload)
    except BaseException as exc:
        app_id = str(getattr(backend, "last_app_id", "") or "")
        persisted_app = output_dir / "app_identity.json"
        if not app_id and persisted_app.is_file():
            app_id = str(
                json.loads(persisted_app.read_text(encoding="utf-8")).get("app_id")
                or ""
            )
        stop_evidence: dict[str, Any] = {"attempted": False}
        if app_id:
            try:
                stop_evidence = {**backend.stop_app(app_id), "attempted": True}
            except Exception as stop_exc:  # noqa: BLE001
                stop_evidence = {
                    "attempted": True,
                    "verified": False,
                    "error": f"{type(stop_exc).__name__}: {stop_exc}",
                }
        _write(
            output_dir / "failures" / "launch_failure.json",
            {
                "ok": False,
                "kind": kind,
                "app_id": app_id,
                "error": {"type": type(exc).__name__, "message": str(exc)},
                "traceback": traceback.format_exc(),
                "stop": stop_evidence,
                "reservation": reservation,
            },
        )
        raise
    app_id = str(launch.get("app_id") or "")
    fc_id = str(launch.get("function_call_id") or "")
    _write(
        output_dir / "launch_identity.json",
        {
            "app_id": app_id,
            "function_call_id": fc_id,
            "run_id": run_id,
            "execution_git_sha": payload.get("execution_git_sha"),
            "detached": True,
            "persisted_before_monitoring": True,
            "timestamp": time.time(),
        },
    )
    if not app_id or not fc_id:
        stop_evidence = {"attempted": False}
        if app_id:
            try:
                stop_evidence = {**backend.stop_app(app_id), "attempted": True}
            except Exception as stop_exc:  # noqa: BLE001
                stop_evidence = {
                    "attempted": True,
                    "verified": False,
                    "error": f"{type(stop_exc).__name__}: {stop_exc}",
                }
        _write(
            output_dir / "failures" / "launch_failure.json",
            {
                "ok": False,
                "kind": kind,
                "app_id": app_id,
                "function_call_id": fc_id,
                "error": {
                    "type": "PreflightError",
                    "message": f"launch missing app_id/function_call_id: {launch}",
                },
                "stop": stop_evidence,
                "reservation": reservation,
            },
        )
        raise PreflightError(f"launch missing app_id/function_call_id: {launch}")
    launched_at = time.monotonic()

    _write(
        output_dir / "launch.json",
        {
            "ok": True,
            "task": TASK_ID,
            "kind": kind,
            "app_id": app_id,
            "function_call_id": fc_id,
            "detached": True,
            "backend_contacted_modal": backend.contacted_modal,
            "reservation": reservation,
            "timestamp": time.time(),
        },
    )

    stop: dict[str, Any] = {}
    stop_attempted = False

    def _stop() -> dict[str, Any]:
        nonlocal stop, stop_attempted
        stop_attempted = True
        try:
            stop = backend.stop_app(app_id)
        except Exception as exc:  # noqa: BLE001
            stop = {
                "ok": False,
                "verified": False,
                "app_id": app_id,
                "error": f"{type(exc).__name__}: {exc}",
            }
        return stop

    expenditure = ExpenditureWatchdog(
        ceiling_usd=max(float(reservation_usd), 0.0),
        already_spent_usd=0.0,
        projected_envelope_usd=max(float(reservation_usd), 0.0),
        on_trip=lambda _reason: _stop(),
    )
    aggregate = AggregateWatchdog(
        limit_seconds=max(float(poll_timeout_seconds), 1.0),
        stop_fn=_stop,
    )
    aggregate.start()
    poller = aggregate.start_background_poller(interval_seconds=1.0)
    expenditure_samples: list[dict[str, Any]] = [
        {
            "elapsed_seconds": 0.0,
            "accrued_usd_from_elapsed_time": 0.0,
            "ceiling_usd": float(reservation_usd),
        }
    ]
    monitor_trips: list[str] = []

    def _monitor_expenditure() -> None:
        while not expenditure_stop.wait(5.0):
            elapsed = time.monotonic() - launched_at
            accrued = elapsed / 3600.0 * float(hourly_usd)
            sample = {
                "elapsed_seconds": elapsed,
                "accrued_usd_from_elapsed_time": accrued,
                "ceiling_usd": float(reservation_usd),
            }
            expenditure_samples.append(sample)
            if (
                float(reservation_usd) > 0.0
                and float(hourly_usd) > 0.0
                and accrued >= float(reservation_usd)
            ):
                monitor_trips.append("expenditure_ceiling")
                _stop()
                return
            try:
                expenditure.record(
                    max(0.0, accrued - expenditure.accrued_usd),
                    stage="active_expenditure_monitor",
                )
            except PreflightError:
                monitor_trips.append("expenditure_watchdog")
                _stop()
                return
            if elapsed > float(poll_timeout_seconds):
                monitor_trips.append("hard_runtime_limit")
                _stop()
                return

    expenditure_stop = threading.Event()
    expenditure_thread = threading.Thread(
        target=_monitor_expenditure,
        name="ipr03-expenditure-monitor",
        daemon=True,
    )
    expenditure_thread.start()
    failure: BaseException | None = None
    monitor_result: Any = None
    try:
        expenditure.record(0.0, stage="monitor_start")
        aggregate.mark_stage("monitor_start")
        monitor_result = backend.poll_call(fc_id, timeout_seconds=poll_timeout_seconds)
        aggregate.raise_if_failed()
        if time.monotonic() - launched_at > float(poll_timeout_seconds):
            raise PreflightError("hard runtime limit exceeded during monitoring")
        if monitor_trips:
            raise PreflightError(
                f"monitoring limit reached: {', '.join(monitor_trips)}"
            )
        _write(
            output_dir / "monitor.json",
            {
                "ok": True,
                "function_call_id": fc_id,
                "result": monitor_result,
                "watchdog": "t011_r2_expenditure_and_aggregate",
            },
        )
    except BaseException as exc:  # noqa: BLE001
        failure = exc
        _write(
            output_dir / "failures" / "monitor_failure.json",
            {
                "ok": False,
                "task": TASK_ID,
                "kind": kind,
                "app_id": app_id,
                "function_call_id": fc_id,
                "error": {"type": type(exc).__name__, "message": str(exc)},
                "traceback": traceback.format_exc(),
            },
        )
    finally:
        expenditure_stop.set()
        expenditure_thread.join(timeout=2.0)
        if not stop_attempted:
            _stop()
        elif not _termination_verified(stop, app_id):
            _stop()
        try:
            aggregate.stop_background_poller(poller)
        except Exception:  # noqa: BLE001
            pass
        _write(output_dir / "stop_and_verify.json", stop)
        _write(
            output_dir / "expenditure_monitor.json",
            {
                "hourly_usd": float(hourly_usd),
                "ceiling_usd": float(reservation_usd),
                "hard_runtime_limit_seconds": float(poll_timeout_seconds),
                "samples": expenditure_samples,
                "trips": list(monitor_trips),
                "watchdog_events": expenditure.events,
            },
        )

    billing: dict[str, Any]
    try:
        billing = backend.capture_billing(app_id)
    except Exception as exc:  # noqa: BLE001
        billing = {
            "ok": False,
            "app_id": app_id,
            "measured_usd": None,
            "error": f"{type(exc).__name__}: {exc}",
        }
    measured = billing.get("measured_usd")
    reconciliation = {
        "app_id": app_id,
        "run_id": reservation.get("run_id") or run_id,
        "reserved_usd": float(reservation_usd),
        "measured_usd": measured,
        "within_reservation": (
            measured is not None and float(measured) <= float(reservation_usd) + 1e-9
        ),
        "source": billing.get("source"),
    }
    billing = {**billing, "reconciliation": reconciliation}
    _write(output_dir / "billing.json", billing)
    _write(output_dir / "billing_reconciliation.json", reconciliation)

    retrieve_dir = output_dir / "retrieved"
    retrieve: dict[str, Any]
    try:
        retrieve = backend.volume_get(remote_volume_path, retrieve_dir)
    except Exception as exc:  # noqa: BLE001
        retrieve = {
            "returncode": 1,
            "error": f"{type(exc).__name__}: {exc}",
        }
    integrity = artifact_integrity(retrieve_dir)
    if require_artifact_seal:
        from routerinterp.representations.ipr03_r4.benchmark import (
            verify_retrieved_benchmark_artifacts,
        )

        try:
            seal_check = verify_retrieved_benchmark_artifacts(
                retrieve_dir,
                kind=kind,
                run_id=str(run_id or payload.get("run_id") or ""),
                remote_volume_path=remote_volume_path,
                execution_git_sha=payload.get("execution_git_sha"),
            )
        except Exception as exc:  # noqa: BLE001
            seal_check = {
                "ok": False,
                "seal_verified": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
        integrity = {**integrity, "worker_seal": seal_check}
        if not seal_check.get("ok"):
            integrity["ok"] = False
    retrieve = {**retrieve, "artifact_integrity": integrity}
    _write(output_dir / "retrieve.json", retrieve)
    _write(output_dir / "artifact_hashes.json", integrity)

    verified = _termination_verified(stop, app_id)
    billing_ok = (
        bool(billing.get("ok"))
        and billing.get("measured_usd") is not None
        and bool(reconciliation["within_reservation"])
    )
    retrieve_ok = int(retrieve.get("returncode") or 0) == 0 and bool(integrity["ok"])
    complete = failure is None and verified and billing_ok and retrieve_ok
    summary = {
        "ok": complete,
        "task": TASK_ID,
        "kind": kind,
        "app_id": app_id,
        "function_call_id": fc_id,
        "verified_termination": verified,
        "stop_attempted": stop_attempted,
        "billing": billing,
        "retrieve_dest": str(retrieve_dir),
        "artifact_integrity": integrity,
        "reservation": reservation,
        "monitor_ok": failure is None,
        "lifecycle_complete": complete,
        "failure": None
        if failure is None
        else {"type": type(failure).__name__, "message": str(failure)},
    }
    _write(output_dir / "lifecycle_summary.json", summary)
    if failure is not None:
        _write(
            output_dir / "failures" / "lifecycle_failure.json",
            {**summary, "archived": True},
        )
        raise PreflightError(
            f"lifecycle failed during monitoring: {type(failure).__name__}: {failure}"
        ) from failure
    if not complete:
        _write(
            output_dir / "failures" / "lifecycle_failure.json",
            {**summary, "archived": True},
        )
        raise PreflightError(
            "lifecycle incomplete: "
            f"verified_termination={verified}, billing_ok={billing_ok}, "
            f"retrieve_ok={retrieve_ok}"
        )
    return summary
