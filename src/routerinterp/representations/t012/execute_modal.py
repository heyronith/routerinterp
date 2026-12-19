"""Modal launch / monitor helpers for T012-B routing extract + CPU analysis."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Protocol

from routerinterp.datasets.paths import repo_root
from routerinterp.execution.budget import (
    PreflightError,
    estimate_cost,
    load_compute_config,
)
from routerinterp.execution.provenance import require_verified_git_sha
from routerinterp.execution.watchdog import AggregateWatchdog
from routerinterp.representations.t011_r2.expenditure import measure_app_billing
from routerinterp.representations.t011_r2.pilot_catalog import (
    load_pilot_extraction_rows,
)
from routerinterp.representations.t011_r2.pins import expected_runtime_identity
from routerinterp.representations.t011_r2.safeguards import ExpenditureWatchdog
from routerinterp.representations.t011_r2.spec import EXTRACTION_PINS
from routerinterp.representations.t011_r2.t010_reuse import (
    poll_function_call,
    stop_and_verify_app,
)
from routerinterp.representations.t012.authorization import (
    build_auth_payload,
    paid_gpu_extraction_permitted,
)
from routerinterp.representations.t012.envelope import extraction_resource_spec
from routerinterp.representations.t012.execute_production import (
    load_reference_activation_hashes,
    production_evidence_dir,
)
from routerinterp.representations.t012.spec import (
    ANALYSIS_CPU_APP_NAME,
    ANALYSIS_CPU_WATCHDOG_SECONDS,
    COMBINED_MAXIMUM_USD,
    EXTRACTION_WATCHDOG_SECONDS,
    MODELS_VOLUME_NAME,
    PAID_EXECUTE_ENV,
    PROJECTED_ANALYSIS_CPU_ENVELOPE_USD,
    PROJECTED_EXTRACTION_ENVELOPE_USD,
    ROUTING_ANALYSIS_RUN_ID,
    ROUTING_APP_NAME,
    ROUTING_EXTRACTION_RUN_ID,
    TASK_ID,
    VOLUME_REMOTE_PREFIX,
)


class ModalBackend(Protocol):
    contacted_modal: bool

    def launch_gpu(self, payload: dict[str, Any]) -> dict[str, Any]: ...

    def launch_cpu(self, payload: dict[str, Any]) -> dict[str, Any]: ...

    def poll_call(
        self, function_call_id: str, *, timeout_seconds: float | None = None
    ) -> dict[str, Any]: ...

    def stop_app(self, app_id: str) -> dict[str, Any]: ...

    def retrieve(self, remote: str, dest: Path) -> dict[str, Any]: ...


def persist_launch_state(path: Path, state: dict[str, Any]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)
    return state


def load_launch_state(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise PreflightError(f"launch state missing: {path}")
    state = json.loads(path.read_text(encoding="utf-8"))
    if not state.get("app_id") or not state.get("function_call_id"):
        raise PreflightError("launch state missing app_id or function_call_id")
    return state


def build_gpu_payload(
    *,
    git_commit_sha: str,
    records: list[dict[str, Any]],
    output_remote: str,
) -> dict[str, Any]:
    auth = build_auth_payload(
        git_commit_sha=git_commit_sha,
        run_id=ROUTING_EXTRACTION_RUN_ID,
        paid_execution_authorized=True,
    )
    return {
        **auth,
        "task_id": TASK_ID,
        "session_id": "t012_b_routing_pilot",
        "records": records,
        "output_dir": f"/models/{output_remote}",
        "runtime_identity": expected_runtime_identity(),
        "extraction_pins": EXTRACTION_PINS,
        "models_volume": MODELS_VOLUME_NAME,
        "projected_envelope_usd": PROJECTED_EXTRACTION_ENVELOPE_USD,
    }


def build_cpu_payload(
    *,
    git_commit_sha: str,
    routing_remote: str,
    activations_remote: str,
    output_remote: str,
) -> dict[str, Any]:
    auth = build_auth_payload(
        git_commit_sha=git_commit_sha,
        run_id=ROUTING_ANALYSIS_RUN_ID,
        paid_execution_authorized=True,
        cpu_analysis=True,
    )
    return {
        **auth,
        "task_id": TASK_ID,
        "routing_dir": f"/models/{routing_remote}",
        "activations_dir": f"/models/{activations_remote}",
        "output_dir": f"/models/{output_remote}",
        "n_bootstrap": __import__(
            "routerinterp.representations.t012.spec", fromlist=["N_BOOTSTRAP"]
        ).N_BOOTSTRAP,
        "projected_envelope_usd": PROJECTED_ANALYSIS_CPU_ENVELOPE_USD,
    }


def _is_poll_still_running(exc: BaseException) -> bool:
    """Builtin TimeoutError = poll wait; Modal FunctionTimeoutError = terminal."""
    name = type(exc).__name__
    if name == "FunctionTimeoutError":
        return False
    # Modal may nest the name; never treat FunctionTimeout as "still running".
    if "FunctionTimeout" in name:
        return False
    return isinstance(exc, TimeoutError)


def archive_monitor_failure(
    *,
    app_id: str,
    function_call_id: str,
    error: BaseException,
    partial: dict[str, Any] | None = None,
    failure_dir: Any | None = None,
) -> dict[str, Any]:
    """Persist monitor failure artifacts on any exception (F8 iii)."""
    from pathlib import Path

    payload = {
        "ok": False,
        "app_id": app_id,
        "function_call_id": function_call_id,
        "error": {
            "type": type(error).__name__,
            "message": str(error),
        },
        "partial": partial or {},
        "archived_at_unix": time.time(),
    }
    if failure_dir is not None:
        out = Path(failure_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "monitor_failure.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
        (out / "FAILURE.md").write_text(
            f"# Monitor failure\n\n`{type(error).__name__}`: {error}\n",
            encoding="utf-8",
        )
        payload["failure_dir"] = str(out)
    return payload


def monitor_until_termination(
    *,
    app_id: str,
    function_call_id: str,
    projected_envelope_usd: float,
    already_spent_usd: float,
    watchdog_seconds: float,
    backend: ModalBackend | None = None,
    poll_fn=None,
    stop_fn=None,
    billing_fetch_fn=None,
    failure_dir: Any | None = None,
) -> dict[str, Any]:
    """Poll FC with expenditure + aggregate watchdogs; verified stop.

    Archives failure artifacts on any exception, including Modal
    ``FunctionTimeoutError`` (IPR-03-F8 iii).
    """
    poll = poll_fn or (
        (backend.poll_call if backend is not None else None) or poll_function_call
    )
    stop = stop_fn or (
        (backend.stop_app if backend is not None else None) or stop_and_verify_app
    )
    cancel_reasons: list[str] = []

    def on_trip(reason: str) -> None:
        cancel_reasons.append(reason)
        stop(app_id)

    spend = ExpenditureWatchdog(
        ceiling_usd=projected_envelope_usd,
        already_spent_usd=already_spent_usd,
        projected_envelope_usd=projected_envelope_usd,
        on_trip=on_trip,
    )
    agg = AggregateWatchdog(
        limit_seconds=watchdog_seconds,
        stop_fn=lambda: stop(app_id),
    )
    started = time.time()
    last: dict[str, Any] = {}
    last_burn = 0.0
    result_payload: Any = None
    try:
        while True:
            agg.check(stage="poll")
            elapsed = time.time() - started
            config = load_compute_config()
            spec = extraction_resource_spec()
            est = estimate_cost(spec, config)
            burn = float(est.total_usd) * min(
                1.0, elapsed / max(spec.max_runtime_seconds, 1.0)
            )
            delta = max(0.0, burn - last_burn)
            last_burn = burn
            if delta > 0:
                spend.record(delta, stage="poll")
            try:
                result_payload = poll(function_call_id, timeout_seconds=30.0)
                if isinstance(result_payload, dict):
                    last = result_payload
                    status = str(
                        result_payload.get("status")
                        or result_payload.get("state")
                        or "success"
                    ).lower()
                else:
                    last = {"status": "success", "result": result_payload}
                    status = "success"
                if status in {"success", "completed", "done"} or (
                    isinstance(result_payload, dict) and result_payload.get("ok")
                ):
                    break
                if status in {"failed", "cancelled", "terminated", "timeout"}:
                    stop(app_id)
                    raise PreflightError(
                        f"Modal call ended with status={status}: {last}"
                    )
            except Exception as exc:  # noqa: BLE001
                if _is_poll_still_running(exc):
                    last = {"status": "running", "polled_at_unix": time.time()}
                    time.sleep(1.0)
                    continue
                # Terminal errors (including FunctionTimeoutError)
                raise
            time.sleep(1.0)
        termination = stop(app_id)
        billing = None
        if billing_fetch_fn is not None:
            billing = billing_fetch_fn()
        else:
            try:
                billing = measure_app_billing(app_id)
            except Exception as exc:  # noqa: BLE001
                billing = {"ok": False, "error": str(exc), "app_id": app_id}
        return {
            "ok": True,
            "app_id": app_id,
            "function_call_id": function_call_id,
            "final_poll": last,
            "termination": termination,
            "billing": billing,
            "cancel_reasons": cancel_reasons,
            "elapsed_seconds": time.time() - started,
        }
    except BaseException as exc:
        termination = None
        try:
            termination = stop(app_id)
        except Exception as stop_exc:  # noqa: BLE001
            termination = {"ok": False, "error": str(stop_exc)}
        failure = archive_monitor_failure(
            app_id=app_id,
            function_call_id=function_call_id,
            error=exc,
            partial={
                "last_poll": last,
                "cancel_reasons": cancel_reasons,
                "elapsed_seconds": time.time() - started,
                "termination": termination,
            },
            failure_dir=failure_dir,
        )
        return {
            "ok": False,
            "app_id": app_id,
            "function_call_id": function_call_id,
            "final_poll": last,
            "termination": termination,
            "billing": None,
            "cancel_reasons": cancel_reasons,
            "elapsed_seconds": time.time() - started,
            "error": failure["error"],
            "failure_archive": failure,
        }


def launch_gpu_extraction_live(
    *,
    root: Path | None = None,
    backend: ModalBackend | None = None,
) -> dict[str, Any]:
    """Authorized live GPU launch (or injected backend for tests)."""
    root = root or repo_root()
    if not paid_gpu_extraction_permitted():
        raise PreflightError(
            f"GPU extraction refused: authorize flags + {PAID_EXECUTE_ENV}=1"
        )
    sha, tree = require_verified_git_sha(allow_dirty=False)
    if tree != "clean":
        raise PreflightError("live launch requires clean working tree")
    rows = load_pilot_extraction_rows(root)
    ref = load_reference_activation_hashes(root)
    out = production_evidence_dir(root) / "routing_extraction"
    out.mkdir(parents=True, exist_ok=True)
    remote = f"{VOLUME_REMOTE_PREFIX}/{ROUTING_EXTRACTION_RUN_ID}"
    payload = build_gpu_payload(
        git_commit_sha=sha, records=rows, output_remote=remote
    )
    payload["reference_activation_hashes"] = ref

    if backend is not None:
        launch = backend.launch_gpu(payload)
    else:
        from modal_jobs import t012_b_runtime as runtime

        launch = runtime.launch_detached_routing_extraction(payload)

    state = {
        "task": TASK_ID,
        "run_id": ROUTING_EXTRACTION_RUN_ID,
        "app_name": ROUTING_APP_NAME,
        "app_id": launch["app_id"],
        "function_call_id": launch["function_call_id"],
        "git_commit_sha": sha,
        "projected_envelope_usd": PROJECTED_EXTRACTION_ENVELOPE_USD,
        "combined_maximum_usd": COMBINED_MAXIMUM_USD,
        "artifact_volume_remote": remote,
        "launched_at_unix": time.time(),
        "detached": True,
    }
    persist_launch_state(out / "launch_state.json", state)
    (out / "launch.json").write_text(
        json.dumps({"launch": launch, "state": state}, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    return {"ok": True, "state": state, "launch": launch}


def launch_cpu_analysis_live(
    *,
    root: Path | None = None,
    routing_remote: str | None = None,
    backend: ModalBackend | None = None,
) -> dict[str, Any]:
    root = root or repo_root()
    from routerinterp.representations.t012.authorization import (
        cpu_analysis_execution_permitted,
    )

    if not cpu_analysis_execution_permitted():
        raise PreflightError("CPU analysis refused: authorize flags + env")
    sha, tree = require_verified_git_sha(allow_dirty=False)
    if tree != "clean":
        raise PreflightError("live launch requires clean working tree")
    remote = routing_remote or f"{VOLUME_REMOTE_PREFIX}/{ROUTING_EXTRACTION_RUN_ID}"
    out_remote = f"{VOLUME_REMOTE_PREFIX}/{ROUTING_ANALYSIS_RUN_ID}"
    payload = build_cpu_payload(
        git_commit_sha=sha,
        routing_remote=remote,
        activations_remote=remote,
        output_remote=out_remote,
    )
    out = production_evidence_dir(root) / "routing_analysis"
    out.mkdir(parents=True, exist_ok=True)
    if backend is not None:
        launch = backend.launch_cpu(payload)
    else:
        from modal_jobs import t012_b_cpu_analysis as cpu_runtime

        launch = cpu_runtime.launch_detached_cpu_analysis(payload)
    state = {
        "task": TASK_ID,
        "run_id": ROUTING_ANALYSIS_RUN_ID,
        "app_name": ANALYSIS_CPU_APP_NAME,
        "app_id": launch["app_id"],
        "function_call_id": launch["function_call_id"],
        "git_commit_sha": sha,
        "projected_envelope_usd": PROJECTED_ANALYSIS_CPU_ENVELOPE_USD,
        "artifact_volume_remote": out_remote,
        "routing_volume_remote": remote,
        "launched_at_unix": time.time(),
        "detached": True,
        "watchdog_seconds": ANALYSIS_CPU_WATCHDOG_SECONDS,
    }
    persist_launch_state(out / "launch_state.json", state)
    return {"ok": True, "state": state, "launch": launch}


def gpu_watchdog_seconds() -> float:
    return float(EXTRACTION_WATCHDOG_SECONDS)
