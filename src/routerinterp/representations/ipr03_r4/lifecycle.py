"""IPR-03-R4 launch → monitor → stop_and_verify → billing → retrieve.

Reuses T011-R2 / T010 ExternalModalBackend patterns. Tests may mock only the
external Modal surface; orchestration and scientific workers remain real.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r2.authorization import (
    require_cpu_authorized,
    require_gpu_authorized,
)
from routerinterp.representations.ipr03_r4.spec import TASK_ID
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

    def spawn(self, payload: dict[str, Any]) -> dict[str, Any]:
        del payload
        return dict(self.spawn_result)

    def poll_call(
        self, function_call_id: str, *, timeout_seconds: float | None = None
    ) -> Any:
        del timeout_seconds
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
        return {"ok": True, "app_id": app_id, "verified_termination": True}

    def capture_billing(self, app_id: str) -> dict[str, Any]:
        self.billing_log.append(app_id)
        return {
            "ok": True,
            "app_id": app_id,
            "measured_usd": 0.0,
            "status": "captured",
        }


@dataclass
class ProductionModalBackend:
    """Live Modal backend — contacts Modal (not used under $0 prep)."""

    contacted_modal: bool = True
    spawn_fn: Any = None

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
        return {
            "ok": True,
            "app_id": app_id,
            "status": "pending_platform_query",
            "note": "billing capture via Modal usage APIs after termination",
        }


def execute_lifecycle(
    *,
    kind: str,
    payload: dict[str, Any],
    backend: ExternalModalBackend,
    output_dir: Path,
    poll_timeout_seconds: float = 30.0,
    remote_volume_path: str = "ipr03_r4/outputs",
) -> dict[str, Any]:
    """Full orchestration boundary used in production (and synthetic E2E tests)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if kind == "cpu":
        require_cpu_authorized()
    elif kind == "gpu":
        require_gpu_authorized()
    else:
        raise PreflightError(f"unknown lifecycle kind: {kind}")

    launch = backend.spawn(payload)
    app_id = str(launch.get("app_id") or "")
    fc_id = str(launch.get("function_call_id") or "")
    if not app_id or not fc_id:
        raise PreflightError(f"launch missing app_id/function_call_id: {launch}")

    launch_record = {
        "ok": True,
        "task": TASK_ID,
        "kind": kind,
        "app_id": app_id,
        "function_call_id": fc_id,
        "detached": True,
        "backend_contacted_modal": backend.contacted_modal,
        "timestamp": time.time(),
    }
    (output_dir / "launch.json").write_text(
        json.dumps(launch_record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    monitor = {
        "ok": True,
        "function_call_id": fc_id,
        "result": backend.poll_call(fc_id, timeout_seconds=poll_timeout_seconds),
    }
    (output_dir / "monitor.json").write_text(
        json.dumps(monitor, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )

    stop = backend.stop_app(app_id)
    (output_dir / "stop_and_verify.json").write_text(
        json.dumps(stop, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    billing = backend.capture_billing(app_id)
    (output_dir / "billing.json").write_text(
        json.dumps(billing, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    retrieve_dir = output_dir / "retrieved"
    retrieve = backend.volume_get(remote_volume_path, retrieve_dir)
    (output_dir / "retrieve.json").write_text(
        json.dumps(retrieve, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )

    summary = {
        "ok": bool(stop.get("ok")) and bool(billing.get("ok")),
        "task": TASK_ID,
        "kind": kind,
        "app_id": app_id,
        "function_call_id": fc_id,
        "verified_termination": bool(stop.get("verified_termination")),
        "billing": billing,
        "retrieve_dest": str(retrieve_dir),
        "monitor_ok": True,
        "lifecycle_complete": True,
    }
    (output_dir / "lifecycle_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary
