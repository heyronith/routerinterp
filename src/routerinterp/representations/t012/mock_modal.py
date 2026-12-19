"""In-process Modal stand-in for T012-B authorized-branch tests ($0)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.t012.authorization import (
    build_auth_payload,
    verify_worker_authorization,
)
from routerinterp.representations.t012.execute_production import (
    run_session_routing_extraction,
)
from routerinterp.representations.t012.extract_co import make_mock_routing_extract
from routerinterp.representations.t012.spec import (
    ROUTING_ANALYSIS_RUN_ID,
    ROUTING_EXTRACTION_RUN_ID,
)


class MockModalBackend:
    """Never contacts the Modal API."""

    contacted_modal = False

    def __init__(self, *, fail_spawn: bool = False) -> None:
        self.fail_spawn = fail_spawn
        self.app_id = "ap-t012bmock01"
        self.spawned: list[dict[str, Any]] = []
        self.stopped: list[str] = []
        self.results: dict[str, Any] = {}
        self._outputs: dict[str, Path] = {}

    def launch_gpu(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.fail_spawn:
            raise RuntimeError("mocked Modal GPU spawn failed")
        auth = build_auth_payload(
            git_commit_sha=str(payload["git_commit_sha"]),
            run_id=str(payload.get("run_id") or ROUTING_EXTRACTION_RUN_ID),
            paid_execution_authorized=True,
        )
        verify_worker_authorization({**payload, **auth})
        out = Path(str(payload.get("output_dir") or "/tmp/t012_b_mock_gpu"))
        # Local mock writes under a host temp if path is remote-looking
        if str(out).startswith("/models/"):
            out = Path("/tmp") / "t012_b_mock_gpu" / ROUTING_EXTRACTION_RUN_ID
        extract = make_mock_routing_extract(seed=11)
        records = list(payload.get("records") or [])
        summary = run_session_routing_extraction(
            records=records[:8] if len(records) > 8 else records,
            extract_fn=extract,
            output_dir=out,
            run_id=ROUTING_EXTRACTION_RUN_ID,
            git_commit_sha=str(payload["git_commit_sha"]),
            paid_execution_authorized=True,
            skip_hash_coverify=True,
        )
        call_id = "fc-t012b-gpu-mock"
        self.results[call_id] = {"status": "success", "result": summary}
        self._outputs[call_id] = out
        self.spawned.append({"kind": "gpu", "auth": auth})
        return {
            "ok": True,
            "app_id": self.app_id,
            "function_call_id": call_id,
            "mocked": True,
            "contacted_modal": False,
        }

    def launch_cpu(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.fail_spawn:
            raise RuntimeError("mocked Modal CPU spawn failed")
        auth = build_auth_payload(
            git_commit_sha=str(payload["git_commit_sha"]),
            run_id=str(payload.get("run_id") or ROUTING_ANALYSIS_RUN_ID),
            paid_execution_authorized=True,
            cpu_analysis=True,
        )
        verify_worker_authorization({**payload, **auth})
        routing_dir = Path(str(payload.get("routing_dir") or ""))
        if str(routing_dir).startswith("/models/") or not routing_dir.is_dir():
            # Fall back to last GPU mock output
            routing_dir = next(
                iter(self._outputs.values()), Path("/tmp/t012_b_mock_gpu")
            )
        out = Path("/tmp") / "t012_b_mock_cpu" / ROUTING_ANALYSIS_RUN_ID
        out.mkdir(parents=True, exist_ok=True)
        from routerinterp.datasets.paths import repo_root
        from routerinterp.representations.t012.analysis import analyze_from_directories

        analysis = analyze_from_directories(
            routing_dir=routing_dir,
            activations_dir=routing_dir,
            root=repo_root(),
            n_bootstrap=32,
            allow_test_bootstrap=True,
        )
        (out / "analyze.json").write_text(
            json.dumps(analysis, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
        call_id = "fc-t012b-cpu-mock"
        self.results[call_id] = {"status": "success", "result": analysis}
        self._outputs[call_id] = out
        self.spawned.append({"kind": "cpu", "auth": auth})
        return {
            "ok": True,
            "app_id": self.app_id + "cpu",
            "function_call_id": call_id,
            "mocked": True,
            "contacted_modal": False,
        }

    def poll_call(
        self, function_call_id: str, *, timeout_seconds: float | None = None
    ) -> dict[str, Any]:
        del timeout_seconds
        if function_call_id not in self.results:
            raise PreflightError(f"unknown mocked call {function_call_id}")
        return dict(self.results[function_call_id])

    def stop_app(self, app_id: str) -> dict[str, Any]:
        self.stopped.append(app_id)
        return {
            "ok": True,
            "app_id": app_id,
            "stopped": True,
            "verified": True,
            "mocked": True,
        }

    def retrieve(self, remote: str, dest: Path) -> dict[str, Any]:
        dest.mkdir(parents=True, exist_ok=True)
        # Copy from last known mock output
        src = next(iter(self._outputs.values()), None)
        files = []
        if src is not None and src.is_dir():
            for path in src.iterdir():
                if path.is_file():
                    target = dest / path.name
                    target.write_bytes(path.read_bytes())
                    files.append(path.name)
        return {
            "ok": True,
            "remote": remote,
            "dest": str(dest),
            "files": files,
            "mocked": True,
            "retrieved_at_unix": time.time(),
        }
