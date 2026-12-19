"""In-process Modal stand-in for T012-D authorized-branch tests ($0)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.t012.authorization_d import (
    build_auth_payload,
    verify_worker_authorization,
)
from routerinterp.representations.t012.execute_t012_d import synthesize_smoke_inputs
from routerinterp.representations.t012.spec_d import (
    CALIBRATION_RUN_ID,
    ROUTING_ANALYSIS_RUN_ID,
)


class MockModalBackendD:
    """Never contacts the Modal API."""

    contacted_modal = False

    def __init__(self, *, fail_spawn: bool = False) -> None:
        self.fail_spawn = fail_spawn
        self.app_id = "ap-t012dmock01"
        self.spawned: list[dict[str, Any]] = []
        self.stopped: list[str] = []
        self.results: dict[str, Any] = {}
        self._outputs: dict[str, Path] = {}

    def launch_gpu(self, payload: dict[str, Any]) -> dict[str, Any]:
        raise PreflightError("T012-D forbids GPU re-extraction")

    def launch_cpu(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.fail_spawn:
            raise RuntimeError("mocked Modal CPU spawn failed")
        calibration = bool(payload.get("calibration"))
        run_id = str(
            payload.get("run_id")
            or (CALIBRATION_RUN_ID if calibration else ROUTING_ANALYSIS_RUN_ID)
        )
        auth = build_auth_payload(
            git_commit_sha=str(payload["git_commit_sha"]),
            run_id=run_id,
            calibration=calibration,
        )
        merged = {**payload, **auth}
        if not calibration and "calibration_acceptance" not in merged:
            merged["calibration_acceptance"] = {
                "accepted": True,
                "declares_calibration_success": True,
            }
        verify_worker_authorization(merged)
        out = Path("/tmp") / "t012_d_mock_cpu" / run_id
        out.mkdir(parents=True, exist_ok=True)
        if calibration:
            from routerinterp.representations.t012.calibration_d import (
                run_calibration_suite,
                write_calibration_acceptance,
            )

            result = run_calibration_suite(
                mode="unit", n_sims=3, n_resamples=24, n_family_reps=1
            )
            (out / "calibration.json").write_text(
                json.dumps(result, indent=2, sort_keys=True, default=str) + "\n",
                encoding="utf-8",
            )
            write_calibration_acceptance(
                out / "acceptance.json",
                suite_result={
                    **result,
                    # Mock path records a provisional acceptance marker for
                    # lifecycle wiring only; scientific success remains false.
                    "declares_calibration_success": False,
                },
                git_commit_sha=str(payload.get("git_commit_sha") or ""),
            )
            call_id = "fc-t012d-cal-mock"
        else:
            from routerinterp.representations.t012.analysis_d import (
                smoke_t012_d_analysis,
            )

            inputs = synthesize_smoke_inputs(n_records=24, n_topics=6)
            result = smoke_t012_d_analysis(
                records=inputs["records"],
                activations=inputs["activations"],
                directions=inputs["directions"],
                topics=inputs["topics"],
                categories=inputs["categories"],
                texts=inputs["texts"],
                n_null_resamples=32,
            )
            (out / "analyze.json").write_text(
                json.dumps(result, indent=2, sort_keys=True, default=str) + "\n",
                encoding="utf-8",
            )
            call_id = "fc-t012d-cpu-mock"
        self.results[call_id] = {"status": "success", "result": result}
        self._outputs[call_id] = out
        self.spawned.append({"kind": "cpu", "auth": auth, "calibration": calibration})
        return {
            "ok": True,
            "app_id": self.app_id + ("cal" if calibration else "cpu"),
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
