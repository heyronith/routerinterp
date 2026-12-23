"""Mock only the external Modal transport for production-contract tests."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_integration.fixtures import (
    complete_engineering_result,
    seal_stage_output,
    write_authenticated_trace_dir,
    write_routing_trace,
)
from routerinterp.representations.ipr03_r4.integrity import (
    load_committed_discovery_evidence,
)
from routerinterp.representations.ipr03_r5.reextraction import (
    activation_reference,
    integrate_routing_manifests,
    original_manifest,
    reextraction_targets,
)
from routerinterp.representations.t011_r2.expenditure import measure_app_billing


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class CampaignMockBackend:
    """Spawn, poll, retrieve, stop and bill without contacting Modal."""

    contacted_modal = False

    def __init__(
        self,
        volume_root: Path,
        *,
        measured_usd: float | None = 0.02,
        poll_error: Exception | None = None,
        engineering_result: dict[str, Any] | None = None,
        interrupt_before_poll: bool = False,
        force_incomplete_engineering: bool = False,
    ) -> None:
        self.volume_root = Path(volume_root)
        self.volume_root.mkdir(parents=True, exist_ok=True)
        self.measured_usd = measured_usd
        self.poll_error = poll_error
        self.engineering_result = engineering_result
        self.interrupt_before_poll = interrupt_before_poll
        self.force_incomplete_engineering = force_incomplete_engineering
        self.spawn_count = 0
        self.stopped: list[str] = []
        self.payloads: list[dict[str, Any]] = []
        self.last_app_id = ""
        self._calls: dict[str, dict[str, Any]] = {}
        self.existing_traces = (
            self.volume_root / "t012" / "T012-B-routing-extraction-pilot"
        )
        self.existing_traces.mkdir(parents=True, exist_ok=True)
        write_authenticated_trace_dir(self.existing_traces)

    def spawn(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.spawn_count += 1
        app_id = f"ap-mock-integration-{self.spawn_count}"
        call_id = f"fc-mock-integration-{self.spawn_count}"
        self.last_app_id = app_id
        self.payloads.append(dict(payload))
        dest = self.volume_root / str(payload["output_path"])
        self._materialize(payload, dest)
        result = {
            "ok": True,
            "app_id": app_id,
            "function_call_id": call_id,
        }
        self._calls[call_id] = result
        return result

    def poll_call(
        self, function_call_id: str, *, timeout_seconds: float | None = None
    ) -> Any:
        del timeout_seconds
        if self.interrupt_before_poll:
            raise RuntimeError("injected production interruption")
        if self.poll_error is not None:
            raise self.poll_error
        if function_call_id not in self._calls:
            raise PreflightError(
                f"mocked backend missing result for {function_call_id}"
            )
        return self._calls[function_call_id]

    def volume_get(self, remote: str, dest: Path) -> dict[str, Any]:
        src = self.volume_root / remote
        if not src.exists():
            raise PreflightError(f"mocked volume missing tree for {remote}")
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        for path in src.rglob("*"):
            if path.is_file():
                target = dest / path.relative_to(src)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
        return {"returncode": 0, "remote": remote, "dest": str(dest)}

    def stop_app(self, app_id: str) -> dict[str, Any]:
        self.stopped.append(app_id)
        return {
            "ok": True,
            "app_id": app_id,
            "verified": True,
            "verified_termination": True,
        }

    def capture_billing(self, app_id: str) -> dict[str, Any]:
        if self.measured_usd is None:
            return {
                "ok": False,
                "app_id": app_id,
                "measured_usd": None,
                "source": "mocked_missing_billing",
            }
        return measure_app_billing(
            app_id,
            billing_unique={
                app_id: {"cost_usd": float(self.measured_usd), "object_id": app_id}
            },
        )

    def _materialize(self, payload: dict[str, Any], dest: Path) -> None:
        dest.mkdir(parents=True, exist_ok=True)
        if "record_ids" in payload:
            self._materialize_reextraction(payload, dest)
            return
        self._materialize_engineering(payload, dest)

    def _materialize_reextraction(self, payload: dict[str, Any], dest: Path) -> None:
        evidence = load_committed_discovery_evidence()
        manifest_path = dest / "reextraction_manifest.json"
        records = (
            json.loads(manifest_path.read_text(encoding="utf-8")).get("records") or {}
            if manifest_path.is_file()
            else {}
        )
        for rid in payload["record_ids"]:
            ref = evidence[str(rid)]
            path = dest / f"{rid}.routing.json"
            write_routing_trace(
                path,
                record_id=str(rid),
                text_sha256=str(ref["text_sha256"]),
                activation_sha256=activation_reference(ref),
                n_tokens=int(ref["last_token_index"]) + 1,
                expert=abs(hash(str(rid))) % 25,
            )
            records[str(rid)] = {
                "record_id": str(rid),
                "research_category": ref["research_category"],
                "topic": ref["topic"],
                "text_sha256": ref["text_sha256"],
                "activation_sha256_reference": activation_reference(ref),
                "routing_json_volume_relpath": path.name,
                "activation_npy_volume_relpath": f"{rid}.npy",
                "routing_sha256": _sha(path),
                "routing_hash_provenance": "recorded_at_reextraction_time",
            }
        _, manifest_sha = original_manifest()
        re_manifest = {
            "records": records,
            "n_records": len(records),
            "original_manifest_sha256": manifest_sha,
            "complete": len(records)
            == len(reextraction_targets()["target_record_ids"]),
        }
        manifest_path.write_text(
            json.dumps(re_manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        complete = bool(re_manifest["complete"])
        if complete:
            integrated = (
                self.volume_root
                / "ipr03_r5_1"
                / "routing_integrated"
                / str(payload["campaign_id"])
            )
            integrate_routing_manifests(
                existing_trace_dir=self.existing_traces,
                reextraction_dir=dest,
                integrated_dir=integrated,
            )
        seal_stage_output(
            dest,
            stage="routing_reextraction",
            campaign_id=str(payload["campaign_id"]),
            invocation_id=str(payload["invocation_id"]),
            remote_output=str(payload["output_path"]),
            complete=complete,
            resume=bool(payload.get("resume_authorized")),
            extra={"n_records": len(records)},
        )

    def _materialize_engineering(self, payload: dict[str, Any], dest: Path) -> None:
        assigned = str(payload.get("assigned_chunk") or "")
        plan = list(payload.get("chunk_plan") or [])
        last = plan[-1]["chunk_id"] if plan else assigned
        complete = assigned == last and not self.force_incomplete_engineering
        if complete:
            result = self.engineering_result or complete_engineering_result()
            (dest / "engineering.json").write_text(
                json.dumps(result, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        seal_stage_output(
            dest,
            stage="gpu_engineering_validation",
            campaign_id=str(payload["campaign_id"]),
            invocation_id=str(payload["invocation_id"]),
            remote_output=str(payload["output_path"]),
            complete=complete,
            resume=bool(payload.get("resume_authorized")),
            extra={"assigned_chunk": assigned, "n_chunks": len(plan)},
        )
