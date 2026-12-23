"""Resumable campaign orchestration over the production stage launchers."""

from __future__ import annotations

import hashlib
import json
import shutil
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_integration import CAMPAIGN_ID
from routerinterp.representations.ipr03_integration.authorization import (
    remaining_campaign_paid_permitted,
    require_remaining_campaign_authorized,
)
from routerinterp.representations.ipr03_integration.budget import integration_budget
from routerinterp.representations.ipr03_integration.gates import (
    evaluate_final_engineering_gates,
)
from routerinterp.representations.ipr03_integration.natural import (
    compute_integrated_natural_contrasts,
)
from routerinterp.representations.ipr03_integration.settlement import (
    measured_billing_usd,
)
from routerinterp.representations.ipr03_integration.t013_analysis import (
    enforce_t013_locks,
)
from routerinterp.representations.ipr03_integration.workload import workload_assessment
from routerinterp.representations.ipr03_prelaunch.campaign import write_failure_artifact
from routerinterp.representations.ipr03_prelaunch.spec import (
    ENGINEERING_DOSE_GRID,
    SEALED_TEST_ACCESSED,
    T013_STARTED,
)
from routerinterp.representations.ipr03_r4.benchmark import (
    resolve_retrieved_benchmark_directory,
)
from routerinterp.representations.ipr03_r5.campaign import campaign_output_path

OWNER_ADDITIONAL_EXPENDITURE_USD = 10.0
Launcher = Callable[..., dict[str, Any]]

STAGES = (
    "routing_reextraction",
    "integrated_routing_and_natural_contrasts",
    "pretrained_p2_engineering_validation",
    "f1_f4_evidence_assembly",
)
LAUNCH_STAGE = {
    "routing_reextraction": "routing_reextraction",
    "pretrained_p2_engineering_validation": "gpu_engineering_validation",
}


def _sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def load_state(state_dir: Path) -> dict[str, Any]:
    path = Path(state_dir) / "campaign_state.json"
    if not path.is_file():
        return {
            "campaign_id": CAMPAIGN_ID,
            "stages": {stage: {"status": "pending"} for stage in STAGES},
            "paid_execution_authorized": remaining_campaign_paid_permitted(),
            "t013_executed": False,
            "sealed_test_accessed": SEALED_TEST_ACCESSED,
        }
    return json.loads(path.read_text(encoding="utf-8"))


def save_state(state_dir: Path, state: dict[str, Any]) -> None:
    _write(Path(state_dir) / "campaign_state.json", state)


def production_launcher(
    stage: str,
    *,
    run_id: str,
    campaign_id: str,
    payload: dict[str, Any],
    reservation_usd: float,
    backend: Any | None = None,
    lifecycle_root: Path | None = None,
    ledger_dir: Path | None = None,
    project_ledger: Path | None = None,
) -> dict[str, Any]:
    from modal_jobs.ipr03_r5_stages import launch_stage

    return launch_stage(
        stage,
        run_id=run_id,
        campaign_id=campaign_id,
        payload=payload,
        reservation_usd=reservation_usd,
        backend=backend,
        lifecycle_root=lifecycle_root,
        ledger_dir=ledger_dir,
        project_ledger=project_ledger,
    )


def production_payload(
    stage: str,
    *,
    chunk: dict[str, Any],
    plan: dict[str, Any],
    resume: bool,
    invocation_id: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "campaign_id": CAMPAIGN_ID,
        "invocation_id": invocation_id or f"{CAMPAIGN_ID}-{chunk['chunk_id']}",
        "resume_authorized": resume,
        "assigned_chunk": chunk["chunk_id"],
        "chunk_plan": list(plan["chunks"]),
    }
    if stage == "routing_reextraction":
        payload["record_ids"] = list(chunk["unit_ids"])
        return payload
    payload.update(
        {
            "doses": list(ENGINEERING_DOSE_GRID),
            "n_doses": len(ENGINEERING_DOSE_GRID),
            "n_prompts": 8,
            "n_controls": 32,
        }
    )
    return payload


def _dependency_ok(state: dict[str, Any], stage: str, state_dir: Path) -> None:
    required = {
        "integrated_routing_and_natural_contrasts": ["routing_reextraction"],
        "pretrained_p2_engineering_validation": [
            "integrated_routing_and_natural_contrasts"
        ],
        "f1_f4_evidence_assembly": [
            "integrated_routing_and_natural_contrasts",
            "pretrained_p2_engineering_validation",
        ],
    }.get(stage, [])
    for dependency in required:
        record = state["stages"][dependency]
        if record.get("status") != "complete":
            raise PreflightError(f"{stage} depends on incomplete stage {dependency}")
        artifact = Path(state_dir) / dependency / "summary.json"
        if not artifact.is_file():
            raise PreflightError(f"authenticated output missing for {dependency}")
        digest = _sha_file(artifact)
        if record.get("summary_sha256") != digest:
            raise PreflightError(f"authenticated output hash mismatch for {dependency}")


def _integrated_trace_dir(state_dir: Path) -> Path:
    retrieved = Path(state_dir) / "routing_reextraction" / "integrated"
    if (retrieved / "integrated_routing_manifest.json").is_file():
        return retrieved
    nested = retrieved / CAMPAIGN_ID
    if (nested / "integrated_routing_manifest.json").is_file():
        return nested
    raise PreflightError("authenticated integrated routing traces are missing")


def _copy_integrated_traces(result: dict[str, Any], output: Path) -> None:
    source = result.get("integrated_retrieve_dest")
    if not source:
        raise PreflightError(
            "authenticated integrated routing traces were not retrieved"
        )
    source_path = Path(str(source))
    destination = Path(output) / "integrated"
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True, exist_ok=True)
    for path in source_path.rglob("*"):
        if path.is_file():
            target = destination / path.relative_to(source_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    if not (destination / "integrated_routing_manifest.json").is_file():
        nested = destination / CAMPAIGN_ID / "integrated_routing_manifest.json"
        if not nested.is_file() and not any(
            destination.rglob("integrated_routing_manifest.json")
        ):
            raise PreflightError("retrieved integrated routing traces are incomplete")


def _final_engineering_dir(result: dict[str, Any]) -> tuple[Path, str]:
    retrieve_dest = Path(str(result.get("retrieve_dest") or ""))
    if not retrieve_dest.exists():
        raise PreflightError("final engineering artifacts were not retrieved")
    remote = campaign_output_path("gpu_engineering_validation", CAMPAIGN_ID)
    resolve_retrieved_benchmark_directory(
        retrieve_dest, remote_volume_path=remote
    )
    return retrieve_dest, remote


def _local_stage(stage: str, state_dir: Path) -> dict[str, Any]:
    output = Path(state_dir) / stage
    output.mkdir(parents=True, exist_ok=True)
    if stage == "integrated_routing_and_natural_contrasts":
        source = Path(state_dir) / "routing_reextraction" / "summary.json"
        traces = _integrated_trace_dir(state_dir)
        natural = compute_integrated_natural_contrasts(traces)
        if natural.get("matching_metadata_substituted"):
            raise PreflightError(
                "matching metadata cannot substitute for routing traces"
            )
        if int(natural.get("n_contrasts") or 0) != 6:
            raise PreflightError("natural routing contrasts are incomplete")
        summary = {
            "ok": True,
            "stage": stage,
            "source_sha256": _sha_file(source),
            "natural_contrast_sha256": natural["natural_contrast_sha256"],
            "partition": "discovery_only",
            "n_contrasts": natural["n_contrasts"],
            "contrasts": {
                name: {
                    "signed_routing_difference": row["signed_routing_difference"],
                    "overlap": row.get("overlap"),
                    "matching_attrition": row.get("matching_attrition"),
                    "length_sensitivity": row.get("length_sensitivity"),
                }
                for name, row in natural["contrasts"].items()
            },
            "matching_metadata_substituted": False,
            "validation_evaluation_executed": False,
            "t013_executed": False,
            "sealed_test_accessed": False,
        }
        _write(output / "natural_contrasts.json", natural)
    else:
        locks = enforce_t013_locks()
        gpu = json.loads(
            (
                Path(state_dir)
                / "pretrained_p2_engineering_validation"
                / "summary.json"
            ).read_text(encoding="utf-8")
        )
        if not gpu.get("scientific_gates_passed"):
            raise PreflightError("F4 scientific gates failed")
        if gpu.get("partial_chunk_accepted_as_final"):
            raise PreflightError(
                "partial engineering chunks are not final scientific gate results"
            )
        summary = {
            "ok": True,
            "stage": stage,
            "f4_gates": "passed",
            "locks": locks,
            "t013_executed": False,
            "t013_analysis_path_enforced": True,
            "sealed_test_accessed": SEALED_TEST_ACCESSED,
        }
    _write(output / "summary.json", summary)
    return summary


def _settled_from_markers(output: Path) -> float:
    total = 0.0
    for marker in output.glob("*.json"):
        if marker.name in {"summary.json", "gate.json"}:
            continue
        payload = json.loads(marker.read_text(encoding="utf-8"))
        total += measured_billing_usd(payload)
    return total


def _campaign_settled_usd(state_dir: Path) -> float:
    total = 0.0
    for stage in LAUNCH_STAGE:
        output = Path(state_dir) / stage
        if output.is_dir():
            total += _settled_from_markers(output)
    return total


def _launch_paid_stage(
    stage: str,
    *,
    state_dir: Path,
    launcher: Launcher,
    workload: dict[str, Any],
    budget: dict[str, Any],
    interrupt_after: str | None,
    launch_kwargs: dict[str, Any],
) -> dict[str, Any]:
    launch_name = LAUNCH_STAGE[stage]
    plan = workload["chunk_plan"]
    output = Path(state_dir) / stage
    output.mkdir(parents=True, exist_ok=True)
    completed = []
    ceiling = float(
        budget["stages"][launch_name].get("recovery_ceiling_usd")
        or budget["stages"][launch_name]["ceiling_usd"]
    )
    spent = _settled_from_markers(output)
    reserved_open = 0.0
    last_result: dict[str, Any] | None = None
    for chunk in plan["chunks"]:
        invocation_id = str(
            (launch_kwargs.get("invocation_ids") or {}).get(chunk["chunk_id"])
            or f"{CAMPAIGN_ID}-{chunk['chunk_id']}"
        )
        marker = output / f"{chunk['chunk_id']}.json"
        if marker.is_file():
            saved = json.loads(marker.read_text(encoding="utf-8"))
            if not saved.get("ok"):
                raise PreflightError(
                    f"checkpoint is not authenticated: {chunk['chunk_id']}"
                )
            measured_billing_usd(saved)
            completed.append(chunk["chunk_id"])
            last_result = saved
            continue
        reservation = min(
            ceiling,
            float(budget["stages"][launch_name]["timeout_cost_usd"]),
        )
        campaign_spent = _campaign_settled_usd(state_dir)
        unresolved_hold = float(launch_kwargs.get("unresolved_hold_usd") or 0.0)
        if campaign_spent + unresolved_hold + reserved_open + reservation > (
            OWNER_ADDITIONAL_EXPENDITURE_USD + 1e-12
        ):
            raise PreflightError(
                "reservation would exceed the $10 additional expenditure authorization"
            )
        if spent + reserved_open + reservation > ceiling + 1e-12:
            raise PreflightError(f"{stage} reservation would exceed the stage ceiling")
        payload = production_payload(
            stage,
            chunk=chunk,
            plan=plan,
            resume=bool(completed),
            invocation_id=invocation_id,
        )
        reserved_open += reservation
        launcher_kwargs = {
            key: value
            for key, value in launch_kwargs.items()
            if key not in {"invocation_ids", "unresolved_hold_usd"}
        }
        try:
            result = launcher(
                launch_name,
                run_id=invocation_id,
                campaign_id=CAMPAIGN_ID,
                payload=payload,
                reservation_usd=reservation,
                **launcher_kwargs,
            )
        except Exception:
            reserved_open -= reservation
            raise
        reserved_open -= reservation
        if not result.get("ok"):
            raise PreflightError(f"{stage} invocation failed: {invocation_id}")
        spent += measured_billing_usd(result)
        _write(marker, result)
        completed.append(chunk["chunk_id"])
        last_result = result
        if stage == "routing_reextraction":
            _copy_integrated_traces(result, output)
        if interrupt_after == chunk["chunk_id"]:
            raise PreflightError(f"interrupted after {chunk['chunk_id']}")
    gates_passed = True
    gate_record = None
    if stage == "pretrained_p2_engineering_validation":
        if last_result is None:
            raise PreflightError("final engineering artifacts are missing")
        retrieve_dest, remote = _final_engineering_dir(last_result)
        gate_record = evaluate_final_engineering_gates(
            retrieve_dest,
            campaign_id=CAMPAIGN_ID,
            invocation_id=f"{CAMPAIGN_ID}-{completed[-1]}",
            remote_volume_path=remote,
        )
        gates_passed = bool(gate_record.get("scientific_gates_passed"))
        _write(output / "gate.json", gate_record)
    summary = {
        "ok": True,
        "stage": stage,
        "completed_chunks": completed,
        "n_chunks": plan["n_chunks"],
        "settled_usd": spent,
        "scientific_gates_passed": gates_passed,
        "partial_chunk_accepted_as_final": False,
    }
    _write(output / "summary.json", summary)
    if stage == "pretrained_p2_engineering_validation" and not gates_passed:
        raise PreflightError("F4 scientific gates failed")
    return summary


def execute_campaign(
    state_dir: Path,
    *,
    launcher: Launcher | None = None,
    mock_remote: bool = False,
    interrupt_after: str | None = None,
    ledger_dir: Path | None = None,
    backend: Any | None = None,
    lifecycle_root: Path | None = None,
    project_ledger: Path | None = None,
) -> dict[str, Any]:
    state_dir = Path(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    if T013_STARTED or SEALED_TEST_ACCESSED:
        raise PreflightError("campaign refuses T013 execution and sealed-test access")
    if mock_remote and launcher is None and backend is None:
        raise PreflightError(
            "mocked campaign execution must use the production launcher "
            "with a mocked Modal transport"
        )
    launch_kwargs: dict[str, Any] = {}
    if backend is not None:
        launch_kwargs = {
            "backend": backend,
            "lifecycle_root": lifecycle_root or (state_dir / "lifecycle"),
            "ledger_dir": ledger_dir or (state_dir / "ledgers"),
            "project_ledger": project_ledger or (state_dir / "project_ledger.json"),
        }
    if launcher is None and backend is not None:
        launcher = production_launcher
    if launcher is None:
        try:
            require_remaining_campaign_authorized()
        except PreflightError as error:
            write_failure_artifact(
                state_dir / "launch_refused.json",
                stage="campaign_launch",
                error=error,
            )
            raise
        launcher = production_launcher
    state = load_state(state_dir)
    workload = workload_assessment()
    budget = integration_budget()
    state["workload_ok"] = workload["ok"]
    state["budget"] = budget
    try:
        if not workload["ok"]:
            raise PreflightError("workload assessment failed the F8 gate")
        for stage in STAGES:
            record = state["stages"][stage]
            summary_path = state_dir / stage / "summary.json"
            if record.get("status") == "complete":
                if not summary_path.is_file():
                    raise PreflightError(f"authenticated output missing for {stage}")
                if record.get("summary_sha256") != _sha_file(summary_path):
                    raise PreflightError(f"completed stage output changed: {stage}")
                continue
            _dependency_ok(state, stage, state_dir)
            record["status"] = "running"
            save_state(state_dir, state)
            if stage in LAUNCH_STAGE:
                key = (
                    "reextraction"
                    if stage == "routing_reextraction"
                    else "engineering"
                )
                summary = _launch_paid_stage(
                    stage,
                    state_dir=state_dir,
                    launcher=launcher,
                    workload=workload[key],
                    budget=budget,
                    interrupt_after=interrupt_after,
                    launch_kwargs={
                        **launch_kwargs,
                        "invocation_ids": dict(state.get("invocation_ids") or {}),
                        "unresolved_hold_usd": float(
                            state.get("unresolved_hold_usd") or 0.0
                        ),
                    },
                )
            else:
                summary = _local_stage(stage, state_dir)
            record["status"] = "complete"
            record["summary_sha256"] = _sha_file(state_dir / stage / "summary.json")
            record["summary"] = summary
            save_state(state_dir, state)
        state["status"] = "complete"
        save_state(state_dir, state)
        return state
    except Exception as error:
        write_failure_artifact(
            state_dir / "failure.json",
            stage=str(state.get("failed_stage") or "campaign"),
            error=error,
        )
        state["status"] = "failed"
        state["error_type"] = type(error).__name__
        state["traceback"] = traceback.format_exc()
        for stage in STAGES:
            if state["stages"][stage].get("status") == "running":
                state["stages"][stage]["status"] = "failed"
        save_state(state_dir, state)
        raise
