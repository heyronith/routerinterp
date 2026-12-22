"""Resumable campaign orchestration over the production stage launchers."""

from __future__ import annotations

import hashlib
import json
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_integration import CAMPAIGN_ID
from routerinterp.representations.ipr03_integration.budget import integration_budget
from routerinterp.representations.ipr03_integration.t013_analysis import (
    enforce_t013_locks,
)
from routerinterp.representations.ipr03_integration.workload import workload_assessment
from routerinterp.representations.ipr03_prelaunch.campaign import write_failure_artifact
from routerinterp.representations.ipr03_prelaunch.spec import (
    ENGINEERING_DOSE_GRID,
    PAID_EXECUTION_AUTHORIZED,
    SEALED_TEST_ACCESSED,
    T013_STARTED,
)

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
            "paid_execution_authorized": PAID_EXECUTION_AUTHORIZED,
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
) -> dict[str, Any]:
    from modal_jobs.ipr03_r5_stages import launch_stage

    return launch_stage(
        stage,
        run_id=run_id,
        campaign_id=campaign_id,
        payload=payload,
        reservation_usd=reservation_usd,
    )


def production_payload(
    stage: str,
    *,
    chunk: dict[str, Any],
    plan: dict[str, Any],
    resume: bool,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "campaign_id": CAMPAIGN_ID,
        "invocation_id": f"{CAMPAIGN_ID}-{chunk['chunk_id']}",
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


def _local_stage(stage: str, state_dir: Path) -> dict[str, Any]:
    output = Path(state_dir) / stage
    output.mkdir(parents=True, exist_ok=True)
    if stage == "integrated_routing_and_natural_contrasts":
        source = Path(state_dir) / "routing_reextraction" / "summary.json"
        matching = (
            repo_root()
            / "execution_records/ipr_03_prelaunch/natural_contrast_matching.json"
        )
        if not matching.is_file():
            raise PreflightError("discovery natural-contrast matching artifact missing")
        natural = json.loads(matching.read_text(encoding="utf-8"))
        if natural.get("partition") != "discovery_only":
            raise PreflightError("natural contrasts must remain discovery-only")
        summary = {
            "ok": True,
            "stage": stage,
            "source_sha256": _sha_file(source),
            "natural_contrast_sha256": _sha_file(matching),
            "partition": "discovery_only",
            "validation_evaluation_executed": False,
            "t013_executed": False,
            "sealed_test_accessed": False,
        }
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
        total += float(payload.get("settled_usd") or 0.0)
    return total


def _launch_paid_stage(
    stage: str,
    *,
    state_dir: Path,
    launcher: Launcher,
    workload: dict[str, Any],
    budget: dict[str, Any],
    interrupt_after: str | None,
) -> dict[str, Any]:
    launch_name = LAUNCH_STAGE[stage]
    plan = workload["chunk_plan"]
    output = Path(state_dir) / stage
    output.mkdir(parents=True, exist_ok=True)
    completed = []
    ceiling = float(budget["stages"][launch_name]["ceiling_usd"])
    spent = _settled_from_markers(output)
    reserved_open = 0.0
    for chunk in plan["chunks"]:
        invocation_id = f"{CAMPAIGN_ID}-{chunk['chunk_id']}"
        marker = output / f"{chunk['chunk_id']}.json"
        if marker.is_file():
            saved = json.loads(marker.read_text(encoding="utf-8"))
            if not saved.get("ok"):
                raise PreflightError(
                    f"checkpoint is not authenticated: {chunk['chunk_id']}"
                )
            completed.append(chunk["chunk_id"])
            continue
        reservation = min(
            ceiling,
            float(budget["stages"][launch_name]["timeout_cost_usd"]),
        )
        if spent + reserved_open + reservation > ceiling + 1e-12:
            raise PreflightError(f"{stage} reservation would exceed the stage ceiling")
        payload = production_payload(
            stage, chunk=chunk, plan=plan, resume=bool(completed)
        )
        reserved_open += reservation
        try:
            result = launcher(
                launch_name,
                run_id=invocation_id,
                campaign_id=CAMPAIGN_ID,
                payload=payload,
                reservation_usd=reservation,
            )
        except Exception:
            reserved_open -= reservation
            raise
        reserved_open -= reservation
        if not result.get("ok"):
            raise PreflightError(f"{stage} invocation failed: {invocation_id}")
        spent += float(result.get("settled_usd") or 0.0)
        _write(marker, result)
        completed.append(chunk["chunk_id"])
        if interrupt_after == chunk["chunk_id"]:
            raise PreflightError(f"interrupted after {chunk['chunk_id']}")
    gates_passed = True
    if stage == "pretrained_p2_engineering_validation":
        for chunk_id in completed:
            saved = json.loads(
                (output / f"{chunk_id}.json").read_text(encoding="utf-8")
            )
            gates_passed = gates_passed and bool(saved.get("scientific_gates_passed"))
        gate_path = output / "gate.json"
        if gate_path.is_file():
            gate = json.loads(gate_path.read_text(encoding="utf-8"))
            gates_passed = gates_passed and bool(gate.get("passed"))
    summary = {
        "ok": True,
        "stage": stage,
        "completed_chunks": completed,
        "n_chunks": plan["n_chunks"],
        "settled_usd": spent,
        "scientific_gates_passed": gates_passed,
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
) -> dict[str, Any]:
    state_dir = Path(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    if T013_STARTED or SEALED_TEST_ACCESSED:
        raise PreflightError("campaign refuses T013 execution and sealed-test access")
    if launcher is None and mock_remote:
        from routerinterp.representations.ipr03_integration.mock_launcher import (
            MockRemoteLauncher,
        )

        launcher = MockRemoteLauncher(ledger_dir or (state_dir / "ledgers"))
    if launcher is None and not mock_remote:
        if not PAID_EXECUTION_AUTHORIZED:
            error = PreflightError(
                "remaining campaign refused: paid execution is not authorized"
            )
            write_failure_artifact(
                state_dir / "launch_refused.json",
                stage="campaign_launch",
                error=error,
            )
            raise error
        launcher = production_launcher
    if launcher is None:
        raise PreflightError("campaign launcher is unavailable")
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
