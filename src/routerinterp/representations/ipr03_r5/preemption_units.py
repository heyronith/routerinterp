"""Worker execution for IPR-03-R5.7, including infrastructure restart handling."""

from __future__ import annotations

import time
import traceback
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r5.parallel_campaign import (
    CAMPAIGN_ID,
    R54_REMOTE_OUTPUT,
    R54_UNIT_ID,
    SUPPLEMENT_ID,
    atomic_write_json,
    lifecycle_dir,
    read_json,
    unit_dir,
    valid_sha,
    write_unit_result,
)
from routerinterp.representations.ipr03_r5.parallel_units import (
    compute_supplement,
    compute_unit,
    load_inputs,
)
from routerinterp.representations.ipr03_r5.preemption_recovery import (
    AGGREGATION_ID,
    ASSIGNMENT_WAIT_SECONDS,
    INFRASTRUCTURE_MARKERS,
    INVOCATION_ID,
    assignment_path,
    claims_dir,
    failure_record,
    verify_unit_artifacts,
    worker_claims,
)


def _safe_name(value: str) -> str:
    return (
        "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in value) or "unknown"
    )


def record_claim(
    output_dir: Path,
    *,
    unit_id: str,
    worker_id: str,
    function_call_id: str,
    kind: str,
    generation: Any,
) -> None:
    path = claims_dir(output_dir, unit_id) / f"{_safe_name(function_call_id)}.json"
    if path.is_file():
        previous = read_json(path)
        previous["entries"] = int(previous.get("entries", 1)) + 1
        previous["last_entry_at_unix"] = time.time()
        atomic_write_json(path, previous)
        return
    atomic_write_json(
        path,
        {
            "unit_id": unit_id,
            "worker_id": worker_id,
            "function_call_id": function_call_id,
            "kind": kind,
            "generation": generation,
            "invocation_id": INVOCATION_ID,
            "started_at_unix": time.time(),
            "entries": 1,
        },
    )


def wait_for_assignment(
    output_dir: Path,
    unit_id: str,
    *,
    reload_volume: Any = None,
    timeout: float = ASSIGNMENT_WAIT_SECONDS,
    sleep: Any = time.sleep,
) -> dict[str, Any]:
    deadline = time.time() + timeout
    path = assignment_path(output_dir, unit_id)
    while True:
        if reload_volume is not None:
            reload_volume()
        if path.is_file():
            return read_json(path)
        if time.time() >= deadline:
            raise PreflightError(f"unit {unit_id} has no persisted assignment")
        sleep(5)


def failure_class(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}".lower()
    if any(marker in text for marker in INFRASTRUCTURE_MARKERS):
        return "infrastructure"
    return "scientific"


def execute_assignment(
    payload: dict[str, Any],
    *,
    output_dir: Path,
    function_call_id: str,
    volume_root: Path = Path("/models"),
    reload_volume: Any = None,
    commit_volume: Any = None,
    assignment_wait_seconds: float = ASSIGNMENT_WAIT_SECONDS,
) -> dict[str, Any]:
    from routerinterp.representations.ipr03_r5.preemption_authorization import (
        require_recovery_authorized,
    )

    require_recovery_authorized(payload)
    execution_git_sha = str(payload.get("execution_git_sha") or "")
    if not valid_sha(execution_git_sha):
        raise PreflightError("recovery worker requires the exact execution git SHA")
    unit_id = str(payload.get("unit_id") or "")
    worker_id = str(payload.get("worker_id") or "")
    kind = str(payload.get("kind") or "unit")
    output_dir = Path(output_dir)
    started = time.perf_counter()
    started_unix = time.time()

    # Record the call before waiting for its assignment, so an orchestrator
    # restart can find a worker created before assignment persistence.
    record_claim(
        output_dir,
        unit_id=unit_id,
        worker_id=worker_id,
        function_call_id=function_call_id,
        kind=kind,
        generation=payload.get("generation"),
    )
    if commit_volume is not None:
        commit_volume()

    if kind == "final_aggregation":
        return _aggregate(
            payload,
            output_dir=output_dir,
            execution_git_sha=execution_git_sha,
            commit_volume=commit_volume,
        )

    directory = unit_dir(output_dir, unit_id)
    try:
        if (directory / "completion.json").is_file():
            _, completion = verify_unit_artifacts(output_dir, unit_id)
            return {
                "ok": True,
                "unit_id": unit_id,
                "worker_id": worker_id,
                "result_sha256": completion["result_sha256"],
                "recognized_existing_result": True,
                "recomputed": False,
            }
        assignment = wait_for_assignment(
            output_dir,
            unit_id,
            reload_volume=reload_volume,
            timeout=assignment_wait_seconds,
        )
        if assignment.get("worker_id") != worker_id:
            raise PreflightError(f"unit {unit_id} is assigned to another worker")
        others = [
            claim
            for claim in worker_claims(output_dir, unit_id)
            if claim.get("worker_id") == worker_id
            and claim.get("function_call_id") != function_call_id
        ]
        if others:
            return {
                "ok": False,
                "unit_id": unit_id,
                "worker_id": worker_id,
                "duplicate_call_refused": True,
                "recomputed": False,
            }
        previous_failure = failure_record(output_dir, unit_id)
        if (
            previous_failure
            and previous_failure.get("worker_id") == worker_id
            and previous_failure.get("failure_class") == "scientific"
        ):
            raise PreflightError(
                f"unit {unit_id} previously failed scientific computation; "
                "retry refused"
            )
        if (directory / "completion.json").is_file():
            _, completion = verify_unit_artifacts(output_dir, unit_id)
            return {
                "ok": True,
                "unit_id": unit_id,
                "result_sha256": completion["result_sha256"],
                "recognized_existing_result": True,
                "recomputed": False,
            }
        inputs = load_inputs()
        binding_sha256 = inputs["binding"]["binding_sha256"]
        if unit_id == SUPPLEMENT_ID:
            source = (
                Path(volume_root)
                / R54_REMOTE_OUTPUT
                / "checkpoints"
                / f"chunk_{R54_UNIT_ID}.json"
            )
            result = compute_supplement(inputs, source)
            result_kind = "r54_supplement"
        else:
            result = compute_unit(inputs, unit_id)
            result_kind = "statistical_unit"
        result["execution_git_sha"] = execution_git_sha
        result["invocation_id"] = INVOCATION_ID
        result["campaign_id"] = CAMPAIGN_ID
        result["worker_id"] = worker_id
        seconds = time.perf_counter() - started
        if not result.get("ok"):
            raise PreflightError(
                f"unit {unit_id} did not complete successfully: {result.get('reason')}"
            )
        if (directory / "completion.json").is_file():
            _, completion = verify_unit_artifacts(output_dir, unit_id)
            return {
                "ok": True,
                "unit_id": unit_id,
                "result_sha256": completion["result_sha256"],
                "recognized_existing_result": True,
                "recomputed": False,
            }
        completion = write_unit_result(
            output_dir,
            unit_id=unit_id,
            payload=result,
            binding_sha256=binding_sha256,
            seconds=seconds,
            execution_git_sha=execution_git_sha,
            invocation_id=INVOCATION_ID,
            worker_id=worker_id,
            kind=result_kind,
        )
        atomic_write_json(
            directory / "runtime.json",
            {
                "unit_id": unit_id,
                "worker_id": worker_id,
                "started_at_unix": started_unix,
                "finished_at_unix": time.time(),
                "seconds_including_input_load": seconds,
                "execution_git_sha": execution_git_sha,
                "invocation_id": INVOCATION_ID,
                "function_call_id": function_call_id,
                "modal_task_id": __import__("os").environ.get("MODAL_TASK_ID"),
            },
        )
        return {
            "ok": True,
            "unit_id": unit_id,
            "worker_id": worker_id,
            "seconds": seconds,
            "result_sha256": completion["result_sha256"],
            "recomputed": False,
        }
    except Exception as exc:  # noqa: BLE001
        if (directory / "completion.json").is_file():
            try:
                _, completion = verify_unit_artifacts(output_dir, unit_id)
            except PreflightError:
                pass
            else:
                return {
                    "ok": True,
                    "unit_id": unit_id,
                    "result_sha256": completion["result_sha256"],
                    "recognized_existing_result": True,
                    "recomputed": False,
                }
        atomic_write_json(
            lifecycle_dir(output_dir) / "failures" / f"{unit_id or 'unknown'}.json",
            {
                "ok": False,
                "unit_id": unit_id,
                "worker_id": worker_id,
                "function_call_id": function_call_id,
                "execution_git_sha": execution_git_sha,
                "invocation_id": INVOCATION_ID,
                "error": {"type": type(exc).__name__, "message": str(exc)},
                "failure_class": failure_class(exc),
                "traceback": traceback.format_exc(),
                "automatic_retry": False,
                "failed_at_unix": time.time(),
            },
        )
        raise


def _aggregate(
    payload: dict[str, Any],
    *,
    output_dir: Path,
    execution_git_sha: str,
    commit_volume: Any,
) -> dict[str, Any]:
    from routerinterp.representations.ipr03_r4.benchmark import verify_artifact_seal
    from routerinterp.representations.ipr03_r5.parallel_aggregation import (
        final_aggregation,
    )
    from routerinterp.representations.ipr03_r5.parallel_campaign import scientific_dir

    if (
        payload.get("unit_id") != AGGREGATION_ID
        or payload.get("worker_id") != "final-aggregation"
    ):
        raise PreflightError("final aggregation call has an unexpected identity")
    scientific = scientific_dir(output_dir)
    if (scientific / "artifact_seal.json").is_file():
        verification = verify_artifact_seal(scientific)
        summary = read_json(scientific / "summary.json")
        return {
            **summary,
            "complete": True,
            "artifact_seal_verified": verification["seal_verified"],
            "recognized_existing_aggregation": True,
        }
    try:
        return final_aggregation(output_dir, execution_git_sha=execution_git_sha)
    except Exception as exc:
        atomic_write_json(
            lifecycle_dir(output_dir) / "failures" / f"{AGGREGATION_ID}.json",
            {
                "ok": False,
                "unit_id": AGGREGATION_ID,
                "error": {"type": type(exc).__name__, "message": str(exc)},
                "failure_class": failure_class(exc),
                "traceback": traceback.format_exc(),
                "automatic_retry": False,
            },
        )
        raise
    finally:
        if commit_volume is not None:
            commit_volume()
