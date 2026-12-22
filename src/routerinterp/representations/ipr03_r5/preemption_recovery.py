"""IPR-03-R5.7 recovery of preserved R5.6 results and restart-aware orchestration."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r5.aggregation import frozen_unit_ids
from routerinterp.representations.ipr03_r5.parallel_campaign import (
    CAMPAIGN_ID,
    N_BOOTSTRAP,
    N_PERMUTATIONS,
    N_WORKERS,
    ORCHESTRATOR_CPU,
    ORCHESTRATOR_MEMORY_GIB,
    R54_BINDING_SHA256,
    R54_UNIT_ID,
    R54_UNIT_SHA256,
    SUPPLEMENT_ID,
    WORKER_HOURLY_USD,
    atomic_write_json,
    genuine_probe_problems,
    lifecycle_dir,
    load_completed_unit,
    next_assignments,
    observed_concurrency_limit,
    read_json,
    scientific_dir,
    unit_dir,
)
from routerinterp.representations.ipr03_r5.parallel_orchestration import (
    AGGREGATION_RESERVE_SECONDS,
    BUDGET_STOP_MARGIN_USD,
    HANDOFF_AFTER_SECONDS,
    ORCHESTRATOR_SHUTDOWN_ALLOWANCE_SECONDS,
    POLL_SECONDS,
    WORKER_SHUTDOWN_ALLOWANCE_SECONDS,
    WORKER_STARTUP_ALLOWANCE_SECONDS,
    load_state,
    save_state,
)

TASK_ID = "IPR-03-R5.7"
BASELINE_SHA = "24b10fd777599a95e8c803f9bf4dfa6606e14ed4"
INVOCATION_ID = "IPR-03-R5_7-production-1"
REMOTE_OUTPUT = f"ipr03_r5_7/cpu_statistical_analysis/{CAMPAIGN_ID}"
PRESERVED_SOURCE_INVOCATION = "IPR-03-R5_6-production-1"
PRESERVED_SOURCE_EXECUTION_SHA = "a9e74480180572a8d66b997b278229b6a5bbe069"
PRESERVED_MANIFEST = (
    "execution_records/ipr_03_r5_7/prelaunch/preserved_r5_6_manifest.json"
)
PRESERVED_STATISTICAL_UNITS = 29
PRESERVED_DIRECTORIES = 30
OUTSTANDING_AT_START = 76

R56_SETTLED_USD = 1.71346372
R55_SETTLED_USD = 0.00042182
ORIGINAL_CUMULATIVE_CEILING_USD = 15.0
RECOVERY_CEILING_USD = 13.28611446

NONPREEMPTIBLE_PRICE_MULTIPLIER = 3.0
ORCHESTRATOR_BASE_HOURLY_USD = (
    ORCHESTRATOR_CPU * 0.0000131 + ORCHESTRATOR_MEMORY_GIB * 0.00000222
) * 3600.0
ORCHESTRATOR_HOURLY_USD = ORCHESTRATOR_BASE_HOURLY_USD * NONPREEMPTIBLE_PRICE_MULTIPLIER

AGGREGATION_ID = "__final_aggregation__"
UNRESOLVED_SPAWN_TIMEOUT_SECONDS = 900.0
ASSIGNMENT_WAIT_SECONDS = 300.0

INFRASTRUCTURE_MARKERS = (
    "preemption",
    "preempted",
    "container terminated",
    "outputexpirederror",
    "connection",
    "internalfailure",
    "internal error",
    "runner terminated",
    "worker disappeared",
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def repo_root() -> Path:
    from routerinterp.execution.budget_types import repo_root as root

    return Path(root())


def load_preserved_manifest(root: Path | None = None) -> dict[str, Any]:
    path = Path(root or repo_root()) / PRESERVED_MANIFEST
    if not path.is_file():
        raise PreflightError(f"preserved R5.6 manifest is missing: {path}")
    return read_json(path)


def expected_work_items() -> list[str]:
    return [SUPPLEMENT_ID, *[uid for uid in frozen_unit_ids() if uid != R54_UNIT_ID]]


def verify_preserved_source(root: Path | None = None) -> dict[str, Any]:
    """Verify every archived preserved file against its archived SHA-256 hash."""
    root = Path(root or repo_root())
    manifest = load_preserved_manifest(root)
    archive = root / manifest["archive_manifest"]
    if sha256_file(archive) != manifest["archive_manifest_sha256"]:
        raise PreflightError("archived R5.6 hash manifest changed")
    archived = {item["path"]: item["sha256"] for item in read_json(archive)["files"]}
    problems: list[str] = []
    for item in manifest["files"]:
        source = root / item["source_path"]
        if not source.is_file():
            problems.append(f"missing preserved source {item['source_path']}")
            continue
        digest = sha256_file(source)
        if digest != item["sha256"]:
            problems.append(f"preserved source hash differs: {item['source_path']}")
        if archived.get(item["source_path"]) != item["sha256"]:
            problems.append(
                f"preserved source differs from archived hash: {item['source_path']}"
            )
    units = manifest["preserved_unit_directories"]
    statistical = [uid for uid in units if uid != SUPPLEMENT_ID]
    if (
        len(units) != PRESERVED_DIRECTORIES
        or len(statistical) != PRESERVED_STATISTICAL_UNITS
    ):
        problems.append(
            f"preserved set has {len(statistical)} statistical units "
            f"and {len(units)} directories"
        )
    if SUPPLEMENT_ID not in units or R54_UNIT_ID not in units:
        problems.append("accepted R5.4 unit or its supplement is not preserved")
    if problems:
        raise PreflightError(
            "preserved R5.6 artifacts failed verification: " + "; ".join(problems)
        )
    return {
        "ok": True,
        "n_files": len(manifest["files"]),
        "n_preserved_directories": len(units),
        "n_preserved_statistical_units": len(statistical),
        "supplement_preserved": SUPPLEMENT_ID in units,
        "archive_manifest_sha256": manifest["archive_manifest_sha256"],
    }


def verify_unit_artifacts(
    output_dir: Path,
    unit_id: str,
    *,
    expected_files: dict[str, str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify hash, scientific binding, completion record and genuine probe."""
    binding = R54_BINDING_SHA256
    loaded = load_completed_unit(output_dir, unit_id, binding_sha256=binding)
    if loaded is None:
        raise PreflightError(f"unit {unit_id} has no durable completion record")
    payload, completion = loaded
    directory = unit_dir(output_dir, unit_id)
    if completion.get("status") != "completed" or completion.get("ok") is not True:
        raise PreflightError(f"unit {unit_id} completion record is not successful")
    if completion.get("result_path") != f"scientific/units/{unit_id}/result.json":
        raise PreflightError(f"unit {unit_id} completion record names another result")
    if (
        completion.get("n_bootstrap") != N_BOOTSTRAP
        or completion.get("n_permutations") != N_PERMUTATIONS
    ):
        raise PreflightError(
            f"unit {unit_id} completion record changes statistical settings"
        )
    if unit_id != R54_UNIT_ID and payload.get("binding_sha256") != binding:
        raise PreflightError(f"unit {unit_id} result is bound to another workload")
    if payload.get("ok") is not True:
        raise PreflightError(f"unit {unit_id} result did not succeed")
    if expected_files:
        for name, digest in expected_files.items():
            path = directory / name
            if not path.is_file() or sha256_file(path) != digest:
                raise PreflightError(
                    f"preserved file {unit_id}/{name} differs from archived hash"
                )
    if unit_id == R54_UNIT_ID:
        if sha256_file(directory / "result.json") != R54_UNIT_SHA256:
            raise PreflightError("accepted R5.4 result differs from its accepted hash")
        if completion.get("imported_without_recomputation") is not True:
            raise PreflightError(
                "accepted R5.4 completion does not record import without recomputation"
            )
        if completion.get("invocation_id") != "IPR-03-R5_3-production-1":
            raise PreflightError(
                "accepted R5.4 completion lost its execution provenance"
            )
    else:
        if unit_id == SUPPLEMENT_ID:
            if payload.get("unit_id") != R54_UNIT_ID:
                raise PreflightError("R5.4 supplement names another unit")
            if payload.get("source_checkpoint_sha256") != R54_UNIT_SHA256:
                raise PreflightError(
                    "R5.4 supplement is not bound to the accepted checkpoint"
                )
            if payload.get("accepted_statistics_recomputed") is not False:
                raise PreflightError("R5.4 supplement recomputed accepted statistics")
        elif payload.get("unit_id") != unit_id:
            raise PreflightError(f"unit {unit_id} result names another unit")
        problems = genuine_probe_problems(
            payload.get("genuine_residualized_logistic_probe")
        )
        if problems:
            raise PreflightError(
                f"unit {unit_id} genuine probe is invalid: {'; '.join(problems)}"
            )
    return payload, completion


def preserved_file_expectations(manifest: dict[str, Any]) -> dict[str, dict[str, str]]:
    expected: dict[str, dict[str, str]] = {}
    for item in manifest["files"]:
        rel = item["relative_path"]
        if rel.startswith("scientific/units/"):
            _, _, unit_id, name = rel.split("/", 3)
            expected.setdefault(unit_id, {})[name] = item["sha256"]
    return expected


def import_preserved_results(
    output_dir: Path,
    *,
    root: Path | None = None,
) -> dict[str, Any]:
    """Copy verified preserved artifacts byte-for-byte.

    Repeating the copy after an interruption is safe.
    """
    root = Path(root or repo_root())
    output_dir = Path(output_dir)
    source_check = verify_preserved_source(root)
    manifest = load_preserved_manifest(root)
    copied = 0
    already_present = 0
    for item in manifest["files"]:
        source = root / item["source_path"]
        target = output_dir / item["relative_path"]
        if target.is_file():
            if sha256_file(target) != item["sha256"]:
                raise PreflightError(
                    "existing recovered artifact differs from preserved hash: "
                    f"{item['relative_path']}"
                )
            already_present += 1
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(
            f".{target.name}.{os.getpid()}.{time.time_ns()}.tmp"
        )
        shutil.copyfile(source, temporary)
        if sha256_file(temporary) != item["sha256"]:
            temporary.unlink(missing_ok=True)
            raise PreflightError(
                f"copy of {item['relative_path']} failed hash verification"
            )
        os.replace(temporary, target)
        copied += 1

    expectations = preserved_file_expectations(manifest)
    verified = []
    for unit_id in manifest["preserved_unit_directories"]:
        _, completion = verify_unit_artifacts(
            output_dir, unit_id, expected_files=expectations.get(unit_id)
        )
        verified.append(
            {
                "unit_id": unit_id,
                "result_sha256": completion["result_sha256"],
                "binding_sha256": completion["binding_sha256"],
                "source_invocation_id": completion.get("invocation_id"),
                "source_execution_git_sha": completion.get("execution_git_sha"),
                "completion_status": completion.get("status"),
            }
        )
    identity_path = scientific_dir(output_dir) / "campaign_identity.json"
    identity = read_json(identity_path)
    if (
        identity.get("scientific_binding", {}).get("binding_sha256")
        != R54_BINDING_SHA256
    ):
        raise PreflightError(
            "preserved campaign identity has another scientific binding"
        )
    if identity.get("campaign_id") != CAMPAIGN_ID:
        raise PreflightError("preserved campaign identity names another campaign")
    record = {
        "task": TASK_ID,
        "invocation_id": INVOCATION_ID,
        "source_invocation_id": PRESERVED_SOURCE_INVOCATION,
        "source_execution_git_sha": PRESERVED_SOURCE_EXECUTION_SHA,
        "source_evidence_commit": manifest["source_evidence_commit"],
        "source_check": source_check,
        "copied_files": copied,
        "already_present_files": already_present,
        "verified_units": verified,
        "recomputed_preserved_results": False,
        "campaign_identity_sha256": identity.get("identity_sha256"),
    }
    atomic_write_json(lifecycle_dir(output_dir) / "preserved_import.json", record)
    return record


def durable_results(output_dir: Path) -> dict[str, dict[str, Any]]:
    """Return every verified durable result, independent of orchestration state."""
    output_dir = Path(output_dir)
    results: dict[str, dict[str, Any]] = {}
    manifest = load_preserved_manifest()
    preserved_units = set(manifest["preserved_unit_directories"])
    expectations = preserved_file_expectations(manifest)
    for item in manifest["files"]:
        relative = item["relative_path"]
        if relative.startswith("scientific/units/"):
            continue
        target = output_dir / relative
        if not target.is_file() or sha256_file(target) != item["sha256"]:
            raise PreflightError(
                f"preserved artifact differs from archived hash: {relative}"
            )
    for unit_id in [R54_UNIT_ID, *expected_work_items()]:
        if unit_id in preserved_units:
            directory = unit_dir(output_dir, unit_id)
            for name, digest in expectations.get(unit_id, {}).items():
                path = directory / name
                if not path.is_file() or sha256_file(path) != digest:
                    raise PreflightError(
                        f"preserved file {unit_id}/{name} differs from archived hash"
                    )
        directory = unit_dir(output_dir, unit_id)
        if (
            not (directory / "completion.json").is_file()
            and not (directory / "result.json").is_file()
        ):
            continue
        _, completion = verify_unit_artifacts(output_dir, unit_id)
        results[unit_id] = {
            "result_sha256": completion["result_sha256"],
            "seconds": completion.get("seconds"),
            "worker_id": completion.get("worker_id"),
            "invocation_id": completion.get("invocation_id"),
            "execution_git_sha": completion.get("execution_git_sha"),
        }
    units_root = scientific_dir(output_dir) / "units"
    if units_root.is_dir():
        allowed = {R54_UNIT_ID, *expected_work_items()}
        unexpected = sorted(
            p.name for p in units_root.iterdir() if p.is_dir() and p.name not in allowed
        )
        if unexpected:
            raise PreflightError(f"unexpected unit directories: {unexpected}")
    return results


def outstanding_from_durable_results(output_dir: Path) -> list[str]:
    durable = durable_results(output_dir)
    return [unit_id for unit_id in expected_work_items() if unit_id not in durable]


def assignment_path(output_dir: Path, unit_id: str) -> Path:
    return lifecycle_dir(output_dir) / "assignments" / f"{unit_id}.json"


def claims_dir(output_dir: Path, unit_id: str) -> Path:
    return lifecycle_dir(output_dir) / "worker_claims" / unit_id


def worker_claims(output_dir: Path, unit_id: str) -> list[dict[str, Any]]:
    directory = claims_dir(output_dir, unit_id)
    if not directory.is_dir():
        return []
    return [read_json(path) for path in sorted(directory.glob("*.json"))]


def failure_record(output_dir: Path, unit_id: str) -> dict[str, Any] | None:
    path = lifecycle_dir(output_dir) / "failures" / f"{unit_id}.json"
    return read_json(path) if path.is_file() else None


def classify_failure(error: Any, failure: dict[str, Any] | None) -> str:
    """Separate infrastructure interruptions from scientific computation failures."""
    if failure and failure.get("failure_class") == "scientific":
        return "scientific"
    text = str(error or "").lower()
    if failure:
        text += " " + json.dumps(failure.get("error") or {}).lower()
    if any(marker in text for marker in INFRASTRUCTURE_MARKERS):
        return "infrastructure"
    if failure and failure.get("failure_class") == "infrastructure":
        return "infrastructure"
    return "scientific"


def initial_state(
    output_dir: Path,
    *,
    execution_git_sha: str,
    function_call_id: str | None,
) -> dict[str, Any]:
    durable = durable_results(output_dir)
    outstanding = [uid for uid in expected_work_items() if uid not in durable]
    return {
        "task": TASK_ID,
        "campaign_id": CAMPAIGN_ID,
        "invocation_id": INVOCATION_ID,
        "execution_git_sha": execution_git_sha,
        "binding_sha256": R54_BINDING_SHA256,
        "preserved_source_invocation_id": PRESERVED_SOURCE_INVOCATION,
        "preserved_source_execution_git_sha": PRESERVED_SOURCE_EXECUTION_SHA,
        "preserved_unit_ids": sorted(durable),
        "status": "running",
        "phase": "parallel",
        "pilot_complete": True,
        "pilot_repeated": False,
        "generation": 0,
        "owner_generation": 0,
        "owner_function_call_id": function_call_id,
        "configured_concurrency": N_WORKERS,
        "pending": outstanding,
        "active": {},
        "completed": {uid: durable[uid] for uid in durable if uid != R54_UNIT_ID},
        "accepted_r54_unit": durable.get(R54_UNIT_ID),
        "failed": {},
        "infrastructure_interruptions": [],
        "assignments": [],
        "orchestrators": [
            {
                "generation": 0,
                "function_call_id": function_call_id,
                "started_at_unix": time.time(),
            }
        ],
        "orchestrator_restarts": [],
        "worker_calls_started": 0,
        "worker_container_seconds": 0.0,
        "orchestrator_seconds": 0.0,
        "max_active_workers": 0,
        "seconds_per_unit_estimate": 650.0746792340001,
        "stop_reason": None,
        "automatic_retries": 0,
        "scientific_failure_retries": 0,
        "ceiling_usd": RECOVERY_CEILING_USD,
        "reservation_usd": RECOVERY_CEILING_USD,
        "orchestrator_price_multiplier": NONPREEMPTIBLE_PRICE_MULTIPLIER,
        "started_at_unix": time.time(),
    }


def initialize_or_resume(
    output_dir: Path,
    *,
    execution_git_sha: str,
    generation: int,
    function_call_id: str | None,
    root: Path | None = None,
    bind: Callable[[int], None] | None = None,
) -> dict[str, Any]:
    """Create campaign state once, or resume it after a restart."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    state = load_state(output_dir)
    if generation == 0 and state is None:
        import_preserved_results(output_dir, root=root)
        if bind is not None:
            bind(0)
        state = initial_state(
            output_dir,
            execution_git_sha=execution_git_sha,
            function_call_id=function_call_id,
        )
        if len(state["pending"]) != OUTSTANDING_AT_START:
            raise PreflightError(
                f"durable results leave {len(state['pending'])} outstanding units; "
                f"expected {OUTSTANDING_AT_START}"
            )
        save_state(output_dir, state)
        return {**state, "initialization": "created"}
    if state is None:
        raise PreflightError("successor orchestrator found no campaign state")
    if state.get("invocation_id") != INVOCATION_ID:
        raise PreflightError("campaign state belongs to another invocation")
    if state.get("execution_git_sha") != execution_git_sha:
        raise PreflightError("orchestrator execution SHA differs from campaign SHA")
    if generation == 0:
        if int(state.get("owner_generation", 0)) != 0:
            return {**state, "initialization": "ownership_transferred", "resume": False}
        state.setdefault("orchestrator_restarts", []).append(
            {
                "generation": 0,
                "function_call_id": function_call_id,
                "restarted_at_unix": time.time(),
                "reason": (
                    "generation-0 orchestrator re-entered existing campaign state"
                ),
            }
        )
        for item in state.get("orchestrators") or []:
            if int(item.get("generation", -1)) == 0:
                item.setdefault("restarts", 0)
                item["restarts"] += 1
        save_state(output_dir, state)
        return {**state, "initialization": "resumed_after_restart", "resume": True}
    return {**state, "initialization": "successor", "resume": True}


def accrued_cost(state: dict[str, Any], *, now: float | None = None) -> float:
    now = time.time() if now is None else now
    worker_seconds = float(state.get("worker_container_seconds", 0.0))
    for item in (state.get("active") or {}).values():
        worker_seconds += max(0.0, now - float(item["assigned_at_unix"]))
    aggregation_call = state.get("aggregation_call")
    if aggregation_call:
        worker_seconds += max(0.0, now - float(aggregation_call["assigned_at_unix"]))
    calls_started = int(state.get("worker_calls_started", 0))
    worker_seconds += calls_started * (
        WORKER_STARTUP_ALLOWANCE_SECONDS + WORKER_SHUTDOWN_ALLOWANCE_SECONDS
    )
    orchestrator_seconds = 0.0
    recorded = state.get("orchestrators") or []
    restarts = len(state.get("orchestrator_restarts") or [])
    for index, item in enumerate(recorded):
        start = item.get("started_at_unix", item.get("spawned_at_unix"))
        if start is None:
            continue
        end = item.get("finished_at_unix")
        if end is None:
            if int(item.get("generation", -1)) < int(state.get("owner_generation", 0)):
                later = [
                    other.get("started_at_unix", other.get("spawned_at_unix"))
                    for other in recorded[index + 1 :]
                ]
                later = [value for value in later if value is not None]
                end = (
                    min(later) if later else now
                ) + ORCHESTRATOR_SHUTDOWN_ALLOWANCE_SECONDS
            else:
                end = now
        orchestrator_seconds += max(0.0, float(end) - float(start))
    orchestrator_seconds += (
        max(1, len(recorded)) + restarts
    ) * ORCHESTRATOR_SHUTDOWN_ALLOWANCE_SECONDS
    state["cost_components"] = {
        "worker_seconds_including_startup_and_shutdown": worker_seconds,
        "orchestrator_seconds_including_overlap_restart_and_shutdown": (
            orchestrator_seconds
        ),
        "orchestrator_price_multiplier": NONPREEMPTIBLE_PRICE_MULTIPLIER,
        "orchestrator_hourly_usd": ORCHESTRATOR_HOURLY_USD,
        "worker_hourly_usd": WORKER_HOURLY_USD,
        "worker_calls_started": calls_started,
    }
    return (
        worker_seconds / 3600.0 * WORKER_HOURLY_USD
        + orchestrator_seconds / 3600.0 * ORCHESTRATOR_HOURLY_USD
    )


def project_cost(
    *,
    outstanding_units: int,
    seconds_per_unit: float,
    elapsed_cost_usd: float,
) -> dict[str, Any]:
    worker_seconds = int(outstanding_units) * float(seconds_per_unit)
    wall = worker_seconds / N_WORKERS + AGGREGATION_RESERVE_SECONDS
    worker_cost = worker_seconds / 3600.0 * WORKER_HOURLY_USD
    orchestration_cost = (
        wall / 3600.0 * ORCHESTRATOR_HOURLY_USD
        + AGGREGATION_RESERVE_SECONDS / 3600.0 * WORKER_HOURLY_USD
    )
    total = float(elapsed_cost_usd) + worker_cost + orchestration_cost
    return {
        "outstanding_units": int(outstanding_units),
        "seconds_per_unit": float(seconds_per_unit),
        "concurrency": N_WORKERS,
        "projected_remaining_wall_seconds": wall,
        "projected_remaining_worker_cost_usd": worker_cost,
        "projected_remaining_orchestration_cost_usd": orchestration_cost,
        "orchestrator_price_multiplier": NONPREEMPTIBLE_PRICE_MULTIPLIER,
        "elapsed_cost_usd": float(elapsed_cost_usd),
        "projected_campaign_cost_usd": total,
        "ceiling_usd": RECOVERY_CEILING_USD,
        "within_ceiling": total <= RECOVERY_CEILING_USD,
    }


def _stop(state: dict[str, Any], status: str, reason: str) -> None:
    if state["status"] == "running":
        state["status"] = status
        state["stop_reason"] = reason


def reconcile(
    output_dir: Path,
    state: dict[str, Any],
    *,
    poll_worker: Callable[[str], tuple[str, Any]],
    now: float,
) -> None:
    """Reconcile durable results, assignments and worker calls before scheduling."""
    try:
        durable = durable_results(output_dir)
    except PreflightError as exc:
        _stop(
            state,
            "stopped_checkpoint_corruption",
            f"checkpoint integrity failure: {exc}",
        )
        return

    for unit_id, record in durable.items():
        if unit_id == R54_UNIT_ID:
            state["accepted_r54_unit"] = record
            continue
        state["completed"][unit_id] = record
    state["pending"] = [
        uid
        for uid in expected_work_items()
        if uid not in durable and uid not in state["failed"]
    ]

    # Reconstruct assignments that workers recorded before the orchestrator
    # persisted them, including interruption between worker creation and
    # assignment persistence.
    known = set()
    assignments_root = lifecycle_dir(output_dir) / "assignments"
    if assignments_root.is_dir():
        known = {path.stem for path in assignments_root.glob("*.json")}
    claims_root = lifecycle_dir(output_dir) / "worker_claims"
    if claims_root.is_dir():
        for directory in sorted(claims_root.iterdir()):
            if not directory.is_dir() or directory.name in known:
                continue
            claims = worker_claims(output_dir, directory.name)
            if not claims:
                continue
            claim = claims[0]
            recovered = {
                "unit_id": directory.name,
                "worker_id": claim.get("worker_id"),
                "assigned_at_unix": claim.get("started_at_unix", now),
                "generation": claim.get("generation"),
                "execution_git_sha": state["execution_git_sha"],
                "function_call_id": claim.get("function_call_id"),
                "stage": "recovered_from_worker_claim",
                "kind": claim.get("kind", "unit"),
            }
            atomic_write_json(assignment_path(output_dir, directory.name), recovered)
            state.setdefault("recovered_assignments", []).append(directory.name)
            known.add(directory.name)

    for unit_id in sorted(known):
        assignment = read_json(assignment_path(output_dir, unit_id))
        if assignment.get("invocation_id") not in (None, INVOCATION_ID):
            continue
        claims = [
            claim
            for claim in worker_claims(output_dir, unit_id)
            if claim.get("worker_id") == assignment.get("worker_id")
        ]
        call_ids = sorted(
            {
                str(c.get("function_call_id"))
                for c in claims
                if c.get("function_call_id")
            }
        )
        if len(call_ids) > 1:
            _stop(
                state,
                "stopped_duplicate_assignment",
                f"unit {unit_id} was started by multiple function calls: {call_ids}",
            )
            continue
        if not assignment.get("function_call_id") and call_ids:
            assignment["function_call_id"] = call_ids[0]
            assignment["stage"] = "call_id_recovered_from_worker_claim"
            atomic_write_json(assignment_path(output_dir, unit_id), assignment)

        if unit_id == AGGREGATION_ID:
            if state.get("aggregation", {}).get("complete"):
                continue
            if assignment.get("stage") == "intent_persisted":
                state["aggregation_intent"] = assignment
                continue
            state["aggregation_call"] = {
                **assignment,
                "function_call_id": assignment.get("function_call_id"),
            }
            continue

        if unit_id in durable:
            if unit_id in state["active"]:
                item = state["active"].pop(unit_id)
                state.setdefault("finished_calls", {})[unit_id] = {
                    **item,
                    "recognized_from_durable_result": True,
                }
            if unit_id in state["pending"]:
                state["pending"].remove(unit_id)
            continue

        failure = failure_record(output_dir, unit_id)
        if failure and failure.get("worker_id") == assignment.get("worker_id"):
            kind = classify_failure(None, failure)
            if kind == "scientific":
                state["failed"][unit_id] = {
                    **assignment,
                    "error": failure.get("error"),
                    "failure_class": "scientific",
                    "automatic_retry": False,
                }
                _stop(
                    state,
                    "stopped_worker_failure",
                    f"scientific computation failure for {unit_id}",
                )
                state["active"].pop(unit_id, None)
                if unit_id in state["pending"]:
                    state["pending"].remove(unit_id)
                continue

        if assignment.get("stage") == "intent_persisted" and not claims:
            # Persisted before any spawn attempt. Scheduling may spawn it once.
            state.setdefault("unspawned_intents", {})[unit_id] = assignment
            state["active"].pop(unit_id, None)
            continue
        state.setdefault("unspawned_intents", {}).pop(unit_id, None)

        if unit_id in state["pending"]:
            state["pending"].remove(unit_id)
        active = state["active"].get(unit_id, dict(assignment))
        active.update({k: v for k, v in assignment.items() if v is not None})
        state["active"][unit_id] = active

        call_id = active.get("function_call_id")
        if not call_id:
            age = now - float(
                active.get("spawn_attempted_at_unix")
                or active.get("assigned_at_unix")
                or now
            )
            active["unresolved_spawn"] = True
            if age > UNRESOLVED_SPAWN_TIMEOUT_SECONDS:
                state["infrastructure_interruptions"].append(
                    {
                        "unit_id": unit_id,
                        "failure_class": "infrastructure",
                        "reason": (
                            "spawn attempt has no function call identity "
                            "or worker claim"
                        ),
                        "automatic_retry": False,
                    }
                )
                _stop(
                    state,
                    "stopped_orchestration_failure",
                    f"unresolved worker creation for {unit_id}; "
                    "duplicate scheduling refused",
                )
            continue
        active.pop("unresolved_spawn", None)
        status, value = poll_worker(str(call_id))
        if status == "pending":
            continue
        duration = max(0.0, now - float(active.get("assigned_at_unix") or now))
        if unit_id not in state.get("accounted_calls", []):
            state["worker_container_seconds"] = (
                float(state.get("worker_container_seconds", 0.0)) + duration
            )
            state.setdefault("accounted_calls", []).append(unit_id)
        # A result may have become durable while the call was polled.
        if (unit_dir(output_dir, unit_id) / "completion.json").is_file():
            try:
                verify_unit_artifacts(output_dir, unit_id)
            except PreflightError as exc:
                _stop(
                    state,
                    "stopped_checkpoint_corruption",
                    f"checkpoint integrity failure: {exc}",
                )
                continue
            state.setdefault("finished_calls", {})[unit_id] = {
                **active,
                "recognized_from_durable_result": True,
                "call_status": status,
            }
            state["active"].pop(unit_id, None)
            continue
        kind = classify_failure(value, failure)
        if status == "done":
            kind = "scientific"
            value = "worker returned without a durable completion record"
        if kind == "infrastructure":
            state["infrastructure_interruptions"].append(
                {
                    "unit_id": unit_id,
                    "function_call_id": call_id,
                    "failure_class": "infrastructure",
                    "error": str(value),
                    "automatic_retry": False,
                }
            )
            _stop(
                state,
                "stopped_infrastructure_interruption",
                f"infrastructure interruption for {unit_id} "
                f"without a durable result: {value}",
            )
        else:
            state["failed"][unit_id] = {
                **active,
                "error": str(value),
                "failure_class": "scientific",
                "automatic_retry": False,
            }
            _stop(
                state,
                "stopped_worker_failure",
                f"worker failure for {unit_id}: {value}",
            )
        state["active"].pop(unit_id, None)


def run_orchestration(
    output_dir: Path,
    state: dict[str, Any],
    *,
    spawn_worker: Callable[[dict[str, Any]], str],
    poll_worker: Callable[[str], tuple[str, Any]],
    spawn_successor: Callable[[dict[str, Any]], str],
    reload_volume: Callable[[], None],
    commit_volume: Callable[[], None],
    generation_started: float,
    cancel_worker: Callable[[str], None] | None = None,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
    handoff_after_seconds: float = HANDOFF_AFTER_SECONDS,
    caller_generation: int = 0,
    aggregation_complete: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    generation = int(caller_generation)
    if int(state.get("owner_generation", generation)) != generation:
        raise PreflightError("orchestrator generation does not own the campaign")

    def persist() -> None:
        state["outstanding_unit_ids"] = list(state["pending"]) + list(state["active"])
        save_state(output_dir, state)
        commit_volume()

    def record_spawn(
        unit_id: str, assignment: dict[str, Any], item: dict[str, Any]
    ) -> None:
        path = assignment_path(output_dir, unit_id)
        assignment = {
            **assignment,
            "invocation_id": INVOCATION_ID,
            "stage": "spawn_attempted",
            "spawn_attempted_at_unix": clock(),
        }
        atomic_write_json(path, assignment)
        commit_volume()
        try:
            call_id = spawn_worker({**item, "invocation_id": INVOCATION_ID})
        except Exception as exc:  # noqa: BLE001
            assignment["stage"] = "spawn_failed"
            assignment["spawn_error"] = f"{type(exc).__name__}: {exc}"
            atomic_write_json(path, assignment)
            _stop(
                state,
                "stopped_orchestration_failure",
                f"worker spawn failed for {unit_id}: {exc}",
            )
            return
        current = read_json(path) if path.is_file() else assignment
        current["function_call_id"] = call_id
        current["stage"] = "spawned"
        atomic_write_json(path, current)
        state["worker_calls_started"] = int(state.get("worker_calls_started", 0)) + 1
        if unit_id == AGGREGATION_ID:
            state["aggregation_call"] = dict(current)
            state.pop("aggregation_intent", None)
        else:
            state["assignments"].append(dict(current))
            state["active"][unit_id] = dict(current)
            if unit_id in state["pending"]:
                state["pending"].remove(unit_id)
            state.setdefault("unspawned_intents", {}).pop(unit_id, None)
        commit_volume()

    while True:
        reload_volume()
        latest = load_state(output_dir)
        if (
            latest is not None
            and int(latest.get("owner_generation", generation)) != generation
        ):
            return {**latest, "ownership_lost": True}
        reconcile(output_dir, state, poll_worker=poll_worker, now=clock())

        durations = [
            float(item["seconds"])
            for uid, item in state["completed"].items()
            if item.get("seconds") and not str(uid).startswith("supplement__")
        ]
        if durations:
            state["seconds_per_unit_estimate"] = max(durations)
            state["seconds_per_unit_mean"] = sum(durations) / len(durations)

        live_cost = accrued_cost(state, now=clock())
        state["accrued_cost_estimate_usd"] = live_cost
        if (
            state["status"] == "running"
            and live_cost >= RECOVERY_CEILING_USD - BUDGET_STOP_MARGIN_USD
        ):
            _stop(
                state,
                "stopped_budget",
                f"accrued cost estimate ${live_cost:.6f} reached the "
                f"cancellation threshold below ${RECOVERY_CEILING_USD}",
            )
            cancelled = []
            calls = [item.get("function_call_id") for item in state["active"].values()]
            if state.get("aggregation_call"):
                calls.append(state["aggregation_call"].get("function_call_id"))
            for call_id in calls:
                if call_id and cancel_worker is not None:
                    try:
                        cancel_worker(str(call_id))
                        cancelled.append(call_id)
                    except Exception as exc:  # noqa: BLE001
                        state.setdefault("cancellation_errors", []).append(
                            f"{call_id}: {exc}"
                        )
            state["budget_cancelled_calls"] = cancelled

        if state["status"] != "running":
            for unit_id, item in list(state["active"].items()):
                call_id = item.get("function_call_id")
                if not call_id:
                    age = clock() - float(
                        item.get("spawn_attempted_at_unix")
                        or item.get("assigned_at_unix")
                        or clock()
                    )
                    if age > UNRESOLVED_SPAWN_TIMEOUT_SECONDS:
                        state["active"].pop(unit_id, None)
                elif poll_worker(str(call_id))[0] != "pending":
                    state["active"].pop(unit_id, None)
            if state["active"]:
                persist()
                sleep(POLL_SECONDS)
                continue
            persist()
            return state

        if (
            not state["pending"]
            and not state["active"]
            and not state.get("unspawned_intents")
        ):
            seal_done = aggregation_complete() if aggregation_complete else False
            if state.get("aggregation", {}).get("complete") or seal_done:
                state["aggregation"] = {
                    **(state.get("aggregation") or {}),
                    "complete": True,
                }
                state["status"] = "complete"
                persist()
                return state
            call = state.get("aggregation_call")
            intent = state.get("aggregation_intent")
            if call is None and intent is None:
                cost = accrued_cost(state, now=clock())
                if (
                    cost + AGGREGATION_RESERVE_SECONDS / 3600.0 * WORKER_HOURLY_USD
                    > RECOVERY_CEILING_USD
                ):
                    _stop(
                        state,
                        "stopped_budget",
                        "remaining budget cannot cover final aggregation",
                    )
                    persist()
                    return state
                intent = {
                    "unit_id": AGGREGATION_ID,
                    "worker_id": "final-aggregation",
                    "kind": "final_aggregation",
                    "assigned_at_unix": clock(),
                    "generation": generation,
                    "execution_git_sha": state["execution_git_sha"],
                    "invocation_id": INVOCATION_ID,
                    "stage": "intent_persisted",
                }
                atomic_write_json(assignment_path(output_dir, AGGREGATION_ID), intent)
                commit_volume()
                record_spawn(
                    AGGREGATION_ID,
                    intent,
                    {
                        "unit_id": AGGREGATION_ID,
                        "worker_id": "final-aggregation",
                        "kind": "final_aggregation",
                    },
                )
            elif call is None and intent is not None:
                record_spawn(
                    AGGREGATION_ID,
                    intent,
                    {
                        "unit_id": AGGREGATION_ID,
                        "worker_id": "final-aggregation",
                        "kind": "final_aggregation",
                    },
                )
            elif call is not None and call.get("function_call_id"):
                status, value = poll_worker(str(call["function_call_id"]))
                if status != "pending":
                    state["worker_container_seconds"] += max(
                        0.0, clock() - float(call["assigned_at_unix"])
                    )
                    if aggregation_complete and aggregation_complete():
                        state["aggregation"] = (
                            value if isinstance(value, dict) else {"complete": True}
                        )
                        state["aggregation"]["complete"] = True
                        state["status"] = "complete"
                    elif status == "failed" or not (
                        isinstance(value, dict) and value.get("complete")
                    ):
                        kind = classify_failure(
                            value, failure_record(output_dir, AGGREGATION_ID)
                        )
                        _stop(
                            state,
                            "stopped_infrastructure_interruption"
                            if kind == "infrastructure"
                            else "stopped_aggregation_failure",
                            f"final aggregation failed ({kind}): {value}",
                        )
                    else:
                        state["aggregation"] = value
                        state["status"] = "complete"
                    state["aggregation_call_finished"] = state.pop("aggregation_call")
            persist()
            if state["status"] != "running":
                return state
            sleep(POLL_SECONDS)
            continue

        cost = accrued_cost(state, now=clock())
        outstanding = len(state["pending"]) + len(state["active"])
        state["projection"] = project_cost(
            outstanding_units=outstanding,
            seconds_per_unit=float(state["seconds_per_unit_estimate"]),
            elapsed_cost_usd=cost,
        )
        concurrency = observed_concurrency_limit(
            configured=N_WORKERS,
            remaining_budget_usd=RECOVERY_CEILING_USD - cost,
            seconds_per_unit=float(state["seconds_per_unit_estimate"]),
        )
        state["allocation_concurrency"] = concurrency
        if concurrency == 0 and not state["active"] and state["pending"]:
            _stop(
                state,
                "stopped_budget",
                "remaining budget cannot cover another statistical unit",
            )
            persist()
            return state

        if clock() - generation_started >= handoff_after_seconds:
            next_generation = generation + 1
            state["handoff_in_progress"] = next_generation
            persist()
            try:
                successor = spawn_successor(
                    {"generation": next_generation, "handoff_from": generation}
                )
            except Exception as exc:  # noqa: BLE001
                state["handoff_in_progress"] = None
                _stop(
                    state,
                    "stopped_orchestration_failure",
                    f"orchestrator handoff failed: {exc}",
                )
                persist()
                return state
            state["orchestrators"].append(
                {
                    "generation": next_generation,
                    "function_call_id": successor,
                    "handoff_from": generation,
                    "spawned_at_unix": clock(),
                    "started_at_unix": clock(),
                }
            )
            state["owner_generation"] = next_generation
            state["generation"] = next_generation
            state["handoff_in_progress"] = None
            persist()
            return {**state, "handed_off": True}

        intents = state.get("unspawned_intents") or {}
        for unit_id, intent in list(intents.items()):
            if len(state["active"]) >= concurrency:
                break
            record_spawn(
                unit_id,
                intent,
                {"unit_id": unit_id, "worker_id": intent["worker_id"], "kind": "unit"},
            )

        occupied = len(state["active"])
        for unit_id in next_assignments(
            pending=[
                uid
                for uid in state["pending"]
                if not assignment_path(output_dir, uid).is_file()
            ],
            active_count=occupied,
            concurrency=concurrency,
        ):
            worker_id = f"r57-worker-{len(state['assignments']):04d}-{unit_id}"
            assignment = {
                "unit_id": unit_id,
                "worker_id": worker_id,
                "assigned_at_unix": clock(),
                "generation": generation,
                "execution_git_sha": state["execution_git_sha"],
                "invocation_id": INVOCATION_ID,
                "stage": "intent_persisted",
                "kind": "unit",
            }
            atomic_write_json(assignment_path(output_dir, unit_id), assignment)
            commit_volume()
            record_spawn(
                unit_id,
                assignment,
                {"unit_id": unit_id, "worker_id": worker_id, "kind": "unit"},
            )
            if state["status"] != "running":
                break
        state["max_active_workers"] = max(
            int(state.get("max_active_workers", 0)), len(state["active"])
        )
        persist()
        if state["status"] != "running":
            continue
        sleep(POLL_SECONDS)
