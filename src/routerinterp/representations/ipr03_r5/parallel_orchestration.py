"""Modal-side orchestration state for the parallel production campaign."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r5.parallel_campaign import (
    CAMPAIGN_CEILING_USD,
    CAMPAIGN_ID,
    INVOCATION_ID,
    N_WORKERS,
    ORCHESTRATOR_HOURLY_USD,
    PILOT_CONCURRENCY,
    R54_UNIT_SECONDS,
    R54_UNIT_SHA256,
    SUPPLEMENT_ID,
    WORKER_HOURLY_USD,
    atomic_write_json,
    genuine_probe_problems,
    lifecycle_dir,
    load_completed_unit,
    next_assignments,
    observed_concurrency_limit,
    pilot_work_items,
    project_campaign_cost,
    read_json,
    work_items,
)

STATE_FILE = "campaign_state.json"
HANDOFF_AFTER_SECONDS = 6300.0
POLL_SECONDS = 15.0
BUDGET_STOP_MARGIN_USD = 0.25
WORKER_STARTUP_ALLOWANCE_SECONDS = 120.0
WORKER_SHUTDOWN_ALLOWANCE_SECONDS = 60.0
ORCHESTRATOR_SHUTDOWN_ALLOWANCE_SECONDS = 60.0
AGGREGATION_RESERVE_SECONDS = 900.0


def state_path(output_dir: Path) -> Path:
    return lifecycle_dir(output_dir) / "orchestration" / STATE_FILE


def load_state(output_dir: Path) -> dict[str, Any] | None:
    path = state_path(output_dir)
    if not path.is_file():
        return None
    return read_json(path)


def save_state(output_dir: Path, state: dict[str, Any]) -> None:
    state["updated_at_unix"] = time.time()
    atomic_write_json(state_path(output_dir), state)
    atomic_write_json(
        lifecycle_dir(output_dir)
        / "orchestration"
        / "history"
        / f"{time.time_ns()}.json",
        state,
    )


def initial_state(*, execution_git_sha: str, binding_sha256: str) -> dict[str, Any]:
    return {
        "task": "IPR-03-R5.6",
        "pilot_unit_ids": pilot_work_items(),
        "pilot_complete": False,
        "phase": "pilot",
        "worker_calls_started": 0,
        "campaign_id": CAMPAIGN_ID,
        "invocation_id": INVOCATION_ID,
        "execution_git_sha": execution_git_sha,
        "binding_sha256": binding_sha256,
        "status": "running",
        "generation": 0,
        "owner_generation": 0,
        "configured_concurrency": N_WORKERS,
        "pending": work_items(),
        "active": {},
        "completed": {},
        "failed": {},
        "assignments": [],
        "orchestrators": [],
        "worker_container_seconds": 0.0,
        "orchestrator_seconds": 0.0,
        "max_active_workers": 0,
        "seconds_per_unit_estimate": R54_UNIT_SECONDS,
        "stop_reason": None,
        "automatic_retries": 0,
        "ceiling_usd": CAMPAIGN_CEILING_USD,
        "reservation_usd": CAMPAIGN_CEILING_USD,
        "started_at_unix": time.time(),
    }


def accrued_cost(state: dict[str, Any], *, now: float | None = None) -> float:
    """Estimate cumulative cost, including every billable overhead component.

    Included: finished worker calls, active worker calls from assignment time
    (which includes container startup), the active final-aggregation call,
    startup and shutdown allowances for every worker call, every orchestrator
    generation including overlap during handoff, and orchestrator shutdown.
    """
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
    for index, item in enumerate(recorded):
        start = item.get("started_at_unix", item.get("spawned_at_unix"))
        if start is None:
            continue
        end = item.get("finished_at_unix")
        if end is None:
            if int(item.get("generation", -1)) < int(state.get("owner_generation", 0)):
                # A predecessor finishes shortly after transferring ownership.
                later = [
                    other.get("started_at_unix", other.get("spawned_at_unix"))
                    for other in recorded[index + 1 :]
                ]
                later = [value for value in later if value is not None]
                end = min(later) if later else now
                end = float(end) + ORCHESTRATOR_SHUTDOWN_ALLOWANCE_SECONDS
            else:
                end = now
        orchestrator_seconds += max(0.0, float(end) - float(start))
    if not recorded:
        orchestrator_seconds = float(state.get("orchestrator_seconds", 0.0))
    orchestrator_seconds += max(1, len(recorded)) * (
        ORCHESTRATOR_SHUTDOWN_ALLOWANCE_SECONDS
    )
    state["cost_components"] = {
        "worker_seconds_including_startup_and_shutdown": worker_seconds,
        "orchestrator_seconds_including_overlap_and_shutdown": orchestrator_seconds,
        "worker_calls_started": calls_started,
    }
    return (
        worker_seconds / 3600.0 * WORKER_HOURLY_USD
        + orchestrator_seconds / 3600.0 * ORCHESTRATOR_HOURLY_USD
    )


def pilot_validation(output_dir: Path, state: dict[str, Any]) -> list[str]:
    """Check that both pilot results are durable, hash-bound and valid."""
    problems: list[str] = []
    for unit_id in state.get("pilot_unit_ids") or pilot_work_items():
        if unit_id not in state["completed"]:
            problems.append(f"pilot item {unit_id} is incomplete")
            continue
        loaded = load_completed_unit(
            output_dir, unit_id, binding_sha256=state["binding_sha256"]
        )
        if loaded is None:
            problems.append(f"pilot item {unit_id} has no durable result")
            continue
        payload, completion = loaded
        if completion.get("result_sha256") != state["completed"][unit_id].get(
            "result_sha256"
        ):
            problems.append(f"pilot item {unit_id} hash differs from orchestration")
        if payload.get("ok") is not True:
            problems.append(f"pilot item {unit_id} did not succeed")
        probe = payload.get("genuine_residualized_logistic_probe")
        for problem in genuine_probe_problems(probe):
            problems.append(f"pilot item {unit_id}: {problem}")
        if unit_id == SUPPLEMENT_ID and (
            payload.get("accepted_statistics_recomputed") is not False
            or payload.get("source_checkpoint_sha256") != R54_UNIT_SHA256
        ):
            problems.append("R5.4 supplement is not bound to the accepted checkpoint")
    return problems


def refresh_completed(output_dir: Path, state: dict[str, Any]) -> None:
    binding = state["binding_sha256"]
    for unit_id in list(state["pending"]) + list(state["active"]):
        if unit_id in state["completed"]:
            continue
        loaded = load_completed_unit(output_dir, unit_id, binding_sha256=binding)
        if loaded is not None:
            _, completion = loaded
            if not completion.get("ok"):
                raise PreflightError(f"completed unit {unit_id} is not successful")
            state["completed"][unit_id] = {
                "result_sha256": completion["result_sha256"],
                "seconds": completion.get("seconds"),
                "worker_id": completion.get("worker_id"),
            }
            if unit_id in state["pending"]:
                state["pending"].remove(unit_id)


def update_runtime_estimate(state: dict[str, Any]) -> None:
    durations = [
        float(item["seconds"])
        for unit_id, item in state["completed"].items()
        if item.get("seconds") and not str(unit_id).startswith("supplement__")
    ]
    if durations:
        state["seconds_per_unit_estimate"] = max(durations)
        state["seconds_per_unit_mean"] = sum(durations) / len(durations)
        state["n_timed_units"] = len(durations)


def run_orchestration(
    output_dir: Path,
    state: dict[str, Any],
    *,
    spawn_worker: Callable[[dict[str, Any]], str],
    poll_worker: Callable[[str], tuple[str, Any]],
    spawn_successor: Callable[[dict[str, Any]], str],
    reload_volume: Callable[[], None],
    commit_volume: Callable[[], None],
    aggregate: Callable[[], dict[str, Any]],
    generation_started: float,
    cancel_worker: Callable[[str], None] | None = None,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
    handoff_after_seconds: float = HANDOFF_AFTER_SECONDS,
    caller_generation: int | None = None,
) -> dict[str, Any]:
    """Schedule units dynamically until completion, failure, budget stop or handoff."""
    output_dir = Path(output_dir)
    generation = (
        int(state["generation"])
        if caller_generation is None
        else int(caller_generation)
    )
    if int(state.get("owner_generation", generation)) != generation:
        raise PreflightError("orchestrator generation does not own the campaign")
    last_tick = clock()

    def account_orchestrator() -> None:
        nonlocal last_tick
        now = clock()
        state["orchestrator_seconds"] = float(
            state.get("orchestrator_seconds", 0.0)
        ) + max(0.0, now - last_tick)
        last_tick = now

    while True:
        reload_volume()
        account_orchestrator()
        try:
            refresh_completed(output_dir, state)
        except PreflightError as exc:
            if state["status"] == "running":
                state["status"] = "stopped_checkpoint_corruption"
                state["stop_reason"] = f"checkpoint integrity failure: {exc}"
            if not state["active"]:
                state["outstanding_unit_ids"] = list(state["pending"]) + list(
                    state["active"]
                )
                save_state(output_dir, state)
                commit_volume()
                return state
        update_runtime_estimate(state)

        live_cost = accrued_cost(state, now=clock())
        if (
            state["status"] == "running"
            and live_cost >= CAMPAIGN_CEILING_USD - BUDGET_STOP_MARGIN_USD
        ):
            state["status"] = "stopped_budget"
            state["stop_reason"] = (
                f"accrued cost estimate ${live_cost:.6f} reached the "
                f"cancellation threshold below the ${CAMPAIGN_CEILING_USD} ceiling"
            )
            cancelled = []
            calls = [item["function_call_id"] for item in state["active"].values()]
            if state.get("aggregation_call"):
                calls.append(state["aggregation_call"]["function_call_id"])
            for call_id in calls:
                if cancel_worker is not None:
                    try:
                        cancel_worker(call_id)
                        cancelled.append(call_id)
                    except Exception as exc:  # noqa: BLE001
                        state.setdefault("cancellation_errors", []).append(
                            f"{call_id}: {type(exc).__name__}: {exc}"
                        )
            state["budget_cancelled_calls"] = cancelled
            state["budget_cancellation"] = True
            state["outstanding_unit_ids"] = list(state["pending"]) + list(
                state["active"]
            )

        finished: list[str] = []
        for unit_id, item in list(state["active"].items()):
            status, value = poll_worker(item["function_call_id"])
            if status == "pending":
                continue
            duration = max(0.0, clock() - float(item["assigned_at_unix"]))
            state["worker_container_seconds"] = (
                float(state.get("worker_container_seconds", 0.0)) + duration
            )
            item["finished_at_unix"] = clock()
            item["container_seconds"] = duration
            finished.append(unit_id)
            if status == "failed" and state.get("budget_cancellation"):
                state["failed"][unit_id] = {
                    **item,
                    "error": str(value),
                    "cancelled_for_budget": True,
                    "automatic_retry": False,
                }
            elif status == "failed":
                state["failed"][unit_id] = {
                    **item,
                    "error": str(value),
                    "automatic_retry": False,
                }
                state["status"] = "stopped_worker_failure"
                state["stop_reason"] = f"worker failure for {unit_id}: {value}"
            elif unit_id not in state["completed"]:
                reload_volume()
                refresh_completed(output_dir, state)
                if unit_id not in state["completed"]:
                    state["failed"][unit_id] = {
                        **item,
                        "error": "worker returned without a durable completion record",
                        "automatic_retry": False,
                    }
                    state["status"] = "stopped_checkpoint_corruption"
                    state["stop_reason"] = (
                        f"unit {unit_id} returned without a verified completion record"
                    )
            else:
                item["result"] = value
                state.setdefault("finished_calls", {})[unit_id] = item
        for unit_id in finished:
            state["active"].pop(unit_id, None)

        if state["status"] != "running":
            for unit_id, item in list(state["active"].items()):
                status, _ = poll_worker(item["function_call_id"])
                if status != "pending":
                    state["worker_container_seconds"] += max(
                        0.0, clock() - float(item["assigned_at_unix"])
                    )
                    state["active"].pop(unit_id, None)
            if state["active"]:
                save_state(output_dir, state)
                commit_volume()
                sleep(POLL_SECONDS)
                continue
            save_state(output_dir, state)
            commit_volume()
            return state

        if not state["pending"] and not state["active"]:
            if state.get("aggregation", {}).get("complete"):
                state["status"] = "complete"
                save_state(output_dir, state)
                commit_volume()
                return state
            aggregation_call = state.get("aggregation_call")
            if aggregation_call is None:
                cost = accrued_cost(state, now=clock())
                if cost + 900.0 / 3600.0 * WORKER_HOURLY_USD > CAMPAIGN_CEILING_USD:
                    state["status"] = "stopped_budget"
                    state["stop_reason"] = (
                        "remaining budget cannot cover final aggregation"
                    )
                else:
                    call_id = spawn_worker(
                        {
                            "unit_id": "__final_aggregation__",
                            "worker_id": "final-aggregation",
                            "kind": "final_aggregation",
                        }
                    )
                    state["aggregation_call"] = {
                        "function_call_id": call_id,
                        "assigned_at_unix": clock(),
                    }
                    state["worker_calls_started"] = (
                        int(state.get("worker_calls_started", 0)) + 1
                    )
            else:
                status, value = poll_worker(aggregation_call["function_call_id"])
                if status != "pending":
                    state["worker_container_seconds"] += max(
                        0.0, clock() - float(aggregation_call["assigned_at_unix"])
                    )
                    if status == "failed" or not (
                        isinstance(value, dict) and value.get("complete")
                    ):
                        state["status"] = "stopped_aggregation_failure"
                        state["stop_reason"] = f"final aggregation failed: {value}"
                    else:
                        state["aggregation"] = value
                        state["status"] = "complete"
                    state["aggregation_call_finished"] = state.pop("aggregation_call")
            save_state(output_dir, state)
            commit_volume()
            if state["status"] != "running":
                return state
            sleep(POLL_SECONDS)
            continue

        cost = accrued_cost(state, now=clock())
        remaining_budget = CAMPAIGN_CEILING_USD - cost
        outstanding = len(state["pending"]) + len(state["active"])
        projection = project_campaign_cost(
            outstanding_units=outstanding,
            seconds_per_unit=float(state["seconds_per_unit_estimate"]),
            concurrency=N_WORKERS,
            elapsed_cost_usd=cost,
        )
        state["accrued_cost_estimate_usd"] = cost
        state["projection"] = projection
        pilot_ids = list(state.get("pilot_unit_ids") or pilot_work_items())
        if not state.get("pilot_complete"):
            if all(unit_id in state["completed"] for unit_id in pilot_ids):
                problems = pilot_validation(output_dir, state)
                if problems:
                    state["status"] = "stopped_pilot_validation_failure"
                    state["stop_reason"] = "; ".join(problems)
                    state["pilot_problems"] = problems
                    save_state(output_dir, state)
                    commit_volume()
                    return state
                state["pilot_complete"] = True
                state["phase"] = "parallel"
                state["pilot_validated_at_unix"] = clock()
        configured = N_WORKERS if state.get("pilot_complete") else PILOT_CONCURRENCY
        concurrency = observed_concurrency_limit(
            configured=configured,
            remaining_budget_usd=remaining_budget,
            seconds_per_unit=float(state["seconds_per_unit_estimate"]),
        )
        state["allocation_concurrency"] = concurrency
        state["configured_concurrency_for_phase"] = configured
        candidates = list(state["pending"])
        if not state.get("pilot_complete"):
            candidates = [unit_id for unit_id in candidates if unit_id in pilot_ids]
        if concurrency == 0 and not state["active"] and state["pending"]:
            state["status"] = "stopped_budget"
            state["stop_reason"] = (
                "remaining budget cannot cover another statistical unit"
            )
            state["outstanding_unit_ids"] = list(state["pending"])
            save_state(output_dir, state)
            commit_volume()
            return state

        if clock() - generation_started >= handoff_after_seconds:
            next_generation = generation + 1
            state["handoff_in_progress"] = next_generation
            save_state(output_dir, state)
            commit_volume()
            try:
                successor = spawn_successor(
                    {"generation": next_generation, "handoff_from": generation}
                )
            except Exception as exc:  # noqa: BLE001
                state["handoff_in_progress"] = None
                state["status"] = "stopped_orchestration_failure"
                state["stop_reason"] = f"orchestrator handoff failed: {exc}"
                save_state(output_dir, state)
                commit_volume()
                return state
            # The successor waits until ownership changes, so this final write
            # by the predecessor cannot overwrite successor updates.
            state["orchestrators"].append(
                {
                    "generation": next_generation,
                    "function_call_id": successor,
                    "handoff_from": generation,
                    "spawned_at_unix": clock(),
                }
            )
            state["owner_generation"] = next_generation
            state["generation"] = next_generation
            state["handoff_in_progress"] = None
            state["status_note"] = "handed off to successor orchestrator"
            save_state(output_dir, state)
            commit_volume()
            return {**state, "handed_off": True}

        for unit_id in next_assignments(
            pending=candidates,
            active_count=len(state["active"]),
            concurrency=concurrency,
        ):
            worker_id = f"worker-{len(state['assignments']):04d}-{unit_id}"
            assignment = {
                "unit_id": unit_id,
                "worker_id": worker_id,
                "assigned_at_unix": clock(),
                "generation": generation,
                "execution_git_sha": state["execution_git_sha"],
            }
            assignment_path = (
                lifecycle_dir(output_dir) / "assignments" / f"{unit_id}.json"
            )
            if assignment_path.is_file():
                state["status"] = "stopped_duplicate_assignment"
                state["stop_reason"] = f"unit {unit_id} already has an assignment"
                break
            atomic_write_json(assignment_path, assignment)
            commit_volume()
            try:
                call_id = spawn_worker(
                    {
                        "unit_id": unit_id,
                        "worker_id": worker_id,
                        "kind": "unit",
                    }
                )
            except Exception as exc:  # noqa: BLE001
                state["status"] = "stopped_orchestration_failure"
                state["stop_reason"] = f"worker spawn failed for {unit_id}: {exc}"
                break
            assignment["function_call_id"] = call_id
            atomic_write_json(assignment_path, assignment)
            state["assignments"].append(dict(assignment))
            state["active"][unit_id] = dict(assignment)
            state["pending"].remove(unit_id)
            state["worker_calls_started"] = (
                int(state.get("worker_calls_started", 0)) + 1
            )
        state["max_active_workers"] = max(
            int(state.get("max_active_workers", 0)), len(state["active"])
        )
        state["outstanding_unit_ids"] = list(state["pending"]) + list(state["active"])
        save_state(output_dir, state)
        commit_volume()
        if state["status"] != "running":
            continue
        sleep(POLL_SECONDS)
