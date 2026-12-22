"""IPR-03-R5.8 detached durable completion reconciliation on Modal."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import modal  # noqa: E402

from routerinterp.execution.budget import PreflightError  # noqa: E402
from routerinterp.representations.ipr03_r4.spec import (  # noqa: E402
    MODAL_VOLUME_MOUNT,
    MODAL_VOLUME_NAME,
    PAID_EXECUTE_ENV,
)
from routerinterp.representations.ipr03_r5.durable_authorization import (  # noqa: E402
    CAMPAIGN_EXECUTE_ENV,
    CAMPAIGN_INVOCATION_ENV,
    require_recovery_authorized,
)
from routerinterp.representations.ipr03_r5.durable_reconciliation import (  # noqa: E402
    INVOCATION_ID,
    NONPREEMPTIBLE_PRICE_MULTIPLIER,
    ORCHESTRATOR_HOURLY_USD,
    RECOVERY_CEILING_USD,
    REMOTE_OUTPUT,
)
from routerinterp.representations.ipr03_r5.parallel_campaign import (  # noqa: E402
    CAMPAIGN_ID,
    FAILED_R55_APP_ID,
    FAILED_R55_CAMPAIGN_ID,
    FAILED_R55_INVOCATION_ID,
    N_BOOTSTRAP,
    N_PERMUTATIONS,
    N_WORKERS,
    ORCHESTRATOR_CPU,
    ORCHESTRATOR_MEMORY_GIB,
    ORCHESTRATOR_TIMEOUT_SECONDS,
    SELECTED_ITERATION,
    WORKER_CPU,
    WORKER_MEMORY_MIB,
    WORKER_TIMEOUT_SECONDS,
    atomic_write_json,
)

APP_NAME = "routerinterp-ipr03-r5-8-durable-completion-reconciliation"
ORCHESTRATOR_NONPREEMPTIBLE = True
WORKER_NONPREEMPTIBLE = False
FAILED_R56_INVOCATION_ID = "IPR-03-R5_6-production-1"
FAILED_R56_APP_ID = "ap-AncB2g4NKZE3momCf8st50"
FAILED_R57_INVOCATION_ID = "IPR-03-R5_7-production-1"
FAILED_R57_APP_ID = "ap-2CNB87fzwbYciZRxcIe0mQ"
LIFECYCLE_DIR = (
    ROOT / "execution_records/ipr_03_r5_8/lifecycle" / CAMPAIGN_ID / INVOCATION_ID
)
OUTPUT_DIR = Path(MODAL_VOLUME_MOUNT) / REMOTE_OUTPUT

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(MODAL_VOLUME_NAME, create_if_missing=False)


def build_image() -> modal.Image:
    """Return the runtime image without reading local files during remote import."""
    if modal.is_local():
        from modal_jobs.ipr03_r5_8_image import build_local_image

        return build_local_image()
    return (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install("numpy==2.5.5", "scikit-learn==1.6.1")
        .pip_install("torch==2.6.0", index_url="https://download.pytorch.org/whl/cpu")
        .env({"PYTHONPATH": "/root/src:/root", "ROUTERINTERP_ROOT": "/root"})
    )


FUNCTION_ENV = {
    "ROUTERINTERP_ROOT": "/root",
    PAID_EXECUTE_ENV: "1",
    CAMPAIGN_EXECUTE_ENV: "1",
    CAMPAIGN_INVOCATION_ENV: INVOCATION_ID,
}

IMAGE = build_image()


def _identity(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        **payload,
        "campaign_id": CAMPAIGN_ID,
        "invocation_id": INVOCATION_ID,
        "n_bootstrap": N_BOOTSTRAP,
        "n_permutations": N_PERMUTATIONS,
        "selected_iteration": SELECTED_ITERATION,
        "n_workers": N_WORKERS,
    }


@app.function(
    image=IMAGE,
    volumes={MODAL_VOLUME_MOUNT: volume},
    env=FUNCTION_ENV,
    cpu=WORKER_CPU,
    memory=WORKER_MEMORY_MIB,
    timeout=WORKER_TIMEOUT_SECONDS,
    retries=0,
    max_containers=N_WORKERS,
    single_use_containers=True,
    nonpreemptible=WORKER_NONPREEMPTIBLE,
)
def campaign_worker(payload: dict[str, Any]) -> dict[str, Any]:
    from routerinterp.representations.ipr03_r4.lifecycle import _authorize
    from routerinterp.representations.ipr03_r5.durable_units import (
        execute_assignment,
    )

    payload = _identity(payload)
    require_recovery_authorized(payload)
    _authorize("durable_completion_reconciliation")
    volume.reload()
    try:
        return execute_assignment(
            payload,
            output_dir=OUTPUT_DIR,
            function_call_id=str(modal.current_function_call_id() or "unknown"),
            reload_volume=volume.reload,
            commit_volume=volume.commit,
        )
    finally:
        volume.commit()


@app.function(
    image=IMAGE,
    volumes={MODAL_VOLUME_MOUNT: volume},
    env=FUNCTION_ENV,
    cpu=ORCHESTRATOR_CPU,
    memory=int(ORCHESTRATOR_MEMORY_GIB * 1024),
    timeout=ORCHESTRATOR_TIMEOUT_SECONDS,
    retries=0,
    max_containers=2,
    single_use_containers=True,
    nonpreemptible=ORCHESTRATOR_NONPREEMPTIBLE,
)
def campaign_orchestrator(payload: dict[str, Any]) -> dict[str, Any]:
    from routerinterp.representations.ipr03_r4.lifecycle import _authorize
    from routerinterp.representations.ipr03_r5.durable_reconciliation import (
        initialize_or_resume,
        run_orchestration,
    )
    from routerinterp.representations.ipr03_r5.parallel_campaign import (
        bind_campaign,
        scientific_campaign_identity,
    )
    from routerinterp.representations.ipr03_r5.parallel_orchestration import (
        load_state,
    )
    from routerinterp.representations.ipr03_r5.parallel_units import load_inputs

    payload = _identity(payload)
    require_recovery_authorized(payload)
    _authorize("durable_completion_reconciliation")
    execution_git_sha = str(payload.get("execution_git_sha") or "")
    generation = int(payload.get("generation", 0))
    started = time.time()
    volume.reload()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    call_id = modal.current_function_call_id()

    def bind(current_generation: int) -> None:
        inputs = load_inputs()
        bind_campaign(
            OUTPUT_DIR,
            identity=scientific_campaign_identity(
                campaign_id=CAMPAIGN_ID,
                binding_sha256=inputs["binding"]["binding_sha256"],
            ),
            invocation_id=INVOCATION_ID,
            execution_git_sha=execution_git_sha,
            generation=current_generation,
        )

    if generation == 0:
        state = initialize_or_resume(
            OUTPUT_DIR,
            execution_git_sha=execution_git_sha,
            generation=0,
            function_call_id=call_id,
            bind=bind,
        )
        volume.commit()
        if state.get("initialization") == "ownership_transferred":
            return {
                "status": state.get("status"),
                "generation": 0,
                "ownership_transferred": True,
                "initialization": state.get("initialization"),
            }
        if state.get("status") != "running":
            return {
                "status": state.get("status"),
                "stop_reason": state.get("stop_reason"),
                "generation": 0,
                "initialization": state.get("initialization"),
            }
    else:
        state = load_state(OUTPUT_DIR)
        if state is None:
            raise PreflightError("successor orchestrator found no campaign state")
        wait_started = time.time()
        while int(state.get("owner_generation", -1)) != generation:
            if time.time() - wait_started > 600:
                raise PreflightError("successor orchestrator did not receive ownership")
            time.sleep(5)
            volume.reload()
            state = load_state(OUTPUT_DIR)
            if state is None:
                raise PreflightError("campaign state disappeared during handoff")
            if state.get("status") != "running":
                return {
                    "status": state.get("status"),
                    "stop_reason": state.get("stop_reason"),
                    "generation": generation,
                    "ownership_received": False,
                }
        if state.get("invocation_id") != INVOCATION_ID:
            raise PreflightError("campaign state belongs to another invocation")
        if state.get("execution_git_sha") != execution_git_sha:
            raise PreflightError("successor execution SHA differs from campaign SHA")
        bind(generation)
        for item in state["orchestrators"]:
            if int(item.get("generation", -1)) == generation:
                item["successor_function_call_id"] = call_id
                item["started_at_unix"] = started

    common = {
        "execution_git_sha": execution_git_sha,
        "campaign_id": CAMPAIGN_ID,
        "invocation_id": INVOCATION_ID,
    }

    def spawn_worker(item: dict[str, Any]) -> str:
        call = campaign_worker.spawn({**common, **item})
        return str(call.object_id)

    def poll_worker(call_id: str) -> tuple[str, Any]:
        call = modal.FunctionCall.from_id(call_id)
        try:
            return "done", call.get(timeout=0)
        except modal.exception.OutputExpiredError as exc:
            return "failed", f"OutputExpiredError: {exc}"
        except TimeoutError:
            return "pending", None
        except Exception as exc:  # noqa: BLE001
            return "failed", f"{type(exc).__name__}: {exc}"

    def cancel_worker(call_id: str) -> None:
        modal.FunctionCall.from_id(call_id).cancel()

    def spawn_successor(item: dict[str, Any]) -> str:
        call = campaign_orchestrator.spawn({**common, **item})
        return str(call.object_id)

    def aggregation_complete() -> bool:
        from routerinterp.representations.ipr03_r4.benchmark import (
            verify_artifact_seal,
        )

        scientific = OUTPUT_DIR / "scientific"
        if not (scientific / "artifact_seal.json").is_file():
            return False
        try:
            return bool(verify_artifact_seal(scientific).get("seal_verified"))
        except PreflightError:
            return False

    result = run_orchestration(
        OUTPUT_DIR,
        state,
        spawn_worker=spawn_worker,
        poll_worker=poll_worker,
        spawn_successor=spawn_successor,
        reload_volume=volume.reload,
        commit_volume=volume.commit,
        aggregation_complete=aggregation_complete,
        generation_started=started,
        caller_generation=generation,
        cancel_worker=cancel_worker,
    )
    volume.commit()
    return {
        "status": result.get("status"),
        "stop_reason": result.get("stop_reason"),
        "handed_off": bool(result.get("handed_off")),
        "generation": generation,
        "n_completed": len(result.get("completed") or {}),
        "n_pending": len(result.get("pending") or []),
        "n_active": len(result.get("active") or {}),
    }


def sdk_compatibility() -> dict[str, Any]:
    """Check that the installed Modal SDK accepts nonpreemptible placement."""
    import inspect

    signature = inspect.signature(modal.App.function)
    parameter = signature.parameters.get("nonpreemptible")
    source = Path(modal.__file__).parent / "_functions.py"
    text = source.read_text(encoding="utf-8") if source.is_file() else ""
    placement = (
        "SchedulerPlacement(regions=regions, nonpreemptible=nonpreemptible)" in text
    )
    return {
        "ok": parameter is not None and parameter.default is False and placement,
        "modal_version": modal.__version__,
        "pinned_modal_version": "1.7.0",
        "function_accepts_nonpreemptible": parameter is not None,
        "nonpreemptible_default": None if parameter is None else parameter.default,
        "scheduler_placement_forwards_nonpreemptible": placement,
        "orchestrator_nonpreemptible": ORCHESTRATOR_NONPREEMPTIBLE,
        "worker_nonpreemptible": WORKER_NONPREEMPTIBLE,
        "orchestrator_price_multiplier": NONPREEMPTIBLE_PRICE_MULTIPLIER,
        "orchestrator_hourly_usd": ORCHESTRATOR_HOURLY_USD,
        "checked_at_unix": time.time(),
    }


def _persist(name: str, record: dict[str, Any]) -> None:
    atomic_write_json(LIFECYCLE_DIR / name, record)


def duplicate_running_workers() -> dict[str, Any]:
    """Refuse launch while any Modal application or container is still running."""
    apps = json.loads(
        subprocess.check_output(
            [sys.executable, "-m", "modal", "app", "list", "--json"], text=True
        )
    )
    running_apps = [
        app_record
        for app_record in apps
        if str(app_record.get("state", "")).lower() not in {"stopped"}
        or int(app_record.get("tasks") or 0) > 0
    ]
    containers = subprocess.run(
        [sys.executable, "-m", "modal", "container", "list", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        container_rows = json.loads(containers.stdout or "[]")
    except json.JSONDecodeError:
        container_rows = None
    remote = subprocess.run(
        [
            sys.executable,
            "-m",
            "modal",
            "volume",
            "ls",
            MODAL_VOLUME_NAME,
            REMOTE_OUTPUT.rsplit("/", 1)[0],
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    output_exists = remote.returncode == 0 and CAMPAIGN_ID in remote.stdout
    running = {
        "apps": running_apps,
        "containers": container_rows,
        "remote_output_exists": output_exists,
    }
    ok = (
        not running_apps
        and containers.returncode == 0
        and container_rows == []
        and not output_exists
    )
    return {
        "ok": ok,
        "running": running,
        "failed_r55_app_id": FAILED_R55_APP_ID,
        "failed_r55_invocation_id": FAILED_R55_INVOCATION_ID,
        "failed_r56_app_id": FAILED_R56_APP_ID,
        "failed_r56_invocation_id": FAILED_R56_INVOCATION_ID,
        "failed_r57_app_id": FAILED_R57_APP_ID,
        "failed_r57_invocation_id": FAILED_R57_INVOCATION_ID,
        "new_invocation_id": INVOCATION_ID,
        "checked_at_unix": time.time(),
    }


def launch() -> dict[str, Any]:
    from modal_jobs.ipr03_r4_gpu_engineering import (
        close_detached_app_context,
        open_detached_app_context,
    )
    from routerinterp.representations.ipr03_r4.benchmark import local_execution_git_sha
    from routerinterp.representations.ipr03_r4.lifecycle import _authorize
    from routerinterp.representations.t011_r2.expenditure import reserve_t011_r2_launch

    require_recovery_authorized(_identity({}))
    _authorize("durable_completion_reconciliation")
    import os

    if os.environ.get(PAID_EXECUTE_ENV) != "1":
        raise PreflightError("paid execution environment is not enabled")
    execution_git_sha = str(local_execution_git_sha() or "")
    if len(execution_git_sha) != 40:
        raise PreflightError("execution git SHA is unavailable")
    dirty = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True
    ).strip()
    if dirty:
        raise PreflightError(
            "campaign launch requires a clean checkout of tracked files"
        )
    if LIFECYCLE_DIR.exists() and any(LIFECYCLE_DIR.iterdir()):
        raise PreflightError(
            "campaign invocation already has launch evidence; use recovery"
        )
    failed_dir = (
        ROOT
        / "execution_records/ipr_03_r5_5/lifecycle"
        / FAILED_R55_CAMPAIGN_ID
        / FAILED_R55_INVOCATION_ID
    )
    if not (failed_dir / "termination.json").is_file():
        raise PreflightError("failed R5.5 invocation evidence is missing")
    if INVOCATION_ID in {
        FAILED_R55_INVOCATION_ID,
        FAILED_R56_INVOCATION_ID,
        FAILED_R57_INVOCATION_ID,
    }:
        raise PreflightError("recovery must use a new invocation identity")
    r56_dir = (
        ROOT
        / "execution_records/ipr_03_r5_6/lifecycle"
        / CAMPAIGN_ID
        / FAILED_R56_INVOCATION_ID
    )
    r56_final = r56_dir / "finalization.json"
    if not r56_final.is_file():
        raise PreflightError("failed R5.6 invocation evidence is missing")
    termination = (
        json.loads(r56_final.read_text(encoding="utf-8")).get("termination") or {}
    )
    if (
        termination.get("verified") is not True
        or termination.get("app_id") != FAILED_R56_APP_ID
    ):
        raise PreflightError("failed R5.6 application termination is not verified")
    r57_final = (
        ROOT
        / "execution_records/ipr_03_r5_7/lifecycle"
        / CAMPAIGN_ID
        / FAILED_R57_INVOCATION_ID
        / "finalization.json"
    )
    if not r57_final.is_file():
        raise PreflightError("failed R5.7 invocation evidence is missing")
    r57_termination = (
        json.loads(r57_final.read_text(encoding="utf-8")).get("termination") or {}
    )
    if (
        r57_termination.get("verified") is not True
        or r57_termination.get("app_id") != FAILED_R57_APP_ID
    ):
        raise PreflightError("failed R5.7 application termination is not verified")
    from routerinterp.representations.ipr03_r5.durable_reconciliation import (
        verify_preserved_source,
    )

    preserved = verify_preserved_source(ROOT)
    _persist("preserved_source_verification.json", preserved)
    compatibility = sdk_compatibility()
    _persist("sdk_compatibility.json", compatibility)
    if not compatibility["ok"]:
        raise PreflightError(f"Modal SDK is incompatible: {compatibility}")
    duplicates = duplicate_running_workers()
    _persist("duplicate_worker_check.json", duplicates)
    if not duplicates["ok"]:
        raise PreflightError(
            f"running Modal work prevents launch: {duplicates['running']}"
        )
    stage_ledger = (
        ROOT
        / "execution_records/ipr_03_r5_1/stage_budgets/cpu_statistical_analysis.json"
    )
    if stage_ledger.is_file():
        recorded = json.loads(stage_ledger.read_text(encoding="utf-8"))
        for campaign in recorded.get("campaigns", {}).values():
            if INVOCATION_ID in campaign.get("invocations", {}):
                raise PreflightError(
                    "campaign invocation already recorded in stage ledger"
                )
    from routerinterp.representations.ipr03_r5.campaign import (
        reserve_parallel_campaign,
    )

    stage_reservation = reserve_parallel_campaign(
        campaign_id=CAMPAIGN_ID,
        invocation_id=INVOCATION_ID,
        reservation_usd=RECOVERY_CEILING_USD,
        campaign_ceiling_usd=RECOVERY_CEILING_USD,
    )
    project_reservation = reserve_t011_r2_launch(
        run_id=INVOCATION_ID, amount_usd=RECOVERY_CEILING_USD
    )
    _persist(
        "reservation.json",
        {
            "stage_ledger": stage_reservation,
            "project_ledger": project_reservation,
            "ceiling_usd": RECOVERY_CEILING_USD,
            "execution_git_sha": execution_git_sha,
        },
    )
    _persist(
        "launch_intent.json",
        {
            "campaign_id": CAMPAIGN_ID,
            "invocation_id": INVOCATION_ID,
            "execution_git_sha": execution_git_sha,
            "detached": True,
            "status": "opening_detached_app",
        },
    )
    app_id = open_detached_app_context(app)
    _persist(
        "app_identity.json",
        {
            "app_id": app_id,
            "campaign_id": CAMPAIGN_ID,
            "invocation_id": INVOCATION_ID,
            "execution_git_sha": execution_git_sha,
            "detached": True,
            "status": "app_created_before_spawn",
        },
    )
    try:
        call = campaign_orchestrator.spawn(
            {
                **_identity({}),
                "execution_git_sha": execution_git_sha,
                "generation": 0,
            }
        )
    except BaseException as exc:
        from routerinterp.representations.t011_r2.t010_reuse import stop_and_verify_app

        stop = stop_and_verify_app(app_id)
        _persist(
            "spawn_failure.json",
            {"app_id": app_id, "error": f"{type(exc).__name__}: {exc}", "stop": stop},
        )
        close_detached_app_context()
        raise
    record = {
        "app_id": app_id,
        "function_call_id": str(call.object_id),
        "campaign_id": CAMPAIGN_ID,
        "invocation_id": INVOCATION_ID,
        "execution_git_sha": execution_git_sha,
        "detached": True,
        "persisted_immediately_after_spawn": True,
        "configuration": {
            "concurrent_cpu_containers": N_WORKERS,
            "cpu_cores_per_container": WORKER_CPU,
            "memory_mib_per_container": WORKER_MEMORY_MIB,
            "worker_timeout_seconds": WORKER_TIMEOUT_SECONDS,
            "orchestrator_timeout_seconds": ORCHESTRATOR_TIMEOUT_SECONDS,
            "automatic_retries": 0,
            "orchestrator_nonpreemptible": ORCHESTRATOR_NONPREEMPTIBLE,
            "worker_nonpreemptible": WORKER_NONPREEMPTIBLE,
            "orchestrator_price_multiplier": NONPREEMPTIBLE_PRICE_MULTIPLIER,
            "ceiling_usd": RECOVERY_CEILING_USD,
        },
    }
    _persist("launch_identity.json", record)
    close_detached_app_context()
    return record


def status() -> dict[str, Any]:
    """Read remote campaign state without launching work."""
    import tempfile

    identity = {}
    path = LIFECYCLE_DIR / "launch_identity.json"
    if path.is_file():
        identity = json.loads(path.read_text(encoding="utf-8"))
    if not identity.get("app_id"):
        app_path = LIFECYCLE_DIR / "app_identity.json"
        if app_path.is_file():
            identity = {
                **json.loads(app_path.read_text(encoding="utf-8")),
                **identity,
            }
    call_status: dict[str, Any] = {}
    if identity.get("function_call_id"):
        call_status = function_call_status(identity["function_call_id"])
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "campaign_state.json"
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "modal",
                "volume",
                "get",
                "--force",
                MODAL_VOLUME_NAME,
                f"{REMOTE_OUTPUT}/lifecycle/orchestration/campaign_state.json",
                str(target),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        state = (
            json.loads(target.read_text(encoding="utf-8")) if target.is_file() else None
        )
    summary = None
    if state is not None:
        summary = {
            key: state.get(key)
            for key in (
                "status",
                "stop_reason",
                "generation",
                "max_active_workers",
                "accrued_cost_estimate_usd",
                "projection",
                "seconds_per_unit_estimate",
                "allocation_concurrency",
            )
        }
        summary["n_completed"] = len(state.get("completed") or {})
        summary["n_pending"] = len(state.get("pending") or [])
        summary["n_active"] = len(state.get("active") or {})
        summary["n_failed"] = len(state.get("failed") or {})
        summary["n_awaiting_artifact_visibility"] = len(
            state.get("awaiting_artifact_visibility") or {}
        )
        summary["aggregation_awaiting_artifact_visibility"] = bool(
            state.get("aggregation_awaiting_artifact_visibility")
        )
        summary["orchestrators"] = state.get("orchestrators")
        summary["phase"] = state.get("phase")
        summary["pilot_complete"] = state.get("pilot_complete")
        summary["cost_components"] = state.get("cost_components")
    orchestrator_calls = []
    for item in (state or {}).get("orchestrators") or []:
        call_id = item.get("successor_function_call_id") or item.get("function_call_id")
        if call_id and int(item.get("generation", 0)) > 0:
            orchestrator_calls.append(
                {**function_call_status(str(call_id)), "generation": item["generation"]}
            )
    failure = orchestrator_failures(
        initial_call=call_status,
        state=state,
        orchestrator_calls=orchestrator_calls,
    )
    return {
        "launch_identity": identity,
        "initial_orchestrator_call": call_status,
        "successor_orchestrator_calls": orchestrator_calls,
        "orchestrator_failure": failure,
        "campaign_state_present": state is not None,
        "state": summary,
        "state_download_returncode": result.returncode,
        "apps": json.loads(
            subprocess.check_output(
                [sys.executable, "-m", "modal", "app", "list", "--json"], text=True
            )
        ),
    }


TERMINAL_STATES = {
    "complete",
    "stopped_budget",
    "stopped_worker_failure",
    "stopped_checkpoint_corruption",
    "stopped_aggregation_failure",
    "stopped_orchestration_failure",
    "stopped_duplicate_assignment",
    "stopped_pilot_validation_failure",
    "stopped_infrastructure_interruption",
    "stopped_artifact_visibility_timeout",
}


def function_call_status(call_id: str) -> dict[str, Any]:
    call = modal.FunctionCall.from_id(call_id)
    try:
        return {
            "function_call_id": call_id,
            "status": "done",
            "result": call.get(timeout=0),
        }
    except TimeoutError:
        return {"function_call_id": call_id, "status": "pending"}
    except Exception as exc:  # noqa: BLE001
        return {
            "function_call_id": call_id,
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
        }


def orchestrator_failures(
    *,
    initial_call: dict[str, Any],
    state: dict[str, Any] | None,
    orchestrator_calls: list[dict[str, Any]],
) -> dict[str, Any]:
    """Identify orchestrator failures, including failure before state creation."""
    failures = []
    if initial_call.get("status") == "failed":
        failures.append(
            {
                "generation": 0,
                "function_call_id": initial_call.get("function_call_id"),
                "error": initial_call.get("error"),
                "campaign_state_created": state is not None,
            }
        )
    for item in orchestrator_calls:
        if int(item.get("generation", 0)) == 0:
            continue
        if item.get("status") == "failed":
            failures.append(
                {
                    "generation": item.get("generation"),
                    "function_call_id": item.get("function_call_id"),
                    "error": item.get("error"),
                    "successor": True,
                }
            )
    handed_off = bool(
        isinstance(initial_call.get("result"), dict)
        and initial_call["result"].get("handed_off")
    )
    relevant = [
        failure
        for failure in failures
        if not (failure["generation"] == 0 and handed_off)
    ]
    state_running = state is None or state.get("status") == "running"
    return {
        "failures": relevant,
        "orchestrator_failed": bool(relevant) and state_running,
        "failed_before_campaign_state": state is None
        and initial_call.get("status") == "failed",
    }


def retrieve_outputs() -> dict[str, Any]:
    destination = LIFECYCLE_DIR / "retrieved"
    destination.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "modal",
            "volume",
            "get",
            "--force",
            MODAL_VOLUME_NAME,
            REMOTE_OUTPUT,
            str(destination),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    from routerinterp.representations.ipr03_r4.lifecycle import artifact_integrity

    integrity = artifact_integrity(destination / CAMPAIGN_ID)
    return {
        "returncode": result.returncode,
        "stderr": result.stderr[-2000:],
        "destination": str(destination / CAMPAIGN_ID),
        "integrity": integrity,
    }


def recover(*, finalize: bool = False) -> dict[str, Any]:
    """Inspect and collect the campaign without launching any worker.

    Finalization stops the detached application only after the remote campaign
    reached a terminal state, then records verified termination. Failed
    computations are not retried.
    """
    from routerinterp.representations.t011_r2.t010_reuse import stop_and_verify_app

    current = status()
    state = current.get("state") or {}
    identity = current.get("launch_identity") or {}
    app_id = identity.get("app_id")
    record: dict[str, Any] = {
        "observed": current,
        "launched_workers": False,
        "automatic_retry": False,
    }
    terminal = state.get("status") in TERMINAL_STATES
    failure = current.get("orchestrator_failure") or {}
    orchestrator_failed = bool(failure.get("orchestrator_failed"))
    record["orchestrator_failure"] = failure
    record["failed_before_campaign_state"] = bool(
        failure.get("failed_before_campaign_state")
    )
    if finalize and (terminal or orchestrator_failed):
        if not app_id:
            raise PreflightError("campaign app identity is unavailable")
        try:
            record["retrieved"] = retrieve_outputs()
        except Exception as exc:  # noqa: BLE001
            record["retrieved"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        scientific = Path(record["retrieved"].get("destination") or "") / "scientific"
        if (scientific / "artifact_seal.json").is_file():
            from routerinterp.representations.ipr03_r4.benchmark import (
                verify_artifact_seal,
            )

            try:
                record["scientific_seal"] = verify_artifact_seal(scientific)
            except PreflightError as exc:
                record["scientific_seal"] = {"ok": False, "error": str(exc)}
        record["termination"] = stop_and_verify_app(app_id)
        record["orchestrator_failed_unexpectedly"] = orchestrator_failed
    record["terminal"] = terminal
    _persist(f"recovery_{time.time_ns()}.json", record)
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--recover", action="store_true")
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args(argv)
    if args.recover or args.finalize:
        print(
            json.dumps(
                recover(finalize=args.finalize), indent=2, sort_keys=True, default=str
            )
        )
        return 0
    if args.launch:
        print(json.dumps(launch(), indent=2, sort_keys=True, default=str))
        return 0
    if args.status:
        print(json.dumps(status(), indent=2, sort_keys=True, default=str))
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except PreflightError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2) from exc
