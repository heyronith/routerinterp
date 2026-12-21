"""IPR-03-R5.5 detached parallel CPU production campaign on Modal."""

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
from routerinterp.representations.ipr03_r5.parallel_authorization import (  # noqa: E402
    CAMPAIGN_EXECUTE_ENV,
    CAMPAIGN_INVOCATION_ENV,
    require_parallel_campaign_authorized,
)
from routerinterp.representations.ipr03_r5.parallel_campaign import (  # noqa: E402
    CAMPAIGN_CEILING_USD,
    CAMPAIGN_ID,
    INVOCATION_ID,
    N_BOOTSTRAP,
    N_PERMUTATIONS,
    N_WORKERS,
    ORCHESTRATOR_CPU,
    ORCHESTRATOR_MEMORY_GIB,
    ORCHESTRATOR_TIMEOUT_SECONDS,
    REMOTE_OUTPUT,
    SELECTED_ITERATION,
    WORKER_CPU,
    WORKER_MEMORY_MIB,
    WORKER_TIMEOUT_SECONDS,
    atomic_write_json,
)

APP_NAME = "routerinterp-ipr03-r5-5-parallel-cpu-production"
LIFECYCLE_DIR = (
    ROOT / "execution_records/ipr_03_r5_5/lifecycle" / CAMPAIGN_ID / INVOCATION_ID
)
OUTPUT_DIR = Path(MODAL_VOLUME_MOUNT) / REMOTE_OUTPUT

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(MODAL_VOLUME_NAME, create_if_missing=False)


def build_image() -> modal.Image:
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install("numpy==2.5.5", "scikit-learn==1.6.1")
        .pip_install("torch==2.6.0", index_url="https://download.pytorch.org/whl/cpu")
        .env({"PYTHONPATH": "/root/src:/root", "ROUTERINTERP_ROOT": "/root"})
    )
    if not modal.is_local():
        # The remote container imports this module from /root. Its image is
        # already built, and the local source paths used below do not exist
        # beside /root/ipr03_r5_5_campaign.py.
        return image
    from modal_jobs.ipr03_r5_stages import image_contents

    for item in image_contents():
        local = ROOT / item["local"]
        if not local.exists():
            raise PreflightError(f"campaign image input missing locally: {local}")
        if item["kind"] == "directory":
            image = image.add_local_dir(str(local), remote_path=item["remote"])
        else:
            image = image.add_local_file(str(local), remote_path=item["remote"])
    r54 = (
        "execution_records/ipr_03_r5_4/lifecycle/cpu_statistical_analysis/"
        "IPR-03-R5_3-production/IPR-03-R5_3-production-1/retrieved/"
        "IPR-03-R5_3-production"
    )
    for name in (
        "campaign_identity.json",
        "checkpoints/chunk_fear_versus_other_affect__iter_0.json",
    ):
        image = image.add_local_file(
            str(ROOT / r54 / name),
            remote_path=f"/root/{r54}/{name}",
        )
    return image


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
)
def campaign_worker(payload: dict[str, Any]) -> dict[str, Any]:
    from routerinterp.representations.ipr03_r4.lifecycle import _authorize
    from routerinterp.representations.ipr03_r5.parallel_units import execute_assignment

    payload = _identity(payload)
    require_parallel_campaign_authorized(payload)
    _authorize("parallel_campaign")
    volume.reload()
    if payload.get("kind") == "final_aggregation":
        from routerinterp.representations.ipr03_r5.parallel_aggregation import (
            final_aggregation,
        )

        if (
            payload.get("unit_id") != "__final_aggregation__"
            or payload.get("worker_id") != "final-aggregation"
        ):
            raise PreflightError("final aggregation call has an unexpected identity")

        try:
            result = final_aggregation(
                OUTPUT_DIR,
                execution_git_sha=str(payload.get("execution_git_sha") or ""),
            )
        finally:
            volume.commit()
        return result
    try:
        return execute_assignment(payload, output_dir=OUTPUT_DIR)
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
)
def campaign_orchestrator(payload: dict[str, Any]) -> dict[str, Any]:
    from routerinterp.representations.ipr03_r4.lifecycle import _authorize
    from routerinterp.representations.ipr03_r5.parallel_campaign import (
        bind_campaign,
        scientific_campaign_identity,
    )
    from routerinterp.representations.ipr03_r5.parallel_orchestration import (
        initial_state,
        load_state,
        run_orchestration,
        save_state,
    )
    from routerinterp.representations.ipr03_r5.parallel_units import (
        load_inputs,
        prepare_campaign,
    )

    payload = _identity(payload)
    require_parallel_campaign_authorized(payload)
    _authorize("parallel_campaign")
    execution_git_sha = str(payload.get("execution_git_sha") or "")
    generation = int(payload.get("generation", 0))
    started = time.time()
    volume.reload()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    state = load_state(OUTPUT_DIR)
    if generation == 0:
        if state is not None:
            raise PreflightError(
                "campaign state already exists; "
                "recover without launching duplicate workers"
            )
        inputs = load_inputs()
        binding_sha256 = inputs["binding"]["binding_sha256"]
        bind_campaign(
            OUTPUT_DIR,
            identity=scientific_campaign_identity(
                campaign_id=CAMPAIGN_ID, binding_sha256=binding_sha256
            ),
            invocation_id=INVOCATION_ID,
            execution_git_sha=execution_git_sha,
            generation=0,
        )
        prepare_campaign(OUTPUT_DIR)
        state = initial_state(
            execution_git_sha=execution_git_sha, binding_sha256=binding_sha256
        )
        state["orchestrators"].append(
            {
                "generation": 0,
                "function_call_id": modal.current_function_call_id(),
                "started_at_unix": started,
            }
        )
        save_state(OUTPUT_DIR, state)
        volume.commit()
    else:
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
        if state.get("execution_git_sha") != execution_git_sha:
            raise PreflightError("successor execution SHA differs from campaign SHA")
        bind_campaign(
            OUTPUT_DIR,
            identity=scientific_campaign_identity(
                campaign_id=CAMPAIGN_ID,
                binding_sha256=state["binding_sha256"],
            ),
            invocation_id=INVOCATION_ID,
            execution_git_sha=execution_git_sha,
            generation=generation,
        )
        for item in state["orchestrators"]:
            if int(item.get("generation", -1)) == generation:
                item["successor_function_call_id"] = modal.current_function_call_id()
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

    def aggregate() -> dict[str, Any]:
        raise PreflightError("aggregation runs as a worker call")

    result = run_orchestration(
        OUTPUT_DIR,
        state,
        spawn_worker=spawn_worker,
        poll_worker=poll_worker,
        spawn_successor=spawn_successor,
        reload_volume=volume.reload,
        commit_volume=volume.commit,
        aggregate=aggregate,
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


def _persist(name: str, record: dict[str, Any]) -> None:
    atomic_write_json(LIFECYCLE_DIR / name, record)


def launch() -> dict[str, Any]:
    from modal_jobs.ipr03_r4_gpu_engineering import (
        close_detached_app_context,
        open_detached_app_context,
    )
    from routerinterp.representations.ipr03_r4.benchmark import local_execution_git_sha
    from routerinterp.representations.ipr03_r4.lifecycle import _authorize
    from routerinterp.representations.t011_r2.expenditure import reserve_t011_r2_launch

    require_parallel_campaign_authorized(_identity({}))
    _authorize("parallel_campaign")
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
        reservation_usd=CAMPAIGN_CEILING_USD,
        campaign_ceiling_usd=CAMPAIGN_CEILING_USD,
    )
    project_reservation = reserve_t011_r2_launch(
        run_id=INVOCATION_ID, amount_usd=CAMPAIGN_CEILING_USD
    )
    _persist(
        "reservation.json",
        {
            "stage_ledger": stage_reservation,
            "project_ledger": project_reservation,
            "ceiling_usd": CAMPAIGN_CEILING_USD,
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
    call_status: dict[str, Any] = {}
    if identity.get("function_call_id"):
        call = modal.FunctionCall.from_id(identity["function_call_id"])
        try:
            call_status = {"status": "done", "result": call.get(timeout=0)}
        except TimeoutError:
            call_status = {"status": "pending"}
        except Exception as exc:  # noqa: BLE001
            call_status = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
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
                f"{REMOTE_OUTPUT}/orchestration/campaign_state.json",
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
        summary["orchestrators"] = state.get("orchestrators")
    return {
        "launch_identity": identity,
        "initial_orchestrator_call": call_status,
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
    orchestrator_failed = (
        current.get("initial_orchestrator_call", {}).get("status") == "failed"
        and not state.get("orchestrators", [])[1:]
        and state.get("status") == "running"
    )
    if finalize and (terminal or orchestrator_failed):
        if not app_id:
            raise PreflightError("campaign app identity is unavailable")
        record["retrieved"] = retrieve_outputs()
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
