"""Sequential exploratory-pilot supervisor for the authorized campaign."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from routerinterp.execution.approvals import ledger_path
from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_a.authorization import (
    PILOT_EXECUTE_ENV,
    require_paid_authorized,
)
from routerinterp.representations.ipr03_a.ci import require_green_ci_at_sha
from routerinterp.representations.ipr03_a.closeout import closeout_exploratory_campaign
from routerinterp.representations.ipr03_a.continuation import (
    authenticate_recovery_0000,
    completed_recovery_invocation,
    prepare_continuation_stage_ledger,
    preserve_historical_failures,
    record_descriptive_interim_analysis,
)
from routerinterp.representations.ipr03_a.costs import exploratory_cost_estimate
from routerinterp.representations.ipr03_a.directions import (
    authenticate_exploratory_directions,
)
from routerinterp.representations.ipr03_a.identity import (
    bind_committed_provenance,
    canonical_invocations,
    recovery_invocations,
)
from routerinterp.representations.ipr03_a.lifecycle import (
    PilotBackend,
    ProductionPilotBackend,
    launch_pilot_campaign,
    resume_monitor_without_relaunch,
)
from routerinterp.representations.ipr03_a.packaging import verify_isolated_replica
from routerinterp.representations.ipr03_a.prompts import (
    load_authenticated_validation_prompts,
    redacted_validation_prompts,
)
from routerinterp.representations.ipr03_a.spec import (
    AUTHORIZED_CEILING_USD,
    CAMPAIGN_ID,
    EXECUTION_COMMAND,
    MODAL_OUTPUT_DIR,
    ORIGINAL_PRODUCTION_DIR,
    PAID_EXECUTION_AUTHORIZED,
    RECOVERY_OUTPUT_DIR,
    SEALED_TEST_ACCESSED,
)
from routerinterp.representations.ipr03_r4.spec import PAID_EXECUTE_ENV


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


DETACHED_ENV = "IPR03_A_SUPERVISOR_DETACHED"
FOREGROUND_ENV = "IPR03_A_SUPERVISOR_FOREGROUND"
RESUME_ENV = "IPR03_A_MONITOR_RESUME"


def invocation_payloads(
    *,
    git_commit_sha: str,
    validation_prompts: list[dict[str, Any]] | None = None,
    model_path: str = "/models/moe_huginn/500b",
    recovery: bool = False,
) -> list[dict[str, Any]]:
    payloads = []
    rows = recovery_invocations() if recovery else canonical_invocations()
    for row in rows:
        payload = {
            "stage": "exploratory_causal_pilot",
            "campaign_id": CAMPAIGN_ID,
            "invocation_id": row["invocation_id"],
            "prompt_start": row["prompt_start"],
            "prompt_count": row["prompt_count"],
            "git_commit_sha": git_commit_sha,
            "root": "/root",
            "output_dir": f"{MODAL_OUTPUT_DIR}/{row['invocation_id']}",
            "model_path": model_path,
            "resume_authorized": False,
            "recovery": recovery,
            "t013": False,
            "sealed_test": False,
        }
        if validation_prompts is not None:
            payload["validation_prompts"] = validation_prompts
        payloads.append(payload)
    ids = [item["invocation_id"] for item in payloads]
    if len(ids) != len(set(ids)):
        raise PreflightError("exploratory invocation identities are not unique")
    return payloads


def _progress(dest: Path, payload: dict[str, Any]) -> None:
    _write(
        dest / "progress.json",
        {**payload, "updated_at_utc": datetime.now(UTC).isoformat()},
    )


def supervise_exploratory_campaign(
    *,
    payload: dict[str, Any] | None = None,
    backend: PilotBackend | None = None,
    output_dir: Path | None = None,
    require_paid_authorization: bool = True,
    require_clean: bool = True,
    require_ci: bool = True,
    require_validation_prompts: bool = True,
    stage_ledger: Path | None = None,
    project_ledger: Path | None = None,
    execute_invocations: bool = False,
    records_path: Path | None = None,
) -> dict[str, Any]:
    if SEALED_TEST_ACCESSED or (payload or {}).get("sealed_test"):
        raise PreflightError("sealed-test access remains unauthorized")
    root = repo_root()
    dest = Path(output_dir or (root / RECOVERY_OUTPUT_DIR))
    dest.mkdir(parents=True, exist_ok=True)
    launch_payload = dict(payload or {})
    provenance = bind_committed_provenance(
        launch_payload,
        repo=root,
        require_clean=require_clean,
        require_fully_clean=False,
    )
    ci = None
    if require_ci:
        ci = require_green_ci_at_sha(provenance["git_commit_sha"])
    directions = authenticate_exploratory_directions(root)
    replica = verify_isolated_replica(root)
    cost = exploratory_cost_estimate()
    if cost["sequential_peak_usd"] > AUTHORIZED_CEILING_USD:
        raise PreflightError("sequential peak exceeds the authorized ceiling")
    prompts = launch_payload.get("validation_prompts")
    if prompts is None and require_validation_prompts:
        prompts = load_authenticated_validation_prompts(
            root=root, records_path=records_path
        )
    if require_validation_prompts and not prompts:
        raise PreflightError("authorized launch requires validation prompt texts")
    recovery = bool(launch_payload.get("recovery", True))
    plans = invocation_payloads(
        git_commit_sha=provenance["git_commit_sha"],
        validation_prompts=prompts,
        model_path=str(launch_payload.get("model_path") or "/models/moe_huginn/500b"),
        recovery=recovery,
    )
    original_ledger = root / ORIGINAL_PRODUCTION_DIR / "stage_ledger.json"
    original_committed = _original_committed_usd(original_ledger)
    continuation = bool(recovery and output_dir is None)
    preservation = None
    authentication = None
    interim = None
    if continuation and require_validation_prompts:
        preservation = preserve_historical_failures(root)
        authentication = authenticate_recovery_0000(root)
        interim = record_descriptive_interim_analysis(root)
    if stage_ledger is not None:
        shared_stage = Path(stage_ledger)
    elif continuation:
        shared_stage = prepare_continuation_stage_ledger(root)
    elif output_dir is None:
        shared_stage = prepare_runtime_stage_ledger(root)
    else:
        shared_stage = dest / "stage_ledger.json"
    shared_project = Path(project_ledger or ledger_path())
    if shared_stage.is_file():
        continuation_ledger = json.loads(shared_stage.read_text(encoding="utf-8"))
    else:
        continuation_ledger = {"committed_usd": original_committed}
    intent = {
        "campaign_id": CAMPAIGN_ID,
        "execution_command": EXECUTION_COMMAND,
        "git_commit_sha": provenance["git_commit_sha"],
        "provenance": provenance,
        "ci": ci,
        "n_invocations": len(plans),
        "invocation_ids": [item["invocation_id"] for item in plans],
        "sequential": True,
        "shared_stage_ledger": str(shared_stage),
        "shared_project_ledger": str(shared_project),
        "authorized_ceiling_usd": AUTHORIZED_CEILING_USD,
        "authenticated_directions": {
            "ok": directions["ok"],
            "control_manifest_sha256": directions["control_manifest_sha256"],
            "n_verified_control_files": directions["n_verified_control_files"],
        },
        "n_validation_prompts": 0 if not prompts else len(prompts),
        "validation_prompt_hashes": (
            redacted_validation_prompts(prompts) if prompts else []
        ),
        "replica_ok": replica["ok"],
        "cost": {
            "projected_usd_total": cost["projected_usd_total"],
            "sequential_peak_usd": cost["sequential_peak_usd"],
        },
        "paid_execution_authorized": PAID_EXECUTION_AUTHORIZED,
        "automatic_relaunch": False,
        "recovery": recovery,
        "shared_original_ledger": str(shared_stage),
        "original_fail_preserved": True,
        "original_committed_usd": original_committed,
        "tracked_production_ledger": str(original_ledger),
        "runtime_stage_ledger": str(shared_stage),
        "continuation": continuation,
        "preserved_historical_failures": preservation,
        "authenticated_recovery_0000": authentication,
        "descriptive_interim_analysis": (
            None
            if interim is None
            else {
                "occurred": True,
                "registered_h1_h2_h3_computed": False,
                "design_modified_from_interim_findings": False,
            }
        ),
        "skip_completed_invocation_0000": continuation,
        "continuation_committed_usd": continuation_ledger.get("committed_usd"),
    }
    intent_name = (
        "continuation_launch_intent.json" if continuation else "launch_intent.json"
    )
    _write(dest / intent_name, intent)
    for item in plans:
        invocation_dir = dest / item["invocation_id"]
        invocation_dir.mkdir(parents=True, exist_ok=True)
        if continuation and completed_recovery_invocation(dest, item["invocation_id"]):
            continue
        archived = dict(item)
        if archived.get("validation_prompts"):
            archived["validation_prompts"] = redacted_validation_prompts(
                list(archived["validation_prompts"])
            )
            archived["validation_texts_redacted"] = True
        payload_name = (
            "continuation_launch_payload.json"
            if continuation
            else "launch_payload.json"
        )
        _write(invocation_dir / payload_name, archived)
    if require_paid_authorization:
        try:
            require_paid_authorized()
        except PreflightError:
            failure = {
                "ok": False,
                "refused": True,
                "reason": "IPR-03-A paid execution is not authorized",
                "contacted_modal": bool(getattr(backend, "contacted_modal", False)),
                "automatic_relaunch": False,
            }
            _write(dest / "launch_refused.json", failure)
            raise
    if not execute_invocations:
        raise PreflightError("exploratory campaign execution requires an explicit flag")
    worker = backend or ProductionPilotBackend()
    results = []
    measured = float(continuation_ledger.get("committed_usd") or original_committed)
    progress_name = "continuation_progress.json" if continuation else "progress.json"
    try:
        for item in plans:
            invocation_dir = dest / item["invocation_id"]
            state_path = invocation_dir / "campaign_state.json"
            prior_complete = completed_recovery_invocation(dest, item["invocation_id"])
            if continuation and prior_complete is not None:
                if item["invocation_id"].endswith("gpu_0000"):
                    authenticate_recovery_0000(root)
                results.append(
                    {
                        "ok": True,
                        "skipped_completed": True,
                        "invocation_id": item["invocation_id"],
                        "measured_usd": 0.0,
                        "automatic_relaunch": False,
                    }
                )
                continue
            if state_path.is_file():
                prior = json.loads(state_path.read_text(encoding="utf-8"))
                if prior.get("status") in {
                    "running",
                    "launching",
                    "complete",
                    "failed",
                    "settlement_hold",
                }:
                    raise PreflightError(
                        "exploratory campaign already has a recorded launch; "
                        "automatic relaunch is refused"
                    )
            _write(
                dest / progress_name,
                {
                    "status": "running",
                    "invocation_id": item["invocation_id"],
                    "completed_invocations": len(
                        [row for row in results if not row.get("skipped_completed")]
                    ),
                    "measured_usd": measured,
                    "updated_at_utc": datetime.now(UTC).isoformat(),
                },
            )
            result = launch_pilot_campaign(
                payload=item,
                backend=worker,
                output_dir=invocation_dir,
                require_paid_authorization=require_paid_authorization,
                require_clean_provenance=require_clean,
                stage_ledger=shared_stage,
                project_ledger=shared_project,
                remote_volume_path=f"ipr03_a/outputs/{item['invocation_id']}",
            )
            measured += float(result.get("measured_usd") or 0.0)
            if measured > AUTHORIZED_CEILING_USD + 1e-12:
                raise PreflightError(
                    "measured campaign spend exceeds the authorized ceiling"
                )
            results.append(result)
    except Exception as exc:
        failure = {
            "ok": False,
            "error": {"type": type(exc).__name__, "message": str(exc)},
            "completed_invocations": len(results),
            "measured_usd": measured,
            "automatic_relaunch": False,
            "partial_results_preserved": True,
        }
        failure_name = (
            "continuation_supervisor_failure.json"
            if continuation
            else "supervisor_failure.json"
        )
        _write(dest / failure_name, failure)
        _write(
            dest / progress_name,
            {
                "status": "failed",
                **failure,
                "updated_at_utc": datetime.now(UTC).isoformat(),
            },
        )
        raise
    closeout = None
    if require_validation_prompts:
        closeout = closeout_exploratory_campaign(
            dest,
            git_commit_sha=provenance["git_commit_sha"],
            measured_usd=measured,
            root=root,
        )
    summary = {
        "ok": True,
        "results": results,
        "n_invocations": len(results),
        "measured_usd": measured,
        "git_commit_sha": provenance["git_commit_sha"],
        "execution_command": EXECUTION_COMMAND,
        "closeout": closeout,
        "automatic_relaunch": False,
    }
    result_name = (
        "continuation_supervisor_result.json"
        if continuation
        else "supervisor_result.json"
    )
    _write(dest / result_name, summary)
    _write(
        dest / progress_name,
        {
            "status": "complete",
            "measured_usd": measured,
            "updated_at_utc": datetime.now(UTC).isoformat(),
        },
    )
    return summary


ORIGINAL_FAIL_USD = 0.051539
ORIGINAL_FAIL_INVOCATION = "IPR-03-A-exploratory-pilot-gpu_0000"


def _original_committed_usd(ledger_path: Path) -> float:
    ledger = json.loads(Path(ledger_path).read_text(encoding="utf-8"))
    row = ledger["campaigns"][CAMPAIGN_ID]["invocations"][ORIGINAL_FAIL_INVOCATION]
    settled = float(row["settled_usd"])
    if row.get("status") != "settled" or abs(settled - ORIGINAL_FAIL_USD) > 1e-12:
        raise PreflightError(
            "original FAIL expenditure is not preserved in the campaign ledger"
        )
    return settled


def prepare_runtime_stage_ledger(root: Path | None = None) -> Path:
    """Copy the tracked FAIL ledger into an untracked runtime ledger."""
    base = Path(root or repo_root())
    original = base / ORIGINAL_PRODUCTION_DIR / "stage_ledger.json"
    runtime = base / RECOVERY_OUTPUT_DIR / "stage_ledger.json"
    original_committed = _original_committed_usd(original)
    runtime.parent.mkdir(parents=True, exist_ok=True)
    if not runtime.is_file():
        runtime.write_text(original.read_text(encoding="utf-8"), encoding="utf-8")
    runtime_ledger = json.loads(runtime.read_text(encoding="utf-8"))
    runtime_row = runtime_ledger["campaigns"][CAMPAIGN_ID]["invocations"][
        ORIGINAL_FAIL_INVOCATION
    ]
    if (
        runtime_row.get("status") != "settled"
        or abs(float(runtime_row["settled_usd"]) - original_committed) > 1e-12
    ):
        raise PreflightError(
            "runtime ledger does not preserve the original FAIL expenditure"
        )
    if original.read_bytes() != (
        base / ORIGINAL_PRODUCTION_DIR / "stage_ledger.json"
    ).read_bytes():
        raise PreflightError("tracked production ledger was modified")
    return runtime


def _persisted_execution_sha(dest: Path) -> str:
    for name in ("continuation_launch_intent.json", "launch_intent.json"):
        intent_path = Path(dest) / name
        if intent_path.is_file():
            intent = json.loads(intent_path.read_text(encoding="utf-8"))
            sha = str(intent.get("git_commit_sha") or "")
            if len(sha) == 40:
                return sha
    raise PreflightError("monitor resume requires the persisted execution SHA")


def daemonize_supervisor(output_dir: Path) -> dict[str, Any] | None:
    """Detach supervision from the local terminal. Parent returns the child pid."""
    if os.environ.get(FOREGROUND_ENV) == "1" or os.environ.get(DETACHED_ENV) == "1":
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        return None
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "supervisor.log"
    pid_path = output_dir / "campaign.pid"
    log_handle = log_path.open("a", encoding="utf-8")
    env = dict(os.environ)
    env[DETACHED_ENV] = "1"
    proc = subprocess.Popen(
        [sys.executable, "-m", "routerinterp.representations.ipr03_a.supervise"],
        cwd=str(repo_root()),
        env=env,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    pid_path.write_text(f"{proc.pid}\n", encoding="utf-8")
    identity = {
        "ok": True,
        "detached": True,
        "pid": proc.pid,
        "log_path": str(log_path),
        "start_new_session": True,
        "sighup_ignored_in_child": True,
        "automatic_relaunch": False,
        "recovery": True,
    }
    identity_name = (
        "continuation_supervisor_identity.json"
        if (output_dir / "supervisor_identity.json").is_file()
        else "supervisor_identity.json"
    )
    _write(output_dir / identity_name, identity)
    return identity


def resume_running_recovery_monitors(
    *,
    backend: PilotBackend | None = None,
    output_dir: Path | None = None,
    require_paid_authorization: bool = True,
    require_clean: bool = True,
    stage_ledger: Path | None = None,
    project_ledger: Path | None = None,
) -> dict[str, Any]:
    """Resume persisted recovery invocations. Never spawn a replacement."""
    root = repo_root()
    dest = Path(output_dir or (root / RECOVERY_OUTPUT_DIR))
    worker = backend or ProductionPilotBackend()
    shared_stage = Path(stage_ledger or prepare_runtime_stage_ledger(root))
    shared_project = Path(project_ledger or ledger_path())
    persisted_sha = _persisted_execution_sha(dest)
    results = []
    for row in recovery_invocations():
        invocation_dir = dest / row["invocation_id"]
        state_path = invocation_dir / "campaign_state.json"
        if not state_path.is_file():
            continue
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("status") not in {"running", "launching"}:
            continue
        identity = {}
        identity_path = invocation_dir / "launch_identity.json"
        if identity_path.is_file():
            identity = json.loads(identity_path.read_text(encoding="utf-8"))
        invocation_sha = str(identity.get("git_commit_sha") or persisted_sha)
        results.append(
            resume_monitor_without_relaunch(
                payload={
                    "invocation_id": row["invocation_id"],
                    "prompt_start": row["prompt_start"],
                    "prompt_count": row["prompt_count"],
                    "git_commit_sha": invocation_sha,
                },
                backend=worker,
                output_dir=invocation_dir,
                require_paid_authorization=require_paid_authorization,
                require_clean_provenance=require_clean,
                stage_ledger=shared_stage,
                project_ledger=shared_project,
                remote_volume_path=f"ipr03_a/outputs/{row['invocation_id']}",
            )
        )
    if not results:
        raise PreflightError(
            "monitor resume requires a running durable recovery invocation"
        )
    summary = {
        "ok": True,
        "monitor_resumed": True,
        "relaunch": False,
        "automatic_relaunch": False,
        "n_resumed": len(results),
        "results": results,
    }
    _write(dest / "monitor_resume.json", summary)
    return summary


def main() -> None:
    os.environ.setdefault(PAID_EXECUTE_ENV, "1")
    os.environ.setdefault(PILOT_EXECUTE_ENV, "1")
    dest = repo_root() / RECOVERY_OUTPUT_DIR
    detached = daemonize_supervisor(dest)
    if detached is not None:
        print(json.dumps(detached))
        return
    if os.environ.get(RESUME_ENV) == "1":
        result = resume_running_recovery_monitors()
        print(
            json.dumps(
                {"ok": result.get("ok"), "n_resumed": result.get("n_resumed")}
            )
        )
        return
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    result = supervise_exploratory_campaign(
        payload={"git_commit_sha": sha, "recovery": True},
        backend=ProductionPilotBackend(),
        execute_invocations=True,
        require_paid_authorization=True,
        require_clean=True,
        require_ci=True,
        require_validation_prompts=True,
    )
    print(
        json.dumps(
            {
                "ok": result.get("ok"),
                "n_invocations": result.get("n_invocations"),
                "measured_usd": result.get("measured_usd"),
                "git_commit_sha": result.get("git_commit_sha"),
            }
        )
    )


if __name__ == "__main__":
    main()
