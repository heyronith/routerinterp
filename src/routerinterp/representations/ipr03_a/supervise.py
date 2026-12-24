"""Sequential exploratory-pilot supervisor for the authorized campaign."""

from __future__ import annotations

import json
import os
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
from routerinterp.representations.ipr03_a.costs import exploratory_cost_estimate
from routerinterp.representations.ipr03_a.directions import (
    authenticate_exploratory_directions,
)
from routerinterp.representations.ipr03_a.identity import (
    bind_committed_provenance,
    canonical_invocations,
)
from routerinterp.representations.ipr03_a.lifecycle import (
    PilotBackend,
    ProductionPilotBackend,
    launch_pilot_campaign,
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
    PAID_EXECUTION_AUTHORIZED,
    SEALED_TEST_ACCESSED,
)
from routerinterp.representations.ipr03_r4.spec import PAID_EXECUTE_ENV


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def invocation_payloads(
    *,
    git_commit_sha: str,
    validation_prompts: list[dict[str, Any]] | None = None,
    model_path: str = "/models/moe_huginn/500b",
) -> list[dict[str, Any]]:
    payloads = []
    for row in canonical_invocations():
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
    dest = Path(
        output_dir or (root / "execution_records" / "ipr_03_a" / "production")
    )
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
        raise PreflightError("sequential peak exceeds the $5 authorized ceiling")
    prompts = launch_payload.get("validation_prompts")
    if prompts is None and require_validation_prompts:
        prompts = load_authenticated_validation_prompts(
            root=root, records_path=records_path
        )
    if require_validation_prompts and not prompts:
        raise PreflightError("authorized launch requires validation prompt texts")
    plans = invocation_payloads(
        git_commit_sha=provenance["git_commit_sha"],
        validation_prompts=prompts,
        model_path=str(launch_payload.get("model_path") or "/models/moe_huginn/500b"),
    )
    shared_stage = Path(stage_ledger or (dest / "stage_ledger.json"))
    shared_project = Path(project_ledger or ledger_path())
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
    }
    _write(dest / "launch_intent.json", intent)
    for item in plans:
        invocation_dir = dest / item["invocation_id"]
        invocation_dir.mkdir(parents=True, exist_ok=True)
        archived = dict(item)
        if archived.get("validation_prompts"):
            archived["validation_prompts"] = redacted_validation_prompts(
                list(archived["validation_prompts"])
            )
            archived["validation_texts_redacted"] = True
        _write(invocation_dir / "launch_payload.json", archived)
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
    measured = 0.0
    try:
        for item in plans:
            invocation_dir = dest / item["invocation_id"]
            state_path = invocation_dir / "campaign_state.json"
            if state_path.is_file():
                prior = json.loads(state_path.read_text(encoding="utf-8"))
                if prior.get("status") in {
                    "running",
                    "launching",
                    "complete",
                    "failed",
                }:
                    raise PreflightError(
                        "exploratory campaign already has a recorded launch; "
                        "automatic relaunch is refused"
                    )
            _progress(
                dest,
                {
                    "status": "running",
                    "invocation_id": item["invocation_id"],
                    "completed_invocations": len(results),
                    "measured_usd": measured,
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
                raise PreflightError("measured campaign spend exceeds the $5 ceiling")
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
        _write(dest / "supervisor_failure.json", failure)
        _progress(dest, {"status": "failed", **failure})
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
    _write(dest / "supervisor_result.json", summary)
    _progress(dest, {"status": "complete", "measured_usd": measured})
    return summary


def main() -> None:
    import subprocess

    os.environ.setdefault(PAID_EXECUTE_ENV, "1")
    os.environ.setdefault(PILOT_EXECUTE_ENV, "1")
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    result = supervise_exploratory_campaign(
        payload={"git_commit_sha": sha},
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
