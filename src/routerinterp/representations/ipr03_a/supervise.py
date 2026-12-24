"""Sequential exploratory-pilot supervisor. Paid execution remains refused."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from routerinterp.execution.approvals import ledger_path
from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_a.authorization import refuse_paid_execution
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
    RefusingPilotBackend,
    launch_pilot_campaign,
)
from routerinterp.representations.ipr03_a.packaging import verify_isolated_replica
from routerinterp.representations.ipr03_a.spec import (
    CAMPAIGN_ID,
    EXECUTION_COMMAND,
    MODAL_OUTPUT_DIR,
    PAID_EXECUTION_AUTHORIZED,
    SEALED_TEST_ACCESSED,
)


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


def supervise_exploratory_campaign(
    *,
    payload: dict[str, Any] | None = None,
    backend: PilotBackend | None = None,
    output_dir: Path | None = None,
    require_paid_authorization: bool = True,
    require_clean: bool = True,
    stage_ledger: Path | None = None,
    project_ledger: Path | None = None,
    execute_invocations: bool = False,
) -> dict[str, Any]:
    if SEALED_TEST_ACCESSED or (payload or {}).get("sealed_test"):
        raise PreflightError("sealed-test access remains unauthorized")
    root = repo_root()
    dest = Path(output_dir or (root / "execution_records" / "ipr_03_a" / "launch"))
    dest.mkdir(parents=True, exist_ok=True)
    launch_payload = dict(payload or {})
    provenance = bind_committed_provenance(
        launch_payload,
        repo=root,
        require_clean=require_clean,
        require_fully_clean=False,
    )
    directions = authenticate_exploratory_directions(root)
    replica = verify_isolated_replica(root)
    cost = exploratory_cost_estimate()
    plans = invocation_payloads(
        git_commit_sha=provenance["git_commit_sha"],
        validation_prompts=launch_payload.get("validation_prompts"),
        model_path=str(launch_payload.get("model_path") or "/models/moe_huginn/500b"),
    )
    shared_stage = Path(stage_ledger or (dest / "stage_ledger.json"))
    shared_project = Path(project_ledger or ledger_path())
    intent = {
        "campaign_id": CAMPAIGN_ID,
        "execution_command": EXECUTION_COMMAND,
        "git_commit_sha": provenance["git_commit_sha"],
        "provenance": provenance,
        "n_invocations": len(plans),
        "invocation_ids": [item["invocation_id"] for item in plans],
        "sequential": True,
        "shared_stage_ledger": str(shared_stage),
        "shared_project_ledger": str(shared_project),
        "authenticated_directions": {
            "ok": directions["ok"],
            "control_manifest_sha256": directions["control_manifest_sha256"],
            "n_verified_control_files": directions["n_verified_control_files"],
        },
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
        _write(invocation_dir / "launch_payload.json", item)
    if require_paid_authorization or not PAID_EXECUTION_AUTHORIZED:
        failure = {
            "ok": False,
            "refused": True,
            "reason": "IPR-03-A paid execution is not authorized",
            "execution_command": EXECUTION_COMMAND,
            "git_commit_sha": provenance["git_commit_sha"],
            "contacted_modal": bool(getattr(backend, "contacted_modal", False)),
            "automatic_relaunch": False,
        }
        _write(dest / "launch_refused.json", failure)
        refuse_paid_execution()
    if not execute_invocations:
        raise PreflightError("exploratory campaign execution requires an explicit flag")
    worker = backend or RefusingPilotBackend()
    results = []
    for item in plans:
        invocation_dir = dest / item["invocation_id"]
        result = launch_pilot_campaign(
            payload=item,
            backend=worker,
            output_dir=invocation_dir,
            require_paid_authorization=require_paid_authorization,
            require_clean_provenance=True,
            stage_ledger=shared_stage,
            project_ledger=shared_project,
        )
        results.append(result)
    return {
        "ok": True,
        "results": results,
        "n_invocations": len(results),
        "git_commit_sha": provenance["git_commit_sha"],
        "execution_command": EXECUTION_COMMAND,
        "automatic_relaunch": False,
    }


def main() -> None:
    import subprocess

    sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()
    supervise_exploratory_campaign(payload={"git_commit_sha": sha})


if __name__ == "__main__":
    main()
