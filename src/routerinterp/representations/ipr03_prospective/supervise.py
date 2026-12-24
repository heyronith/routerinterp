"""Durable local supervisor for the locked prospective evaluation."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_prospective.aggregate import (
    aggregate_evaluation_chunks,
)
from routerinterp.representations.ipr03_prospective.authorization import (
    require_prospective_authorized,
)
from routerinterp.representations.ipr03_prospective.costs import (
    n_evaluation_invocations,
)
from routerinterp.representations.ipr03_prospective.lifecycle import (
    ProductionProspectiveBackend,
    launch_prospective_campaign,
)
from routerinterp.representations.ipr03_prospective.partitions import (
    load_frozen_partitions,
)
from routerinterp.representations.ipr03_prospective.spec import (
    CAMPAIGN_ID,
    MODAL_OUTPUT_DIR,
    N_PROMPTS_PER_INVOCATION,
    OUTPUT_DIR,
    PAID_EXECUTION_AUTHORIZED,
    PROSPECTIVE_EVALUATION_AUTHORIZED,
    SEALED_TEST_ACCESSED,
    T013_STARTED,
)

PRODUCTION_DIR = "execution_records/ipr_03_prospective/production"


def production_dir(root: Path | None = None) -> Path:
    return (root or repo_root()) / PRODUCTION_DIR


def supervise_prospective_campaign(
    *,
    root: Path | None = None,
    require_paid_authorization: bool = True,
) -> dict[str, Any]:
    """Launch the prospective evaluation. Automatic relaunch is refused."""
    root = Path(root) if root is not None else repo_root()
    if T013_STARTED or SEALED_TEST_ACCESSED:
        raise PreflightError(
            "prospective supervisor refuses T013 or sealed-test access"
        )
    if require_paid_authorization:
        require_prospective_authorized()
        if not PAID_EXECUTION_AUTHORIZED or not PROSPECTIVE_EVALUATION_AUTHORIZED:
            raise PreflightError("paid execution is not authorized")
    dest = production_dir(root)
    dest.mkdir(parents=True, exist_ok=True)
    pid_path = dest / "supervisor.pid"
    if pid_path.is_file():
        existing = pid_path.read_text(encoding="utf-8").strip()
        if existing and existing != str(os.getpid()):
            raise PreflightError(
                "prospective supervisor already recorded; automatic relaunch is refused"
            )
    pid_path.write_text(f"{os.getpid()}\n", encoding="utf-8")
    results = []
    n_invocations = n_evaluation_invocations()
    for index in range(n_invocations):
        invocation_id = f"{CAMPAIGN_ID}-gpu_{index:04d}"
        state_path = dest / invocation_id / "campaign_state.json"
        if state_path.is_file():
            prior = json.loads(state_path.read_text(encoding="utf-8"))
            if prior.get("status") in {"running", "launching", "complete", "failed"}:
                raise PreflightError(
                    "prospective campaign already has a recorded launch; "
                    "automatic relaunch is refused"
                )
        payload = {
            "stage": "prospective_positive_control",
            "invocation_id": invocation_id,
            "root": "/root",
            "output_dir": f"{MODAL_OUTPUT_DIR}/{invocation_id}",
            "model_path": "/models/moe_huginn/500b",
            "prompt_start": index * N_PROMPTS_PER_INVOCATION,
            "prompt_count": N_PROMPTS_PER_INVOCATION,
            "resume_authorized": False,
            "t013": False,
            "sealed_test": False,
        }
        invocation_dir = dest / invocation_id
        invocation_dir.mkdir(parents=True, exist_ok=True)
        (invocation_dir / "launch_payload.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        try:
            result = launch_prospective_campaign(
                payload=payload,
                backend=ProductionProspectiveBackend(),
                output_dir=invocation_dir,
                require_paid_authorization=require_paid_authorization,
                stage_ledger=root / OUTPUT_DIR / "stage_ledger.json",
                project_ledger=root / "results" / "budget_ledger.json",
                remote_volume_path=f"ipr03_prospective/outputs/{invocation_id}",
            )
        except Exception as exc:
            failure = {
                "ok": False,
                "invocation_id": invocation_id,
                "error": {"type": type(exc).__name__, "message": str(exc)},
                "automatic_relaunch": False,
                "partial_results_preserved": True,
            }
            (invocation_dir / "supervisor_failure.json").write_text(
                json.dumps(failure, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            raise
        results.append(result)
    chunk_results = []
    for index in range(n_invocations):
        invocation_id = f"{CAMPAIGN_ID}-gpu_{index:04d}"
        retrieved = dest / invocation_id / "retrieved"
        matches = list(retrieved.rglob("result.json"))
        if not matches:
            raise PreflightError(
                f"prospective invocation {invocation_id} lacks a retrieved result"
            )
        chunk_results.append(json.loads(matches[0].read_text(encoding="utf-8")))
    partitions = load_frozen_partitions(root)
    aggregated = aggregate_evaluation_chunks(
        chunk_results,
        expected_prompts=len(partitions["evaluation_record_ids"]),
        require_frozen_direction=True,
        require_success_gates=True,
    )
    if list(aggregated["record_ids"]) != list(partitions["evaluation_record_ids"]):
        raise PreflightError(
            "aggregated evaluation record identifiers drifted from the locked partition"
        )
    (dest / "aggregated_result.json").write_text(
        json.dumps(aggregated, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    summary = {
        "ok": True,
        "n_invocations": n_invocations,
        "automatic_relaunch": False,
        "results": results,
        "aggregated_ok": aggregated["ok"],
    }
    (dest / "supervisor_result.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    result = supervise_prospective_campaign()
    print(
        json.dumps(
            {"ok": result.get("ok"), "n_invocations": result.get("n_invocations")}
        )
    )


if __name__ == "__main__":
    main()
