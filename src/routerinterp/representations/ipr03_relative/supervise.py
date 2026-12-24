"""Durable local supervisor for the locked relative-dose successor."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_prospective.preflight import state_sha256
from routerinterp.representations.ipr03_relative.aggregate import (
    aggregate_evaluation_chunks,
)
from routerinterp.representations.ipr03_relative.authorization import (
    require_relative_authorized,
)
from routerinterp.representations.ipr03_relative.lifecycle import (
    ProductionRelativeBackend,
    launch_relative_campaign,
)
from routerinterp.representations.ipr03_relative.partitions import (
    load_frozen_partitions,
)
from routerinterp.representations.ipr03_relative.spec import (
    CAMPAIGN_ID,
    EVALUATION_STAGE,
    INDEPENDENT_PRELAUNCH_REVIEW_CLEARED,
    MODAL_OUTPUT_DIR,
    N_PROMPTS_PER_INVOCATION,
    N_PROSPECTIVE_EVALUATION_PROMPTS,
    OUTPUT_DIR,
    PAID_EXECUTION_AUTHORIZED,
    PREFLIGHT_INVOCATION_ID,
    PREFLIGHT_STAGE,
    PRODUCTION_DIR,
    RANGE_CONSTRAINT_REVISION_APPROVED,
    RELATIVE_EVALUATION_AUTHORIZED,
    SEALED_TEST_ACCESSED,
    T013_STARTED,
)


def production_dir(root: Path | None = None) -> Path:
    return (root or repo_root()) / PRODUCTION_DIR


def n_evaluation_invocations() -> int:
    import math

    return int(
        math.ceil(N_PROSPECTIVE_EVALUATION_PROMPTS / N_PROMPTS_PER_INVOCATION)
    )


def _load_authenticated_preflight(dest: Path, preflight_id: str) -> dict[str, Any]:
    retrieved = dest / preflight_id / "retrieved"
    result_files = (
        list(retrieved.rglob("result.json")) if retrieved.is_dir() else []
    )
    state_files = (
        list(retrieved.rglob("carried_states.json")) if retrieved.is_dir() else []
    )
    if not result_files:
        raise PreflightError("numerical preflight retrieval produced no result")
    if not state_files:
        raise PreflightError("numerical preflight retrieval produced no carried states")
    observed = json.loads(result_files[0].read_text(encoding="utf-8"))
    if observed.get("ok") is not True:
        raise PreflightError(
            "numerical preflight failed; intervention execution is refused"
        )
    if observed.get("intervention_packs_executed"):
        raise PreflightError("numerical preflight executed intervention packs")
    carried = json.loads(state_files[0].read_text(encoding="utf-8"))
    hashes: dict[str, str] = {}
    for row in carried.get("states") or []:
        record_id = str(row["record_id"])
        recorded = str(row["state_sha256"])
        if "carried_state" not in row:
            raise PreflightError(
                "authenticated preflight carried state is missing for "
                f"{record_id}"
            )
        recomputed = state_sha256(row["carried_state"])
        if recomputed != recorded:
            raise PreflightError(
                "authenticated preflight carried-state hash does not match "
                f"the archived state for {record_id}"
            )
        hashes[record_id] = recorded
    n_prompts = int(observed.get("n_prompts") or 0)
    if len(hashes) != n_prompts or n_prompts != N_PROSPECTIVE_EVALUATION_PROMPTS:
        raise PreflightError(
            "authenticated preflight carried-state hashes are incomplete"
        )
    result_hashes = {
        str(key): str(value)
        for key, value in (observed.get("carried_state_hashes") or {}).items()
    }
    if result_hashes and result_hashes != hashes:
        raise PreflightError(
            "preflight result hashes differ from recomputed carried-state hashes"
        )
    return {
        "ok": True,
        "result": observed,
        "carried_hashes": hashes,
        "carried_states_path": str(state_files[0]),
        "result_path": str(result_files[0]),
    }


def recover_relative_invocation(
    invocation_id: str,
    *,
    root: Path | None = None,
) -> dict[str, Any]:
    """Stop, retrieve and settle one invocation. Never relaunch."""
    from routerinterp.representations.ipr03_relative.lifecycle import (
        ProductionRelativeBackend,
    )

    root = Path(root) if root is not None else repo_root()
    dest = production_dir(root) / invocation_id
    identity_path = dest / "launch_identity.json"
    if not identity_path.is_file():
        raise PreflightError(
            "relative-dose recovery requires a persisted launch identity"
        )
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    app_id = str(identity.get("app_id") or "")
    if not app_id:
        raise PreflightError("relative-dose recovery identity lacks app_id")
    backend = ProductionRelativeBackend()
    stop = backend.stop_app(app_id)
    remote = f"ipr03_relative/outputs/{invocation_id}"
    retrieve_dir = dest / "retrieved"
    try:
        retrieve = backend.volume_get(remote, retrieve_dir)
    except Exception as exc:  # noqa: BLE001
        retrieve = {"returncode": 1, "error": f"{type(exc).__name__}: {exc}"}
    try:
        billing = backend.capture_billing(app_id)
    except Exception as exc:  # noqa: BLE001
        billing = {
            "ok": False,
            "app_id": app_id,
            "error": f"{type(exc).__name__}: {exc}",
        }
    payload = {
        "ok": bool(stop.get("verified") or stop.get("verified_termination")),
        "invocation_id": invocation_id,
        "app_id": app_id,
        "automatic_relaunch": False,
        "scientific_rerun": False,
        "stop": stop,
        "retrieve": retrieve,
        "billing": billing,
        "recovery_without_relaunch": True,
    }
    (dest / "supervisor_recovery.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    return payload


def _preserve_available_aggregate(
    dest: Path,
    root: Path,
    n_invocations: int,
) -> dict[str, Any] | None:
    chunk_results = []
    missing = []
    for index in range(n_invocations):
        invocation_id = f"{CAMPAIGN_ID}-gpu_{index:04d}"
        retrieved = dest / invocation_id / "retrieved"
        matches = list(retrieved.rglob("result.json")) if retrieved.is_dir() else []
        raw_matches = (
            list(retrieved.rglob("raw_measurements.json"))
            if retrieved.is_dir()
            else []
        )
        source = raw_matches[0] if raw_matches else (matches[0] if matches else None)
        if source is None:
            missing.append(invocation_id)
            continue
        chunk_results.append(json.loads(source.read_text(encoding="utf-8")))
    payload: dict[str, Any]
    if missing or len(chunk_results) != n_invocations:
        payload = {
            "ok": False,
            "n_chunks_available": len(chunk_results),
            "missing_invocations": missing,
            "raw_chunk_results": chunk_results,
            "raw_measurements_preserved": bool(chunk_results),
            "scientific_gate_validated": False,
            "negative_aggregate_preserved": True,
            "never_pool_with_original_prospective": True,
        }
        (dest / "aggregated_result.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
        return payload
    partitions = load_frozen_partitions(root)
    try:
        aggregated = aggregate_evaluation_chunks(
            chunk_results,
            expected_prompts=len(partitions["evaluation_record_ids"]),
            require_frozen_direction=True,
            require_success_gates=False,
            require_preflight_consistency=True,
        )
        if list(aggregated["record_ids"]) != list(
            partitions["evaluation_record_ids"]
        ):
            aggregated["ok"] = False
            aggregated.setdefault("gate_failures", []).append(
                "aggregated evaluation record identifiers drifted "
                "from the locked partition"
            )
    except Exception as exc:  # noqa: BLE001
        aggregated = {
            "ok": False,
            "error": {"type": type(exc).__name__, "message": str(exc)},
            "raw_chunk_results": chunk_results,
            "raw_measurements_preserved": True,
            "scientific_gate_validated": False,
            "negative_aggregate_preserved": True,
            "never_pool_with_original_prospective": True,
        }
    (dest / "aggregated_result.json").write_text(
        json.dumps(aggregated, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    return aggregated


def supervise_relative_campaign(
    *,
    root: Path | None = None,
    require_paid_authorization: bool = True,
) -> dict[str, Any]:
    """Launch the relative-dose successor. Automatic relaunch is refused."""
    root = Path(root) if root is not None else repo_root()
    if T013_STARTED or SEALED_TEST_ACCESSED:
        raise PreflightError(
            "relative-dose supervisor refuses T013 or sealed-test access"
        )
    if not RANGE_CONSTRAINT_REVISION_APPROVED:
        raise PreflightError(
            "relative-dose launch is blocked pending explicit external "
            "approval of any revised range constraint"
        )
    if not INDEPENDENT_PRELAUNCH_REVIEW_CLEARED:
        raise PreflightError(
            "relative-dose launch is blocked pending independent pre-launch review"
        )
    if require_paid_authorization:
        require_relative_authorized()
        if not PAID_EXECUTION_AUTHORIZED or not RELATIVE_EVALUATION_AUTHORIZED:
            raise PreflightError("paid execution is not authorized")
    dest = production_dir(root)
    dest.mkdir(parents=True, exist_ok=True)
    pid_path = dest / "supervisor.pid"
    if pid_path.is_file():
        existing = pid_path.read_text(encoding="utf-8").strip()
        if existing and existing != str(os.getpid()):
            raise PreflightError(
                "relative-dose supervisor already recorded; "
                "automatic relaunch is refused"
            )
    pid_path.write_text(f"{os.getpid()}\n", encoding="utf-8")
    results = []
    n_eval_invocations = n_evaluation_invocations()
    preflight_id = PREFLIGHT_INVOCATION_ID
    preflight_state = dest / preflight_id / "campaign_state.json"
    if preflight_state.is_file():
        prior = json.loads(preflight_state.read_text(encoding="utf-8"))
        if prior.get("status") in {"running", "launching", "complete", "failed"}:
            raise PreflightError(
                "relative-dose campaign already has a recorded launch; "
                "automatic relaunch is refused"
            )
    preflight_payload = {
        "stage": PREFLIGHT_STAGE,
        "invocation_id": preflight_id,
        "root": "/root",
        "output_dir": f"{MODAL_OUTPUT_DIR}/{preflight_id}",
        "model_path": "/models/moe_huginn/500b",
        "prompt_start": 0,
        "prompt_count": N_PROSPECTIVE_EVALUATION_PROMPTS,
        "resume_authorized": False,
        "t013": False,
        "sealed_test": False,
        "run_abcd": False,
    }
    preflight_dir = dest / preflight_id
    preflight_dir.mkdir(parents=True, exist_ok=True)
    (preflight_dir / "launch_payload.json").write_text(
        json.dumps(preflight_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    try:
        preflight_result = launch_relative_campaign(
            payload=preflight_payload,
            backend=ProductionRelativeBackend(),
            output_dir=preflight_dir,
            require_paid_authorization=require_paid_authorization,
            stage_ledger=root / OUTPUT_DIR / "stage_ledger.json",
            project_ledger=root / "results" / "budget_ledger.json",
            remote_volume_path=f"ipr03_relative/outputs/{preflight_id}",
        )
    except Exception as exc:
        failure = {
            "ok": False,
            "invocation_id": preflight_id,
            "error": {"type": type(exc).__name__, "message": str(exc)},
            "automatic_relaunch": False,
            "partial_results_preserved": True,
            "evaluation_started": False,
        }
        (preflight_dir / "supervisor_failure.json").write_text(
            json.dumps(failure, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        raise
    authenticated = _load_authenticated_preflight(dest, preflight_id)
    results.append(preflight_result)
    n_invocations = n_eval_invocations
    for index in range(n_invocations):
        invocation_id = f"{CAMPAIGN_ID}-gpu_{index:04d}"
        state_path = dest / invocation_id / "campaign_state.json"
        if state_path.is_file():
            prior = json.loads(state_path.read_text(encoding="utf-8"))
            if prior.get("status") in {"running", "launching", "complete", "failed"}:
                raise PreflightError(
                    "relative-dose campaign already has a recorded launch; "
                    "automatic relaunch is refused"
                )
        payload = {
            "stage": EVALUATION_STAGE,
            "invocation_id": invocation_id,
            "root": "/root",
            "output_dir": f"{MODAL_OUTPUT_DIR}/{invocation_id}",
            "model_path": "/models/moe_huginn/500b",
            "prompt_start": index * N_PROMPTS_PER_INVOCATION,
            "prompt_count": N_PROMPTS_PER_INVOCATION,
            "resume_authorized": False,
            "t013": False,
            "sealed_test": False,
            "preflight_invocation_id": preflight_id,
            "preflight_authenticated": True,
            "preflight_carried_hashes": authenticated["carried_hashes"],
        }
        invocation_dir = dest / invocation_id
        invocation_dir.mkdir(parents=True, exist_ok=True)
        (invocation_dir / "launch_payload.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        try:
            result = launch_relative_campaign(
                payload=payload,
                backend=ProductionRelativeBackend(),
                output_dir=invocation_dir,
                require_paid_authorization=require_paid_authorization,
                stage_ledger=root / OUTPUT_DIR / "stage_ledger.json",
                project_ledger=root / "results" / "budget_ledger.json",
                remote_volume_path=f"ipr03_relative/outputs/{invocation_id}",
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
            _preserve_available_aggregate(dest, root, n_invocations)
            raise
        results.append(result)
    aggregated = _preserve_available_aggregate(dest, root, n_invocations)
    if aggregated is None:
        raise PreflightError("relative-dose aggregation produced no result")
    if not aggregated.get("ok"):
        raise PreflightError(
            "relative-dose scientific gates failed after aggregate results were written"
        )
    summary = {
        "ok": True,
        "n_invocations": n_invocations + 1,
        "n_evaluation_invocations": n_invocations,
        "preflight_invocation_id": preflight_id,
        "automatic_relaunch": False,
        "results": results,
        "aggregated_ok": aggregated["ok"],
        "never_pool_with_original_prospective": True,
    }
    (dest / "supervisor_result.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    result = supervise_relative_campaign()
    print(
        json.dumps(
            {"ok": result.get("ok"), "n_invocations": result.get("n_invocations")}
        )
    )


if __name__ == "__main__":
    main()
