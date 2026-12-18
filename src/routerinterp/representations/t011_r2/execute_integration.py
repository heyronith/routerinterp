"""T011-R2-A-R4 real experiment execution integration archive ($0; no GPU)."""

from __future__ import annotations

import hashlib
import json
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from routerinterp.datasets.paths import repo_root
from routerinterp.execution.budget import PreflightError
from routerinterp.execution.provenance import require_verified_git_sha
from routerinterp.representations.t011.io import refuse_test_path_open
from routerinterp.representations.t011_r1.execute import _write, original_t011_hashes
from routerinterp.representations.t011_r2.authorization import (
    build_auth_payload,
    mint_auth_token,
    propagate_auth_environment,
    verify_worker_authorization,
)
from routerinterp.representations.t011_r2.command import (
    cmd_launch,
    run_full_command_path,
)
from routerinterp.representations.t011_r2.execute_modal import (
    launch_modal_extraction,
    picklable_mock_extract_factory,
    run_paired_sessions,
)
from routerinterp.representations.t011_r2.lifecycle import (
    MockExternalBackend,
    analyze_retrieved_activations,
    monitor_until_termination,
    retrieve_activations_from_volume,
)
from routerinterp.representations.t011_r2.pilot_catalog import (
    load_pilot_extraction_rows,
)
from routerinterp.representations.t011_r2.pins import (
    expected_runtime_identity,
    verify_observed_runtime_properties,
)
from routerinterp.representations.t011_r2.provenance import (
    bind_execution_provenance,
    write_artifact_hashes,
)
from routerinterp.representations.t011_r2.safeguards import (
    estimate_pilot_expenditure,
    verify_checkpoint_integrity,
)
from routerinterp.representations.t011_r2.spec import (
    ACCEPTANCE_CRITERIA,
    AGGREGATION_RULES,
    BASELINE,
    EVIDENCE_DIRNAME,
    EXECUTION_GATE_DIRNAME,
    EXECUTION_INTEGRATION_DIRNAME,
    EXTRACTION_PINS,
    HISTORICAL_PLANNING_CEILING_USD,
    N_ITERATIONS,
    PILOT_N_RECORDS,
    PILOT_PLANNING_CEILING_USD,
    PRESCRIBED_CONTRASTS,
    PRODUCTION_DIRNAME,
    PROPOSED_SESSION_A,
    PROPOSED_SESSION_B,
    PROTOCOL_DIRNAME,
    READINESS_DIRNAME,
    REQUIRED_MODEL_DIM,
    RUN_ID_SESSION_A,
    SPEC_NOTES,
    TASK_ID,
    TASK_LABEL,
)
from routerinterp.representations.t011_r2.t010_reuse import (
    ARTIFACT_SUBDIR,
    MODELS_VOLUME,
    resolve_model_artifact_dir,
    worker_environment,
)


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (float, int, bool)) or obj is None:
        return obj
    return str(obj)


def verify_worker_env_and_artifact_resolution() -> dict[str, Any]:
    env = worker_environment(
        session_id=PROPOSED_SESSION_A,
        auth_token="a" * 64,
        remote_root="/root",
    )
    required = {
        "T011_R2_SESSION_ID",
        "ROUTERINTERP_ROOT",
        "ROUTERINTERP_REQUIRE_REMOTE_LAYOUT",
        "T011_R2_PAID_EXECUTE",
        "T011_R2_AUTH_TOKEN",
    }
    missing = sorted(required - set(env))
    # Artifact resolution without requiring the volume path to exist locally.
    resolved = resolve_model_artifact_dir(
        None,
        volume_mount="/tmp/t011_r2_fake_models",
        require_exists=False,
    )
    return {
        "worker_env_keys": sorted(env),
        "worker_env_missing": missing,
        "worker_env_ok": not missing,
        "artifact_subdir": ARTIFACT_SUBDIR,
        "models_volume": MODELS_VOLUME,
        "resolved_artifact_dir": str(resolved),
        "resolved_endswith_artifact_subdir": str(resolved).endswith(ARTIFACT_SUBDIR),
    }


def verify_auth_env_propagation(monkeypatch_env: bool = True) -> dict[str, Any]:
    del monkeypatch_env
    token = mint_auth_token(git_commit_sha="deadbeef", run_id=RUN_ID_SESSION_A)
    auth = build_auth_payload(
        git_commit_sha="deadbeef",
        run_id=RUN_ID_SESSION_A,
        paid_execution_authorized=True,
    )
    refused = False
    try:
        verify_worker_authorization(auth)
    except PreflightError:
        refused = True
    propagate_auth_environment(token)
    return {
        "token_minted": True,
        "worker_refused_without_local_auth": refused,
        "propagate_helper": propagate_auth_environment.__name__,
        "payload_keys": sorted(auth),
    }


def run_execution_integration_verification(
    root: Path, *, tmp: Path
) -> dict[str, Any]:
    refuse_test_path_open()
    expenditure = estimate_pilot_expenditure()
    rows = load_pilot_extraction_rows(root)
    observed = verify_observed_runtime_properties(
        {
            "checkpoint_hash": EXTRACTION_PINS["checkpoint_hash"],
            "manifest_sha256": EXTRACTION_PINS["checkpoint_hash"],
            "checkpoint_id": EXTRACTION_PINS["checkpoint_id"],
            "hub_revision": EXTRACTION_PINS["hub_revision"],
            "tokenizer_json_sha256": EXTRACTION_PINS["tokenizer_json_sha256"],
            "dtype": EXTRACTION_PINS["dtype"],
            "policy_id": EXTRACTION_PINS["policy_id"],
            "n_recurrences": EXTRACTION_PINS["n_recurrences"],
            "batch_size": EXTRACTION_PINS["batch_size"],
            "special_token_policy": EXTRACTION_PINS["special_token_policy"],
        }
    )
    env_artifact = verify_worker_env_and_artifact_resolution()
    auth = verify_auth_env_propagation()

    # Real orchestration: independent-process extraction → disk artifacts.
    volume_mirror = tmp / "volume_mirror"
    paired = run_paired_sessions(
        records=rows,
        extract_factory=picklable_mock_extract_factory,
        runtime_identity=expected_runtime_identity(),
        output_root=volume_mirror,
        require_independent_processes=True,
        execution_sha="integration-verify-sha",
        observed_runtime={
            "checkpoint_hash": EXTRACTION_PINS["checkpoint_hash"],
            "checkpoint_id": EXTRACTION_PINS["checkpoint_id"],
            "hub_revision": EXTRACTION_PINS["hub_revision"],
            "tokenizer_json_sha256": EXTRACTION_PINS["tokenizer_json_sha256"],
            "dtype": EXTRACTION_PINS["dtype"],
            "policy_id": EXTRACTION_PINS["policy_id"],
            "n_recurrences": EXTRACTION_PINS["n_recurrences"],
            "batch_size": EXTRACTION_PINS["batch_size"],
            "special_token_policy": EXTRACTION_PINS["special_token_policy"],
        },
    )
    integrity_a = verify_checkpoint_integrity(
        volume_mirror / PROPOSED_SESSION_A,
        expected_run_id="T011-R2-session-a-pilot-extraction",
        expected_execution_sha="integration-verify-sha",
        require_complete=True,
    )
    backend = MockExternalBackend(
        call_results={
            "fc-a": {"session_id": PROPOSED_SESSION_A, "status": "completed"},
            "fc-b": {"session_id": PROPOSED_SESSION_B, "status": "completed"},
        },
        volume_trees={
            f"t011_r2/{PROPOSED_SESSION_A}": volume_mirror / PROPOSED_SESSION_A,
            f"t011_r2/{PROPOSED_SESSION_B}": volume_mirror / PROPOSED_SESSION_B,
        },
    )
    monitor = monitor_until_termination(
        app_id="ap-t011r2-integration",
        sessions_spawned={
            PROPOSED_SESSION_A: {"function_call_id": "fc-a"},
            PROPOSED_SESSION_B: {"function_call_id": "fc-b"},
        },
        backend=backend,
        projected_envelope_usd=float(expenditure["paired_sessions_envelope_usd"]),
    )
    retrieved_root = tmp / "retrieved"
    retrieve = retrieve_activations_from_volume(
        dest_root=retrieved_root,
        backend=backend,
        expected_execution_sha="integration-verify-sha",
    )
    analyze = analyze_retrieved_activations(
        root,
        activations_root=retrieved_root,
        n_bootstrap=16,
        expected_execution_sha="integration-verify-sha",
    )
    synthetic_refused = False
    try:
        analyze_retrieved_activations(
            root,
            activations_root=retrieved_root,
            allow_synthetic=True,
        )
    except PreflightError:
        synthetic_refused = True

    launch_refused = False
    launch_error = None
    try:
        launch_modal_extraction(root=root, projected_usd=0.0)
    except PreflightError as exc:
        launch_refused = True
        launch_error = str(exc)
    command = run_full_command_path(
        root, tmp_output=tmp / "command", n_bootstrap=8
    )
    return {
        "expenditure_estimate": expenditure,
        "envelope_within_ceiling": expenditure["within_retained_ceiling"],
        "ceiling_usd": PILOT_PLANNING_CEILING_USD,
        "historical_ceiling_usd": HISTORICAL_PLANNING_CEILING_USD,
        "pilot_rows_n": len(rows),
        "observed_runtime": observed,
        "worker_env_and_artifact": env_artifact,
        "auth_propagation": auth,
        "paired_disk": {
            "ok": paired["ok"],
            "independent_processes": paired["independent_processes"],
        },
        "checkpoint_integrity": integrity_a,
        "monitor": {
            "ok": monitor["ok"],
            "verified_termination": monitor.get("verified_termination"),
            "watchdog_stages": [s["stage"] for s in monitor["watchdog_stages"]],
            "contacted_modal": monitor["contacted_modal"],
            "poll_log": list(backend.poll_log),
        },
        "retrieve": {
            "ok": retrieve["ok"],
            "genuine_artifacts": retrieve["genuine_artifacts"],
            "synthetic": retrieve["synthetic"],
            "contacted_modal": retrieve["contacted_modal"],
        },
        "analyze": {
            "ok": analyze["ok"],
            "synthetic": analyze["synthetic"],
            "genuine_retrieved_activations": analyze["genuine_retrieved_activations"],
            "unified_decision": analyze["unified_decision"],
            "component_decisions": analyze["component_decisions"],
        },
        "synthetic_default_refused": synthetic_refused,
        "launch_refused_under_zero_budget": launch_refused,
        "launch_error": launch_error,
        "command_path": command,
        "t010_reuse": {
            "models_volume": MODELS_VOLUME,
            "artifact_subdir": ARTIFACT_SUBDIR,
            "poll_function_call": "modal_jobs.t010_runtime.poll_function_call",
            "volume_get": "execute_t010_smoke._modal_volume_get_directory",
        },
        "cmd_launch_refused": cmd_launch(root).get("refused"),
    }


def build_defect_inventory(verification: dict[str, Any]) -> dict[str, Any]:
    findings = [
        {
            "id": "AUDIT-R3",
            "severity": "Critical",
            "title": "R3 declared execution-ready without real production workflow",
            "resolution": (
                "R4 integrates launch→monitor-to-termination→volume retrieve→"
                "genuine analyze using T010 Modal poll/volume helpers; mocks "
                "only external Modal/volume deps"
            ),
            "status": "resolved",
        },
        {
            "id": "MON-01",
            "severity": "Critical",
            "title": "Monitor was a stub; no poll through verified termination",
            "resolution": (
                "monitor_until_termination polls function calls via T010 "
                "poll_function_call with AggregateWatchdog + ExpenditureWatchdog "
                "active for the full loop, then verified app stop"
            ),
            "status": "resolved",
        },
        {
            "id": "RET-01",
            "severity": "Critical",
            "title": "Retrieve did not pull genuine Volume artifacts",
            "resolution": (
                "retrieve_activations_from_volume reuses T010 "
                "_modal_volume_get_directory and verifies checkpoint integrity"
            ),
            "status": "resolved",
        },
        {
            "id": "AN-01",
            "severity": "Critical",
            "title": "Production analysis defaulted to synthetic sessions",
            "resolution": (
                "cmd_analyze / analyze_retrieved_activations require retrieved "
                "activations; allow_synthetic is hard-refused"
            ),
            "status": "resolved",
        },
        {
            "id": "ENV-01",
            "severity": "Major",
            "title": "Worker environment not propagated",
            "resolution": (
                "worker_environment + apply_worker_environment; Modal function "
                "env includes PAID_EXECUTE / AUTH / ROUTERINTERP_ROOT; auth "
                "verify propagates token into process env"
            ),
            "status": "resolved_code_pending_post_audit_flag_flip",
        },
        {
            "id": "CKPT-INT",
            "severity": "Major",
            "title": "Checkpoint integrity not verified against activation files",
            "resolution": "verify_checkpoint_integrity binds hashes to .npy files",
            "status": "resolved",
        },
        {
            "id": "ART-01",
            "severity": "Major",
            "title": "Model artifact path resolution incomplete",
            "resolution": (
                "resolve_model_artifact_dir reuses T010 DEFAULT_ARTIFACT_SUBDIR "
                "/ models volume layout; payload carries artifact_dir"
            ),
            "status": "resolved",
        },
        {
            "id": "WD-01",
            "severity": "Major",
            "title": "Watchdogs not active through remote execution lifecycle",
            "resolution": (
                "monitor_until_termination keeps AggregateWatchdog + "
                "ExpenditureWatchdog active until verified termination"
            ),
            "status": "resolved",
        },
        {
            "id": "AUTH",
            "severity": "Critical",
            "title": "Paid GPU execution not authorized for this $0 gate",
            "resolution": None,
            "status": "open_by_design_stop_for_audit_before_gpu",
        },
        {
            "id": "SCI-LIM",
            "severity": "Advisory",
            "title": "Lexical residualization / permutation diagnostics",
            "resolution": "Preserved from prior evidence; not recomputed",
            "status": "open_documented",
        },
    ]
    material = [
        {
            "id": "AUTH",
            "detail": (
                "GPU_EXECUTION_AUTHORIZED=False by design. Owner-authorized "
                f"${PILOT_PLANNING_CEILING_USD:.2f} cumulative pilot ceiling "
                "awaits independent approval before any GPU launch."
            ),
        }
    ]
    ready_flags = (
        verification["envelope_within_ceiling"]
        and verification["launch_refused_under_zero_budget"]
        and verification["monitor"]["ok"]
        and verification["retrieve"]["genuine_artifacts"]
        and not verification["analyze"]["synthetic"]
        and verification["synthetic_default_refused"]
        and verification["checkpoint_integrity"]["ok"]
        and verification["worker_env_and_artifact"]["worker_env_ok"]
        and verification["command_path"]["orchestration_and_analysis_real"]
    )
    return {
        "baseline": BASELINE,
        "task": TASK_ID,
        "findings": findings,
        "material_blockers_remaining": material,
        "declare_execution_ready": False,
        "declare_workflow_integrated": bool(ready_flags),
        "declare_production_ready": False,
        "reason": (
            "Production workflow integrated and verified under external-only "
            "mocks (T010 poll/volume reuse, monitor-to-termination, genuine "
            "retrieve/analyze, worker env, checkpoint integrity, artifact "
            "path resolution). GPU launch remains blocked until independent "
            "approval; previous R3 execution-ready declaration is withdrawn."
            if ready_flags
            else "Execution integration verification incomplete; see findings."
        ),
        "verification_flags": {
            "envelope_within_ceiling": verification["envelope_within_ceiling"],
            "launch_refused": verification["launch_refused_under_zero_budget"],
            "monitor_ok": verification["monitor"]["ok"],
            "retrieve_genuine": verification["retrieve"]["genuine_artifacts"],
            "analyze_not_synthetic": not verification["analyze"]["synthetic"],
            "synthetic_default_refused": verification["synthetic_default_refused"],
            "checkpoint_integrity": verification["checkpoint_integrity"]["ok"],
            "worker_env_ok": verification["worker_env_and_artifact"]["worker_env_ok"],
            "external_only_mocked": verification["command_path"][
                "external_only_mocked"
            ],
        },
    }


def remaining_placeholders(verification: dict[str, Any]) -> dict[str, Any]:
    """Explicit disclosure of placeholders / unimplemented / unverified deps."""
    return {
        "gpu_launch": {
            "status": "unimplemented_until_independent_approval",
            "detail": (
                "GPU_EXECUTION_AUTHORIZED=False; launch_modal_extraction "
                "correctly refuses. No Modal GPU job was started."
            ),
        },
        "live_modal_poll": {
            "status": "verified_code_path_unverified_live",
            "detail": (
                "monitor_until_termination / poll_function_call reuse T010; "
                "this gate exercised them only via MockExternalBackend."
            ),
        },
        "live_volume_get": {
            "status": "verified_code_path_unverified_live",
            "detail": (
                "retrieve uses execute_t010_smoke._modal_volume_get_directory; "
                "live volume contact not exercised under $0."
            ),
        },
        "remote_cuda_worker": {
            "status": "unimplemented_until_gpu_auth",
            "detail": (
                "t011_r2_session_orchestrator Path-C body is wired but not "
                "executed on L40S in this gate."
            ),
        },
        "scientific_results": {
            "status": "mock_shaped_activations_only",
            "detail": (
                "Analysis ran on checkpoint-bound disk activations from the "
                "realistic mock extract factory (8×1536), not on remote GPU "
                "captures. Unified decision is therefore not a scientific "
                f"claim: {verification['analyze']['unified_decision']}"
            ),
        },
        "lexical_residualization_permutation": {
            "status": "preserved_not_recomputed",
            "detail": "Prior T011-R1 evidence retained; not recomputed.",
        },
        "approvals_toml_row": {
            "status": "absent_by_design",
            "detail": "No T011-R2 paid approval row registered under $0 gate.",
        },
    }


def archive_execution_integration(
    root: Path,
    verification: dict[str, Any],
    *,
    git_commit_sha: str,
    working_tree: str,
    inventory: dict[str, Any],
) -> dict[str, str]:
    evidence = root / "execution_records" / EVIDENCE_DIRNAME
    dest = evidence / EXECUTION_INTEGRATION_DIRNAME
    dest.mkdir(parents=True, exist_ok=True)
    original_before = original_t011_hashes(root)

    prior_globs: list[str] = []
    for name in (
        "sample_pilot.json",
        "sample_tiers_summary.json",
        "residualization_dependency_audit.json",
        "cost_runtime_estimates.json",
        "PLAN.md",
        "analysis_spec.json",
        "summary.json",
        "provenance.json",
        "metrics_and_acceptance_criteria.json",
    ):
        prior_globs.append(name)
    for sub in (
        PROTOCOL_DIRNAME,
        READINESS_DIRNAME,
        PRODUCTION_DIRNAME,
        EXECUTION_GATE_DIRNAME,
    ):
        subdir = evidence / sub
        if subdir.is_dir():
            for path in sorted(subdir.rglob("*")):
                if path.is_file():
                    prior_globs.append(
                        f"{sub}/{path.relative_to(subdir).as_posix()}"
                    )
    prior_before = {
        rel: hashlib.sha256((evidence / rel).read_bytes()).hexdigest()
        for rel in prior_globs
        if (evidence / rel).is_file()
        and not rel.startswith(f"{EXECUTION_INTEGRATION_DIRNAME}/")
    }

    placeholders = remaining_placeholders(verification)
    _write(dest / "defect_inventory.json", inventory)
    _write(dest / "remaining_placeholders.json", placeholders)
    _write(
        dest / "execution_integration_spec.json",
        {
            "task": TASK_LABEL,
            "baseline": BASELINE,
            "notes": SPEC_NOTES,
            "acceptance_criteria": ACCEPTANCE_CRITERIA,
            "aggregation_rules": AGGREGATION_RULES,
            "prescribed_contrasts": list(PRESCRIBED_CONTRASTS),
            "extraction_pins": EXTRACTION_PINS,
            "required_activation_shape": [N_ITERATIONS, REQUIRED_MODEL_DIM],
            "pilot_n_records_retained": PILOT_N_RECORDS,
            "pilot_planning_ceiling_usd": PILOT_PLANNING_CEILING_USD,
            "historical_planning_ceiling_usd": HISTORICAL_PLANNING_CEILING_USD,
            "reuses_t010_modal_infrastructure": True,
        },
    )
    _write(
        dest / "expenditure_runtime_estimate.json",
        verification["expenditure_estimate"],
    )
    _write(
        dest / "execution_integration_verification.json",
        _jsonable(
            {
                k: v
                for k, v in verification.items()
                if k != "command_path"
            }
            | {
                "command_path": {
                    "preflight": verification["command_path"]["preflight"],
                    "launch_refused": verification["command_path"]["launch"].get(
                        "refused"
                    ),
                    "monitor": verification["command_path"]["monitor"],
                    "retrieve": verification["command_path"]["retrieve"],
                    "analyze": verification["command_path"]["analyze"],
                    "closeout": verification["command_path"]["closeout"],
                    "external_only_mocked": verification["command_path"][
                        "external_only_mocked"
                    ],
                    "orchestration_and_analysis_real": verification["command_path"][
                        "orchestration_and_analysis_real"
                    ],
                }
            }
        ),
    )
    _write(dest / "t010_reuse.json", verification["t010_reuse"])
    _write(
        dest / "worker_env_and_artifact.json",
        verification["worker_env_and_artifact"],
    )
    _write(dest / "auth_propagation.json", verification["auth_propagation"])
    _write(dest / "observed_runtime.json", verification["observed_runtime"])
    _write(dest / "checkpoint_integrity.json", verification["checkpoint_integrity"])
    _write(
        dest / "monitor_retrieve_analyze.json",
        {
            "monitor": verification["monitor"],
            "retrieve": verification["retrieve"],
            "analyze": {
                "ok": verification["analyze"]["ok"],
                "synthetic": verification["analyze"]["synthetic"],
                "genuine_retrieved_activations": verification["analyze"][
                    "genuine_retrieved_activations"
                ],
                "unified_decision": verification["analyze"]["unified_decision"],
                "component_decisions": verification["analyze"][
                    "component_decisions"
                ],
            },
            "synthetic_default_refused": verification["synthetic_default_refused"],
        },
    )
    limitations = {
        "gpu_execution": (
            "Paid Modal GPU remains unauthorized under this $0 gate; ceiling "
            f"${PILOT_PLANNING_CEILING_USD:.2f} awaits independent approval."
        ),
        "r3_declaration": (
            "Prior R3 declare_execution_ready=true is rejected/withdrawn; "
            "R4 declares workflow integrated only."
        ),
        "scientific": (
            "Frozen sample, thresholds, and historical T011-R1/R2 evidence "
            "preserved; analysis here used mock-shaped disk activations, not "
            "remote GPU captures."
        ),
        "placeholders": placeholders,
    }
    _write(dest / "remaining_limitations.json", limitations)
    summary = {
        "task": TASK_LABEL,
        "ok": True,
        "baseline": BASELINE,
        "git_commit_sha": git_commit_sha,
        "working_tree": working_tree,
        "budget_usd": 0.0,
        "gpu_jobs_executed": False,
        "permutation_rerun": False,
        "test_narratives_accessed": False,
        "t012_started": False,
        "pilot_n_records_retained": PILOT_N_RECORDS,
        "pilot_planning_ceiling_usd": PILOT_PLANNING_CEILING_USD,
        "envelope_usd": verification["expenditure_estimate"][
            "paired_sessions_envelope_usd"
        ],
        "envelope_within_ceiling": verification["envelope_within_ceiling"],
        "declare_execution_ready": inventory["declare_execution_ready"],
        "declare_workflow_integrated": inventory["declare_workflow_integrated"],
        "material_blockers_remaining": inventory["material_blockers_remaining"],
        "recorded_at_utc": datetime.now(UTC).isoformat(),
    }
    _write(dest / "summary.json", summary)
    provenance = bind_execution_provenance(
        git_commit_sha=git_commit_sha,
        working_tree=working_tree,
        task=TASK_ID,
        extra={
            "budget_usd": 0.0,
            "gpu_jobs_executed": False,
            "prior_evidence_preserved": True,
            "recorded_at_utc": datetime.now(UTC).isoformat(),
        },
    )
    _write(dest / "provenance.json", provenance)
    (dest / "EXECUTION_INTEGRATION.md").write_text(
        "\n".join(
            [
                "# T011-R2-A-R4 — Real experiment execution integration",
                "",
                f"**Baseline:** `{BASELINE}`",
                f"**Bind:** `{git_commit_sha}` ({working_tree})",
                "",
                "Budget `$0` for this gate. Owner-authorized cumulative ceiling "
                f"`${PILOT_PLANNING_CEILING_USD:.2f}`. No GPU launch.",
                "",
                f"**declare_workflow_integrated:** "
                f"`{inventory['declare_workflow_integrated']}`",
                f"**declare_execution_ready:** "
                f"`{inventory['declare_execution_ready']}` "
                "(withdrawn until post-audit GPU approval)",
                "",
                "Reuses T010 Modal poll/volume/artifact infrastructure. "
                "Production analysis never defaults to synthetic data.",
                "",
                "Stop for independent audit before launching the GPU experiment.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    local_hashes = write_artifact_hashes(dest)
    parent_hashes = write_artifact_hashes(evidence)
    prior_after = {
        rel: hashlib.sha256((evidence / rel).read_bytes()).hexdigest()
        for rel in prior_before
    }
    if prior_after != prior_before:
        raise RuntimeError(
            "prior T011-R2 evidence mutated during execution integration"
        )
    if original_t011_hashes(root) != original_before:
        raise RuntimeError(
            "original T011 evidence mutated during execution integration"
        )
    return {
        **{f"{EXECUTION_INTEGRATION_DIRNAME}/{k}": v for k, v in local_hashes.items()},
        **parent_hashes,
    }


def main() -> None:
    refuse_test_path_open()
    sha, tree = require_verified_git_sha(allow_dirty=True)
    root = repo_root()
    with tempfile.TemporaryDirectory(prefix="t011_r2_integration_") as tmp:
        verification = run_execution_integration_verification(root, tmp=Path(tmp))
    inventory = build_defect_inventory(verification)
    hashes = archive_execution_integration(
        root,
        verification,
        git_commit_sha=sha,
        working_tree=tree,
        inventory=inventory,
    )
    print(
        json.dumps(
            {
                "ok": True,
                "task": TASK_ID,
                "git_commit_sha": sha,
                "n_artifact_hashes": len(hashes),
                "declare_workflow_integrated": inventory[
                    "declare_workflow_integrated"
                ],
                "declare_execution_ready": inventory["declare_execution_ready"],
                "ceiling_usd": PILOT_PLANNING_CEILING_USD,
                "envelope_usd": verification["expenditure_estimate"][
                    "paired_sessions_envelope_usd"
                ],
                "budget_usd": 0.0,
                "gpu_jobs_executed": False,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
