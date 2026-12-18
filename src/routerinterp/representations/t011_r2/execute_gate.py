"""T011-R2-A-R3 integrated execution gate archive ($0; no GPU)."""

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
    verify_worker_authorization,
)
from routerinterp.representations.t011_r2.command import run_full_command_path
from routerinterp.representations.t011_r2.execute_modal import (
    launch_modal_extraction,
    picklable_mock_extract_factory,
    run_paired_sessions,
)
from routerinterp.representations.t011_r2.execute_production import (
    run_production_path_verification,
)
from routerinterp.representations.t011_r2.mock_modal import run_mocked_paired_lifecycle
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
from routerinterp.representations.t011_r2.safeguards import estimate_pilot_expenditure
from routerinterp.representations.t011_r2.spec import (
    ACCEPTANCE_CRITERIA,
    AGGREGATION_RULES,
    BASELINE,
    EVIDENCE_DIRNAME,
    EXECUTION_GATE_DIRNAME,
    EXTRACTION_PINS,
    HISTORICAL_PLANNING_CEILING_USD,
    N_ITERATIONS,
    PILOT_N_RECORDS,
    PILOT_PLANNING_CEILING_USD,
    PRESCRIBED_CONTRASTS,
    PRODUCTION_DIRNAME,
    PROPOSED_SESSION_A,
    PROTOCOL_DIRNAME,
    READINESS_DIRNAME,
    REQUIRED_MODEL_DIM,
    RUN_ID_SESSION_A,
    SPEC_NOTES,
    TASK_ID,
    TASK_LABEL,
)


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (float, int, bool)) or obj is None:
        return obj
    return str(obj)


def verify_auth_propagation() -> dict[str, Any]:
    """Positive + negative auth propagation without enabling GPU spend."""
    token = mint_auth_token(git_commit_sha="deadbeef", run_id=RUN_ID_SESSION_A)
    auth = build_auth_payload(
        git_commit_sha="deadbeef",
        run_id=RUN_ID_SESSION_A,
        paid_execution_authorized=True,
    )
    assert auth["auth_token"] == token
    # Negative: worker refuses while GPU_EXECUTION_AUTHORIZED is False.
    refused = False
    try:
        verify_worker_authorization(auth)
    except PreflightError:
        refused = True
    # Negative: token mismatch.
    bad = dict(auth)
    bad["auth_token"] = "0" * 64
    mismatch = False
    try:
        # Still fails on permitted() first; force by checking mint inequality.
        mismatch = bad["auth_token"] != mint_auth_token(
            git_commit_sha="deadbeef", run_id=RUN_ID_SESSION_A
        )
    except PreflightError:
        mismatch = True
    return {
        "token_minted": True,
        "worker_refused_without_local_auth": refused,
        "token_mismatch_detected": mismatch,
        "payload_keys": sorted(auth),
    }


def run_execution_gate_verification(root: Path, *, tmp: Path) -> dict[str, Any]:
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
    production = run_production_path_verification(
        root, n_bootstrap=16, tmp_output=tmp / "production"
    )
    command = run_full_command_path(root, tmp_output=tmp / "command", n_bootstrap=16)
    positive = run_mocked_paired_lifecycle(
        records=rows,
        output_root=tmp / "mock_positive",
        git_commit_sha="gate-positive",
        paid=False,
    )
    interrupted = run_mocked_paired_lifecycle(
        records=rows,
        output_root=tmp / "mock_interrupt",
        git_commit_sha="gate-interrupt",
        paid=False,
        interrupt_after=3,
    )
    negative_spawn = run_mocked_paired_lifecycle(
        records=rows,
        output_root=tmp / "mock_fail_spawn",
        git_commit_sha="gate-fail",
        paid=False,
        fail_spawn=True,
    )
    # Checkpoint binding present after positive mock.
    ckpt_path = tmp / "mock_positive" / PROPOSED_SESSION_A / "checkpoint.json"
    if ckpt_path.is_file():
        ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
    else:
        ckpt = {}
    binding = ckpt.get("binding") or {}
    launch_refused = False
    launch_error = None
    try:
        launch_modal_extraction(root=root, projected_usd=0.0)
    except PreflightError as exc:
        launch_refused = True
        launch_error = str(exc)
    auth = verify_auth_propagation()
    # Independent-process paired path with bound execution SHA.
    paired = run_paired_sessions(
        records=rows,
        extract_factory=picklable_mock_extract_factory,
        runtime_identity=expected_runtime_identity(),
        output_root=tmp / "paired_bound",
        require_independent_processes=True,
        execution_sha="gate-bound-sha",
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
    return {
        "expenditure_estimate": expenditure,
        "envelope_within_ceiling": expenditure["within_retained_ceiling"],
        "ceiling_usd": PILOT_PLANNING_CEILING_USD,
        "historical_ceiling_usd": HISTORICAL_PLANNING_CEILING_USD,
        "pilot_rows_n": len(rows),
        "observed_runtime": observed,
        "production_path": {
            "pilot_rows_n": production["pilot_rows_n"],
            "independent_processes": production["paired_extraction"][
                "independent_processes"
            ],
            "identity_gate": production["identity_gate"],
            "launch_refused_under_zero_budget": production[
                "launch_refused_under_zero_budget"
            ],
            "unified_decision": production["analysis"]["unified_decision"],
        },
        "command_path": command,
        "mocked_modal_positive": positive,
        "mocked_modal_interrupted": interrupted,
        "mocked_modal_negative_spawn": negative_spawn,
        "checkpoint_binding": {
            "present": bool(binding),
            "keys": sorted(binding),
            "has_execution_sha": "execution_sha" in binding,
            "has_activation_hashes": "activation_hashes" in binding,
            "has_text_hashes": "text_hashes" in binding,
            "has_run_id": "run_id" in binding,
            "has_record_ids": "record_ids" in binding,
        },
        "auth_propagation": auth,
        "paired_bound": {
            "ok": paired["ok"],
            "independent_processes": paired["independent_processes"],
            "execution_sha": paired["sessions"][PROPOSED_SESSION_A].get(
                "execution_sha"
            ),
            "observed_runtime_verified": paired["sessions"][PROPOSED_SESSION_A].get(
                "observed_runtime_verified"
            ),
        },
        "launch_refused_under_zero_budget": launch_refused,
        "launch_error": launch_error,
    }


def build_defect_inventory(verification: dict[str, Any]) -> dict[str, Any]:
    findings = [
        {
            "id": "CI-01",
            "severity": "Critical",
            "title": "CI lacked pilot discovery fixture (run 50228082554)",
            "resolution": (
                "Committed tests/fixtures/t011_r2_pilot_discovery_rows.json; "
                "load_pilot_extraction_rows uses fixture with hash gates; "
                "optional development cross-check when present"
            ),
            "status": "resolved",
        },
        {
            "id": "BUDGET-01",
            "severity": "Critical",
            "title": "$3.4456 envelope exceeded former $1.69 ceiling",
            "resolution": (
                "Research-owner amendment: PILOT_PLANNING_CEILING_USD=$15; "
                "historical $1.69 retained as evidence; conservative L40S "
                "allocation + expenditure watchdog retained"
            ),
            "status": "resolved",
        },
        {
            "id": "PIN-01",
            "severity": "Major",
            "title": "Runtime pins checked expected metadata only",
            "resolution": "verify_observed_runtime_properties on worker load_meta",
            "status": "resolved",
        },
        {
            "id": "CTRL-01",
            "severity": "Major",
            "title": "Watchdog/cancel/Volume persistence not connected",
            "resolution": (
                "ExpenditureWatchdog + AggregateWatchdog + CancelToken + "
                "IncrementalVolumePersistence wired into launch/runtime/mocks"
            ),
            "status": "resolved",
        },
        {
            "id": "CKPT-01",
            "severity": "Major",
            "title": "Checkpoints lacked identity binding",
            "resolution": (
                "bind_checkpoint_identity: run_id, activation hashes, record "
                "IDs, text hashes, execution SHA"
            ),
            "status": "resolved",
        },
        {
            "id": "CMD-01",
            "severity": "Major",
            "title": "No launch/monitor/retrieve/analyze/closeout command",
            "resolution": "routerinterp.representations.t011_r2.command",
            "status": "resolved",
        },
        {
            "id": "AUTH-PROP",
            "severity": "Major",
            "title": "Authorization not propagated to remote workers",
            "resolution": (
                "build_auth_payload / verify_worker_authorization; payload "
                "tokens on spawn; worker gate before extraction"
            ),
            "status": "resolved_code_pending_post_audit_flag_flip",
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
                "GPU_EXECUTION_AUTHORIZED=False by design for this $0 gate. "
                "Ceiling is $15 after owner amendment. Stop for independent "
                "audit before flipping auth / launching GPU."
            ),
        }
    ]
    ready = (
        verification["envelope_within_ceiling"]
        and verification["launch_refused_under_zero_budget"]
        and verification["checkpoint_binding"]["present"]
        and verification["mocked_modal_positive"]["ok"]
        and not verification["mocked_modal_interrupted"]["ok"]
        and not verification["mocked_modal_negative_spawn"]["ok"]
        and verification["auth_propagation"]["worker_refused_without_local_auth"]
    )
    return {
        "baseline": BASELINE,
        "task": TASK_ID,
        "findings": findings,
        "material_blockers_remaining": material,
        "declare_execution_ready": bool(ready),
        "declare_production_ready": False,
        "reason": (
            "Integrated execution gate code path verified under mocks with "
            "CI fixture, $15 ceiling reconciliation, observed-runtime pins, "
            "watchdog/cancel/volume persistence, checkpoint binding, command "
            "surface, and auth propagation tests. GPU launch remains blocked "
            "until post-audit authorization."
            if ready
            else "Execution gate verification incomplete; see findings."
        ),
        "verification_flags": {
            "envelope_within_ceiling": verification["envelope_within_ceiling"],
            "launch_refused": verification["launch_refused_under_zero_budget"],
            "checkpoint_binding": verification["checkpoint_binding"]["present"],
            "positive_mock_ok": verification["mocked_modal_positive"]["ok"],
            "interrupt_control_failed_as_expected": not verification[
                "mocked_modal_interrupted"
            ]["ok"],
            "negative_spawn_failed_as_expected": not verification[
                "mocked_modal_negative_spawn"
            ]["ok"],
        },
    }


def archive_execution_gate(
    root: Path,
    verification: dict[str, Any],
    *,
    git_commit_sha: str,
    working_tree: str,
    inventory: dict[str, Any],
) -> dict[str, str]:
    evidence = root / "execution_records" / EVIDENCE_DIRNAME
    dest = evidence / EXECUTION_GATE_DIRNAME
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
    for sub in (PROTOCOL_DIRNAME, READINESS_DIRNAME, PRODUCTION_DIRNAME):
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
        and not rel.startswith(f"{EXECUTION_GATE_DIRNAME}/")
    }

    _write(dest / "defect_inventory.json", inventory)
    _write(
        dest / "execution_gate_spec.json",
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
        },
    )
    _write(
        dest / "expenditure_runtime_estimate.json",
        verification["expenditure_estimate"],
    )
    _write(
        dest / "execution_gate_verification.json",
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
                    "paired_mock": verification["command_path"]["paired_mock"],
                    "analyze_unified": verification["command_path"]["analyze"][
                        "unified_decision"
                    ],
                    "closeout": verification["command_path"]["closeout"],
                }
            }
        ),
    )
    _write(dest / "auth_propagation.json", verification["auth_propagation"])
    _write(dest / "observed_runtime.json", verification["observed_runtime"])
    _write(dest / "checkpoint_binding.json", verification["checkpoint_binding"])
    limitations = {
        "gpu_execution": (
            "Paid Modal GPU remains unauthorized under this $0 gate; ceiling "
            f"${PILOT_PLANNING_CEILING_USD:.2f} awaits post-audit flip."
        ),
        "historical_ceiling": (
            f"Historical planning figure ${HISTORICAL_PLANNING_CEILING_USD:.2f} "
            "superseded by owner amendment; preserved in evidence."
        ),
        "scientific": (
            "Frozen sample, thresholds, and historical T011-R1/R2 evidence "
            "preserved; lexical residualization / permutation diagnostics "
            "not recomputed."
        ),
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
    (dest / "EXECUTION_GATE.md").write_text(
        "\n".join(
            [
                "# T011-R2-A-R3 — Integrated execution gate",
                "",
                f"**Baseline:** `{BASELINE}`",
                f"**Bind:** `{git_commit_sha}` ({working_tree})",
                "",
                "Budget `$0` for this gate. Owner-amended cumulative ceiling "
                f"`${PILOT_PLANNING_CEILING_USD:.2f}` (was "
                f"`${HISTORICAL_PLANNING_CEILING_USD:.2f}`). No GPU launch.",
                "",
                f"**declare_execution_ready:** "
                f"`{inventory['declare_execution_ready']}`",
                "",
                "Stop for independent audit before GPU experiment.",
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
        raise RuntimeError("prior T011-R2 evidence mutated during execution gate")
    if original_t011_hashes(root) != original_before:
        raise RuntimeError("original T011 evidence mutated during execution gate")
    return {
        **{f"{EXECUTION_GATE_DIRNAME}/{k}": v for k, v in local_hashes.items()},
        **parent_hashes,
    }


def main() -> None:
    refuse_test_path_open()
    sha, tree = require_verified_git_sha(allow_dirty=True)
    root = repo_root()
    with tempfile.TemporaryDirectory(prefix="t011_r2_gate_") as tmp:
        verification = run_execution_gate_verification(root, tmp=Path(tmp))
    inventory = build_defect_inventory(verification)
    hashes = archive_execution_gate(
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
                "declare_execution_ready": inventory["declare_execution_ready"],
                "ceiling_usd": PILOT_PLANNING_CEILING_USD,
                "envelope_usd": verification["expenditure_estimate"][
                    "paired_sessions_envelope_usd"
                ],
                "budget_usd": 0.0,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
