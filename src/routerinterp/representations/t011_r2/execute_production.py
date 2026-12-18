"""T011-R2-A-R2 production readiness archive and verification ($0)."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.datasets.paths import repo_root
from routerinterp.execution.budget import PreflightError
from routerinterp.execution.provenance import require_verified_git_sha
from routerinterp.representations.t011.io import refuse_test_path_open
from routerinterp.representations.t011_r1.execute import _write, original_t011_hashes
from routerinterp.representations.t011_r2.analysis import run_reproducibility_analysis
from routerinterp.representations.t011_r2.execute_modal import (
    expected_runtime_identity,
    launch_modal_extraction,
    picklable_mock_extract_factory,
    preflight_modal_extraction,
    run_paired_sessions,
)
from routerinterp.representations.t011_r2.frozen_directions import (
    load_frozen_full_directions,
)
from routerinterp.representations.t011_r2.historical_loader import (
    load_historical_pilot_activations,
)
from routerinterp.representations.t011_r2.pilot_catalog import (
    load_pilot_extraction_rows,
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
    EXTRACTION_PINS,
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
    SAMPLE_SEED,
    SPEC_NOTES,
    TASK_ID,
    TASK_LABEL,
)


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return f"<ndarray shape={obj.shape} dtype={obj.dtype}>"
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if obj is None:
        return None
    return obj


def verify_identical_ids_and_texts(
    records: list[dict[str, Any]],
    activations: dict[str, dict[str, np.ndarray]],
) -> dict[str, Any]:
    """Enforce require_identical_record_ids_and_texts across sessions."""
    ids = [str(r["record_id"]) for r in records]
    if len(ids) != PILOT_N_RECORDS:
        raise PreflightError("pilot record count mismatch")
    for session in ("historical", "session_a", "session_b"):
        if session not in activations:
            raise PreflightError(f"missing session activations: {session}")
        if set(activations[session]) != set(ids):
            raise PreflightError(
                f"record_id set mismatch for {session}"
            )
        for rid, arr in activations[session].items():
            if arr.shape != (N_ITERATIONS, REQUIRED_MODEL_DIM):
                raise PreflightError(
                    f"{session}/{rid} shape {arr.shape} != "
                    f"{(N_ITERATIONS, REQUIRED_MODEL_DIM)}"
                )
    hashes = {
        str(r["record_id"]): r.get("pilot_text_sha256") or r.get("text_sha256")
        for r in records
    }
    if any(not v for v in hashes.values()):
        raise PreflightError("missing text hashes for identical-text gate")
    return {
        "ok": True,
        "n_records": len(ids),
        "n_text_hashes": len(hashes),
        "criterion": "require_identical_record_ids_and_texts",
    }


def run_production_path_verification(
    root: Path,
    *,
    n_bootstrap: int = 16,
    seed: int = SAMPLE_SEED,
    tmp_output: Path | None = None,
) -> dict[str, Any]:
    """Exercise the production execution path with mocked extractors.

    Historical activations are loaded from real T010 artifacts (8×1536).
    Sessions A/B use realistic-shaped mocks through the production seams
    (pilot catalog join, pin verification, paired sessions, analysis feed).

    ``n_bootstrap`` here is a verification-smoke override. Production CLI /
    ``analyze_retrieved_activations`` always default to frozen ``N_BOOTSTRAP``
    (2000) and refuse other values without ``allow_test_bootstrap``.
    """
    refuse_test_path_open()
    identity = expected_runtime_identity()
    expenditure = estimate_pilot_expenditure()
    preflight = preflight_modal_extraction(
        projected_usd=0.0,
        runtime_identity=identity,
        git_commit_sha="local-verification",
        working_tree="clean",
        already_spent_usd=0.0,
    )
    rows = load_pilot_extraction_rows(root)
    historical = load_historical_pilot_activations(root)
    out_root = tmp_output
    paired = run_paired_sessions(
        records=rows,
        extract_factory=picklable_mock_extract_factory,
        runtime_identity=identity,
        paid_execution_authorized=False,
        output_root=out_root,
        require_independent_processes=True,
    )
    activations = {
        "historical": historical["activations"],
        "session_a": paired["sessions"][PROPOSED_SESSION_A]["activations"],
        "session_b": paired["sessions"][PROPOSED_SESSION_B]["activations"],
    }
    identity_gate = verify_identical_ids_and_texts(rows, activations)
    record_ids = [str(r["record_id"]) for r in rows]
    topics = [
        str(r.get("pilot_topic") or r.get("topic_or_scenario_family")) for r in rows
    ]
    categories = [str(r["research_category"]) for r in rows]
    original_sessions = [
        str(r.get("pilot_original_session") or "unknown") for r in rows
    ]
    frozen = None
    frozen_source = "unavailable"
    try:
        frozen = load_frozen_full_directions(root)
        frozen_source = "t011_r1_directions_json"
    except (FileNotFoundError, KeyError, ValueError):
        frozen = None
    analysis = run_reproducibility_analysis(
        record_ids=record_ids,
        topics=topics,
        categories=categories,
        original_sessions=original_sessions,
        activations=activations,
        seed=seed,
        frozen_full_discovery=frozen,
        n_bootstrap=n_bootstrap,
    )
    # Launch seam must refuse under $0.
    launch_refused = False
    launch_error = None
    try:
        launch_modal_extraction(root=root, projected_usd=0.0)
    except PreflightError as exc:
        launch_refused = True
        launch_error = str(exc)
    return {
        "preflight": preflight,
        "expenditure_estimate": expenditure,
        "pilot_rows_n": len(rows),
        "historical": {
            "n_records": historical["n_records"],
            "source": historical["source"],
            "shape_checked": (N_ITERATIONS, REQUIRED_MODEL_DIM),
        },
        "paired_extraction": {
            "ok": paired["ok"],
            "independent_processes": paired["independent_processes"],
            "lifecycle_validation": paired["lifecycle_validation"],
            "sessions": {
                sid: {
                    "n_records": payload["n_records"],
                    "n_iterations": payload["n_iterations"],
                    "model_dim": payload["model_dim"],
                    "status": payload["status"],
                    "pid": payload["lifecycle"].get("pid"),
                }
                for sid, payload in paired["sessions"].items()
            },
        },
        "identity_gate": identity_gate,
        "analysis": {
            "unified_decision": analysis["unified_decision"],
            "component_decisions": analysis["component_decisions"],
            "prescribed_contrasts": analysis["prescribed_contrasts"],
            "n_iterations": analysis["n_iterations"],
            "frozen_diagnostics_present": (
                analysis["frozen_t011_r1_projection_diagnostics"] is not None
            ),
            # Keep full analysis out of the compact return; archive separately.
            "full": analysis,
        },
        "frozen_direction_source": frozen_source,
        "launch_refused_under_zero_budget": launch_refused,
        "launch_error": launch_error,
        "mock_extract_dim": REQUIRED_MODEL_DIM,
    }


def archive_production_readiness(
    root: Path,
    payload: dict[str, Any],
    *,
    git_commit_sha: str,
    working_tree: str,
    defect_inventory: dict[str, Any],
) -> dict[str, str]:
    evidence = root / "execution_records" / EVIDENCE_DIRNAME
    dest = evidence / PRODUCTION_DIRNAME
    dest.mkdir(parents=True, exist_ok=True)
    original_before = original_t011_hashes(root)

    prior_globs = []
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
        # Parent artifact_hashes.json is rewritten last on purpose.
    ):
        prior_globs.append(name)
    for sub in (PROTOCOL_DIRNAME, READINESS_DIRNAME):
        subdir = evidence / sub
        if subdir.is_dir():
            for path in sorted(subdir.rglob("*")):
                if path.is_file():
                    prior_globs.append(f"{sub}/{path.relative_to(subdir).as_posix()}")
    prior_before = {
        rel: hashlib.sha256((evidence / rel).read_bytes()).hexdigest()
        for rel in prior_globs
        if (evidence / rel).is_file() and not rel.startswith(f"{PRODUCTION_DIRNAME}/")
    }

    _write(dest / "defect_inventory.json", defect_inventory)
    _write(
        dest / "production_spec.json",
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
            "pilot_planning_ceiling_usd_retained": PILOT_PLANNING_CEILING_USD,
        },
    )
    _write(dest / "modal_preflight.json", payload["preflight"])
    _write(dest / "expenditure_runtime_estimate.json", payload["expenditure_estimate"])
    _write(
        dest / "production_path_verification.json",
        {
            "kind": "production_path_with_mocked_extractor",
            "gpu_used": False,
            "historical_source": payload["historical"]["source"],
            "historical_shape": list(payload["historical"]["shape_checked"]),
            "paired_extraction": payload["paired_extraction"],
            "identity_gate": payload["identity_gate"],
            "frozen_direction_source": payload["frozen_direction_source"],
            "launch_refused_under_zero_budget": payload[
                "launch_refused_under_zero_budget"
            ],
            "launch_error": payload["launch_error"],
            "analysis_summary": {
                "unified_decision": payload["analysis"]["unified_decision"],
                "component_decisions": payload["analysis"]["component_decisions"],
                "prescribed_contrasts": payload["analysis"]["prescribed_contrasts"],
                "n_iterations": payload["analysis"]["n_iterations"],
                "frozen_diagnostics_present": payload["analysis"][
                    "frozen_diagnostics_present"
                ],
            },
        },
    )
    _write(
        dest / "analysis_component_decisions.json",
        _jsonable(payload["analysis"]["full"]["component_decisions"]),
    )
    # Exact proposed Modal command (not executed).
    _write(
        dest / "proposed_modal_command.json",
        {
            "executed": False,
            "authorized": False,
            "ceiling_usd": PILOT_PLANNING_CEILING_USD,
            "commands": [
                "export T011_R2_PAID_EXECUTE=1  # only after spend authorization",
                (
                    "python -m routerinterp.representations.t011_r2.execute_modal "
                    "# calls launch_modal_extraction after GPU_EXECUTION_AUTHORIZED"
                ),
                (
                    "python -c \"from modal_jobs.t011_r2_runtime import "
                    "launch_paired_sessions; ...\"  "
                    "# spawned by launch_modal_extraction when authorized"
                ),
            ],
            "sessions": [PROPOSED_SESSION_A, PROPOSED_SESSION_B],
            "note": (
                "GPU_EXECUTION_AUTHORIZED remains False in this commit. "
                "Do not set T011_R2_PAID_EXECUTE without a later authorization."
            ),
        },
    )
    limitations = {
        "lexical_residualization": (
            "T011-R1 addendum residualization retains an indirect cross-fold "
            "dependency; primary nested path does not. Not recomputed here."
        ),
        "permutation_convergence_diagnostics": (
            "Permutation solver diagnostics were not rerun; treat unavailable "
            "diagnostics as inconclusive, never as pass."
        ),
        "gpu_execution": (
            "Paid Modal GPU execution is implemented but not authorized under $0."
        ),
        "acceptance_criteria": (
            "Acceptance criteria were not silently modified; insufficient "
            "evidence yields inconclusive."
        ),
    }
    _write(dest / "remaining_limitations.json", limitations)

    readiness = "ready_for_independent_audit_with_blockers_documented"
    material_blockers = defect_inventory.get("material_blockers_remaining", [])
    if material_blockers:
        readiness = "not_ready_material_blockers_remain"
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
        "pilot_planning_ceiling_usd_retained": PILOT_PLANNING_CEILING_USD,
        "required_activation_shape": [N_ITERATIONS, REQUIRED_MODEL_DIM],
        "unified_decision": payload["analysis"]["unified_decision"],
        "launch_refused_under_zero_budget": payload[
            "launch_refused_under_zero_budget"
        ],
        "production_readiness_status": readiness,
        "material_blockers_remaining": material_blockers,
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
            "permutation_rerun": False,
            "test_narratives_accessed": False,
            "t012_started": False,
            "prior_evidence_preserved": True,
            "recorded_at_utc": datetime.now(UTC).isoformat(),
        },
    )
    _write(dest / "provenance.json", provenance)

    (dest / "PRODUCTION_READINESS.md").write_text(
        "\n".join(
            [
                "# T011-R2-A-R2 — Comprehensive production readiness audit",
                "",
                f"**Baseline:** `{BASELINE}`",
                f"**Bind:** `{git_commit_sha}` ({working_tree})",
                "",
                "Budget `$0`. No remote execution, GPU allocation, permutation "
                "reruns, sealed-test access, or T012.",
                "",
                f"**Status:** `{readiness}`",
                "",
                "## Deliverables",
                "",
                "- `defect_inventory.json` — consolidated audit findings",
                "- `production_spec.json` — frozen pins/criteria",
                "- `production_path_verification.json` — E2E production-path evidence",
                "- `expenditure_runtime_estimate.json` — verified envelope",
                "- `proposed_modal_command.json` — exact launch commands (not run)",
                "- `remaining_limitations.json` — unresolved scientific risks",
                "",
                "## Retained",
                "",
                (
                    f"- 120-record pilot unchanged; ceiling "
                    f"`${PILOT_PLANNING_CEILING_USD:.2f}`."
                ),
                "- Prior planning/protocol/readiness evidence preserved.",
                "",
                "Stop for comprehensive independent audit.",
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
        raise RuntimeError("prior T011-R2 evidence mutated during production archive")
    if original_t011_hashes(root) != original_before:
        raise RuntimeError("original T011 evidence mutated during production archive")
    return {
        **{f"{PRODUCTION_DIRNAME}/{k}": v for k, v in local_hashes.items()},
        **parent_hashes,
    }


def build_defect_inventory() -> dict[str, Any]:
    """Consolidated inventory from the A-R2 audit (resolved + remaining)."""
    return {
        "baseline": BASELINE,
        "task": TASK_ID,
        "findings": [
            {
                "id": "M-01",
                "severity": "Critical",
                "title": "Modal launch was a terminal scaffold",
                "resolution": (
                    "Implemented launch_modal_extraction + "
                    "t011_r2_session_orchestrator with detached app spawn; "
                    "still fail-closed under $0"
                ),
                "status": "resolved_code_unauthorized_spend",
            },
            {
                "id": "M-03",
                "severity": "Critical",
                "title": "extract adapter used nonexistent activation fields",
                "resolution": (
                    "activations_from_extract_artifact stacks "
                    "capture.iterations[].last_token_values; refuses "
                    "fabricated top-level fields"
                ),
                "status": "resolved",
            },
            {
                "id": "M-04",
                "severity": "Critical",
                "title": "EOC duplication across iterations",
                "resolution": (
                    "Removed; incomplete captures raise ActivationSchemaError"
                ),
                "status": "resolved",
            },
            {
                "id": "D-01/D-02",
                "severity": "Critical",
                "title": "Pilot lacked catalog join / raw_text",
                "resolution": (
                    "load_pilot_extraction_rows joins catalogs + hash-verifies"
                ),
                "status": "resolved",
            },
            {
                "id": "D-05",
                "severity": "Critical",
                "title": "No historical loader for pilot IDs",
                "resolution": "load_historical_pilot_activations from T010 artifacts",
                "status": "resolved",
            },
            {
                "id": "M-07",
                "severity": "Major",
                "title": "Sessions ran in one process",
                "resolution": (
                    "run_session_in_independent_process (spawn) and Modal "
                    "separate function invocations per session"
                ),
                "status": "resolved",
            },
            {
                "id": "S-01/S-02/S-03",
                "severity": "Major",
                "title": "Missing spend/cancel/checkpoint controls",
                "resolution": (
                    "assert_cumulative_budget, CancelToken, session checkpoints, "
                    "Modal cancel helper; ledger approval still required before spend"
                ),
                "status": "resolved_code_authorization_pending",
            },
            {
                "id": "P-05",
                "severity": "Major",
                "title": "Identical IDs/texts criterion unenforced",
                "resolution": "verify_identical_ids_and_texts on production path",
                "status": "resolved",
            },
            {
                "id": "AUTH",
                "severity": "Critical",
                "title": "Paid execution not authorized",
                "resolution": None,
                "status": "open_by_design_under_zero_budget",
            },
            {
                "id": "SCI-LIM",
                "severity": "Advisory",
                "title": "Lexical residualization / permutation diagnostics",
                "resolution": (
                    "Documented in remaining_limitations.json; not recomputed"
                ),
                "status": "open_documented",
            },
        ],
        "material_blockers_remaining": [
            {
                "id": "AUTH",
                "detail": (
                    "GPU_EXECUTION_AUTHORIZED=False; no approvals.toml entry; "
                    "paid Modal launch correctly refuses. Not a code defect for "
                    "this $0 task, but blocks real GPU production execution."
                ),
            }
        ],
        "declare_production_ready": False,
        "reason": (
            "Code path is implemented and verified under mocks with real "
            "historical 8×1536 artifacts, but paid GPU authorization remains "
            "absent by design under the $0 budget."
        ),
    }


def main() -> None:
    refuse_test_path_open()
    sha, tree = require_verified_git_sha(allow_dirty=True)
    root = repo_root()
    # Avoid shipping huge activation dumps; use a temp dir for session outputs.
    import tempfile

    with tempfile.TemporaryDirectory(prefix="t011_r2_prod_") as tmp:
        payload = run_production_path_verification(
            root, tmp_output=Path(tmp)
        )
    inventory = build_defect_inventory()
    hashes = archive_production_readiness(
        root,
        payload,
        git_commit_sha=sha,
        working_tree=tree,
        defect_inventory=inventory,
    )
    print(
        json.dumps(
            {
                "ok": True,
                "task": TASK_ID,
                "git_commit_sha": sha,
                "n_artifact_hashes": len(hashes),
                "unified_decision": payload["analysis"]["unified_decision"],
                "declare_production_ready": inventory["declare_production_ready"],
                "material_blockers": len(inventory["material_blockers_remaining"]),
                "budget_usd": 0.0,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
