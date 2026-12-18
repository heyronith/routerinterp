"""Archive T011-R2-A-R1 execution readiness ($0; mocked E2E; no GPU)."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.datasets.paths import repo_root
from routerinterp.execution.provenance import require_verified_git_sha
from routerinterp.representations.t011.io import refuse_test_path_open
from routerinterp.representations.t011_r1.execute import _write, original_t011_hashes
from routerinterp.representations.t011_r2.analysis import run_reproducibility_analysis
from routerinterp.representations.t011_r2.execute_modal import (
    expected_runtime_identity,
    make_mock_extract,
    preflight_modal_extraction,
    run_paired_sessions,
)
from routerinterp.representations.t011_r2.frozen_directions import (
    load_frozen_full_directions,
)
from routerinterp.representations.t011_r2.pins import verify_runtime_identity
from routerinterp.representations.t011_r2.planning import metrics_and_acceptance
from routerinterp.representations.t011_r2.provenance import (
    bind_execution_provenance,
    write_artifact_hashes,
)
from routerinterp.representations.t011_r2.session_lifecycle import (
    simulate_independent_lifecycles_for_tests,
)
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
    PROPOSED_SESSION_A,
    PROPOSED_SESSION_B,
    PROTOCOL_DIRNAME,
    READINESS_DIRNAME,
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
        return obj.tolist()
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if obj is None:
        return None
    return obj


def _load_pilot_records(evidence: Path) -> list[dict[str, Any]]:
    pilot = json.loads((evidence / "sample_pilot.json").read_text(encoding="utf-8"))
    records = pilot["records"]
    if len(records) != PILOT_N_RECORDS:
        raise RuntimeError(
            f"pilot must retain {PILOT_N_RECORDS} records; found {len(records)}"
        )
    return records


def _synthetic_frozen_directions(
    dim: int, seed: int
) -> dict[str, dict[int, np.ndarray]]:
    """Unit vectors matching mock activation dim (reporting path in mocked E2E)."""
    rng = np.random.Generator(np.random.PCG64(seed + 99))
    out: dict[str, dict[int, np.ndarray]] = {}
    for contrast in PRESCRIBED_CONTRASTS:
        by_iter: dict[int, np.ndarray] = {}
        for iteration in range(N_ITERATIONS):
            vec = rng.normal(size=dim)
            by_iter[iteration] = vec / (np.linalg.norm(vec) + 1e-12)
        out[contrast] = by_iter
    return out


def run_mocked_end_to_end(
    root: Path,
    *,
    dim: int | None = None,
    n_bootstrap: int = 64,
    seed: int = SAMPLE_SEED,
) -> dict[str, Any]:
    """Complete 120-record mocked Path-C extraction + analysis pipeline.

    Retained for A-R1 evidence compatibility. Prefer
    ``execute_production.run_production_path_verification`` for A-R2.
    """
    from routerinterp.representations.t011_r2.spec import REQUIRED_MODEL_DIM

    if dim is None:
        dim = REQUIRED_MODEL_DIM
    if dim != REQUIRED_MODEL_DIM:
        raise ValueError(f"mocked E2E requires dim={REQUIRED_MODEL_DIM}")
    evidence = root / "execution_records" / EVIDENCE_DIRNAME
    records = _load_pilot_records(evidence)
    identity = expected_runtime_identity()
    verify_runtime_identity(identity)
    preflight = preflight_modal_extraction(
        projected_usd=0.0,
        runtime_identity=identity,
        git_commit_sha="mocked-local",
        working_tree="clean",
    )
    lifecycles = simulate_independent_lifecycles_for_tests()
    # Enrich lifecycle meta for extraction seam.
    for sid in lifecycles:
        lifecycles[sid]["process_isolation"] = "separate_os_process_required"
        lifecycles[sid]["model_initialization"] = "cold_load_from_pinned_checkpoint"
    extract_fn = make_mock_extract(dim=dim, seed=seed)
    paired = run_paired_sessions(
        records=records,
        extract_fn=extract_fn,
        observed_lifecycles=lifecycles,
        runtime_identity=identity,
        paid_execution_authorized=False,
        require_independent_processes=False,
    )
    # Historical activations: near-copy of session A with tiny deterministic noise.
    hist: dict[str, np.ndarray] = {}
    rng = np.random.Generator(np.random.PCG64(seed + 7))
    for rid, arr in paired["sessions"][PROPOSED_SESSION_A]["activations"].items():
        hist[rid] = arr + rng.normal(scale=0.01, size=arr.shape)
    activations = {
        "historical": hist,
        "session_a": paired["sessions"][PROPOSED_SESSION_A]["activations"],
        "session_b": paired["sessions"][PROPOSED_SESSION_B]["activations"],
    }
    record_ids = [r["record_id"] for r in records]
    topics = [r["topic"] for r in records]
    categories = [r["research_category"] for r in records]
    original_sessions = [
        r.get("original_session", r.get("session", "unknown")) for r in records
    ]
    # Prefer real frozen directions when dimensionality matches; else synthetic.
    frozen = None
    frozen_source = "synthetic_matching_dim"
    try:
        real_frozen = load_frozen_full_directions(root)
        sample = next(iter(next(iter(real_frozen.values())).values()))
        if int(sample.shape[0]) == dim:
            frozen = real_frozen
            frozen_source = "t011_r1_directions_json"
    except (FileNotFoundError, KeyError, ValueError, StopIteration):
        frozen = None
    if frozen is None:
        frozen = _synthetic_frozen_directions(dim, seed)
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
    return {
        "preflight": preflight,
        "paired_extraction": {
            "ok": paired["ok"],
            "lifecycle_validation": paired["lifecycle_validation"],
            "n_records": PILOT_N_RECORDS,
            "sessions": {
                sid: {
                    "n_records": payload["n_records"],
                    "n_iterations": payload["n_iterations"],
                    "lifecycle": payload["lifecycle"],
                }
                for sid, payload in paired["sessions"].items()
            },
        },
        "analysis": analysis,
        "frozen_direction_source": frozen_source,
        "dim": dim,
        "n_bootstrap": n_bootstrap,
    }


def archive_readiness(
    root: Path,
    payload: dict[str, Any],
    *,
    git_commit_sha: str,
    working_tree: str,
) -> dict[str, str]:
    evidence = root / "execution_records" / EVIDENCE_DIRNAME
    readiness = evidence / READINESS_DIRNAME
    readiness.mkdir(parents=True, exist_ok=True)
    original_before = original_t011_hashes(root)
    protocol_dir = evidence / PROTOCOL_DIRNAME
    prior_paths = [
        "sample_pilot.json",
        "sample_tiers_summary.json",
        "residualization_dependency_audit.json",
        "cost_runtime_estimates.json",
        "PLAN.md",
        "analysis_spec.json",
        "summary.json",
        "provenance.json",
        "metrics_and_acceptance_criteria.json",
    ]
    if protocol_dir.is_dir():
        prior_paths.extend(
            f"{PROTOCOL_DIRNAME}/{p.relative_to(protocol_dir).as_posix()}"
            for p in sorted(protocol_dir.rglob("*"))
            if p.is_file()
        )
    prior_hashes_before = {
        name: hashlib.sha256((evidence / name).read_bytes()).hexdigest()
        for name in prior_paths
        if (evidence / name).is_file()
    }

    _write(
        readiness / "readiness_spec.json",
        {
            "task": TASK_LABEL,
            "baseline": BASELINE,
            "notes": SPEC_NOTES,
            "acceptance_criteria": ACCEPTANCE_CRITERIA,
            "aggregation_rules": AGGREGATION_RULES,
            "prescribed_contrasts": list(PRESCRIBED_CONTRASTS),
            "n_iterations": N_ITERATIONS,
            "extraction_pins": EXTRACTION_PINS,
            "pilot_n_records_retained": PILOT_N_RECORDS,
            "pilot_planning_ceiling_usd_retained": PILOT_PLANNING_CEILING_USD,
        },
    )
    _write(
        readiness / "metrics_and_acceptance_criteria.json",
        metrics_and_acceptance(),
    )
    _write(readiness / "modal_preflight.json", payload["preflight"])
    _write(readiness / "mocked_paired_extraction.json", payload["paired_extraction"])
    _write(
        readiness / "mocked_e2e_analysis.json",
        {
            "kind": "mocked_path_c_e2e",
            "gpu_used": False,
            "frozen_direction_source": payload["frozen_direction_source"],
            "dim": payload["dim"],
            "n_bootstrap": payload["n_bootstrap"],
            "results": _jsonable(payload["analysis"]),
        },
    )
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
            "prior_planning_and_protocol_evidence_preserved": True,
            "recorded_at_utc": datetime.now(UTC).isoformat(),
        },
    )
    _write(readiness / "provenance.json", provenance)
    (readiness / "READINESS.md").write_text(
        "\n".join(
            [
                "# T011-R2-A-R1 — Final execution readiness",
                "",
                f"**Baseline:** `{BASELINE}`",
                f"**Bind:** `{git_commit_sha}` ({working_tree})",
                "",
                "Budget `$0`. Local readiness only. No remote execution, GPU "
                "allocation, permutation reruns, sealed-test access, or T012.",
                "",
                "## Corrections",
                "",
                "- All three prescribed contrasts × eight iterations with "
                "contrast-specific sample masks.",
                "- Tie-aware Spearman; documented aggregation; unified decision.",
                "- Historical reproducibility requires both primary constructs "
                "individually.",
                "- Frozen T011-R1 projection diagnostics restored (reporting).",
                "- Modal Path-C extraction entrypoint with pin verification and "
                "non-finite budget rejection; independent A/B lifecycles.",
                "- Mocked end-to-end 120-record pipeline executed locally.",
                "",
                f"Retained pilot ceiling `${PILOT_PLANNING_CEILING_USD:.2f}` "
                "(not authorized).",
                "",
                "Stop for independent audit.",
                "",
            ]
        ),
        encoding="utf-8",
    )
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
        "unified_decision": payload["analysis"]["unified_decision"],
        "component_decisions": payload["analysis"]["component_decisions"],
        "frozen_direction_source": payload["frozen_direction_source"],
        "recorded_at_utc": datetime.now(UTC).isoformat(),
    }
    _write(readiness / "summary.json", summary)
    readiness_hashes = write_artifact_hashes(readiness)
    parent_hashes = write_artifact_hashes(evidence)
    prior_hashes_after = {
        name: hashlib.sha256((evidence / name).read_bytes()).hexdigest()
        for name in prior_paths
        if (evidence / name).is_file()
    }
    if prior_hashes_after != prior_hashes_before:
        raise RuntimeError(
            "prior T011-R2 planning/protocol evidence mutated during readiness"
        )
    original_after = original_t011_hashes(root)
    if original_after != original_before:
        raise RuntimeError("original T011 evidence hashes changed during readiness")
    return {
        **{f"readiness/{k}": v for k, v in readiness_hashes.items()},
        **parent_hashes,
    }


def main() -> None:
    refuse_test_path_open()
    sha, tree = require_verified_git_sha(allow_dirty=True)
    root = repo_root()
    payload = run_mocked_end_to_end(root)
    hashes = archive_readiness(
        root, payload, git_commit_sha=sha, working_tree=tree
    )
    print(
        json.dumps(
            {
                "ok": True,
                "task": TASK_ID,
                "git_commit_sha": sha,
                "n_artifact_hashes": len(hashes),
                "unified_decision": payload["analysis"]["unified_decision"],
                "budget_usd": 0.0,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
