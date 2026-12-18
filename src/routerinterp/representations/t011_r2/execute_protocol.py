"""Archive T011-R2-A finalized reproducibility protocol ($0; no GPU)."""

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
from routerinterp.representations.t011_r2.analysis import (
    run_synthetic_reproducibility_analysis,
)
from routerinterp.representations.t011_r2.planning import metrics_and_acceptance
from routerinterp.representations.t011_r2.preflight import (
    run_dry_run_preflight,
    write_preflight_report,
)
from routerinterp.representations.t011_r2.provenance import (
    bind_execution_provenance,
    write_artifact_hashes,
)
from routerinterp.representations.t011_r2.session_lifecycle import (
    assert_independent_lifecycles,
    build_session_launch_plans,
    simulate_independent_lifecycles_for_tests,
)
from routerinterp.representations.t011_r2.spec import (
    ACCEPTANCE_CRITERIA,
    AGGREGATION_RULES,
    BASELINE,
    DIRECTION_MODES,
    EVIDENCE_DIRNAME,
    EXTRACTION_PINS,
    HARDWARE_PINS,
    PAIRWISE_COMPARES,
    PILOT_N_RECORDS,
    PILOT_PLANNING_CEILING_USD,
    PROTOCOL_DIRNAME,
    SAMPLE_SEED,
    SPEC_NOTES,
    TARGET_CATEGORIES,
    TASK_ID,
    TASK_LABEL,
)


def _load_pilot_record_ids(evidence: Path) -> list[dict[str, Any]]:
    pilot = json.loads((evidence / "sample_pilot.json").read_text(encoding="utf-8"))
    records = pilot["records"]
    if len(records) != PILOT_N_RECORDS:
        raise RuntimeError(
            f"pilot must retain {PILOT_N_RECORDS} records; found {len(records)}"
        )
    return records


def _synthetic_activations(
    records: list[dict[str, Any]],
    *,
    n_iter: int = 2,
    dim: int = 16,
    seed: int = SAMPLE_SEED,
) -> dict[str, Any]:
    """Build near-identical session activations for local regression tests."""
    rng = np.random.Generator(np.random.PCG64(seed))
    record_ids = [r["record_id"] for r in records]
    topics = [r["topic"] for r in records]
    categories = [r["research_category"] for r in records]
    original_sessions = [r.get("session", "unknown") for r in records]
    base: dict[str, np.ndarray] = {}
    for rid in record_ids:
        base[rid] = rng.normal(size=(n_iter, dim)).astype(np.float64)
    activations: dict[str, dict[str, np.ndarray]] = {
        "historical": {rid: base[rid].copy() for rid in record_ids},
        "session_a": {
            rid: base[rid] + rng.normal(scale=0.01, size=(n_iter, dim))
            for rid in record_ids
        },
        "session_b": {
            rid: base[rid] + rng.normal(scale=0.01, size=(n_iter, dim))
            for rid in record_ids
        },
    }
    # Binary contrast labels by category membership (desperation vs other).
    labels = np.asarray([1 if c == "desperation" else 0 for c in categories], dtype=int)
    labels_relax = np.asarray(
        [1 if c == "relaxation" else 0 for c in categories], dtype=int
    )
    return {
        "record_ids": record_ids,
        "topics": topics,
        "categories": categories,
        "original_sessions": original_sessions,
        "activations": activations,
        "labels_by_contrast": {
            "desperation_versus_other_affect_on_pilot_subset": labels,
            "relaxation_versus_other_affect_on_pilot_subset": labels_relax,
        },
    }


def run_protocol_package(root: Path) -> dict[str, Any]:
    refuse_test_path_open()
    evidence = root / "execution_records" / EVIDENCE_DIRNAME
    records = _load_pilot_record_ids(evidence)
    preflight = run_dry_run_preflight(
        repo_root=root,
        projected_usd=0.0,
        require_clean_tree=False,  # allow dirty during local packaging
    )
    synth = _synthetic_activations(records)
    analysis = run_synthetic_reproducibility_analysis(
        record_ids=synth["record_ids"],
        topics=synth["topics"],
        categories=synth["categories"],
        original_sessions=synth["original_sessions"],
        activations=synth["activations"],
        labels_by_contrast=synth["labels_by_contrast"],
        seed=SAMPLE_SEED,
    )
    lifecycle_observed = simulate_independent_lifecycles_for_tests()
    lifecycle_check = assert_independent_lifecycles(lifecycle_observed)
    plans = build_session_launch_plans()
    return {
        "preflight": preflight,
        "synthetic_analysis": analysis,
        "session_lifecycle": {
            "plans": {
                sid: {
                    "session_id": p.session_id,
                    "process_isolation": p.process_isolation,
                    "model_initialization": p.model_initialization,
                    "env": p.env,
                }
                for sid, p in plans.items()
            },
            "synthetic_observed": lifecycle_observed,
            "validation": lifecycle_check,
        },
        "metrics_and_acceptance": metrics_and_acceptance(),
        "pilot_n_records": len(records),
    }


def archive_protocol(
    root: Path,
    payload: dict[str, Any],
    *,
    git_commit_sha: str,
    working_tree: str,
) -> dict[str, str]:
    evidence = root / "execution_records" / EVIDENCE_DIRNAME
    protocol = evidence / PROTOCOL_DIRNAME
    protocol.mkdir(parents=True, exist_ok=True)
    original_before = original_t011_hashes(root)

    # Snapshot hashes of prior planning artifacts before protocol write.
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
    prior_hashes_before = {
        name: hashlib.sha256((evidence / name).read_bytes()).hexdigest()
        for name in prior_paths
        if (evidence / name).is_file()
    }

    _write(
        protocol / "protocol_spec.json",
        {
            "task": TASK_LABEL,
            "baseline": BASELINE,
            "notes": SPEC_NOTES,
            "acceptance_criteria": ACCEPTANCE_CRITERIA,
            "aggregation_rules": AGGREGATION_RULES,
            "pairwise_compares": list(PAIRWISE_COMPARES),
            "direction_modes": DIRECTION_MODES,
            "extraction_pins": EXTRACTION_PINS,
            "hardware_pins": HARDWARE_PINS,
            "pilot_n_records_retained": PILOT_N_RECORDS,
            "pilot_planning_ceiling_usd_retained": PILOT_PLANNING_CEILING_USD,
            "categories": list(TARGET_CATEGORIES),
        },
    )
    _write(
        protocol / "metrics_and_acceptance_criteria.json",
        payload["metrics_and_acceptance"],
    )
    write_preflight_report(protocol / "preflight_dry_run.json", payload["preflight"])
    _write(protocol / "session_lifecycle.json", payload["session_lifecycle"])
    _write(
        protocol / "synthetic_regression_analysis.json",
        {
            "kind": "synthetic_local_only",
            "gpu_used": False,
            "seed": SAMPLE_SEED,
            "results": _jsonable(payload["synthetic_analysis"]),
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
            "prior_planning_evidence_preserved": True,
            "recorded_at_utc": datetime.now(UTC).isoformat(),
        },
    )
    _write(protocol / "provenance.json", provenance)

    report_md = protocol / "PROTOCOL.md"
    report_md.write_text(
        "\n".join(
            [
                "# T011-R2-A — Reproducibility protocol finalization",
                "",
                f"**Baseline:** `{BASELINE}`",
                f"**Protocol bind:** `{git_commit_sha}` ({working_tree})",
                "",
                "Budget `$0`. Local protocol finalization only. No remote "
                "execution, GPU allocation, permutation reruns, sealed-test "
                "access, or T012.",
                "",
                "## Corrections vs T011-R2 planning snapshot",
                "",
                "- Session-probe gate: upper 95% CI ≤ `0.60` (not lower bound).",
                "- Insufficient precision → `inconclusive` (not pass).",
                "- Topic-grouped CV and bootstrap; paired records stay together.",
                "- Pairwise compares: historical↔A, historical↔B, A↔B.",
                "- Historical discrepancies reported by original session + category.",
                "- Identical-sample directions are the acceptance target; "
                "full-discovery frozen EOC directions are reporting-only.",
                "- Aggregation and acceptance rules prespecified across "
                "categories and iterations.",
                "",
                "## Retained",
                "",
                f"- Pilot sample: `{PILOT_N_RECORDS}` records "
                "(unchanged under `sample_pilot.json`).",
                f"- Pilot planning ceiling: `${PILOT_PLANNING_CEILING_USD:.2f}` "
                "(not authorized for spend).",
                "- Prior T011 / T011-R1 / T011-R2 planning scientific evidence.",
                "",
                "## Local pipeline",
                "",
                "- Dry-run preflight (clean SHA required for future GPU exec).",
                "- Pinned checkpoint / tokenizer / precision / policy / hardware.",
                "- Independent process + model initialization plans for A/B.",
                "- Synthetic regression analysis (no GPU).",
                "- Budget safeguard refuses paid execution under `$0`.",
                "",
                "Stop for independent audit. Do not start GPU execution or T012.",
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
        "session_probe_gate": "auroc_ci95_high_max_0.60",
        "insufficient_precision": "inconclusive",
        "preflight_ok": bool(payload["preflight"].get("ok")),
        "synthetic_session_probe_decision": payload["synthetic_analysis"][
            "session_probe"
        ]["gate"]["decision"],
        "recorded_at_utc": datetime.now(UTC).isoformat(),
    }
    _write(protocol / "summary.json", summary)

    # Protocol-local hash manifest, then refresh parent evidence hashes.
    protocol_hashes = write_artifact_hashes(protocol)
    parent_hashes = write_artifact_hashes(evidence)

    prior_hashes_after = {
        name: hashlib.sha256((evidence / name).read_bytes()).hexdigest()
        for name in prior_paths
        if (evidence / name).is_file()
    }
    if prior_hashes_after != prior_hashes_before:
        raise RuntimeError(
            "prior T011-R2 planning evidence mutated during protocol archive"
        )

    original_after = original_t011_hashes(root)
    if original_after != original_before:
        raise RuntimeError("original T011 evidence hashes changed during T011-R2-A")

    return {**{f"protocol/{k}": v for k, v in protocol_hashes.items()}, **parent_hashes}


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


def main() -> None:
    refuse_test_path_open()
    sha, tree = require_verified_git_sha(allow_dirty=True)
    root = repo_root()
    payload = run_protocol_package(root)
    hashes = archive_protocol(root, payload, git_commit_sha=sha, working_tree=tree)
    print(
        json.dumps(
            {
                "ok": True,
                "task": TASK_ID,
                "git_commit_sha": sha,
                "n_artifact_hashes": len(hashes),
                "pilot_n_records_retained": payload["pilot_n_records"],
                "budget_usd": 0.0,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
