"""Archive T011-R2 planning package ($0; no GPU)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from routerinterp.datasets.paths import repo_root
from routerinterp.execution.provenance import require_verified_git_sha
from routerinterp.representations.t011.io import (
    load_discovery_dataset,
    refuse_test_path_open,
)
from routerinterp.representations.t011_r1.execute import _write, original_t011_hashes
from routerinterp.representations.t011_r2.planning import (
    build_cost_runtime_plan,
    metrics_and_acceptance,
)
from routerinterp.representations.t011_r2.provenance import (
    bind_execution_provenance,
    write_artifact_hashes,
)
from routerinterp.representations.t011_r2.residualization_audit import (
    audit_lexical_residualization_dependencies,
)
from routerinterp.representations.t011_r2.sample import select_topic_balanced_sample
from routerinterp.representations.t011_r2.spec import (
    BASELINE,
    EVIDENCE_DIRNAME,
    EXPANDED_N_TOPICS,
    FULL_N_TOPICS,
    PILOT_N_TOPICS,
    SAMPLE_SEED,
    SPEC_NOTES,
    TASK_ID,
    TASK_LABEL,
)


def run_planning(root: Path) -> dict[str, Any]:
    refuse_test_path_open()
    dataset = load_discovery_dataset(root=root)
    records = dataset["primary_records"]
    pilot = select_topic_balanced_sample(
        records, n_topics=PILOT_N_TOPICS, seed=SAMPLE_SEED
    )
    expanded = select_topic_balanced_sample(
        records, n_topics=EXPANDED_N_TOPICS, seed=SAMPLE_SEED
    )
    full = select_topic_balanced_sample(
        records, n_topics=FULL_N_TOPICS, seed=SAMPLE_SEED
    )
    residual = audit_lexical_residualization_dependencies()
    costs = build_cost_runtime_plan()
    metrics = metrics_and_acceptance()
    return {
        "dataset_hashes": dataset["dataset_hashes"],
        "isolation": dataset["isolation"],
        "samples": {
            "pilot_recommended": pilot,
            "expanded": {
                "n_topics": expanded["n_topics"],
                "n_records": expanded["n_records"],
                "n_by_category": expanded["n_by_category"],
                "topics": expanded["topics"],
            },
            "full_shared_topics": {
                "n_topics": full["n_topics"],
                "n_records": full["n_records"],
                "n_by_category": full["n_by_category"],
            },
        },
        "residualization_audit": residual,
        "cost_runtime": costs,
        "metrics_and_acceptance": metrics,
    }


def archive_planning(
    root: Path,
    payload: dict[str, Any],
    *,
    git_commit_sha: str,
    working_tree: str,
) -> dict[str, str]:
    evidence = root / "execution_records" / EVIDENCE_DIRNAME
    evidence.mkdir(parents=True, exist_ok=True)
    original_before = original_t011_hashes(root)

    _write(
        evidence / "analysis_spec.json",
        {
            "task": TASK_LABEL,
            "baseline": BASELINE,
            "notes": SPEC_NOTES,
            "frozen_before_execution": True,
        },
    )
    _write(evidence / "sample_pilot.json", payload["samples"]["pilot_recommended"])
    _write(
        evidence / "sample_tiers_summary.json",
        {
            "pilot": {
                "n_topics": payload["samples"]["pilot_recommended"]["n_topics"],
                "n_records": payload["samples"]["pilot_recommended"]["n_records"],
                "n_by_category": payload["samples"]["pilot_recommended"][
                    "n_by_category"
                ],
                "topics": payload["samples"]["pilot_recommended"]["topics"],
            },
            "expanded": payload["samples"]["expanded"],
            "full_shared_topics": payload["samples"]["full_shared_topics"],
        },
    )
    _write(
        evidence / "residualization_dependency_audit.json",
        payload["residualization_audit"],
    )
    _write(evidence / "cost_runtime_estimates.json", payload["cost_runtime"])
    _write(
        evidence / "metrics_and_acceptance_criteria.json",
        payload["metrics_and_acceptance"],
    )
    provenance = bind_execution_provenance(
        git_commit_sha=git_commit_sha,
        working_tree=working_tree,
        task=TASK_ID,
        extra={
            "dataset_hashes": payload["dataset_hashes"],
            "isolation": payload["isolation"],
            "budget_usd": 0.0,
            "gpu_jobs_executed": False,
            "permutation_rerun": False,
            "test_narratives_accessed": False,
            "t012_started": False,
            "recorded_at_utc": datetime.now(UTC).isoformat(),
        },
    )
    _write(evidence / "provenance.json", provenance)

    report_md = evidence / "PLAN.md"
    pilot = payload["samples"]["pilot_recommended"]
    costs = payload["cost_runtime"]["tiers"]["pilot_recommended"]
    resid = payload["residualization_audit"]["summary"]
    report_md.write_text(
        "\n".join(
            [
                "# T011-R2 — Session reproducibility and scientific feasibility plan",
                "",
                f"**Baseline:** `{BASELINE}`",
                f"**Planning commit bind:** `{git_commit_sha}` ({working_tree})",
                "",
                "Budget `$0`. Planning and local auditing only. No GPU execution, "
                "permutation reruns, sealed-test access, or T012.",
                "",
                "## Minimal paired design (pilot)",
                "",
                f"- Topics: `{pilot['n_topics']}` shared discovery topics",
                f"- Records: `{pilot['n_records']}` "
                f"({pilot['n_by_category']})",
                "- Re-extract identical texts under two new controlled independent "
                "sessions (A/B); preserve all existing scientific evidence.",
                "",
                "## Metrics",
                "",
                "- Activation: paired cosine / L2 by iteration",
                "- Direction: session-A↔B cosine; cosine to frozen T011-R1 EOC",
                "- Projection: Spearman/Pearson onto frozen T011-R1 EOC directions",
                "- Session confound: balanced session probe on paired set",
                "",
                "## Acceptance criteria",
                "",
                "Frozen in `metrics_and_acceptance_criteria.json` before any "
                "execution. T011-R1 feasibility thresholds are unchanged.",
                "",
                "## Lexical residualization audit",
                "",
                f"- T011-R1 primary nested path indirect dependency: "
                f"`{resid['t011_r1_primary_path_indirect_dependency']}`",
                f"- T011-R1 addendum path indirect dependency: "
                f"`{resid['t011_r1_addendum_path_indirect_dependency']}`",
                "",
                "## Pilot expenditure estimate (not authorized)",
                "",
                f"- GPU extractions: `{costs['n_gpu_extractions']}`",
                f"- Estimated wall minutes: "
                f"`{costs['estimated_wall_minutes']:.2f}`",
                f"- Estimated measured USD: "
                f"`{costs['estimated_measured_usd_from_t010_b_r1_rate']:.4f}`",
                f"- Conservative planning ceiling USD: "
                f"`{costs['planning_ceiling_usd_conservative']:.4f}`",
                "",
                "Stop for independent review. Do not start T012.",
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
        "pilot_n_records": pilot["n_records"],
        "pilot_n_topics": pilot["n_topics"],
        "pilot_planning_ceiling_usd": costs[
            "planning_ceiling_usd_conservative"
        ],
        "residualization_addendum_indirect_dependency": resid[
            "t011_r1_addendum_path_indirect_dependency"
        ],
        "residualization_primary_path_indirect_dependency": resid[
            "t011_r1_primary_path_indirect_dependency"
        ],
        "recorded_at_utc": datetime.now(UTC).isoformat(),
    }
    _write(evidence / "summary.json", summary)

    # Hash manifest last — after all other artifacts are final.
    hashes = write_artifact_hashes(evidence)

    original_after = original_t011_hashes(root)
    if original_after != original_before:
        raise RuntimeError("original T011 evidence hashes changed during T011-R2")
    return hashes


def main() -> None:
    refuse_test_path_open()
    sha, tree = require_verified_git_sha(allow_dirty=True)
    root = repo_root()
    payload = run_planning(root)
    hashes = archive_planning(
        root, payload, git_commit_sha=sha, working_tree=tree
    )
    print(
        json.dumps(
            {
                "ok": True,
                "task": TASK_ID,
                "git_commit_sha": sha,
                "n_artifact_hashes": len(hashes),
                "pilot_n_records": payload["samples"]["pilot_recommended"][
                    "n_records"
                ],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
