"""Run and archive the T011-R1 targeted audit addendum ($0 CPU)."""

from __future__ import annotations

import json
from datetime import UTC, datetime

from routerinterp.datasets.paths import repo_root
from routerinterp.execution.provenance import require_verified_git_sha
from routerinterp.representations.t011.io import refuse_test_path_open
from routerinterp.representations.t011_r1.addendum import archive_addendum, run_addendum
from routerinterp.representations.t011_r1.execute import _write, original_t011_hashes
from routerinterp.representations.t011_r1.spec import EVIDENCE_DIRNAME
from routerinterp.representations.t011_r2.provenance import write_artifact_hashes


def main() -> None:
    refuse_test_path_open()
    # Bind HEAD first; evidence writes follow. Hash manifest is written last.
    sha, tree = require_verified_git_sha(allow_dirty=True)
    root = repo_root()
    original_before = original_t011_hashes(root)
    payload = run_addendum(root)
    archive_addendum(root, payload)
    original_after = original_t011_hashes(root)
    if original_after != original_before:
        raise RuntimeError("original T011 evidence hashes changed during addendum")
    evidence = root / "execution_records" / EVIDENCE_DIRNAME / "addendum"
    eoc = payload["summary"]["primary_relaxation_direction_on_rvc_end_of_core"]
    report = {
        "task": "T011-R1-addendum",
        "ok": True,
        "git_commit_sha": sha,
        "working_tree": tree,
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "preserves_existing_scientific_results": True,
        "permutation_rerun": False,
        "gpu_jobs_executed": False,
        "test_narratives_accessed": False,
        "t012_started": False,
        "thresholds_modified": False,
        "primary_relaxation_on_rvc_eoc": eoc,
        "solver_audit_summary": payload["summary"]["solver_audit_summary"],
        "session_confound_doc": (
            "docs/T011_R1_SESSION_CONFOUND_AND_REPRODUCIBILITY.md"
        ),
        "original_t011_preserved": True,
        "artifact_hash_order": "artifact_hashes_json_written_last",
    }
    _write(evidence / "report_summary.json", report)
    md = evidence / "REPORT.md"
    md.write_text(
        "\n".join(
            [
                "# T011-R1 targeted audit addendum",
                "",
                f"**Commit binding:** `{sha}` ({tree}).",
                "",
                "Existing scientific results preserved. No permutation rerun, "
                "GPU jobs, threshold changes, sealed-test access, or T012.",
                "",
                "## Primary relaxation direction on relaxation-versus-calmness",
                "",
                f"- End-of-core OOF AUROC: `{eoc['auroc']}`",
                f"- Topic-clustered 95% CI: "
                f"`[{eoc['bootstrap']['ci95_low']}, {eoc['bootstrap']['ci95_high']}]`",
                f"- Lexical-adjusted (TF-IDF residual) AUROC: "
                f"`{eoc['lexical_adjusted_residual_auroc']}`",
                f"- Lexical-adjusted CI: "
                f"`[{eoc['lexical_adjusted_bootstrap']['ci95_low']}, "
                f"{eoc['lexical_adjusted_bootstrap']['ci95_high']}]`",
                "",
                "## Exports",
                "",
                "- Full-discovery vs OOF projection ranges: `projection_ranges.json`",
                "- OOF predictions with record/topic/fold IDs: "
                "`oof_predictions_with_record_ids.json`",
                "- Solver convergence audit: `solver_convergence_audit.json`",
                "",
                "## Session confound",
                "",
                "See `docs/T011_R1_SESSION_CONFOUND_AND_REPRODUCIBILITY.md`.",
                "",
                "Stop for independent audit.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    # Finalize hashes only after report artifacts exist and will not change.
    hashes = write_artifact_hashes(evidence)
    report["n_artifact_hashes"] = len(hashes)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
