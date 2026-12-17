"""Execute T011-R1 statistical validity correction locally on CPU."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from routerinterp.datasets.paths import repo_root
from routerinterp.datasets.vad import EXPECTED_LEXICON_SHA256
from routerinterp.execution.provenance import require_verified_git_sha
from routerinterp.representations.t011.figures import write_figures
from routerinterp.representations.t011.io import (
    load_discovery_dataset,
    refuse_test_path_open,
)
from routerinterp.representations.t011_r1.analysis import run_corrected_analysis
from routerinterp.representations.t011_r1.linear import solver_equivalence_report
from routerinterp.representations.t011_r1.nested import CheckpointBoundaryStop
from routerinterp.representations.t011_r1.resume import require_resume_provenance
from routerinterp.representations.t011_r1.spec import (
    BASELINE,
    EVIDENCE_DIRNAME,
    N_WORKERS,
    ORIGINAL_EVIDENCE_DIRNAME,
    RESUME_ENV,
    SPEC_NOTES,
    TASK_LABEL,
)

LARGE_KEYS = (
    "oof_scores",
    "oof_proba",
    "oof_projections",
    "oof_residuals",
    "full_direction",
    "fold_directions",
    "fold_models",
    "full_discovery_probe",
    "projections",
    "fold_fits",
)


def _write(path: Path, payload: Any, *, compact: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if compact:
        encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n"
    else:
        encoded = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    path.write_text(encoded, encoding="utf-8")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def original_t011_hashes(root: Path) -> dict[str, str]:
    evidence = root / "execution_records" / ORIGINAL_EVIDENCE_DIRNAME
    hashes = {}
    for path in sorted(evidence.rglob("*")):
        if path.is_file():
            hashes[path.relative_to(evidence).as_posix()] = _sha256(path)
    return hashes


def _split_payload(results: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    metrics = deepcopy(results)
    arrays: dict[str, Any] = {
        "directions": {},
        "probes": {},
        "oof_predictions": {},
        "denoising_projections": {},
        "residualization_fits": {},
    }

    def walk(node: Any, path: list[str]) -> None:
        if isinstance(node, dict):
            for key in list(node.keys()):
                child_path = [*path, key]
                if key in LARGE_KEYS:
                    joined = "/".join(child_path)
                    if key in {"full_direction", "fold_directions"}:
                        arrays["directions"][joined] = node.pop(key)
                    elif key in {"fold_models", "full_discovery_probe"}:
                        arrays["probes"][joined] = node.pop(key)
                    elif key == "projections":
                        arrays["denoising_projections"][joined] = node.pop(key)
                    elif key == "fold_fits":
                        arrays["residualization_fits"][joined] = node.pop(key)
                    else:
                        arrays["oof_predictions"][joined] = node.pop(key)
                else:
                    walk(node[key], child_path)
        elif isinstance(node, list):
            for i, item in enumerate(node):
                walk(item, [*path, str(i)])

    walk(metrics, [])
    return metrics, arrays


def execute() -> dict[str, Any]:
    started = datetime.now(UTC).isoformat()
    resume = os.environ.get(RESUME_ENV) == "1"
    if resume:
        provenance = require_resume_provenance()
        sha = str(provenance["git_commit_sha"])
        tree = str(provenance["working_tree"])
    else:
        sha, tree = require_verified_git_sha(allow_dirty=False)
    refuse_test_path_open()
    root = repo_root()
    original_hashes = original_t011_hashes(root)
    solver = solver_equivalence_report()
    if not solver.get("ok"):
        raise RuntimeError("solver equivalence check failed")
    n_workers = int(os.environ.get("T011_R1_WORKERS", N_WORKERS))
    dataset = load_discovery_dataset()
    original_results = json.loads(
        (
            root / "execution_records" / ORIGINAL_EVIDENCE_DIRNAME / "results.json"
        ).read_text(encoding="utf-8")
    )
    evidence = root / "execution_records" / EVIDENCE_DIRNAME
    evidence.mkdir(parents=True, exist_ok=True)
    try:
        results, profile = run_corrected_analysis(
            dataset,
            original_results=original_results,
            checkpoint_root=evidence,
            n_workers=n_workers,
        )
    except CheckpointBoundaryStop as exc:
        _write(
            evidence / "checkpoint_boundary_stop.json",
            {
                "stopped": True,
                "reason": str(exc),
                "git_commit_sha": sha,
                "working_tree": tree,
                "resume": resume,
                "test_narratives_accessed": False,
            },
        )
        raise
    after_hashes = original_t011_hashes(root)
    if after_hashes != original_hashes:
        raise RuntimeError("original T011 evidence hashes changed")
    metrics, arrays = _split_payload(results)
    figures = write_figures(results, evidence / "figures")
    _write(
        evidence / "analysis_spec.json",
        {
            "task": TASK_LABEL,
            "baseline": BASELINE,
            "notes": SPEC_NOTES,
            "frozen_before_performance_inspection": True,
        },
    )
    _write(evidence / "solver_equivalence.json", solver)
    _write(evidence / "runtime_profile.json", profile)
    _write(
        evidence / "original_t011_preservation.json",
        {
            "preserved": True,
            "n_files": len(original_hashes),
            "hashes": original_hashes,
        },
    )
    _write(evidence / "results.json", metrics)
    _write(evidence / "directions.json", arrays["directions"], compact=True)
    _write(evidence / "probes.json", arrays["probes"], compact=True)
    _write(evidence / "oof_predictions.json", arrays["oof_predictions"], compact=True)
    _write(
        evidence / "denoising_projections.json",
        arrays["denoising_projections"],
        compact=True,
    )
    _write(
        evidence / "residualization_fits.json",
        arrays["residualization_fits"],
        compact=True,
    )
    summary = {
        "task": TASK_LABEL,
        "ok": True,
        "baseline": BASELINE,
        "git_commit_sha": sha,
        "working_tree": tree,
        "n_primary": dataset["n_primary"],
        "n_denoising": dataset["n_denoising"],
        "n_topics": dataset["n_topics"],
        "n_workers": n_workers,
        "test_narratives_accessed": False,
        "validation_narratives_used": False,
        "causal_interventions": False,
        "t012_started": False,
        "gpu_jobs_executed": False,
        "original_t011_preserved": True,
        "solver_equivalence_ok": True,
        "primary_end_of_core": {
            construct: {
                "probe_auroc": results["primary"][construct]["iterations"]["7"][
                    "probe"
                ]["auroc"],
                "direction_auroc": results["primary"][construct]["iterations"]["7"][
                    "direction"
                ]["auroc"],
                "tfidf_auroc": results["primary"][construct]["iterations"]["7"][
                    "lexical_tfidf"
                ]["auroc"],
                "bow_auroc": results["primary"][construct]["iterations"]["7"][
                    "lexical_bow"
                ]["auroc"],
                "feasibility": results["primary"][construct][
                    "end_of_core_feasibility"
                ],
                "paired_probe_minus_tfidf": results["primary"][construct][
                    "iterations"
                ]["7"]["paired_auroc_difference"]["probe_minus_tfidf"],
            }
            for construct in ("desperation", "relaxation")
        },
        "relaxation_versus_calmness_end_of_core": {
            "probe_auroc": results["discriminants"]["relaxation_versus_calmness"][
                "iterations"
            ]["7"]["probe"]["auroc"],
            "direction_auroc": results["discriminants"]["relaxation_versus_calmness"][
                "iterations"
            ]["7"]["direction"]["auroc"],
        },
        "started_at_utc": started,
        "completed_at_utc": datetime.now(UTC).isoformat(),
    }
    _write(evidence / "summary.json", summary)
    provenance = {
        "task_id": TASK_LABEL,
        "baseline_commit": BASELINE,
        "execution_commit": sha,
        "dataset_hashes": dataset["dataset_hashes"],
        "manifest_sha256": dataset["manifest_sha256"],
        "lexicon_sha256": EXPECTED_LEXICON_SHA256,
        "python": sys.version,
        "platform": platform.platform(),
        "gpu_jobs_executed": False,
        "measured_usd": 0.0,
        "n_workers": n_workers,
        "n_primary": dataset["n_primary"],
        "n_denoising": dataset["n_denoising"],
        "n_topics": dataset["n_topics"],
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "test_narratives_accessed": False,
        "validation_narratives_used": False,
        "isolation": dataset["isolation"],
        "original_t011_preserved": True,
    }
    _write(evidence / "provenance.json", provenance)
    hashes = {
        path.relative_to(evidence).as_posix(): _sha256(path)
        for path in sorted(evidence.rglob("*"))
        if path.is_file() and "checkpoints" not in path.parts
    }
    for fig in figures:
        hashes[f"figures/{Path(fig).name}"] = _sha256(Path(fig))
    _write(evidence / "artifact_hashes.json", hashes)
    return summary


def main() -> None:
    summary = execute()
    print(json.dumps(summary, indent=2, sort_keys=True))
    if not summary.get("ok"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
