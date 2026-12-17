"""Execute T011 representation validation locally on CPU."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from routerinterp.datasets.paths import repo_root
from routerinterp.datasets.vad import EXPECTED_LEXICON_SHA256
from routerinterp.execution.provenance import require_verified_git_sha
from routerinterp.representations.t011.analysis import run_analysis
from routerinterp.representations.t011.figures import write_figures
from routerinterp.representations.t011.io import (
    load_discovery_dataset,
    refuse_test_path_open,
)
from routerinterp.representations.t011.spec import (
    BASELINE,
    EVIDENCE_DIRNAME,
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
    "projections",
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


def _split_payload(results: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    metrics = deepcopy(results)
    arrays: dict[str, Any] = {
        "directions": {},
        "probes": {},
        "oof_predictions": {},
        "denoising_projections": {},
    }

    def walk(node: Any, path: list[str]) -> None:
        if isinstance(node, dict):
            for key in list(node.keys()):
                child_path = [*path, key]
                if key in LARGE_KEYS:
                    _store_array(arrays, child_path, node.pop(key))
                else:
                    walk(node[key], child_path)
        elif isinstance(node, list):
            for i, item in enumerate(node):
                walk(item, [*path, str(i)])

    walk(metrics, [])
    return metrics, arrays


def _store_array(arrays: dict[str, Any], path: list[str], value: Any) -> None:
    key = path[-1]
    joined = "/".join(path)
    if key in {"full_direction", "fold_directions"}:
        bucket = arrays["directions"]
    elif key == "fold_models":
        bucket = arrays["probes"]
    elif key == "projections":
        bucket = arrays["denoising_projections"]
    else:
        bucket = arrays["oof_predictions"]
    bucket[joined] = value


def execute() -> dict[str, Any]:
    started = datetime.now(UTC).isoformat()
    sha, tree = require_verified_git_sha(allow_dirty=False)
    refuse_test_path_open()
    dataset = load_discovery_dataset()
    results = run_analysis(dataset)
    metrics, arrays = _split_payload(results)
    evidence = repo_root() / "execution_records" / EVIDENCE_DIRNAME
    evidence.mkdir(parents=True, exist_ok=True)
    figures = write_figures(results, evidence / "figures")
    spec_payload = {
        "task": TASK_LABEL,
        "baseline": BASELINE,
        "notes": SPEC_NOTES,
        "frozen_before_performance_inspection": True,
    }
    _write(evidence / "analysis_spec.json", spec_payload)
    _write(evidence / "results.json", metrics)
    _write(evidence / "directions.json", arrays["directions"], compact=True)
    _write(evidence / "probes.json", arrays["probes"], compact=True)
    _write(evidence / "oof_predictions.json", arrays["oof_predictions"], compact=True)
    _write(
        evidence / "denoising_projections.json",
        arrays["denoising_projections"],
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
        "test_narratives_accessed": False,
        "validation_narratives_used": False,
        "causal_interventions": False,
        "t012_started": False,
        "gpu_jobs_executed": False,
        "direction_estimated": True,
        "independent_probe_fitted": True,
        "lexicon_sha256": EXPECTED_LEXICON_SHA256,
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
        "primary_direction_cosine_end_of_core": results[
            "primary_direction_cosine_end_of_core"
        ],
        "session": {
            "session_probe_auroc": results["session"]["end_of_core"].get(
                "session_probe_auroc"
            ),
            "primary_constructs_identifiable_from_session": False,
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
        "n_primary": dataset["n_primary"],
        "n_denoising": dataset["n_denoising"],
        "n_topics": dataset["n_topics"],
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "test_narratives_accessed": False,
        "validation_narratives_used": False,
        "isolation": dataset["isolation"],
    }
    _write(evidence / "provenance.json", provenance)
    hashes = {
        path.name: _sha256(path)
        for path in sorted(evidence.glob("*"))
        if path.is_file()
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
