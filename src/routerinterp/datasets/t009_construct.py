"""T009 construct-selection amendment and T010 readiness ($0).

Does not modify the dataset, open sealed test narratives, or execute T010.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from routerinterp.datasets.config import (
    PRIMARY_REPRESENTATIONS,
    SAME_QUADRANT_DISCRIMINANT,
    load_dataset_config,
)
from routerinterp.datasets.isolation import (
    denoising_path,
    development_path,
    load_denoising_neutrals,
    load_development_records,
)
from routerinterp.datasets.paths import repo_root
from routerinterp.datasets.t009b_r1 import PRIMARY_HASHES
from routerinterp.datasets.vad import methodology_record

BASELINE = "06920b2010b60c98f8f87cec1902b7e64dfd7e15"
AUDIT_EVIDENCE = [
    "execution_records/semantic_label_audit/scores.json",
    "execution_records/semantic_label_audit/report.md",
    "execution_records/semantic_label_audit/calmness_relaxation.json",
    "execution_records/semantic_label_audit/integrity.json",
    "execution_records/semantic_label_audit/ratings_archive.json",
    "execution_records/semantic_label_audit/qualitative_findings.json",
]
LOCKED_AUDIT_HASHES = {
    "execution_records/semantic_label_audit/scores.json": (
        "45c8615a7a0fe58eeba84bcf228874d7f549ab06632b1a905016adc1c759372c"
    ),
    "execution_records/semantic_label_audit/report.md": (
        "89cdb7b0e231662972039c4c779231531d98143dfd75684e71e141b3cbf79c22"
    ),
}
MODEL_DIM = 1536
BF16_BYTES = 2
N_RECURRENCES = 8
CORE_LAYERS = 12
HOOKED_TOKENS_PER_SEC = 671.5221812459415
L40S_USD_PER_HOUR = 1.99
PLANNING_TOKENS_PER_NARRATIVE = 256
OVERHEAD_MULTIPLIER = 4.0
T010_PROPOSED_CEILING_USD = 2.0
PHASE3_CEILING_USD = 7.0


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(args: list[str]) -> str:
    return subprocess.check_output(["git", *args], cwd=repo_root(), text=True).strip()


def _pkg_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


ARCHIVED_DISCOVERY_LENGTH_STATS = {
    "n_discovery": 840,
    "n_denoising_neutrals": 120,
    "word_min": 111,
    "word_median": 142,
    "word_max": 157,
    "word_mean": 140.35714285714286,
    "test_narratives_accessed": False,
    "source": "local_discovery_measurement_archived_for_planning",
}


def discovery_length_stats() -> dict[str, Any]:
    if not development_path().is_file() or not denoising_path().is_file():
        return {
            **ARCHIVED_DISCOVERY_LENGTH_STATS,
            "local_records_present": False,
        }
    rows = load_development_records()
    words = [len(str(row["raw_text"]).split()) for row in rows]
    denoising = load_denoising_neutrals()
    return {
        "n_discovery": len(rows),
        "n_denoising_neutrals": len(denoising),
        "word_min": min(words),
        "word_median": sorted(words)[len(words) // 2],
        "word_max": max(words),
        "word_mean": sum(words) / len(words),
        "test_narratives_accessed": False,
        "local_records_present": True,
        "source": "local_discovery_records",
    }


def t010_estimates() -> dict[str, Any]:
    stats = discovery_length_stats()
    n = int(stats["n_discovery"]) + int(stats["n_denoising_neutrals"])
    bytes_per_vector = MODEL_DIM * BF16_BYTES
    last_token_end_core = n * bytes_per_vector
    per_iteration_end_core = last_token_end_core * N_RECURRENCES
    all_core_last_token = per_iteration_end_core * CORE_LAYERS
    gpu_seconds = (
        n * PLANNING_TOKENS_PER_NARRATIVE / HOOKED_TOKENS_PER_SEC
    )
    gpu_hours = gpu_seconds / 3600.0
    compute_usd = gpu_hours * L40S_USD_PER_HOUR
    planned_usd = compute_usd * OVERHEAD_MULTIPLIER
    return {
        "task": "T010",
        "execution_authorized": False,
        "gpu_jobs_executed": False,
        "discovery_only": True,
        "n_extract_narratives": n,
        "planning_tokens_per_narrative": PLANNING_TOKENS_PER_NARRATIVE,
        "discovery_length_stats": stats,
        "throughput_basis": {
            "source": "execution_records/t008_b/throughput_memory.json",
            "hooked_tokens_per_sec": HOOKED_TOKENS_PER_SEC,
            "gpu": "L40S",
            "class": "measured_T008_B",
        },
        "runtime_estimate_s": gpu_seconds,
        "runtime_with_overhead_s": gpu_seconds * OVERHEAD_MULTIPLIER,
        "storage_bytes": {
            "last_token_end_of_core": last_token_end_core,
            "per_iteration_end_of_core_last_token": per_iteration_end_core,
            "all_core_layers_last_token": all_core_last_token,
            "full_token_tensors": "not_planned",
        },
        "compute_usd_gpu_only": compute_usd,
        "compute_usd_with_overhead": planned_usd,
        "proposed_ceiling_usd": T010_PROPOSED_CEILING_USD,
        "phase3_planning_ceiling_usd": PHASE3_CEILING_USD,
        "authorized_expenditure_usd": 0.0,
        "l40s_usd_per_hour": L40S_USD_PER_HOUR,
        "artifact_policy": "summary_first_no_full_activation_dump",
        "model_dim": MODEL_DIM,
        "dtype": "bf16",
    }


def preserve_prior_evidence() -> dict[str, Any]:
    root = repo_root()
    lock = json.loads(
        (root / "execution_records/t009_b_r1/primary_hash_lock.json").read_text(
            encoding="utf-8"
        )
    )
    hash_ok = (
        lock["locked_t009a_hashes"] == PRIMARY_HASHES and lock["unchanged"] is True
    )
    audit = {}
    audit_ok = True
    for rel in AUDIT_EVIDENCE:
        digest = _sha256_file(root / rel)
        expected = LOCKED_AUDIT_HASHES.get(rel)
        match = expected is None or digest == expected
        audit[rel] = {"sha256": digest, "locked_match": match}
        audit_ok = audit_ok and match
    scores = json.loads(
        (root / "execution_records/semantic_label_audit/scores.json").read_text(
            encoding="utf-8"
        )
    )
    fail_preserved = scores["acceptance"]["ok"] is False
    thresholds = scores["acceptance"]["checks"]
    calm_fail = (
        thresholds["calmness_source_agreement_rater_a"]["value"] == 0.6
        and thresholds["calmness_source_agreement_rater_a"]["threshold"] == 0.8
    )
    return {
        "ok": bool(hash_ok and audit_ok and fail_preserved and calm_fail),
        "primary_hashes_unchanged": hash_ok,
        "locked_hashes": PRIMARY_HASHES,
        "semantic_audit_evidence": audit,
        "failed_semantic_audit_preserved": fail_preserved,
        "historical_calmness_threshold_preserved": calm_fail,
        "dataset_modified": False,
        "test_narratives_accessed": False,
    }


def qualitative_findings_archive() -> dict[str, Any]:
    return {
        "requested": (
            "Archive the external review agent's qualitative findings "
            "supplied by the researcher."
        ),
        "status": "not_located",
        "invented": False,
        "supplied_text_present_in_authorization": False,
        "searched": [
            "authorization text for this task",
            "repository root, reviews/, and execution_records/",
            "Downloads and Desktop recent files",
            "clipboard",
            "workspace transcripts and agent stores",
        ],
        "note": (
            "No qualitative findings document or pasted findings text was "
            "present with this authorization. Findings were not reconstructed "
            "from ratings or invented."
        ),
        "prior_scoring_archive": (
            "execution_records/semantic_label_audit/qualitative_findings.json"
        ),
    }


def write_evidence() -> dict[str, Any]:
    root = repo_root()
    evidence = root / "execution_records" / "t009_construct_amendment"
    evidence.mkdir(parents=True, exist_ok=True)
    cfg = load_dataset_config()
    preserved = preserve_prior_evidence()
    estimates = t010_estimates()
    findings = qualitative_findings_archive()
    constructs = {
        "primary_representations": list(PRIMARY_REPRESENTATIONS),
        "principal_target": "desperation",
        "second_primary": "relaxation",
        "same_quadrant_discriminant": SAME_QUADRANT_DISCRIMINANT,
        "exploratory": "fear",
        "original_source_labels_preserved": True,
        "config_roles": cfg["categories"]["roles"],
        "future_strict_primary_categories": cfg["human_label_validation"][
            "primary_categories_for_strict_threshold"
        ],
        "thresholds_unchanged": {
            "provisional_alpha_primary_one_vs_rest": cfg["human_label_validation"][
                "provisional_alpha_primary_one_vs_rest"
            ],
            "provisional_source_agreement_primary": cfg["human_label_validation"][
                "provisional_source_agreement_primary"
            ],
            "provisional_alpha_other_categories": cfg["human_label_validation"][
                "provisional_alpha_other_categories"
            ],
        },
        "human_annotation_deferred_for_exploratory_analysis": True,
        "ai_based_annotation_is_not_human_validation": True,
        "h1_h3_unchanged": True,
        "causal_conditions_a_d_unchanged": True,
        "scientific_intervention_gates_unchanged": True,
    }
    summary = {
        "task": "T009_construct_selection_amendment_and_T010_readiness",
        "ok": preserved["ok"],
        "baseline": BASELINE,
        "expenditure_usd": 0.0,
        "t010_executed": False,
        "gpu_jobs_executed": False,
        "dataset_modified": False,
        "test_narratives_accessed": False,
        "qualitative_findings_status": findings["status"],
    }
    provenance = {
        "task_id": "T009_construct_selection_amendment",
        "baseline_commit": BASELINE,
        "execution_commit": _git(["rev-parse", "HEAD"]),
        "working_tree_status": _git(["status", "--porcelain"]),
        "python": sys.version,
        "platform": platform.platform(),
        "dependencies": {
            "numpy": _pkg_version("numpy"),
            "pytest": _pkg_version("pytest"),
            "ruff": _pkg_version("ruff"),
        },
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "expenditure_usd": 0.0,
        "dataset_modified": False,
        "test_narratives_accessed": False,
        "t010_executed": False,
        "vad": methodology_record(),
    }
    payloads = {
        "preservation.json": preserved,
        "constructs.json": constructs,
        "t010_estimates.json": estimates,
        "qualitative_findings.json": findings,
        "summary.json": summary,
        "provenance.json": provenance,
    }
    for name, payload in payloads.items():
        (evidence / name).write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return {"summary": summary, "preservation": preserved, "estimates": estimates}


def main() -> None:
    result = write_evidence()
    print(json.dumps(result["summary"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
