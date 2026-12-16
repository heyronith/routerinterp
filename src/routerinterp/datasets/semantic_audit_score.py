"""Score the blinded discovery semantic-label audit ($0; no relabeling)."""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from routerinterp.datasets.annotation import (
    RESPONSE_SET,
    RatingValidationError,
    parse_rating_rows,
    score_ratings,
)
from routerinterp.datasets.config import ALL_CATEGORIES, load_dataset_config
from routerinterp.datasets.paths import prepared_root, repo_root

CHATGPT_RATINGS = "chatgpt_semantic_audit_ratings.csv"
INDEPENDENT_RATINGS = "independent_semantic_audit_ratings.csv"
PACKET_SHA256 = "61e45cf72ac8c993c063524b03ca34929c7d35aec23789e531b96bcc5527b474"
EXPECTED_CHATGPT_SHA256 = (
    "641984e5223fb94185498ac8d3efa0092b732dde6613a34a53db9c8125519bdd"
)
EXPECTED_INDEPENDENT_SHA256 = (
    "69e84b3a27ce02b85b99f702f4db82833dcfccefdc12d1811279bd68587887d6"
)
EXPECTED_SOURCE_KEY_SHA256 = (
    "7d1072db7501f0c0f9e6efe9c5dda434ea175611560d9c38eb1ab1ce3d1f59d8"
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(args: list[str]) -> str:
    return subprocess.check_output(["git", *args], cwd=repo_root(), text=True).strip()


def _pkg_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def source_key_path() -> Path:
    return prepared_root() / "annotation" / "semantic_audit" / "source_key.json"


def packet_path() -> Path:
    return repo_root() / "reviews" / "semantic_label_audit" / "blinded_packet.json"


def load_audit_ratings(path: Path, expected_ids: set[str]) -> dict[str, str]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["blind_id", "label"]:
            raise RatingValidationError(f"{path.name} header must be blind_id,label")
        rows = list(reader)
    if len(rows) != len(expected_ids):
        raise RatingValidationError(
            f"{path.name} has {len(rows)} rows; expected {len(expected_ids)}"
        )
    return parse_rating_rows(rows, expected_ids=expected_ids, rater_id="")


def verify_inputs() -> dict[str, Any]:
    root = repo_root()
    chatgpt = root / CHATGPT_RATINGS
    independent = root / INDEPENDENT_RATINGS
    key_path = source_key_path()
    packet = packet_path()
    for path in (chatgpt, independent, key_path, packet):
        if not path.is_file():
            raise FileNotFoundError(f"missing audit input: {path}")
    chatgpt_hash = _sha256_file(chatgpt)
    independent_hash = _sha256_file(independent)
    key_hash = _sha256_file(key_path)
    packet_hash = _sha256_file(packet)
    if chatgpt_hash != EXPECTED_CHATGPT_SHA256:
        raise RuntimeError("chatgpt ratings hash does not match the submitted file")
    if independent_hash != EXPECTED_INDEPENDENT_SHA256:
        raise RuntimeError("independent ratings hash does not match the submitted file")
    if key_hash != EXPECTED_SOURCE_KEY_SHA256:
        raise RuntimeError("discovery source key hash does not match the archived key")
    if packet_hash != PACKET_SHA256:
        raise RuntimeError("blinded packet hash does not match the exported packet")
    downloads = Path.home() / "Downloads"
    for name, digest in (
        (CHATGPT_RATINGS, chatgpt_hash),
        (INDEPENDENT_RATINGS, independent_hash),
    ):
        copy = downloads / name
        if copy.is_file() and _sha256_file(copy) != digest:
            raise RuntimeError(f"Downloads copy of {name} differs from the repo file")
    key = json.loads(key_path.read_text(encoding="utf-8"))
    packet_obj = json.loads(packet.read_text(encoding="utf-8"))
    if set(packet_obj) != {"n_items", "items"}:
        raise RuntimeError("blinded packet contains fields beyond n_items/items")
    packet_ids = {item["blind_id"] for item in packet_obj["items"]}
    if any(set(item) != {"blind_id", "text"} for item in packet_obj["items"]):
        raise RuntimeError("packet item contains non-blind fields")
    if set(key) != packet_ids:
        raise RuntimeError("source key identifiers do not match the blinded packet")
    if len(key) != 70:
        raise RuntimeError(f"expected 70 discovery items, got {len(key)}")
    if any(meta.get("partition") != "discovery" for meta in key.values()):
        raise RuntimeError("source key contains a non-discovery item")
    if any(
        not str(meta.get("topic_or_scenario_family") or "").strip()
        for meta in key.values()
    ):
        raise RatingValidationError("source key is missing topic identifiers")
    counts = {cat: 0 for cat in ALL_CATEGORIES}
    for meta in key.values():
        label = meta["source_label"]
        if label not in counts:
            raise RuntimeError(f"unexpected source label: {label}")
        counts[label] += 1
    if any(counts[cat] != 10 for cat in ALL_CATEGORIES):
        raise RuntimeError("source key is not 10 narratives per category")
    ratings_a = load_audit_ratings(chatgpt, set(key))
    ratings_b = load_audit_ratings(independent, set(key))
    return {
        "ok": True,
        "chatgpt_sha256": chatgpt_hash,
        "independent_sha256": independent_hash,
        "source_key_sha256": key_hash,
        "packet_sha256": packet_hash,
        "n_items": len(key),
        "chatgpt_n": len(ratings_a),
        "independent_n": len(ratings_b),
        "category_counts": counts,
        "ratings": {"chatgpt": ratings_a, "independent": ratings_b},
        "source_key": key,
    }


def _pair_counts(
    ratings: dict[str, str],
    source_key: dict[str, dict[str, str]],
    left: str,
    right: str,
) -> dict[str, int]:
    source_left = [
        blind_id
        for blind_id, meta in source_key.items()
        if meta["source_label"] == left
    ]
    source_right = [
        blind_id
        for blind_id, meta in source_key.items()
        if meta["source_label"] == right
    ]
    return {
        f"source_{left}_rated_{right}": sum(ratings[i] == right for i in source_left),
        f"source_{right}_rated_{left}": sum(ratings[i] == left for i in source_right),
        f"source_{left}_rated_{left}": sum(ratings[i] == left for i in source_left),
        f"source_{right}_rated_{right}": sum(ratings[i] == right for i in source_right),
        f"n_source_{left}": len(source_left),
        f"n_source_{right}": len(source_right),
    }


def _submatrix(
    matrix: dict[str, dict[str, int]], labels: tuple[str, ...]
) -> dict[str, dict[str, int]]:
    return {row: {col: matrix[row][col] for col in labels} for row in labels}


def calmness_relaxation_analysis(
    ratings_a: dict[str, str],
    ratings_b: dict[str, str],
    source_key: dict[str, dict[str, str]],
    scored: dict[str, Any],
) -> dict[str, Any]:
    ids = sorted(source_key)
    source_pair = [
        i
        for i in ids
        if source_key[i]["source_label"] in {"calmness", "relaxation"}
    ]
    disagreements = [i for i in ids if ratings_a[i] != ratings_b[i]]
    pair_disagreements = [
        i
        for i in disagreements
        if {ratings_a[i], ratings_b[i]} == {"calmness", "relaxation"}
        or (
            source_key[i]["source_label"] in {"calmness", "relaxation"}
            and (
                ratings_a[i] in {"calmness", "relaxation"}
                or ratings_b[i] in {"calmness", "relaxation"}
            )
        )
    ]
    both_exact_on_pair = sum(
        ratings_a[i] == ratings_b[i] == source_key[i]["source_label"]
        for i in source_pair
    )
    labels = ("calmness", "relaxation")
    return {
        "focus": "calmness_versus_relaxation",
        "n_source_calmness_or_relaxation": len(source_pair),
        "both_reviewers_match_source_on_pair": both_exact_on_pair,
        "chatgpt": _pair_counts(ratings_a, source_key, "calmness", "relaxation"),
        "independent": _pair_counts(ratings_b, source_key, "calmness", "relaxation"),
        "reviewer_cross_labels": {
            "chatgpt_calmness_independent_relaxation": sum(
                ratings_a[i] == "calmness" and ratings_b[i] == "relaxation" for i in ids
            ),
            "chatgpt_relaxation_independent_calmness": sum(
                ratings_a[i] == "relaxation" and ratings_b[i] == "calmness" for i in ids
            ),
        },
        "n_reviewer_disagreements": len(disagreements),
        "n_disagreements_involving_calmness_or_relaxation": len(pair_disagreements),
        "confusion_chatgpt_vs_independent_calmness_relaxation": _submatrix(
            scored["confusion_rater_a_vs_b"], labels
        ),
        "confusion_chatgpt_vs_source_calmness_relaxation": _submatrix(
            scored["confusion_rater_a_vs_source"], labels
        ),
        "confusion_independent_vs_source_calmness_relaxation": _submatrix(
            scored["confusion_rater_b_vs_source"], labels
        ),
        "source_pair_items": [
            {
                "blind_id": i,
                "source_label": source_key[i]["source_label"],
                "chatgpt": ratings_a[i],
                "independent": ratings_b[i],
                "topic_or_scenario_family": source_key[i]["topic_or_scenario_family"],
            }
            for i in source_pair
        ],
        "claim_narrowing_if_undistinguished": (
            "If calmness cannot be distinguished from relaxation, narrow claims."
        ),
    }


def qualitative_findings_archive() -> dict[str, Any]:
    return {
        "requested": (
            "Archive the review agent's qualitative findings regarding "
            "lexical and stylistic confounds."
        ),
        "status": "not_located",
        "invented": False,
        "searched": [
            "repository root and reviews/",
            "chatgpt_semantic_audit_ratings.csv",
            "independent_semantic_audit_ratings.csv",
            "Downloads copies of both rating CSVs and recent Downloads files",
            "agent transcripts for this workspace",
            "current and personal agent stores",
            "REVIEW_INSTRUCTIONS.md (ratings only; no findings file requested there)",
        ],
        "rating_files_contain_only_blind_id_and_label": True,
        "note": (
            "No qualitative findings document from the independent review "
            "agent was present with the completed rating files. Quantitative "
            "calmness-versus-relaxation results are archived separately. "
            "Findings were not reconstructed or invented."
        ),
    }


def scoring_key(source_key: dict[str, dict[str, str]]) -> dict[str, dict[str, str]]:
    return {
        blind_id: {
            "record_id": meta["record_id"],
            "source_label": meta["source_label"],
            "partition": meta["partition"],
            "topic_or_scenario_family": meta["topic_or_scenario_family"],
            "text_hash": meta["text_hash"],
        }
        for blind_id, meta in sorted(source_key.items())
    }


def _reviewer_agreement(
    ratings_a: dict[str, str], ratings_b: dict[str, str]
) -> dict[str, Any]:
    ids = sorted(ratings_a)
    hits = sum(ratings_a[i] == ratings_b[i] for i in ids)
    n = len(ids)
    return {
        "n": n,
        "agree": hits,
        "rate": hits / n if n else None,
        "chatgpt_vs_independent": "rater_a_vs_rater_b",
    }


def run_scoring() -> dict[str, Any]:
    chatgpt_path = repo_root() / CHATGPT_RATINGS
    independent_path = repo_root() / INDEPENDENT_RATINGS
    before_bytes = {
        "chatgpt": chatgpt_path.read_bytes(),
        "independent": independent_path.read_bytes(),
    }
    before = {
        "chatgpt": _sha256_file(chatgpt_path),
        "independent": _sha256_file(independent_path),
    }
    verified = verify_inputs()
    ratings_a = verified["ratings"]["chatgpt"]
    ratings_b = verified["ratings"]["independent"]
    key = verified["source_key"]
    scored = score_ratings(ratings_a, ratings_b, key)
    pair = calmness_relaxation_analysis(ratings_a, ratings_b, key, scored)
    reviewer = _reviewer_agreement(ratings_a, ratings_b)
    after_bytes = {
        "chatgpt": chatgpt_path.read_bytes(),
        "independent": independent_path.read_bytes(),
    }
    after = {
        "chatgpt": _sha256_file(chatgpt_path),
        "independent": _sha256_file(independent_path),
    }
    if before != after or before_bytes != after_bytes:
        raise RuntimeError("rating files changed during scoring")
    cfg = load_dataset_config()["human_label_validation"]
    evidence = repo_root() / "execution_records" / "semantic_label_audit"
    evidence.mkdir(parents=True, exist_ok=True)
    ratings_archive = {
        "chatgpt": [
            {"blind_id": blind_id, "label": ratings_a[blind_id]}
            for blind_id in sorted(ratings_a)
        ],
        "independent": [
            {"blind_id": blind_id, "label": ratings_b[blind_id]}
            for blind_id in sorted(ratings_b)
        ],
        "original_csv_sha256": after,
        "csv_files_modified": False,
        "csv_gitignored": True,
    }
    integrity = {
        "ok": True,
        "chatgpt_sha256": after["chatgpt"],
        "independent_sha256": after["independent"],
        "source_key_sha256": verified["source_key_sha256"],
        "packet_sha256": verified["packet_sha256"],
        "n_items": verified["n_items"],
        "csv_header": ["blind_id", "label"],
        "labels_in_response_set": True,
        "ids_match_source_key_and_packet": True,
        "category_counts": verified["category_counts"],
        "partitions": {"discovery": verified["n_items"]},
        "rating_files_unchanged": True,
        "dataset_modified": False,
        "narratives_relabeled": False,
        "test_narratives_accessed": False,
        "thresholds_lowered": False,
        "response_set": list(RESPONSE_SET),
    }
    summary = {
        "task": "semantic_label_audit_final_scoring",
        "ok": True,
        "n_scored": scored["n_scored"],
        "chatgpt_source_agreement": scored["per_rater_source_label_agreement"]["a"][
            "rate"
        ],
        "independent_source_agreement": scored["per_rater_source_label_agreement"]["b"][
            "rate"
        ],
        "reviewer_exact_agreement": reviewer["rate"],
        "overall_nominal_krippendorff_alpha": scored[
            "overall_nominal_krippendorff_alpha"
        ],
        "acceptance_ok": scored["acceptance"]["ok"],
        "thresholds_lowered": False,
        "expenditure_usd": 0.0,
        "t010_started": False,
        "qualitative_findings_status": "not_located",
    }
    (evidence / "integrity.json").write_text(
        json.dumps(integrity, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (evidence / "ratings_archive.json").write_text(
        json.dumps(ratings_archive, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (evidence / "scoring_key.json").write_text(
        json.dumps(scoring_key(key), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (evidence / "scores.json").write_text(
        json.dumps(scored, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (evidence / "reviewer_agreement.json").write_text(
        json.dumps(reviewer, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (evidence / "calmness_relaxation.json").write_text(
        json.dumps(pair, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (evidence / "qualitative_findings.json").write_text(
        json.dumps(qualitative_findings_archive(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    provenance = {
        "task_id": "semantic_label_audit_final_scoring",
        "baseline_commit": "df999a18a2614d8fec277dfacf89bed6ce8ee8cf",
        "execution_commit": _git(["rev-parse", "HEAD"]),
        "working_tree_status": _git(["status", "--porcelain"]),
        "python": sys.version,
        "platform": platform.platform(),
        "dependencies": {
            "numpy": _pkg_version("numpy"),
            "pytest": _pkg_version("pytest"),
            "ruff": _pkg_version("ruff"),
        },
        "inputs": {
            "chatgpt_ratings": CHATGPT_RATINGS,
            "chatgpt_sha256": after["chatgpt"],
            "independent_ratings": INDEPENDENT_RATINGS,
            "independent_sha256": after["independent"],
            "source_key": "data/prepared/annotation/semantic_audit/source_key.json",
            "source_key_sha256": verified["source_key_sha256"],
            "packet": "reviews/semantic_label_audit/blinded_packet.json",
            "packet_sha256": verified["packet_sha256"],
        },
        "rater_mapping": {
            "a": "chatgpt",
            "b": "independent_review_agent",
        },
        "scoring": {
            "engine": "routerinterp.datasets.annotation.score_ratings",
            "category_specific_alpha": "one_versus_rest",
            "one_versus_rest_definition": scored["one_versus_rest_definition"],
            "uncertainty": "topic_clustered_bootstrap_percentile",
            "bootstrap_seed": 20261213,
            "n_boot": 2000,
        },
        "thresholds": {
            "provisional_alpha_primary_one_vs_rest": cfg[
                "provisional_alpha_primary_one_vs_rest"
            ],
            "provisional_source_agreement_primary": cfg[
                "provisional_source_agreement_primary"
            ],
            "provisional_alpha_other_categories": cfg[
                "provisional_alpha_other_categories"
            ],
            "primary_categories_for_strict_threshold": cfg[
                "primary_categories_for_strict_threshold"
            ],
            "lowered": False,
            "fail_requires_research_lead_review": True,
        },
        "commands": [
            ".venv/bin/python -m routerinterp.datasets.semantic_audit_score",
            ".venv/bin/ruff check .",
            ".venv/bin/pytest",
        ],
        "implementation_sha256": {
            "src/routerinterp/datasets/semantic_audit_score.py": _sha256_file(
                repo_root() / "src/routerinterp/datasets/semantic_audit_score.py"
            ),
            "src/routerinterp/datasets/annotation.py": _sha256_file(
                repo_root() / "src/routerinterp/datasets/annotation.py"
            ),
        },
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "expenditure_usd": 0.0,
        "dataset_modified": False,
        "narratives_relabeled": False,
        "test_narratives_accessed": False,
        "narrative_text_omitted_from_committed_evidence": True,
        "t010_started": False,
    }
    (evidence / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (evidence / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {
        "integrity": integrity,
        "scores": scored,
        "reviewer_agreement": reviewer,
        "calmness_relaxation": pair,
        "summary": summary,
        "qualitative_findings": qualitative_findings_archive(),
    }


def main() -> None:
    result = run_scoring()
    print(
        json.dumps(
            {
                "ok": result["summary"]["ok"],
                "acceptance_ok": result["summary"]["acceptance_ok"],
                "n_scored": result["summary"]["n_scored"],
                "chatgpt_source_agreement": result["summary"][
                    "chatgpt_source_agreement"
                ],
                "independent_source_agreement": result["summary"][
                    "independent_source_agreement"
                ],
                "reviewer_exact_agreement": result["summary"][
                    "reviewer_exact_agreement"
                ],
                "overall_nominal_krippendorff_alpha": result["summary"][
                    "overall_nominal_krippendorff_alpha"
                ],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
