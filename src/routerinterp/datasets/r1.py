"""T009-A-R1 remediation runner ($0; no model inference)."""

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

from routerinterp.datasets.annotation import (
    ratings_status,
    select_annotation_sample,
    verify_category_partition_coverage,
    write_packets,
)
from routerinterp.datasets.config import ALL_CATEGORIES
from routerinterp.datasets.integrity import (
    apply_frozen_selected_exclusions,
    exhaustive_near_duplicate_pairs,
    verify_selected_narratives,
)
from routerinterp.datasets.isolation import (
    denoising_path,
    development_path,
    load_denoising_neutrals,
    load_development_records,
    load_test_records,
    test_path,
)
from routerinterp.datasets.paths import prepared_root, repo_root
from routerinterp.datasets.qc import QCEngine, load_source_candidates
from routerinterp.datasets.sample import (
    SamplingBlockedError,
    canonical_jsonl_hash,
    sample_primary,
)
from routerinterp.datasets.supplementary import supplementary_specification
from routerinterp.instrumentation.execution_flags import (
    verified_pretrained_t008_execution,
)

ORIGINAL_HASHES = {
    "primary_dataset_hash": (
        "e3af965e0abb1abc54a3816ddb5c1b1422ad7d171650d1a2d0a59f525adf01ce"
    ),
    "development_hash": (
        "61d0e0e0a40914ef4faa18cfa042866ea05880344739c35dcdb5e4d9067f22a1"
    ),
    "denoising_hash": (
        "48944f4796088f66aa042bd2af83082e31c34823c20174132432da279f039460"
    ),
    "test_hash": (
        "7edf947bd0d367b884acc720b5513bdbf5318ed24126a536d5a3251c93781ec9"
    ),
    "joint_primary_and_denoising_hash": (
        "0fedc7f5ec2220304728cabe69e10ae61ac43a32ee73fdd63d6464e75220755e"
    ),
}

IMPLEMENTATION_FILES = [
    "src/routerinterp/datasets/annotation.py",
    "src/routerinterp/datasets/integrity.py",
    "src/routerinterp/datasets/isolation.py",
    "src/routerinterp/datasets/qc.py",
    "src/routerinterp/datasets/sample.py",
    "src/routerinterp/datasets/prepare.py",
    "src/routerinterp/datasets/supplementary.py",
    "src/routerinterp/datasets/r1.py",
    "tests/test_t009_a.py",
    "tests/test_t009_a_r1.py",
    "src/routerinterp/instrumentation/execution_flags.py",
    "src/routerinterp/instrumentation/positive_control.py",
    "configs/dataset.toml",
    "configs/dataset_qc.toml",
]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(args: list[str]) -> str:
    return subprocess.check_output(["git", *args], cwd=repo_root(), text=True).strip()


def _pkg_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def record_r1_provenance() -> dict[str, Any]:
    root = repo_root()
    hashes = {
        rel: _sha256_file(root / rel)
        for rel in IMPLEMENTATION_FILES
        if (root / rel).is_file()
    }
    porcelain = _git(["status", "--porcelain"])
    return {
        "task_id": "T009-A-R1",
        "baseline": "483365ec0b1c0b7473ca284116dfac0ccc3bc0ca",
        "execution_commit_at_record": _git(["rev-parse", "HEAD"]),
        "working_tree_porcelain": porcelain,
        "working_tree_clean": porcelain == "",
        "implementation_and_config_sha256": hashes,
        "python": sys.version,
        "platform": platform.platform(),
        "dependencies": {
            "numpy": _pkg_version("numpy"),
            "pyarrow": _pkg_version("pyarrow"),
            "huggingface_hub": _pkg_version("huggingface_hub"),
            "tokenizers": _pkg_version("tokenizers"),
            "pytest": _pkg_version("pytest"),
            "ruff": _pkg_version("ruff"),
            "torch": _pkg_version("torch"),
        },
        "commands": [
            ".venv/bin/python -m routerinterp.datasets.r1",
            ".venv/bin/ruff check .",
            ".venv/bin/pytest",
        ],
        "original_t009a_provenance_not_invented": True,
        "original_t009a_recorded_prepare_sha": (
            "c5124cdb34362a384a0423d37b63ec4e7c72d207"
        ),
        "note": (
            "T009-A prepare_summary recorded HEAD before the T009-A commit. "
            "This R1 record does not reconstruct missing original fields."
        ),
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "expenditure_usd": 0.0,
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in sorted(rows, key=lambda r: r["record_id"]):
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _primary_coverage(primary: list[dict[str, Any]]) -> dict[str, Any]:
    counts = {
        cat: {part: 0 for part in ("discovery", "validation", "test")}
        for cat in ALL_CATEGORIES
    }
    for row in primary:
        counts[row["research_category"]][row["partition"]] += 1
    missing = [
        f"{cat}/{part}"
        for cat in ALL_CATEGORIES
        for part in ("discovery", "validation", "test")
        if counts[cat][part] < 1
    ]
    if missing:
        raise RuntimeError(
            "primary sample missing category-partition cells: " + ",".join(missing)
        )
    return {"ok": True, "counts": counts}


def _resample_after_exclusions(
    excluded_text_hashes: set[str],
) -> dict[str, Any]:
    engine = QCEngine()
    rows = load_source_candidates()
    for row in rows:
        engine.row_qc(row)
    engine.apply_global_duplicates(rows)
    for row in rows:
        if row.text_hash in excluded_text_hashes and row.include:
            row.include = False
            row.reasons.append("r1_exhaustive_near_duplicate_correction")
    try:
        sampled = sample_primary(rows)
    except SamplingBlockedError as exc:
        raise RuntimeError(
            "exhaustive duplicate correction blocked sampling: " + str(exc)
        ) from exc
    return sampled


def _load_selected() -> tuple[
    list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]
]:
    development = load_development_records(include_validation=True)
    discovery_only = load_development_records()
    if any(r["partition"] != "discovery" for r in discovery_only):
        raise RuntimeError("default development loader returned non-discovery rows")
    discovery_topics = {
        str(r["topic_or_scenario_family"])
        for r in development
        if r["partition"] == "discovery"
    }
    denoising = load_denoising_neutrals(discovery_topics=discovery_topics)
    test_rows = load_test_records(allow_test=True)
    return development, denoising, test_rows


def run_r1() -> dict[str, Any]:
    development, denoising, test_rows = _load_selected()
    # Local verification requires the procedural seal override in this runner only.
    primary = development + test_rows
    integrity = verify_selected_narratives(primary, denoising)
    correction = {
        "applied": False,
        "rounds": 0,
        "n_excluded": 0,
        "hashes_rewritten": False,
    }
    selected = primary + denoising
    while not integrity["ok"]:
        pairs_needed = integrity["n_near_duplicate_pairs"]
        if pairs_needed == 0:
            break
        pairs = exhaustive_near_duplicate_pairs(selected)
        exclusions = apply_frozen_selected_exclusions(selected, pairs)
        if exclusions["n_excluded"] == 0:
            raise RuntimeError(
                "exhaustive verification failed without frozen exclusions"
            )
        banned = {selected[i]["text_hash"] for i in exclusions["excluded_indices"]}
        sampled = _resample_after_exclusions(banned)
        primary = sampled["primary"]
        denoising = sampled["denoising"]
        development = [r for r in primary if r["partition"] != "test"]
        test_rows = [r for r in primary if r["partition"] == "test"]
        _write_jsonl(development_path(), development)
        _write_jsonl(denoising_path(), denoising)
        _write_jsonl(test_path(), test_rows)
        selected = primary + denoising
        integrity = verify_selected_narratives(primary, denoising)
        correction["applied"] = True
        correction["rounds"] += 1
        correction["n_excluded"] += exclusions["n_excluded"]
        correction["hashes_rewritten"] = True
        if correction["rounds"] > 8:
            raise RuntimeError("exhaustive correction did not converge")
    hashes = {
        "primary_dataset_hash": canonical_jsonl_hash(primary),
        "development_hash": canonical_jsonl_hash(development),
        "denoising_hash": canonical_jsonl_hash(denoising),
        "test_hash": canonical_jsonl_hash(test_rows),
        "joint_primary_and_denoising_hash": canonical_jsonl_hash(primary + denoising),
    }
    coverage = _primary_coverage(primary)
    hash_changes = {
        key: {"before": ORIGINAL_HASHES[key], "after": hashes[key]}
        for key in ORIGINAL_HASHES
        if ORIGINAL_HASHES[key] != hashes[key]
    }
    sample = select_annotation_sample(primary)
    annotation_coverage = verify_category_partition_coverage(sample)
    packet_info = write_packets(sample)
    evidence = repo_root() / "execution_records" / "t009_a_r1"
    evidence.mkdir(parents=True, exist_ok=True)
    (evidence / "dataset_integrity.json").write_text(
        json.dumps(integrity, indent=2, sort_keys=True) + "\n"
    )
    (evidence / "hash_comparison.json").write_text(
        json.dumps(
            {
                "original_t009a_hashes": ORIGINAL_HASHES,
                "r1_hashes": hashes,
                "changed": hash_changes,
                "n_changed": len(hash_changes),
                "test_text_omitted": True,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    (evidence / "annotation_prep.json").write_text(
        json.dumps(
            {**packet_info, "ratings": ratings_status()},
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    (evidence / "supplementary_templates.json").write_text(
        json.dumps(supplementary_specification(), indent=2, sort_keys=True) + "\n"
    )
    flags = verified_pretrained_t008_execution()
    (evidence / "p2_f3_execution_flags.json").write_text(
        json.dumps(flags, indent=2, sort_keys=True) + "\n"
    )
    provenance = record_r1_provenance()
    (evidence / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n"
    )
    summary = {
        "task_id": "T009-A-R1",
        "ok": bool(integrity["ok"]),
        "integrity_ok": integrity["ok"],
        "hash_changes": hash_changes,
        "correction": correction,
        "primary_category_partition_coverage": coverage["counts"],
        "annotation_category_partition_coverage": annotation_coverage["counts"],
        "n_discovery_default_loader": len(load_development_records()),
        "n_denoising": len(denoising),
        "annotation": packet_info,
        "p2_f3_verified_pretrained_t008": flags,
        "final_supplementary_prompts_generated": False,
        "expenditure_usd": 0.0,
        "test_isolation": "procedural_not_cryptographic",
        "prepared_root": str(prepared_root().relative_to(repo_root())),
    }
    (evidence / "r1_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    return summary


def main() -> None:
    import os

    os.environ["ROUTERINTERP_ALLOW_TEST_PARTITION"] = "1"
    summary = run_r1()
    print(json.dumps({"ok": summary["ok"], "integrity_ok": summary["integrity_ok"]}))
    if not summary["ok"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
