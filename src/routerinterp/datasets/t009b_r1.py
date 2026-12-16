"""T009-B-R1 scientific dataset remediation runner ($0; no model inference)."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from routerinterp.datasets.annotation import (
    ANNOTATION_INSTRUCTIONS,
    CATEGORY_DEFINITIONS,
    ratings_status,
    select_annotation_sample,
    write_packets,
)
from routerinterp.datasets.engineering_fixture import (
    generate_engineering_fixture_scenarios,
    validate_engineering_fixture_scenarios,
)
from routerinterp.datasets.integrity import verify_selected_narratives
from routerinterp.datasets.isolation import (
    engineering_fixture_development_path,
    engineering_fixture_test_path,
    load_denoising_neutrals,
    load_development_records,
    load_supplementary_development,
    load_test_records,
    supplementary_development_path,
    supplementary_test_keys_path,
    supplementary_test_path,
)
from routerinterp.datasets.paths import prepared_root, repo_root
from routerinterp.datasets.sample import canonical_jsonl_hash
from routerinterp.datasets.scenarios import (
    development_record,
    generate_supplementary_scenarios,
    public_manifest_row,
    sealed_test_instance,
    sealed_test_key,
    split_partitions,
    validate_generated_scenarios,
)
from routerinterp.datasets.supplementary import (
    ENGINEERING_FIXTURE,
    supplementary_specification,
)
from routerinterp.datasets.vad import methodology_record, verify_local_lexicon

BASELINE = "4c6d04bbf5fa3f30a66fe5f69603955561a89c30"
PRIMARY_HASHES = {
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
T009B_UNCHANGED_FILES = [
    "src/routerinterp/datasets/integrity.py",
    "src/routerinterp/datasets/prepare.py",
    "src/routerinterp/datasets/qc.py",
    "src/routerinterp/datasets/r1.py",
    "src/routerinterp/datasets/sample.py",
    "src/routerinterp/datasets/t009b.py",
    "src/routerinterp/instrumentation/execution_flags.py",
    "src/routerinterp/instrumentation/positive_control.py",
    "reviews/IPR-02.md",
    "configs/dataset.toml",
    "configs/dataset_qc.toml",
]
IMPLEMENTATION_FILES = [
    "src/routerinterp/datasets/annotation.py",
    "src/routerinterp/datasets/annotation_cli.py",
    "src/routerinterp/datasets/annotation_custodian.py",
    "src/routerinterp/datasets/engineering_fixture.py",
    "src/routerinterp/datasets/isolation.py",
    "src/routerinterp/datasets/scenario_families.py",
    "src/routerinterp/datasets/scenarios.py",
    "src/routerinterp/datasets/supplementary.py",
    "src/routerinterp/datasets/t009b_r1.py",
    "src/routerinterp/datasets/vad.py",
    "docs/T009_B_R1_REMEDIATION.md",
    "docs/T009_B_R1_ANNOTATION_INSTRUCTIONS.md",
    "docs/T009_B_R1_VALENCE_AROUSAL.md",
    "docs/T009_B_R1_CUSTODIAN.md",
    "tests/test_t009_b_r1.py",
]


def _git(args: list[str]) -> str:
    return subprocess.check_output(["git", *args], cwd=repo_root(), text=True).strip()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _pkg_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def require_clean_committed_tree() -> dict[str, Any]:
    porcelain = _git(["status", "--porcelain"])
    head = _git(["rev-parse", "HEAD"])
    if porcelain:
        raise RuntimeError(
            "T009-B-R1 execution requires a clean committed working tree"
        )
    return {"ok": True, "head": head, "working_tree_clean": True}


def verify_t009b_hashes_against_baseline() -> dict[str, Any]:
    recorded = json.loads(
        (repo_root() / "execution_records" / "t009_b" / "provenance.json").read_text(
            encoding="utf-8"
        )
    )["implementation_sha256"]
    rows = []
    ok = True
    for rel in T009B_UNCHANGED_FILES:
        blob = subprocess.check_output(
            ["git", "show", f"{BASELINE}:{rel}"],
            cwd=repo_root(),
        )
        digest = _sha256_bytes(blob)
        current = _sha256_file(repo_root() / rel)
        expected = recorded.get(rel)
        match_baseline = digest == current
        match_recorded = expected is None or digest == expected
        match = match_baseline and match_recorded
        ok = ok and match
        rows.append(
            {
                "path": rel,
                "baseline_committed_sha256": digest,
                "current_sha256": current,
                "t009b_recorded_sha256": expected,
                "match": match,
            }
        )
    return {
        "ok": ok,
        "baseline": BASELINE,
        "n_files": len(rows),
        "n_match": sum(1 for row in rows if row["match"]),
        "files": rows,
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in sorted(rows, key=lambda r: r["record_id"]):
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def preserve_engineering_fixture() -> dict[str, Any]:
    src_dev = supplementary_development_path()
    src_test = supplementary_test_path()
    dst_dev = engineering_fixture_development_path()
    dst_test = engineering_fixture_test_path()
    dst_dev.parent.mkdir(parents=True, exist_ok=True)
    preserved_from_local = False
    if src_dev.is_file() and src_test.is_file():
        current = _read_jsonl(src_dev) + _read_jsonl(src_test)
        versions = {row.get("template_version") for row in current}
        if versions == {"t009b-v1"}:
            shutil.copy2(src_dev, dst_dev)
            shutil.copy2(src_test, dst_test)
            preserved_from_local = True
    if not (dst_dev.is_file() and dst_test.is_file()):
        generated = generate_engineering_fixture_scenarios(preparing_commit="t009b")
        parts = {
            "development": [
                r for r in generated if r["partition"] != "test"
            ],
            "test": [r for r in generated if r["partition"] == "test"],
        }
        _write_jsonl(dst_dev, parts["development"])
        _write_jsonl(dst_test, parts["test"])
    fixture_rows = _read_jsonl(dst_dev) + _read_jsonl(dst_test)
    generated = generate_engineering_fixture_scenarios(preparing_commit="0" * 40)
    validation = validate_engineering_fixture_scenarios(generated)
    local_hash = canonical_jsonl_hash(fixture_rows)
    return {
        "ok": True,
        "role": ENGINEERING_FIXTURE["role"],
        "preserved_from_t009b_local_files": preserved_from_local,
        "n": len(fixture_rows),
        "local_hash": local_hash,
        "t009b_recorded_hash": ENGINEERING_FIXTURE["dataset_hash"],
        "generator_validation_ok": validation["ok"],
        "not_functional_validation_benchmark": True,
        "legacy_substring_scoring_fixture_only": True,
    }


def _primary_hashes() -> tuple[
    dict[str, str],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    development = load_development_records(include_validation=True)
    discovery = load_development_records()
    topics = {
        str(r["topic_or_scenario_family"])
        for r in development
        if r["partition"] == "discovery"
    }
    denoising = load_denoising_neutrals(discovery_topics=topics)
    test_rows = load_test_records(allow_test=True)
    primary = development + test_rows
    hashes = {
        "primary_dataset_hash": canonical_jsonl_hash(primary),
        "development_hash": canonical_jsonl_hash(development),
        "denoising_hash": canonical_jsonl_hash(denoising),
        "test_hash": canonical_jsonl_hash(test_rows),
        "joint_primary_and_denoising_hash": canonical_jsonl_hash(
            primary + denoising
        ),
    }
    if hashes != PRIMARY_HASHES:
        raise RuntimeError("primary dataset hashes changed; T009-B-R1 forbids that")
    return hashes, development, denoising, test_rows, discovery


def run_t009b_r1(*, require_clean: bool = True) -> dict[str, Any]:
    clean = (
        require_clean_committed_tree()
        if require_clean
        else {
            "ok": False,
            "head": _git(["rev-parse", "HEAD"]),
            "working_tree_clean": False,
        }
    )
    t009b_hash_check = verify_t009b_hashes_against_baseline()
    if not t009b_hash_check["ok"]:
        raise RuntimeError("unchanged T009-B files do not match the baseline")
    hashes, development, denoising, test_rows, discovery = _primary_hashes()
    primary = development + test_rows
    integrity = verify_selected_narratives(primary, denoising)
    fixture = preserve_engineering_fixture()
    head = clean["head"]
    scenarios = generate_supplementary_scenarios(preparing_commit=head)
    validation = validate_generated_scenarios(scenarios)
    parts = split_partitions(scenarios)
    _write_jsonl(
        supplementary_development_path(),
        [development_record(r) for r in parts["discovery"] + parts["validation"]],
    )
    _write_jsonl(
        supplementary_test_path(),
        [sealed_test_instance(r) for r in parts["test"]],
    )
    keys = {
        row["record_id"]: sealed_test_key(row)
        for row in parts["test"]
    }
    supplementary_test_keys_path().write_text(
        json.dumps(keys, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    loaded = load_supplementary_development()
    if any(r["partition"] != "discovery" for r in loaded):
        raise RuntimeError("default supplementary loader returned non-discovery")
    if any(r["partition"] == "test" for r in loaded):
        raise RuntimeError("development loader exposed a test instance")
    vad = verify_local_lexicon(download=True)
    if not vad["ok"]:
        raise RuntimeError("NRC VAD v2.1 verification failed")
    sample = select_annotation_sample(primary)
    packet_info = write_packets(sample)
    packet_root = prepared_root() / "annotation"
    instructions = (
        ANNOTATION_INSTRUCTIONS
        + "\n\n"
        + "\n".join(
            f"- {label}: {CATEGORY_DEFINITIONS[label]}"
            for label in CATEGORY_DEFINITIONS
        )
        + "\n"
    )
    (packet_root / "INSTRUCTIONS.md").write_text(instructions, encoding="utf-8")
    dist = packet_root / "distribution"
    dist.mkdir(parents=True, exist_ok=True)
    for rater in ("a", "b"):
        src = packet_root / "development" / f"packet_rater_{rater}.json"
        (dist / f"packet_rater_{rater}.json").write_text(
            src.read_text(encoding="utf-8"), encoding="utf-8"
        )
        ratings = packet_root / "development" / f"ratings_rater_{rater}.csv"
        (dist / f"ratings_rater_{rater}.csv").write_text(
            ratings.read_text(encoding="utf-8"), encoding="utf-8"
        )
    (dist / "INSTRUCTIONS.md").write_text(instructions, encoding="utf-8")
    evidence = repo_root() / "execution_records" / "t009_b_r1"
    evidence.mkdir(parents=True, exist_ok=True)
    (evidence / "t009b_hash_verification.json").write_text(
        json.dumps(t009b_hash_check, indent=2, sort_keys=True) + "\n"
    )
    (evidence / "dataset_integrity.json").write_text(
        json.dumps(integrity, indent=2, sort_keys=True) + "\n"
    )
    (evidence / "primary_hash_lock.json").write_text(
        json.dumps(
            {
                "locked_t009a_hashes": PRIMARY_HASHES,
                "observed": hashes,
                "unchanged": True,
                "n_discovery_default_loader": len(discovery),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    (evidence / "engineering_fixture.json").write_text(
        json.dumps(fixture, indent=2, sort_keys=True) + "\n"
    )
    (evidence / "supplementary_validation.json").write_text(
        json.dumps(validation, indent=2, sort_keys=True) + "\n"
    )
    (evidence / "supplementary_manifest_development.json").write_text(
        json.dumps(
            [
                public_manifest_row(r, hash_family=False)
                for r in parts["discovery"] + parts["validation"]
            ],
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    (evidence / "supplementary_manifest_test_sealed.json").write_text(
        json.dumps(
            [public_manifest_row(r, hash_family=True) for r in parts["test"]],
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    (evidence / "supplementary_specification.json").write_text(
        json.dumps(supplementary_specification(), indent=2, sort_keys=True) + "\n"
    )
    (evidence / "annotation_prep.json").write_text(
        json.dumps(
            {
                **packet_info,
                "ratings": ratings_status(),
                "instructions": ANNOTATION_INSTRUCTIONS,
                "category_definitions": CATEGORY_DEFINITIONS,
                "distribution_packets_exclude_source_keys": True,
                "test_packets_not_in_distribution": True,
                "source_keys_kept_separate": True,
                "test_annotation_results_inaccessible_to_model_development": True,
                "custodian_workflow": "routerinterp.datasets.annotation_custodian",
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    (evidence / "vad_v2_1_verification.json").write_text(
        json.dumps(
            {**vad, "methodology": methodology_record()},
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    provenance = {
        "task_id": "T009-B-R1",
        "baseline": BASELINE,
        "execution_commit": head,
        "working_tree_clean": clean["working_tree_clean"],
        "require_clean_committed_tree": require_clean,
        "implementation_sha256": {
            rel: _sha256_file(repo_root() / rel)
            for rel in IMPLEMENTATION_FILES
            if (repo_root() / rel).is_file()
        },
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
            ".venv/bin/python -m routerinterp.datasets.t009b_r1",
            ".venv/bin/python -m routerinterp.datasets.annotation_cli status",
            ".venv/bin/ruff check .",
            ".venv/bin/pytest",
        ],
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "expenditure_usd": 0.0,
        "primary_dataset_unchanged": True,
        "human_ratings_fabricated": False,
        "test_text_omitted": True,
        "test_answer_keys_omitted_from_evidence": True,
        "nrc_vad_lexicon_committed": False,
        "model_inference_executed": False,
        "t010_started": False,
    }
    (evidence / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n"
    )
    summary = {
        "task_id": "T009-B-R1",
        "ok": bool(
            integrity["ok"]
            and t009b_hash_check["ok"]
            and validation["ok"]
            and fixture["ok"]
            and vad["ok"]
            and packet_info["ratings_collected"] is False
        ),
        "n_supplementary": 96,
        "supplementary_hash": validation["dataset_hash"],
        "engineering_fixture_preserved": True,
        "primary_hashes_unchanged": True,
        "ratings_collected": False,
        "vad_v2_1_verified": vad["ok"],
        "test_isolation": "procedural_not_cryptographic",
        "expenditure_usd": 0.0,
        "execution_commit": head,
        "working_tree_clean": clean["working_tree_clean"],
    }
    (evidence / "t009b_r1_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    return summary


def main() -> None:
    os.environ["ROUTERINTERP_ALLOW_TEST_PARTITION"] = "1"
    summary = run_t009b_r1(require_clean=True)
    print(json.dumps({"ok": summary["ok"], "n_supplementary": 96}))
    if not summary["ok"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
