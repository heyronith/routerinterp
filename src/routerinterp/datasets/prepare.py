"""T009-A end-to-end dataset preparation ($0; no model inference)."""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from routerinterp.datasets.acquire import (
    download_in_scope_files,
    verify_hub_metadata,
    verify_local_files,
    write_provenance,
)
from routerinterp.datasets.annotation import (
    ratings_status,
    select_annotation_sample,
    write_packets,
)
from routerinterp.datasets.config import load_dataset_config
from routerinterp.datasets.integrity import verify_selected_narratives
from routerinterp.datasets.isolation import (
    denoising_path,
    development_path,
    test_path,
)
from routerinterp.datasets.paths import evidence_root, prepared_root, repo_root
from routerinterp.datasets.qc import QCEngine, load_source_candidates
from routerinterp.datasets.sample import (
    SamplingBlockedError,
    canonical_jsonl_hash,
    sample_primary,
)
from routerinterp.datasets.supplementary import supplementary_specification


def _git_sha() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root(),
        text=True,
    ).strip()


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in sorted(rows, key=lambda r: r["record_id"]):
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _public_record(row: dict[str, Any], *, hash_topic: bool = False) -> dict[str, Any]:
    """Manifest row without narrative text."""
    keep = [
        "record_id",
        "source",
        "source_revision",
        "source_file",
        "source_row_hash",
        "original_emotion_label",
        "research_category",
        "pool",
        "topic_or_scenario_family",
        "text_hash",
        "partition",
        "qc_flags",
        "include",
        "inclusion_exclusion_reason",
        "n_words",
        "n_chars",
        "perspective",
        "has_dialogue",
    ]
    out = {k: row[k] for k in keep}
    if hash_topic:
        topic = str(row["topic_or_scenario_family"])
        out["topic_or_scenario_family"] = hashlib.sha256(
            topic.encode("utf-8")
        ).hexdigest()[:16]
        out["topic_hashed"] = True
    return out


def run_prepare(*, download: bool = True) -> dict[str, Any]:
    evidence = evidence_root()
    evidence.mkdir(parents=True, exist_ok=True)
    meta = verify_hub_metadata()
    if download:
        download_in_scope_files()
    local = verify_local_files()
    write_provenance(meta, local)
    if not (meta["ok"] and local["ok"]):
        raise RuntimeError("source provenance verification failed")

    cfg = load_dataset_config()
    engine = QCEngine()
    rows = load_source_candidates()
    coverage_raw = Counter(r.research_category for r in rows)
    for row in rows:
        engine.row_qc(row)
    dup_stats = engine.apply_global_duplicates(rows)

    reason_counts = Counter()
    flag_counts = Counter()
    include_by_cat = Counter()
    words_by_cat: dict[str, list[int]] = defaultdict(list)
    perspective_by_cat: dict[str, Counter[str]] = defaultdict(Counter)
    dialogue_by_cat = Counter()
    for row in rows:
        if row.include:
            include_by_cat[row.research_category] += 1
        for reason in row.reasons:
            reason_counts[reason] += 1
        for flag in row.flags:
            flag_counts[flag.split(":")[0]] += 1
        words_by_cat[row.research_category].append(row.n_words)
        perspective_by_cat[row.research_category][row.perspective] += 1
        if row.has_dialogue:
            dialogue_by_cat[row.research_category] += 1

    blocked = False
    block_reason = None
    sampled: dict[str, Any] | None = None
    try:
        sampled = sample_primary(rows)
    except SamplingBlockedError as exc:
        blocked = True
        block_reason = str(exc)

    qc_report = {
        "n_candidates": len(rows),
        "raw_category_coverage": dict(coverage_raw),
        "n_include_after_qc": int(sum(include_by_cat.values())),
        "include_by_category": dict(include_by_cat),
        "exclusion_reason_counts": dict(reason_counts),
        "flag_counts": dict(flag_counts),
        "duplicate_stats": dup_stats,
        "word_count_by_category": {
            cat: {
                "n": len(vals),
                "min": min(vals) if vals else None,
                "max": max(vals) if vals else None,
                "mean": (sum(vals) / len(vals)) if vals else None,
            }
            for cat, vals in words_by_cat.items()
        },
        "perspective_by_category": {
            cat: dict(cnt) for cat, cnt in perspective_by_cat.items()
        },
        "dialogue_counts": dict(dialogue_by_cat),
        "sampling_blocked": blocked,
        "block_reason": block_reason,
        "n_eligible_topics": None if sampled is None else sampled["n_eligible_topics"],
    }
    (evidence / "qc_report.json").write_text(
        json.dumps(qc_report, indent=2, sort_keys=True) + "\n"
    )

    if blocked or sampled is None:
        summary = {
            "task_id": "T009-A",
            "ok": False,
            "sampling_blocked": True,
            "block_reason": block_reason,
            "qc": qc_report,
        }
        (evidence / "prepare_summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n"
        )
        return summary

    primary = sampled["primary"]
    denoising = sampled["denoising"]
    development = [r for r in primary if r["partition"] in {"discovery", "validation"}]
    test_rows = [r for r in primary if r["partition"] == "test"]
    _write_jsonl(development_path(), development)
    _write_jsonl(denoising_path(), denoising)
    _write_jsonl(test_path(), test_rows)

    manifests = {
        "development": [_public_record(r) for r in development],
        "denoising": [_public_record(r) for r in denoising],
        "test_sealed": [_public_record(r, hash_topic=True) for r in test_rows],
    }
    (evidence / "manifest_development.json").write_text(
        json.dumps(manifests["development"], indent=2, sort_keys=True) + "\n"
    )
    (evidence / "manifest_denoising.json").write_text(
        json.dumps(manifests["denoising"], indent=2, sort_keys=True) + "\n"
    )
    (evidence / "manifest_test_sealed_hashes.json").write_text(
        json.dumps(manifests["test_sealed"], indent=2, sort_keys=True) + "\n"
    )

    part_counts = Counter(r["partition"] for r in primary)
    cat_part = {
        part: dict(
            Counter(
                r["research_category"]
                for r in primary
                if r["partition"] == part
            )
        )
        for part in ("discovery", "validation", "test")
    }
    integrity = verify_selected_narratives(primary, denoising)
    if not integrity["ok"]:
        raise RuntimeError(
            "exhaustive selected-set near-duplicate verification failed"
        )
    hashes = {
        "primary_dataset_hash": canonical_jsonl_hash(primary),
        "development_hash": canonical_jsonl_hash(development),
        "denoising_hash": canonical_jsonl_hash(denoising),
        "test_hash": canonical_jsonl_hash(test_rows),
        "joint_primary_and_denoising_hash": canonical_jsonl_hash(primary + denoising),
    }
    sample_report = {
        "n_primary": len(primary),
        "n_denoising": len(denoising),
        "partition_counts": dict(part_counts),
        "category_by_partition": cat_part,
        "n_eligible_topics": sampled["n_eligible_topics"],
        "n_topics_by_partition": dict(
            Counter(sampled["partition_by_topic"].values())
        ),
        "seed": sampled["seed"],
        "hashes": hashes,
        "test_text_omitted_from_this_report": True,
    }
    (evidence / "sampling_report.json").write_text(
        json.dumps(sample_report, indent=2, sort_keys=True) + "\n"
    )

    coverage = {
        "source_emotions": 171,
        "source_topics": 100,
        "source_affective_rows": 205200,
        "source_neutral_rows": 1200,
        "raw_mapped_category_rows": dict(coverage_raw),
        "eligible_shared_topics": sampled["n_eligible_topics"],
        "topics_by_partition": dict(Counter(sampled["partition_by_topic"].values())),
    }
    (evidence / "coverage_report.json").write_text(
        json.dumps(coverage, indent=2, sort_keys=True) + "\n"
    )

    sample = select_annotation_sample(primary)
    packet_info = write_packets(sample)
    (evidence / "annotation_prep.json").write_text(
        json.dumps(
            {**packet_info, "ratings": ratings_status()},
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )

    supp = supplementary_specification()
    (evidence / "supplementary_specification.json").write_text(
        json.dumps(supp, indent=2, sort_keys=True) + "\n"
    )

    summary = {
        "task_id": "T009-A",
        "ok": True,
        "git_commit_sha_at_prepare": _git_sha(),
        "source_revision": cfg["source"]["revision"],
        "expenditure_usd": 0.0,
        "sampling": sample_report,
        "qc": {
            "n_include_after_qc": qc_report["n_include_after_qc"],
            "exclusion_reason_counts": qc_report["exclusion_reason_counts"],
            "n_eligible_topics": sampled["n_eligible_topics"],
        },
        "annotation": packet_info,
        "supplementary_final_prompts_generated": False,
        "test_partition_sealed": True,
        "test_isolation": "procedural_not_cryptographic",
        "exhaustive_selected_near_duplicate_ok": True,
        "no_gpu": True,
        "no_modal": True,
        "no_model_inference": True,
        "no_t010": True,
        "prepared_at_utc": datetime.now(UTC).isoformat(),
        "prepared_root": str(prepared_root().relative_to(repo_root())),
    }
    (evidence / "prepare_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    return summary


def main() -> None:
    summary = run_prepare(download=True)
    payload = {
        "ok": summary.get("ok"),
        "sampling_blocked": summary.get("sampling_blocked", False),
    }
    print(json.dumps(payload, indent=2))
    if not summary.get("ok"):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
