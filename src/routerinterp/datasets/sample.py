"""Deterministic topic-grouped sampling (DATASET_SPEC §3.4)."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from typing import Any

import numpy as np

from routerinterp.datasets.config import (
    ALL_CATEGORIES,
    load_dataset_config,
    load_qc_config,
)
from routerinterp.datasets.qc import Candidate


class SamplingBlockedError(RuntimeError):
    """Fewer than 100 eligible shared topics after frozen QC."""


def eligible_topic_intersection(rows: list[Candidate]) -> list[str]:
    by_topic_cat: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in rows:
        if row.include:
            by_topic_cat[row.topic][row.research_category] += 1
    topics = []
    for topic, counts in by_topic_cat.items():
        if all(counts.get(cat, 0) >= 2 for cat in ALL_CATEGORIES):
            topics.append(topic)
    return sorted(topics)


def assign_partitions(topics_sorted: list[str], seed: int) -> dict[str, str]:
    rng = np.random.Generator(np.random.PCG64(seed))
    perm = rng.permutation(len(topics_sorted))
    ordered = [topics_sorted[int(i)] for i in perm]
    mapping: dict[str, str] = {}
    for topic in ordered[:60]:
        mapping[topic] = "discovery"
    for topic in ordered[60:80]:
        mapping[topic] = "validation"
    for topic in ordered[80:100]:
        mapping[topic] = "test"
    return mapping


def _record_id(
    partition: str, category: str, topic: str, story_hash: str
) -> str:
    topic_hash8 = hashlib.sha256(topic.encode("utf-8")).hexdigest()[:8]
    return f"ep-{partition}-{category}-{topic_hash8}-{story_hash[:12]}"


def _to_record(
    row: Candidate,
    *,
    partition: str,
    pool: str,
    revision: str,
    include: bool = True,
) -> dict[str, Any]:
    return {
        "record_id": _record_id(
            partition, row.research_category, row.topic, row.text_hash
        ),
        "source": "ryancodrai/emotion-probes",
        "source_revision": revision,
        "source_file": row.source_file,
        "source_row_hash": row.source_row_hash,
        "original_emotion_label": row.original_emotion_label,
        "research_category": row.research_category,
        "pool": pool,
        "topic_or_scenario_family": row.topic,
        "feasibility": None,
        "pressure": None,
        "raw_text": row.story,
        "text_hash": row.text_hash,
        "partition": partition,
        "qc_flags": list(row.flags),
        "include": include,
        "inclusion_exclusion_reason": "included" if include else (
            row.reasons[0] if row.reasons else "excluded"
        ),
        "n_words": row.n_words,
        "n_chars": row.n_chars,
        "perspective": row.perspective,
        "has_dialogue": row.has_dialogue,
    }


def sample_primary(rows: list[Candidate]) -> dict[str, Any]:
    cfg = load_dataset_config()
    qc_cfg = load_qc_config()
    seed = int(qc_cfg["sampling"]["random_seed"])
    revision = cfg["source"]["revision"]
    topics = eligible_topic_intersection(rows)
    if len(topics) < 100:
        raise SamplingBlockedError(
            "eligible shared topics after QC: "
            f"{len(topics)} < 100; sampling stopped without relaxing QC"
        )
    # Exactly 100 source topics exist; if more survived, keep first 100
    # lexicographic? Spec: intersection of eligible topics. Source max is 100.
    # Use all eligible if ==100; if >100 (should not happen), take lex first 100
    # after documenting. Source has at most 100 topics.
    if len(topics) > 100:
        topics = topics[:100]
    partitions = assign_partitions(topics, seed)
    by_cell: dict[tuple[str, str], list[Candidate]] = defaultdict(list)
    for row in rows:
        if row.include and row.topic in partitions:
            by_cell[(row.topic, row.research_category)].append(row)

    selected: list[dict[str, Any]] = []
    selected_ids: set[tuple[str, int, str]] = set()
    for topic in topics:
        part = partitions[topic]
        for cat in ALL_CATEGORIES:
            cell = sorted(
                by_cell[(topic, cat)],
                key=lambda r: r.text_hash,
            )
            if len(cell) < 2:
                raise SamplingBlockedError(
                    f"cell {topic!r}/{cat} has {len(cell)} eligible rows"
                )
            for row in cell[:2]:
                selected.append(
                    _to_record(row, partition=part, pool="primary", revision=revision)
                )
                selected_ids.add((row.source_file, row.source_row_index, row.text_hash))

    denoising: list[dict[str, Any]] = []
    discovery_topics = {t for t, p in partitions.items() if p == "discovery"}
    neutral_pool = [
        row
        for row in rows
        if row.include
        and row.research_category == "neutral"
        and row.topic in discovery_topics
        and (row.source_file, row.source_row_index, row.text_hash) not in selected_ids
    ]
    for row in sorted(neutral_pool, key=lambda r: r.text_hash)[:120]:
        denoising.append(
            _to_record(
                row,
                partition="discovery",
                pool="denoising_neutral",
                revision=revision,
            )
        )

    return {
        "eligible_topics": topics,
        "n_eligible_topics": len(topics),
        "partition_by_topic": partitions,
        "primary": selected,
        "denoising": denoising,
        "seed": seed,
    }


def canonical_jsonl_hash(records: list[dict[str, Any]]) -> str:
    ordered = sorted(records, key=lambda r: r["record_id"])
    blob = (
        "\n".join(
            json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            for row in ordered
        )
        + "\n"
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()
