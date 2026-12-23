"""Topic-aware discovery partitions for calibration and locked evaluation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_calibration.spec import (
    FAILED_EVALUATION_RECORD_IDS,
    N_CALIBRATION_PROMPTS,
    N_CONSTRUCTION_PROMPTS,
    N_PROSPECTIVE_EVALUATION_PROMPTS,
)
from routerinterp.representations.ipr03_r4.benchmark import load_authenticated_discovery


def canonical_topic_group(record: dict[str, Any]) -> str:
    """Canonical research topic group, independent of topic-text variants."""
    topic = str(
        record.get("topic_or_scenario_family") or record.get("topic") or ""
    ).strip()
    if not topic:
        raise PreflightError("canonical research topic group is missing")
    digest = hashlib.sha256(topic.encode("utf-8")).hexdigest()
    record_id = str(record.get("record_id") or "")
    parts = record_id.split("-")
    if len(parts) >= 5 and parts[3] != digest[:8]:
        raise PreflightError(
            f"record {record_id} topic group {parts[3]} does not match "
            f"canonical family hash {digest[:8]}"
        )
    return digest


def _sequence_digest(tokens: list[int]) -> str:
    return hashlib.sha256(
        json.dumps([int(x) for x in tokens], separators=(",", ":")).encode()
    ).hexdigest()


def _take_topic_aware(
    records: list[dict[str, Any]],
    token_batches: list[list[int]],
    *,
    n_prompts: int,
    forbidden_ids: set[str],
    forbidden_topics: set[str],
    forbidden_sequences: set[str],
    require_unique_topics: bool,
    prefer_unique_topics: bool = True,
) -> list[str]:
    chosen: list[str] = []
    by_category: dict[str, list[tuple[dict[str, Any], list[int]]]] = {}
    rows = sorted(
        zip(records, token_batches, strict=True),
        key=lambda item: str(item[0]["record_id"]),
    )
    for record, tokens in rows:
        by_category.setdefault(str(record.get("research_category") or ""), []).append(
            (record, tokens)
        )
    categories = sorted(by_category)

    def _fill(*, unique_topic: bool) -> None:
        positions = {category: 0 for category in categories}
        progressed = True
        while len(chosen) < n_prompts and progressed:
            progressed = False
            for category in categories:
                bucket = by_category[category]
                while positions[category] < len(bucket):
                    record, tokens = bucket[positions[category]]
                    positions[category] += 1
                    rid = str(record["record_id"])
                    topic = canonical_topic_group(record)
                    sequence = _sequence_digest([int(x) for x in tokens])
                    if rid in forbidden_ids or sequence in forbidden_sequences:
                        continue
                    if not tokens:
                        continue
                    if unique_topic and topic in forbidden_topics:
                        continue
                    chosen.append(rid)
                    forbidden_ids.add(rid)
                    forbidden_topics.add(topic)
                    forbidden_sequences.add(sequence)
                    progressed = True
                    break
                if len(chosen) == n_prompts:
                    break

    if prefer_unique_topics:
        _fill(unique_topic=True)
    if len(chosen) < n_prompts and not require_unique_topics:
        _fill(unique_topic=False)
    if len(chosen) < n_prompts:
        raise PreflightError(
            f"only {len(chosen)} topic-aware prompts available; need {n_prompts}"
        )
    return chosen


def _take_topic_diverse_reuse(
    records: list[dict[str, Any]],
    token_batches: list[list[int]],
    *,
    n_prompts: int,
    forbidden_ids: set[str],
    forbidden_sequences: set[str],
) -> list[str]:
    """Fill from leftover records by round-robin over remaining topics."""
    by_topic: dict[str, list[tuple[str, str]]] = {}
    topic_text_of: dict[str, str] = {}
    rows = sorted(
        zip(records, token_batches, strict=True),
        key=lambda item: str(item[0]["record_id"]),
    )
    for record, tokens in rows:
        rid = str(record["record_id"])
        topic = canonical_topic_group(record)
        sequence = _sequence_digest([int(x) for x in tokens])
        if rid in forbidden_ids or sequence in forbidden_sequences or not tokens:
            continue
        by_topic.setdefault(topic, []).append((rid, sequence))
        topic_text_of.setdefault(
            topic,
            str(record.get("topic_or_scenario_family") or record.get("topic") or ""),
        )
    topics = sorted(by_topic, key=lambda group: topic_text_of[group])
    positions = {topic: 0 for topic in topics}
    chosen: list[str] = []
    progressed = True
    while len(chosen) < n_prompts and progressed:
        progressed = False
        for topic in topics:
            bucket = by_topic[topic]
            while positions[topic] < len(bucket):
                rid, sequence = bucket[positions[topic]]
                positions[topic] += 1
                if rid in forbidden_ids or sequence in forbidden_sequences:
                    continue
                chosen.append(rid)
                forbidden_ids.add(rid)
                forbidden_sequences.add(sequence)
                progressed = True
                break
            if len(chosen) == n_prompts:
                break
    if len(chosen) < n_prompts:
        raise PreflightError(
            f"only {len(chosen)} topic-diverse prompts available; need {n_prompts}"
        )
    return chosen


def reserve_topic_aware_partitions(root: Path) -> dict[str, Any]:
    discovery = load_authenticated_discovery(root)
    records = list(discovery["records"])
    tokens = [list(map(int, batch)) for batch in discovery["token_batches"]]
    by_id = {str(record["record_id"]): i for i, record in enumerate(records)}
    forbidden_ids = set(FAILED_EVALUATION_RECORD_IDS)
    forbidden_topics: set[str] = set()
    forbidden_sequences = {
        _sequence_digest(tokens[by_id[rid]]) for rid in FAILED_EVALUATION_RECORD_IDS
    }
    evaluation = _take_topic_aware(
        records,
        tokens,
        n_prompts=N_PROSPECTIVE_EVALUATION_PROMPTS,
        forbidden_ids=forbidden_ids,
        forbidden_topics=forbidden_topics,
        forbidden_sequences=forbidden_sequences,
        require_unique_topics=True,
    )
    calibration = _take_topic_aware(
        records,
        tokens,
        n_prompts=N_CALIBRATION_PROMPTS,
        forbidden_ids=forbidden_ids,
        forbidden_topics=forbidden_topics,
        forbidden_sequences=forbidden_sequences,
        require_unique_topics=False,
    )
    construction = _take_topic_diverse_reuse(
        records,
        tokens,
        n_prompts=N_CONSTRUCTION_PROMPTS,
        forbidden_ids=forbidden_ids,
        forbidden_sequences=forbidden_sequences,
    )
    topic_of = {
        str(record["record_id"]): canonical_topic_group(record) for record in records
    }
    topic_text_of = {
        str(record["record_id"]): str(record["topic"]) for record in records
    }

    def _topics(ids: list[str]) -> list[str]:
        return [topic_of[rid] for rid in ids]

    overlap = (
        set(construction) & set(calibration)
        | set(construction) & set(evaluation)
        | set(calibration) & set(evaluation)
        | set(evaluation) & set(FAILED_EVALUATION_RECORD_IDS)
    )
    if overlap:
        raise PreflightError(f"prompt partitions overlap: {sorted(overlap)}")
    eval_topics = _topics(evaluation)
    cal_topics = _topics(calibration)
    if len(set(eval_topics)) != len(evaluation):
        raise PreflightError(
            "prospective evaluation canonical topic groups are not unique"
        )
    if len(set(cal_topics)) < 12:
        raise PreflightError(
            "calibration partition has too few distinct canonical topic groups"
        )
    if len(set(_topics(construction))) < 24:
        raise PreflightError(
            "construction partition has too few distinct canonical topic groups"
        )
    eval_texts = [topic_text_of[rid] for rid in evaluation]
    if len(set(eval_texts)) != len(set(eval_topics)):
        raise PreflightError(
            "canonical topic groups and topic-text variants disagree on evaluation"
        )
    return {
        "ok": True,
        "partition": "discovery_only",
        "sealed_test_accessed": False,
        "topic_aware": True,
        "topic_independence_unit": "canonical_research_topic_group",
        "canonical_topic_group": "sha256(topic_or_scenario_family)",
        "reason": (
            "Conditional acceptance requires topic-dependent power. Evaluation "
            "reserves 48 unique topics, calibration then maximizes remaining "
            "unique topics, and construction reuses leftover records without "
            "collapsing onto unused topics."
        ),
        "failed_campaign_evaluation_prompts_excluded": True,
        "construction_record_ids": construction,
        "calibration_record_ids": calibration,
        "prospective_evaluation_record_ids": evaluation,
        "n_construction": len(construction),
        "n_calibration": len(calibration),
        "n_prospective_evaluation": len(evaluation),
        "n_construction_topics": len(set(_topics(construction))),
        "n_calibration_topics": len(set(cal_topics)),
        "n_evaluation_topics": len(set(eval_topics)),
        "prospective_evaluation_locked": True,
        "roles": {
            "construction": "routing-Jacobian direction only",
            "calibration": (
                "gradient verification, numerical-policy comparison, "
                "magnitude calibration and dose selection"
            ),
            "prospective_evaluation": (
                "locked until calibration evidence is independently reviewed"
            ),
        },
    }
