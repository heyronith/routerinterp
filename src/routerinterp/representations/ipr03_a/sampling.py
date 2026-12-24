"""Outcome-independent validation sampling for the IPR-03-A exploratory pilot."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_a.spec import (
    DEVELOPMENT_HASH_PIN,
    MEMBERSHIP_PATH,
    N_PROMPTS,
    N_PROMPTS_PER_TOPIC,
    N_SAMPLE_TOPICS,
    N_VALIDATION_TOPICS,
    SAMPLE_CATEGORY,
    SAMPLE_RECORD_IDS_SHA256,
    SEALED_TEST_HASH_PIN,
    VALIDATION_MEMBERSHIP_SHA256,
    VALIDATION_TOPIC_LIST_SHA256,
)
from routerinterp.representations.ipr03_r5.canonical_directions import sha256_file


def _canonical_digest(values: list[str]) -> str:
    return hashlib.sha256(
        json.dumps(sorted(values), separators=(",", ":")).encode()
    ).hexdigest()


def topic_rank(topic: str) -> str:
    return hashlib.sha256(topic.encode("utf-8")).hexdigest()


def load_validation_membership(root: Path | None = None) -> dict[str, Any]:
    """Load committed validation metadata without narratives or sealed-test rows."""
    base = Path(root or repo_root())
    path = base / MEMBERSHIP_PATH
    if not path.is_file():
        raise PreflightError("validation membership file is missing")
    if sha256_file(path) != VALIDATION_MEMBERSHIP_SHA256:
        raise PreflightError("validation membership hash differs from the pin")
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = list(payload["records"])
    if any(row.get("partition") != "validation" for row in records):
        raise PreflightError("membership contains a non-validation partition")
    if any(str(row.get("record_id", "")).startswith("ep-test-") for row in records):
        raise PreflightError("sealed-test record id present in membership")
    if any("raw_text" in row or "text" in row for row in records):
        raise PreflightError("membership must not contain narrative text")
    topics = sorted({row["topic_or_scenario_family"] for row in records})
    digest = _canonical_digest(topics)
    if digest != VALIDATION_TOPIC_LIST_SHA256:
        raise PreflightError(
            "validation topic-list hash differs from the prelaunch pin"
        )
    if digest != payload["topic_list_sha256"]:
        raise PreflightError("membership topic-list hash is internally inconsistent")
    if (
        payload.get("n_topics") != N_VALIDATION_TOPICS
        or len(topics) != N_VALIDATION_TOPICS
    ):
        raise PreflightError("validation topic count is not 20")
    if payload.get("n_records") != 280 or len(records) != 280:
        raise PreflightError("validation membership must contain 280 records")
    if payload.get("overlap_with_discovery_topics"):
        raise PreflightError("validation topics overlap discovery topics")
    if payload.get("sealed_test_accessed") or payload.get("test_narratives_accessed"):
        raise PreflightError("membership records sealed-test access")
    if payload.get("development_hash_pin") != DEVELOPMENT_HASH_PIN:
        raise PreflightError("development hash pin differs")
    return payload


def select_exploratory_sample(root: Path | None = None) -> dict[str, Any]:
    """Select 24 desperation validation prompts from 12 hashed topics."""
    payload = load_validation_membership(root)
    records = list(payload["records"])
    topics = sorted({row["topic_or_scenario_family"] for row in records})
    ranked = sorted(topics, key=lambda topic: (topic_rank(topic), topic))
    selected_topics = ranked[:N_SAMPLE_TOPICS]
    sample: list[dict[str, Any]] = []
    for topic in selected_topics:
        candidates = [
            row
            for row in records
            if row["topic_or_scenario_family"] == topic
            and row["research_category"] == SAMPLE_CATEGORY
        ]
        candidates = sorted(
            candidates,
            key=lambda row: (
                hashlib.sha256(row["record_id"].encode("utf-8")).hexdigest(),
                row["record_id"],
            ),
        )
        if len(candidates) < N_PROMPTS_PER_TOPIC:
            raise PreflightError(
                f"topic lacks {N_PROMPTS_PER_TOPIC} desperation prompts"
            )
        sample.extend(candidates[:N_PROMPTS_PER_TOPIC])
    record_ids = [row["record_id"] for row in sample]
    digest = _canonical_digest(record_ids)
    if len(sample) != N_PROMPTS:
        raise PreflightError("exploratory sample size is not 24")
    if digest != SAMPLE_RECORD_IDS_SHA256:
        raise PreflightError("sample record-id hash differs from the pin")
    return {
        "ok": True,
        "partition": "validation",
        "n_validation_topics": N_VALIDATION_TOPICS,
        "n_sample_topics": N_SAMPLE_TOPICS,
        "n_prompts": N_PROMPTS,
        "category": SAMPLE_CATEGORY,
        "topic_list_sha256": VALIDATION_TOPIC_LIST_SHA256,
        "selected_topics": selected_topics,
        "selected_topics_sha256": _canonical_digest(selected_topics),
        "record_ids": record_ids,
        "record_ids_sha256": digest,
        "records": sample,
        "selection_rule": (
            "Rank the 20 authenticated validation topics by SHA-256 of the "
            "topic string, take the first 12, and take both desperation "
            "narratives in each selected topic ordered by SHA-256 of record_id."
        ),
        "justification": (
            "Sampling uses partition membership, topic identity and record "
            "identity only. Intervention outcomes do not exist for this pilot "
            "and were not inspected. Sealed-test narratives were not opened. "
            "The sample is restricted to desperation-category validation "
            "prompts because that is the locked target construct; other "
            "validation categories are reserved and unused."
        ),
        "intervention_outcomes_inspected": False,
        "sealed_test_accessed": False,
        "sealed_test_hash_pin": SEALED_TEST_HASH_PIN,
        "fit_directions_on_validation": False,
        "select_dose_on_validation": False,
    }
