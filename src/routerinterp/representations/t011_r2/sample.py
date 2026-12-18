"""Deterministic topic-balanced paired re-extraction sample selection."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Any

import numpy as np

from routerinterp.representations.t011_r2.spec import (
    PILOT_N_TOPICS,
    RECORDS_PER_TOPIC_PER_CATEGORY,
    SAMPLE_SEED,
    TARGET_CATEGORIES,
)


def index_by_category_topic(
    records: list[dict[str, Any]],
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    by: dict[str, dict[str, list[dict[str, Any]]]] = {
        cat: defaultdict(list) for cat in TARGET_CATEGORIES
    }
    for rec in records:
        cat = rec["research_category"]
        if cat not in by:
            continue
        by[cat][rec["topic"]].append(rec)
    return by


def shared_topics(
    by_cat_topic: dict[str, dict[str, list[dict[str, Any]]]],
) -> list[str]:
    sets = [set(by_cat_topic[cat]) for cat in TARGET_CATEGORIES]
    shared = set.intersection(*sets)
    # Require enough records per topic per category.
    keep: list[str] = []
    for topic in sorted(shared):
        if all(
            len(by_cat_topic[cat][topic]) >= RECORDS_PER_TOPIC_PER_CATEGORY
            for cat in TARGET_CATEGORIES
        ):
            keep.append(topic)
    return keep


def select_topic_balanced_sample(
    records: list[dict[str, Any]],
    *,
    n_topics: int = PILOT_N_TOPICS,
    seed: int = SAMPLE_SEED,
) -> dict[str, Any]:
    """Select identical discovery records for paired independent re-extraction.

    Design: ``n_topics`` shared topics × 4 categories × 2 records/topic.
    Record identity is fixed by ``record_id`` / text hash; only extraction
    session provenance would change under the proposed re-extraction.
    """
    by = index_by_category_topic(records)
    topics = shared_topics(by)
    if len(topics) < n_topics:
        raise RuntimeError(
            f"need >= {n_topics} shared topics with "
            f"{RECORDS_PER_TOPIC_PER_CATEGORY} records/category; got {len(topics)}"
        )
    rng = np.random.Generator(np.random.PCG64(seed))
    order = rng.permutation(len(topics))
    chosen_topics = [topics[int(i)] for i in order[:n_topics]]
    chosen_topics = sorted(chosen_topics)

    selected: list[dict[str, Any]] = []
    for topic in chosen_topics:
        for cat in TARGET_CATEGORIES:
            pool = sorted(by[cat][topic], key=lambda r: r["record_id"])
            # Within-topic record choice seeded from stable topic digest + seed.
            digest = hashlib.sha256(topic.encode("utf-8")).hexdigest()
            topic_salt = int(digest[:16], 16) % 1_000_000_007
            topic_rng = np.random.Generator(np.random.PCG64(seed + topic_salt))
            idx = topic_rng.choice(
                len(pool), size=RECORDS_PER_TOPIC_PER_CATEGORY, replace=False
            )
            for j in sorted(int(x) for x in idx):
                rec = pool[j]
                selected.append(
                    {
                        "record_id": rec["record_id"],
                        "research_category": cat,
                        "topic": topic,
                        "topic_id": topic,
                        "text_sha256": rec.get("text_sha256"),
                        "original_session": rec.get("session"),
                        "n_tokens": rec.get("n_tokens"),
                        "n_words": rec.get("n_words"),
                    }
                )
    selected = sorted(
        selected, key=lambda r: (r["topic"], r["research_category"], r["record_id"])
    )
    by_cat = {
        cat: sum(1 for r in selected if r["research_category"] == cat)
        for cat in TARGET_CATEGORIES
    }
    return {
        "sample_seed": seed,
        "n_topics": n_topics,
        "n_categories": len(TARGET_CATEGORIES),
        "records_per_topic_per_category": RECORDS_PER_TOPIC_PER_CATEGORY,
        "n_records": len(selected),
        "n_by_category": by_cat,
        "topics": chosen_topics,
        "records": selected,
        "balanced": all(v == by_cat[TARGET_CATEGORIES[0]] for v in by_cat.values()),
        "note": (
            "Proposed experiment re-extracts these identical record texts under "
            "two new controlled independent sessions; original activations remain "
            "untouched scientific evidence."
        ),
    }
