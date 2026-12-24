"""Frozen prospective partitions, disjoint from executed construction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_calibration.partitions import (
    canonical_topic_group,
    reserve_topic_aware_partitions,
)
from routerinterp.representations.ipr03_prospective.spec import (
    EXPANSION_TOPIC_CANDIDATE,
    FAILED_EVALUATION_RECORD_IDS,
    N_DISCOVERY_UNIQUE_TOPICS,
    N_PROSPECTIVE_EVALUATION_PROMPTS,
    PARTITION_PATH,
)
from routerinterp.representations.ipr03_r4.benchmark import load_authenticated_discovery


def load_frozen_partitions(root: Path | None = None) -> dict[str, Any]:
    root = Path(root) if root is not None else repo_root()
    stored = json.loads((root / PARTITION_PATH).read_text(encoding="utf-8"))
    recomputed = reserve_topic_aware_partitions(root)
    for key in (
        "construction_record_ids",
        "calibration_record_ids",
        "prospective_evaluation_record_ids",
    ):
        if list(stored[key]) != list(recomputed[key]):
            raise PreflightError(
                f"frozen partition {key} drifted from the reserved set"
            )
    evaluation = list(stored["prospective_evaluation_record_ids"])
    construction = set(stored["construction_record_ids"])
    calibration = set(stored["calibration_record_ids"])
    failed = set(FAILED_EVALUATION_RECORD_IDS)
    if len(evaluation) != N_PROSPECTIVE_EVALUATION_PROMPTS:
        raise PreflightError("frozen evaluation partition is not 48 prompts")
    if set(evaluation) & construction or set(evaluation) & calibration:
        raise PreflightError("evaluation prompts overlap construction or calibration")
    if set(evaluation) & failed:
        raise PreflightError("evaluation prompts reuse the failed campaign prompts")
    discovery = load_authenticated_discovery(root)
    topic_of = {
        str(record["record_id"]): canonical_topic_group(record)
        for record in discovery["records"]
    }
    eval_topics = [topic_of[rid] for rid in evaluation]
    if len(set(eval_topics)) != len(evaluation):
        raise PreflightError("evaluation topics are not unique")
    construction_topics = {topic_of[rid] for rid in construction}
    calibration_topics = {topic_of[rid] for rid in calibration}
    eval_topics_in_construction = set(eval_topics) & construction_topics
    eval_topics_in_calibration = set(eval_topics) & calibration_topics
    used_ids = construction | calibration | set(evaluation) | failed
    unused_unique_topics = set()
    blocked_topics = set(eval_topics) | {
        topic_of[rid] for rid in construction | calibration
    }
    for record in discovery["records"]:
        rid = str(record["record_id"])
        if rid in used_ids:
            continue
        topic = topic_of[rid]
        if topic not in blocked_topics:
            unused_unique_topics.add(topic)
    n_unique_topics = len(set(topic_of.values()))
    if n_unique_topics != N_DISCOVERY_UNIQUE_TOPICS:
        raise PreflightError(
            f"discovery unique topic count {n_unique_topics} != "
            f"{N_DISCOVERY_UNIQUE_TOPICS}"
        )
    expansion_feasible = (
        n_unique_topics >= EXPANSION_TOPIC_CANDIDATE
        and len(unused_unique_topics) >= (
            EXPANSION_TOPIC_CANDIDATE - N_PROSPECTIVE_EVALUATION_PROMPTS
        )
    )
    return {
        **stored,
        "ok": True,
        "n_discovery_unique_topics": n_unique_topics,
        "n_unused_unique_topics_after_separation": len(unused_unique_topics),
        "expansion_to_64_independent_topics_feasible": expansion_feasible,
        "prospective_separation_preserved": True,
        "prompt_level_independence": True,
        "evaluation_prompts_disjoint_from_construction": True,
        "evaluation_prompts_disjoint_from_calibration": True,
        "topic_level_independence_from_construction": False,
        "n_evaluation_topics_represented_during_construction": len(
            eval_topics_in_construction
        ),
        "n_evaluation_topics_represented_during_calibration": len(
            eval_topics_in_calibration
        ),
        "all_evaluation_topics_represented_during_construction": bool(
            len(eval_topics_in_construction) == len(set(eval_topics))
        ),
        "construction_and_calibration_frozen": True,
        "prospective_evaluation_locked": True,
        "evaluation_record_ids": evaluation,
        "evaluation_topics": eval_topics,
        "independence_note": (
            "Evaluation prompts are disjoint from construction and "
            "calibration prompts. Evaluation topics are not independent of "
            "direction construction: every locked evaluation topic was "
            "represented during construction."
        ),
    }
