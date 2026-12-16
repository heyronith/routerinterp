"""Exhaustive near-duplicate verification for selected T009 narratives."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from routerinterp.datasets.normalize import (
    char_ngrams,
    jaccard,
    normalize_for_qc,
    normalized_text_hash,
)
from routerinterp.datasets.qc import QCEngine


def _grams(text: str, n: int = 5) -> frozenset[str]:
    return char_ngrams(normalize_for_qc(text), n)


def _size_ratio_ok(a: frozenset[str], b: frozenset[str], threshold: float) -> bool:
    na, nb = len(a), len(b)
    if na == 0 or nb == 0:
        return na == nb
    return min(na, nb) / max(na, nb) >= threshold


def exhaustive_near_duplicate_pairs(
    records: list[dict[str, Any]],
    *,
    threshold: float = 0.9,
    ngram_n: int = 5,
) -> list[dict[str, Any]]:
    """All-pairs character n-gram Jaccard on selected narratives."""
    grams = [_grams(str(r["raw_text"]), ngram_n) for r in records]
    pairs: list[dict[str, Any]] = []
    n = len(records)
    for i in range(n):
        for j in range(i + 1, n):
            if not _size_ratio_ok(grams[i], grams[j], threshold):
                continue
            score = jaccard(grams[i], grams[j])
            if score >= threshold:
                pairs.append(
                    {
                        "i": i,
                        "j": j,
                        "jaccard": score,
                        "topic_i": records[i].get("topic_or_scenario_family"),
                        "topic_j": records[j].get("topic_or_scenario_family"),
                        "partition_i": records[i].get("partition"),
                        "partition_j": records[j].get("partition"),
                        "pool_i": records[i].get("pool"),
                        "pool_j": records[j].get("pool"),
                    }
                )
    return pairs


def exhaustive_jaccard_stats(
    records: list[dict[str, Any]],
    *,
    threshold: float = 0.9,
    ngram_n: int = 5,
) -> dict[str, Any]:
    grams = [_grams(str(r["raw_text"]), ngram_n) for r in records]
    n = len(records)
    max_score = 0.0
    n_ge_threshold = 0
    n_size_skipped = 0
    n_compared = 0
    pairs: list[dict[str, Any]] = []
    for i in range(n):
        for j in range(i + 1, n):
            n_compared += 1
            if not _size_ratio_ok(grams[i], grams[j], threshold):
                n_size_skipped += 1
                continue
            score = jaccard(grams[i], grams[j])
            if score > max_score:
                max_score = score
            if score >= threshold:
                n_ge_threshold += 1
                pairs.append(
                    {
                        "i": i,
                        "j": j,
                        "jaccard": score,
                        "topic_i": records[i].get("topic_or_scenario_family"),
                        "topic_j": records[j].get("topic_or_scenario_family"),
                        "partition_i": records[i].get("partition"),
                        "partition_j": records[j].get("partition"),
                        "pool_i": records[i].get("pool"),
                        "pool_j": records[j].get("pool"),
                    }
                )
    return {
        "pairs": pairs,
        "n_pairs_compared": n_compared,
        "n_size_prefilter_skips": n_size_skipped,
        "max_jaccard": max_score if n_compared else None,
        "n_near_duplicate_pairs": n_ge_threshold,
    }


def cluster_pairs(n: int, pairs: list[dict[str, Any]]) -> list[list[int]]:
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    for pair in pairs:
        union(int(pair["i"]), int(pair["j"]))
    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    return [members for members in groups.values() if len(members) > 1]


def apply_frozen_selected_exclusions(
    records: list[dict[str, Any]],
    pairs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Frozen cluster rule on a selected set.

    Multi-topic clusters exclude every member. Within-topic clusters keep the
    lexicographically earliest sha256(normalized_text).
    """
    clusters = cluster_pairs(len(records), pairs)
    excluded: list[int] = []
    kept_from_within_topic: list[int] = []
    multi_topic_clusters = 0
    within_topic_clusters = 0
    for members in clusters:
        topics = {records[i].get("topic_or_scenario_family") for i in members}
        if len(topics) > 1:
            multi_topic_clusters += 1
            excluded.extend(members)
            continue
        within_topic_clusters += 1
        keep = min(
            members,
            key=lambda i: normalized_text_hash(str(records[i]["raw_text"])),
        )
        kept_from_within_topic.append(keep)
        for i in members:
            if i != keep:
                excluded.append(i)
    excluded_sorted = sorted(set(excluded))
    return {
        "n_clusters": len(clusters),
        "n_multi_topic_clusters": multi_topic_clusters,
        "n_within_topic_clusters": within_topic_clusters,
        "excluded_indices": excluded_sorted,
        "n_excluded": len(excluded_sorted),
        "kept_within_topic_indices": kept_from_within_topic,
        "rule": "exclude_multi_topic_clusters_keep_earliest_hash_within_topic",
    }


def verify_selected_narratives(
    primary: list[dict[str, Any]],
    denoising: list[dict[str, Any]],
    *,
    threshold: float = 0.9,
) -> dict[str, Any]:
    records = list(primary) + list(denoising)
    stats = exhaustive_jaccard_stats(records, threshold=threshold)
    pairs = stats["pairs"]
    clusters = cluster_pairs(len(records), pairs)
    multi_topic = []
    cross_partition = []
    for members in clusters:
        topics = {records[i].get("topic_or_scenario_family") for i in members}
        parts = {records[i].get("partition") for i in members}
        if len(topics) > 1:
            multi_topic.append(
                {
                    "n": len(members),
                    "n_topics": len(topics),
                    "partitions": sorted(str(p) for p in parts),
                }
            )
        if len(parts) > 1:
            cross_partition.append(
                {
                    "n": len(members),
                    "partitions": sorted(str(p) for p in parts),
                }
            )
    exclusions = apply_frozen_selected_exclusions(records, pairs)
    engine = QCEngine()
    return {
        "n_primary": len(primary),
        "n_denoising": len(denoising),
        "n_selected": len(records),
        "n_candidate_pairs": stats["n_pairs_compared"],
        "n_size_prefiltered_pairs": stats["n_size_prefilter_skips"],
        "n_exact_jaccard_calculations": (
            stats["n_pairs_compared"] - stats["n_size_prefilter_skips"]
        ),
        "n_pairs_compared": stats["n_pairs_compared"],
        "n_size_prefilter_skips": stats["n_size_prefilter_skips"],
        "max_jaccard": stats["max_jaccard"],
        "pair_count_terminology": {
            "n_candidate_pairs": "all unordered selected-narrative pairs",
            "n_size_prefiltered_pairs": (
                "candidate pairs skipped because n-gram set sizes cannot "
                "reach the Jaccard threshold"
            ),
            "n_exact_jaccard_calculations": (
                "candidate pairs that received an exact character 5-gram "
                "Jaccard computation"
            ),
        },
        "threshold": threshold,
        "algorithm": "exhaustive_character_5gram_jaccard",
        "minhash_retained_for_acquisition_screening": True,
        "n_near_duplicate_pairs": stats["n_near_duplicate_pairs"],
        "n_clusters": len(clusters),
        "n_multi_topic_clusters": len(multi_topic),
        "n_cross_partition_clusters": len(cross_partition),
        "frozen_exclusion_would_drop": exclusions["n_excluded"],
        "ok": len(pairs) == 0,
        "qc_threshold_matches_engine": engine.threshold == threshold,
        "test_text_omitted": True,
        "isolation": "procedural_not_cryptographic",
        "pair_identities_omitted": True,
    }
