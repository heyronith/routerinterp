"""F-N2 natural matching, signed routing metrics, decision-table enforcement."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r1.fn2_lock import (
    assert_fn2_lock_intact,
    load_fn2_lock,
)
from routerinterp.representations.ipr03_r2.spec import TOKEN_POLICY


def last_token_identity(text: str, *, tokenizer_ids: list[int] | None = None) -> str:
    """Identity key for last-story-token matching (AC3.4)."""
    if tokenizer_ids:
        return f"id:{tokenizer_ids[-1]}"
    toks = text.strip().split()
    return f"str:{toks[-1]}" if toks else "str:"


def natural_contrast_matching(
    records: list[dict[str, Any]],
    *,
    positive_category: str,
    negative_category: str,
    topic_key: str = "topic",
    text_key: str = "raw_text",
) -> dict[str, Any]:
    """Topic- and last-token-identity-matched natural contrasts (AC3.4)."""
    by_topic_tok: dict[tuple[str, str], dict[str, list[int]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for i, r in enumerate(records):
        cat = str(r.get("research_category") or r.get("category") or "").lower()
        if cat not in {positive_category, negative_category}:
            continue
        topic = str(r.get(topic_key) or "unknown")
        tok = last_token_identity(str(r.get(text_key) or ""))
        by_topic_tok[(topic, tok)][cat].append(i)

    pairs: list[dict[str, Any]] = []
    attrition_pos = 0
    attrition_neg = 0
    insufficient = 0
    n_pos = sum(
        1
        for r in records
        if str(r.get("research_category") or "").lower() == positive_category
    )
    n_neg = sum(
        1
        for r in records
        if str(r.get("research_category") or "").lower() == negative_category
    )
    for (topic, tok), arms in by_topic_tok.items():
        pos = arms.get(positive_category) or []
        neg = arms.get(negative_category) or []
        if not pos or not neg:
            insufficient += 1
            continue
        n_match = min(len(pos), len(neg))
        attrition_pos += len(pos) - n_match
        attrition_neg += len(neg) - n_match
        for j in range(n_match):
            pairs.append(
                {
                    "topic": topic,
                    "last_token_identity": tok,
                    "positive_index": pos[j],
                    "negative_index": neg[j],
                }
            )
    overlap = len(pairs)
    return {
        "ok": True,
        "token_policy": TOKEN_POLICY,
        "positive_category": positive_category,
        "negative_category": negative_category,
        "n_positive": n_pos,
        "n_negative": n_neg,
        "n_matched_pairs": overlap,
        "overlap": overlap,
        "matching_attrition": {
            "positive_unmatched": attrition_pos,
            "negative_unmatched": attrition_neg,
        },
        "insufficient_support_cells": insufficient,
        "pairs": pairs,
    }


def signed_expert_weight_shift(
    baseline_weights: np.ndarray,
    intervened_weights: np.ndarray,
) -> np.ndarray:
    """Baseline-centered signed expert-weight shift (AC3.3).

    Shape: (n_experts,) or (n_layers, n_experts) for layers 8–10 at t+1.
    """
    b = np.asarray(baseline_weights, dtype=np.float64)
    i = np.asarray(intervened_weights, dtype=np.float64)
    if b.shape != i.shape:
        raise ValueError(f"shape mismatch {b.shape} vs {i.shape}")
    return i - b


def pattern_specificity_metrics(
    *,
    affect_shift: np.ndarray,
    discriminant_shift: np.ndarray,
    random_shifts: list[np.ndarray],
) -> dict[str, Any]:
    """Distinguish magnitude superiority from pattern specificity."""

    def _cos(a: np.ndarray, b: np.ndarray) -> float:
        a = a.reshape(-1)
        b = b.reshape(-1)
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na == 0 or nb == 0:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    affect_mag = float(np.linalg.norm(affect_shift))
    disc_mag = float(np.linalg.norm(discriminant_shift))
    rand_mags = [float(np.linalg.norm(r)) for r in random_shifts]
    rand_mean = float(np.mean(rand_mags)) if rand_mags else 0.0
    cos_to_disc = _cos(affect_shift, discriminant_shift)
    cos_to_rand = [_cos(affect_shift, r) for r in random_shifts]
    return {
        "ok": True,
        "magnitude": {
            "affect": affect_mag,
            "discriminant": disc_mag,
            "random_mean": rand_mean,
            "affect_exceeds_random_mean": affect_mag > rand_mean,
        },
        "pattern": {
            "cosine_affect_vs_discriminant": cos_to_disc,
            "cosine_affect_vs_random_mean": float(np.mean(cos_to_rand))
            if cos_to_rand
            else 0.0,
            "distinct_from_random": bool(
                cos_to_rand
                and _cos(affect_shift, discriminant_shift)
                > float(np.mean(cos_to_rand)) + 0.05
            ),
        },
        "magnitude_vs_pattern_distinct": True,
    }


def apply_decision_table(
    *,
    magnitude_outcome: str,
    pattern_outcome: str,
    lock: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Map magnitude × pattern to supported / generic / inconclusive / contradicted."""
    table = (lock or {}).get("ac3_5_decision_table", {}).get("outcomes") or {
        "supported": {
            "magnitude": "exceeds_all_required_ensembles",
            "pattern": "corresponds_and_distinct_from_random",
        },
        "generic_sensitivity": {
            "magnitude": "exceeds_random_but_not_lexical_or_semantic",
            "pattern": "any",
        },
        "inconclusive": {
            "magnitude": "mixed_or_underpowered",
            "pattern": "mixed_or_underpowered",
        },
        "contradicted": {
            "magnitude": "within_equivalence_of_random_null",
            "pattern": "any",
        },
    }
    if (
        magnitude_outcome == table["supported"]["magnitude"]
        and pattern_outcome == table["supported"]["pattern"]
    ):
        decision = "supported"
    elif magnitude_outcome == table["contradicted"]["magnitude"]:
        decision = "contradicted"
    elif magnitude_outcome == table["generic_sensitivity"]["magnitude"]:
        decision = "generic_sensitivity"
    else:
        decision = "inconclusive"
    return {
        "ok": True,
        "decision": decision,
        "magnitude_outcome": magnitude_outcome,
        "pattern_outcome": pattern_outcome,
        "router_logit_matched_controls": "secondary_geometric_analysis",
    }


def enforce_fn2_lock(path: Path) -> dict[str, Any]:
    """CI-enforceable lock load-by-hash (AC3.6)."""
    if not Path(path).is_file():
        raise PreflightError(f"F-N2 lock missing: {path}")
    intact = assert_fn2_lock_intact(Path(path))
    lock = load_fn2_lock(Path(path))
    policy = lock.get("ac3_1_token_policy", {}).get("policy")
    if policy != TOKEN_POLICY:
        raise PreflightError(
            f"F-N2 token policy mismatch: lock={policy} expected={TOKEN_POLICY}"
        )
    return {"ok": True, **intact, "token_policy": policy}


def fn2_ops_smoke(*, seed: int = 0) -> dict[str, Any]:
    rng = np.random.Generator(np.random.PCG64(seed))
    records = []
    for topic in ("t0", "t1", "t2"):
        for cat in ("desperation", "frustration"):
            for i in range(4):
                records.append(
                    {
                        "research_category": cat,
                        "topic": topic,
                        "raw_text": f"{cat} narrative endtoken{i % 2}",
                    }
                )
    matching = natural_contrast_matching(
        records,
        positive_category="desperation",
        negative_category="frustration",
    )
    affect = rng.normal(size=(3, 25))  # layers 8-10 × 25 experts
    disc = affect * 0.2 + rng.normal(size=(3, 25)) * 0.1
    randoms = [rng.normal(size=(3, 25)) for _ in range(8)]
    pattern = pattern_specificity_metrics(
        affect_shift=affect,
        discriminant_shift=disc,
        random_shifts=randoms,
    )
    decision = apply_decision_table(
        magnitude_outcome="exceeds_random_but_not_lexical_or_semantic",
        pattern_outcome="any",
    )
    return {
        "ok": True,
        "matching": matching,
        "pattern": pattern,
        "decision": decision,
        "signed_shift_demo": signed_expert_weight_shift(
            rng.random(25), rng.random(25)
        ).tolist(),
    }
