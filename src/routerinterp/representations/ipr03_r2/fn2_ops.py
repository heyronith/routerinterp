"""F-N2 dual locks, natural matching, TVD magnitude, computable decisions."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r1.fn2_lock import (
    build_fn2_lock,
    write_fn2_lock,
)
from routerinterp.representations.ipr03_r2.spec import TOKEN_POLICY

# External pins — prefer committed R4 pin file; tests may override module attr
from routerinterp.representations.ipr03_r4 import pins as _r4_pins

METHODOLOGY_LOCK_EXPECTED_SHA256: str | None = _r4_pins.METHODOLOGY_LOCK_EXPECTED_SHA256
ARTIFACT_LOCK_EXPECTED_SHA256: str | None = None
PLACEHOLDER_HASHES = {chr(98) * 64, chr(97) * 64, chr(99) * 64}


def last_token_identity(
    text: str,
    *,
    tokenizer_ids: list[int] | None = None,
    tokenizer: Any | None = None,
) -> str:
    """Require pinned tokenizer last story token ID (B9)."""
    if tokenizer_ids is not None and len(tokenizer_ids) > 0:
        return f"id:{int(tokenizer_ids[-1])}"
    if tokenizer is not None:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            raise PreflightError("tokenizer produced empty token ids")
        return f"id:{int(ids[-1])}"
    raise PreflightError(
        "last_token_identity requires tokenizer_ids or tokenizer; "
        "whitespace fallback is forbidden"
    )


def natural_contrast_matching(
    records: list[dict[str, Any]],
    *,
    positive_category: str,
    negative_category: str,
    topic_key: str = "topic",
    text_key: str = "raw_text",
    tokenizer_ids_by_record: dict[str, list[int]] | None = None,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    by_topic_tok: dict[tuple[str, str], dict[str, list[int]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for i, r in enumerate(records):
        cat = str(r.get("research_category") or r.get("category") or "").lower()
        if cat not in {positive_category, negative_category}:
            continue
        topic = str(r.get(topic_key) or "unknown")
        rid = str(r.get("record_id") or i)
        ids = None
        if tokenizer_ids_by_record and rid in tokenizer_ids_by_record:
            ids = tokenizer_ids_by_record[rid]
        tok = last_token_identity(
            str(r.get(text_key) or ""), tokenizer_ids=ids, tokenizer=tokenizer
        )
        by_topic_tok[(topic, tok)][cat].append(i)
    pairs = []
    attrition_pos = attrition_neg = insufficient = 0
    unsupported_pos = unsupported_neg = 0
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
            unsupported_pos += len(pos)
            unsupported_neg += len(neg)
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
    return {
        "ok": True,
        "token_policy": TOKEN_POLICY,
        "n_matched_pairs": len(pairs),
        "overlap": len(pairs),
        "matching_attrition": {
            "positive_unmatched": attrition_pos,
            "negative_unmatched": attrition_neg,
            "positive_in_cells_without_negative": unsupported_pos,
            "negative_in_cells_without_positive": unsupported_neg,
            "positive_unmatched_including_unsupported_cells": (
                attrition_pos + unsupported_pos
            ),
            "negative_unmatched_including_unsupported_cells": (
                attrition_neg + unsupported_neg
            ),
        },
        "insufficient_support_cells": insufficient,
        "coverage": len(pairs) / max(min(n_pos, n_neg), 1),
        "pairs": pairs,
    }


def signed_expert_weight_shift(
    baseline_weights: np.ndarray,
    intervened_weights: np.ndarray,
) -> np.ndarray:
    b = np.asarray(baseline_weights, dtype=np.float64)
    i = np.asarray(intervened_weights, dtype=np.float64)
    if b.shape != i.shape:
        raise ValueError(f"shape mismatch {b.shape} vs {i.shape}")
    return i - b


def window_tvd(shift: np.ndarray) -> float:
    """Total variation distance on absolute signed mass (magnitude rule)."""
    s = np.asarray(shift, dtype=np.float64).reshape(-1)
    return 0.5 * float(np.abs(s).sum())


def pattern_specificity_metrics(
    *,
    affect_shift: np.ndarray,
    discriminant_shift: np.ndarray,
    random_shifts: list[np.ndarray],
    natural_target_shift: np.ndarray | None = None,
) -> dict[str, Any]:
    def _cos(a: np.ndarray, b: np.ndarray) -> float:
        a = a.reshape(-1)
        b = b.reshape(-1)
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na == 0 or nb == 0:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    affect_mag = window_tvd(affect_shift)
    disc_mag = window_tvd(discriminant_shift)
    rand_mags = [window_tvd(r) for r in random_shifts]
    rand_mean = float(np.mean(rand_mags)) if rand_mags else 0.0
    cos_to_disc = _cos(affect_shift, discriminant_shift)
    # Distinct from discriminant: NOT high similarity
    distinct_from_discriminant = abs(cos_to_disc) < 0.9
    if natural_target_shift is not None:
        cos_nat_affect = _cos(affect_shift, natural_target_shift)
        cos_nat_disc = _cos(discriminant_shift, natural_target_shift)
        cos_nat_rand = [_cos(r, natural_target_shift) for r in random_shifts]
        rand_nat_mean = float(np.mean(cos_nat_rand)) if cos_nat_rand else 0.0
        distinct_from_random = cos_nat_affect > rand_nat_mean + 0.05
    else:
        cos_nat_affect = None
        cos_nat_disc = None
        rand_nat_mean = None
        # No natural target: identical affect/discriminant ≠ specificity
        distinct_from_random = False
    return {
        "ok": True,
        "magnitude": {
            "metric": "window_tvd",
            "affect": affect_mag,
            "discriminant": disc_mag,
            "random_mean": rand_mean,
            "affect_exceeds_random_mean": affect_mag > rand_mean,
        },
        "pattern": {
            "cosine_affect_vs_discriminant": cos_to_disc,
            "distinct_from_discriminant": distinct_from_discriminant,
            "cosine_affect_vs_natural": cos_nat_affect,
            "cosine_discriminant_vs_natural": cos_nat_disc,
            "cosine_random_vs_natural_mean": rand_nat_mean,
            "distinct_from_random": bool(
                distinct_from_random and distinct_from_discriminant
            ),
        },
        "magnitude_vs_pattern_distinct": affect_mag != disc_mag
        or not np.allclose(affect_shift, discriminant_shift),
    }


def apply_decision_table(
    *,
    affect_tvd: float,
    lexical_tvd: float,
    random_tvd: float,
    semantic_tvd: float,
    pattern_corresponds: bool,
    pattern_distinct_from_random: bool,
    min_effect: float = 0.02,
    lock: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Computable decision from numerical results (AC3.5)."""
    floor = float(
        ((lock or {}).get("ac3_2_magnitude_rule") or {})
        .get("minimum_meaningful_effect", {})
        .get("floor", min_effect)
    )
    exceeds_random = affect_tvd > random_tvd + 1e-12 and affect_tvd >= floor
    exceeds_lexical = affect_tvd > lexical_tvd + 1e-12
    exceeds_semantic = affect_tvd > semantic_tvd + 1e-12
    exceeds_all = exceeds_random and exceeds_lexical and exceeds_semantic
    within_random = abs(affect_tvd - random_tvd) <= floor
    if exceeds_all and pattern_corresponds and pattern_distinct_from_random:
        decision = "supported"
        magnitude_outcome = "exceeds_all_required_ensembles"
        pattern_outcome = "corresponds_and_distinct_from_random"
    elif within_random:
        decision = "contradicted"
        magnitude_outcome = "within_equivalence_of_random_null"
        pattern_outcome = "any"
    elif exceeds_random and not (exceeds_lexical and exceeds_semantic):
        decision = "generic_sensitivity"
        magnitude_outcome = "exceeds_random_but_not_lexical_or_semantic"
        pattern_outcome = "any"
    else:
        decision = "inconclusive"
        magnitude_outcome = "mixed_or_underpowered"
        pattern_outcome = "mixed_or_underpowered"
    return {
        "ok": True,
        "decision": decision,
        "magnitude_outcome": magnitude_outcome,
        "pattern_outcome": pattern_outcome,
        "statistics": {
            "affect_tvd": affect_tvd,
            "lexical_tvd": lexical_tvd,
            "random_tvd": random_tvd,
            "semantic_tvd": semantic_tvd,
            "floor": floor,
        },
        "router_logit_matched_controls": "secondary_geometric_analysis",
    }


def body_digest(lock: dict[str, Any]) -> str:
    body = {k: v for k, v in lock.items() if k != "lock_sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def enforce_fn2_lock(
    path: Path,
    *,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Refuse placeholder ensemble hashes; check external expected digest (B9)."""
    if not Path(path).is_file():
        raise PreflightError(f"F-N2 lock missing: {path}")
    lock = json.loads(Path(path).read_text(encoding="utf-8"))
    ens = (
        (lock.get("ac3_2_magnitude_rule") or {})
        .get("ensembles", {})
        .get("lexical_control", {})
        .get("ensemble_sha256")
    )
    lexical = (
        (lock.get("ac3_2_magnitude_rule") or {})
        .get("ensembles", {})
        .get("lexical_control", {})
    )
    if "ensemble_sha256" in lexical and ens in PLACEHOLDER_HASHES:
        raise PreflightError(f"F-N2 lock has placeholder ensemble hash: {ens!r}")
    digest = body_digest(lock)
    stored = str(lock.get("lock_sha256") or "")
    if digest != stored:
        raise PreflightError(
            f"F-N2 lock self-hash mismatch: stored={stored} computed={digest}"
        )
    expected = expected_sha256 or METHODOLOGY_LOCK_EXPECTED_SHA256
    if expected is None:
        expected = _r4_pins.load_methodology_lock_expected_sha256()
    if expected is None:
        raise PreflightError(
            "F-N2 lock requires external expected digest pin "
            "(ipr03_r4/methodology_lock_expected_sha256.txt)"
        )
    if digest != expected:
        raise PreflightError(
            f"F-N2 lock external digest mismatch: expected={expected} got={digest}"
        )
    policy = lock.get("ac3_1_token_policy", {}).get("policy")
    if policy != TOKEN_POLICY:
        raise PreflightError(f"token policy mismatch: {policy}")
    return {"ok": True, "lock_sha256": digest, "external_pin_ok": True}


def write_methodology_lock(
    path: Path,
    *,
    lexical_ensemble_sha256: str,
) -> dict[str, Any]:
    if lexical_ensemble_sha256 in PLACEHOLDER_HASHES:
        raise PreflightError("refusing placeholder lexical ensemble hash in lock")
    lock = build_fn2_lock(lexical_ensemble_sha256=lexical_ensemble_sha256)
    write_fn2_lock(path, lock)
    digest = body_digest(lock)
    return {
        "ok": True,
        "path": str(path),
        "methodology_lock_sha256": digest,
        "lock": lock,
    }


def fn2_ops_smoke(*, seed: int = 0) -> dict[str, Any]:
    rng = np.random.Generator(np.random.PCG64(seed))
    # Skip natural matching without tokenizer in smoke
    affect = rng.normal(size=(3, 25))
    disc = affect * 0.05 + rng.normal(size=(3, 25)) * 0.5
    randoms = [rng.normal(size=(3, 25)) for _ in range(8)]
    natural = rng.normal(size=(3, 25))
    pattern = pattern_specificity_metrics(
        affect_shift=affect,
        discriminant_shift=disc,
        random_shifts=randoms,
        natural_target_shift=natural,
    )
    decision = apply_decision_table(
        affect_tvd=window_tvd(affect),
        lexical_tvd=0.01,
        random_tvd=window_tvd(randoms[0]),
        semantic_tvd=0.02,
        pattern_corresponds=True,
        pattern_distinct_from_random=bool(pattern["pattern"]["distinct_from_random"]),
    )
    return {"ok": True, "pattern": pattern, "decision": decision}
