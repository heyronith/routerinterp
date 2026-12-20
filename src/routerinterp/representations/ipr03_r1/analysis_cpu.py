"""Executable CPU representation / discriminant analysis (prep + smoke)."""

from __future__ import annotations

import hashlib
import itertools
import string
from typing import Any

import numpy as np

from routerinterp.representations.ipr03_r1.authorization import refuse_paid_execution
from routerinterp.representations.ipr03_r1.contrasts import audit_category_coverage
from routerinterp.representations.ipr03_r1.lexical_controls import (
    build_lexical_control_ensemble,
)
from routerinterp.representations.ipr03_r1.residual_direction import (
    length_sensitivity,
    nested_residualized_direction,
)
from routerinterp.representations.ipr03_r1.spec import (
    ANALYSIS_ITERATIONS,
    CLAIM_NARROWING,
    DISCRIMINANT_DIRECTION_FAMILIES,
    INTERVENABLE_ITERATIONS,
    MISSING_CONTRASTS,
    PRIMARY_CONSTRUCTS,
    STAT_PINS,
)
from routerinterp.representations.t011_r1.linear import cosine
from routerinterp.representations.t011_r1.nested import (
    nested_logistic,
    paired_bootstrap_auroc_difference,
)


def _ci_exceeds_flag(ci_low: float | None) -> bool:
    """AC1.1: true only if paired lower bound is above 0."""
    return ci_low is not None and float(ci_low) > 0.0


def apply_claim_narrowing(
    *,
    residualized_results: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Mechanical AC2.3 narrowing — residualization success alone insufficient."""
    relax = residualized_results.get("relaxation_versus_calmness") or {}
    des_fr = residualized_results.get("desperation_versus_frustration") or {}
    des_anx = residualized_results.get("desperation_versus_anxiety") or {}

    def _ok(block: dict[str, Any]) -> bool:
        return bool(
            block.get("meets_ac12_ci_rule")
            and float(block.get("permutation_p") or 1.0) <= 0.05
        )

    relaxation_label = CLAIM_NARROWING["relaxation_default_label"]
    if _ok(relax):
        relaxation_label = "relaxation (lexically residualized; AC1.2 met vs calmness)"
    desperation_label = CLAIM_NARROWING["desperation_default_label"]
    if _ok(des_fr) and _ok(des_anx):
        desperation_label = (
            "desperation (lexically residualized; AC1.2 met vs frustration+anxiety)"
        )
    return {
        "ok": True,
        "relaxation_claim_label": relaxation_label,
        "desperation_claim_label": desperation_label,
        "residualization_alone_does_not_establish_affect_specificity": True,
        "rule": CLAIM_NARROWING["rule"],
    }


def smoke_nested_contrast(
    *,
    features: np.ndarray,
    labels: np.ndarray,
    topics: list[str],
    texts: list[str],
    lengths: np.ndarray | None = None,
    n_bootstrap: int = 64,
) -> dict[str, Any]:
    """Lightweight nested smoke for CI (not production permutation counts)."""
    probe = nested_logistic(
        labels, topics, features=features, texts=None, lexical=None
    )
    lexical = nested_logistic(
        labels, topics, features=None, texts=texts, lexical="tfidf"
    )
    paired = paired_bootstrap_auroc_difference(
        labels,
        np.asarray(probe["oof_scores"]),
        np.asarray(lexical["oof_scores"]),
        topics,
        seed=STAT_PINS["bootstrap_seed"],
        n_bootstrap=n_bootstrap,
    )
    resid = nested_residualized_direction(
        features=features,
        labels=labels,
        topics=topics,
        texts=texts,
        n_bootstrap=n_bootstrap,
        bootstrap_seed=STAT_PINS["bootstrap_seed"],
    )
    length = None
    if lengths is not None:
        length = length_sensitivity(
            labels=labels,
            lengths=lengths,
            residualized_oof=np.asarray(resid["oof_projections"]),
            topics=topics,
        )
    return {
        "ok": True,
        "probe_auroc": probe.get("auroc"),
        "tfidf_auroc": lexical.get("auroc"),
        "paired_diff_ci95_low": paired.get("ci95_low"),
        "probe_exceeds_tfidf_ci": _ci_exceeds_flag(paired.get("ci95_low")),
        "residualized_direction": {
            "held_out_auroc": resid["held_out_auroc"],
            "ci95_low": resid["ci95_low"],
            "meets_ac12_ci_rule": resid["meets_ac12_ci_rule"],
            "direction_dim": len(resid["full_direction"]),
            "sha256": hashlib.sha256(
                np.asarray(resid["full_direction"], dtype=np.float64).tobytes()
            ).hexdigest(),
        },
        "length_sensitivity": length,
        "stat_pins": STAT_PINS,
        "production_note": (
            "Production AC1.2 requires ≥200 permutations with residualizer refit; "
            "execute on Modal after owner authorization."
        ),
    }


def prepare_contrast_plan() -> dict[str, Any]:
    return {
        "ok": True,
        "missing_contrasts": list(MISSING_CONTRASTS),
        "discriminant_direction_families": list(DISCRIMINANT_DIRECTION_FAMILIES),
        "primary_constructs": list(PRIMARY_CONSTRUCTS),
        "iterations": list(ANALYSIS_ITERATIONS),
        "intervenable_iterations": list(INTERVENABLE_ITERATIONS),
        "feasibility_reported_at": list(INTERVENABLE_ITERATIONS),
        "reuse_t011_r1_pipeline": True,
        "same_folds_seeds_c_grid": True,
        "preserve_previous_results": True,
        "paid_execution_authorized": False,
    }


def direction_cosine_matrix(directions: dict[str, np.ndarray]) -> dict[str, Any]:
    keys = sorted(directions)
    matrix: dict[str, dict[str, float]] = {}
    for a in keys:
        matrix[a] = {}
        for b in keys:
            matrix[a][b] = float(cosine(directions[a], directions[b]))
    # Orthogonal component of desperation vs relaxation (AC2.4 secondary target)
    secondary = None
    if "desperation" in directions and "relaxation" in directions:
        d = directions["desperation"]
        r = directions["relaxation"]
        proj = float(np.dot(d, r)) * r
        orth = d - proj
        nrm = float(np.linalg.norm(orth))
        if nrm > 0:
            orth = orth / nrm
        secondary = {
            "name": "desperation_orthogonal_to_relaxation",
            "norm": nrm,
            "vector": orth.tolist(),
            "direction_sha256": hashlib.sha256(
                np.ascontiguousarray(orth).tobytes()
            ).hexdigest(),
            "registered_as_secondary_t013_target": True,
        }
    return {"ok": True, "matrix": matrix, "secondary_t013_target": secondary}


def run_cpu_prep_smoke(*, seed: int = 0) -> dict[str, Any]:
    """Synthetic end-to-end smoke exercising AC wiring without paid Modal."""
    refuse = refuse_paid_execution()
    rng = np.random.Generator(np.random.PCG64(seed))
    n, dim, n_topics = 48, 32, 8
    topics = [f"topic_{i % n_topics}" for i in range(n)]
    labels = np.asarray([i % 2 for i in range(n)], dtype=np.int64)
    features = rng.normal(size=(n, dim))
    features[labels == 1] += 0.4
    # Diverse overlapping tokens so TF-IDF density varies within category
    vocab = ["".join(t) for t in itertools.product(string.ascii_lowercase, repeat=4)][
        :2000
    ]
    texts = []
    for i, y in enumerate(labels):
        stem = "desperate" if int(y) == 1 else "calm"
        # Shared pool + idiosyncratic words → non-constant TF-IDF row mass
        shared = [vocab[k] for k in range(12)]
        uniq = [vocab[(i * 37 + k) % len(vocab)] for k in range(20 + (i % 8))]
        rng_i = np.random.Generator(np.random.PCG64(seed + i + 11))
        bag = shared + uniq
        words = [stem] + list(rng_i.choice(bag, size=40, replace=True))
        texts.append(" ".join(words))
    lengths = np.asarray([len(t.split()) for t in texts], dtype=np.float64)
    smoke = smoke_nested_contrast(
        features=features,
        labels=labels,
        topics=topics,
        texts=texts,
        lengths=lengths,
    )
    lex = build_lexical_control_ensemble(
        features=features, texts=texts, labels=labels, n_directions=32, seed=seed
    )
    records = [
        {"research_category": "desperation" if y else "relaxation", "session": "synth"}
        for y in labels
    ]
    # Add other categories for coverage audit
    for cat in ("calmness", "frustration", "anxiety", "fear", "neutral"):
        records.append({"research_category": cat, "session": "synth"})
    coverage = audit_category_coverage(records)
    d0 = np.asarray(lex["directions"][0]["direction"], dtype=np.float64)
    d1 = np.asarray(lex["directions"][1]["direction"], dtype=np.float64)
    matrix = direction_cosine_matrix({"desperation": d0, "relaxation": d1})
    narrowing = apply_claim_narrowing(
        residualized_results={
            "relaxation_versus_calmness": {
                "meets_ac12_ci_rule": False,
                "permutation_p": 1.0,
            },
            "desperation_versus_frustration": {
                "meets_ac12_ci_rule": False,
                "permutation_p": 1.0,
            },
            "desperation_versus_anxiety": {
                "meets_ac12_ci_rule": False,
                "permutation_p": 1.0,
            },
        }
    )
    return {
        "ok": True,
        "paid_refused": refuse["refused"],
        "contrast_plan": prepare_contrast_plan(),
        "smoke": smoke,
        "lexical_controls": {
            "n": lex["n_directions"],
            "ensemble_sha256": lex["ensemble_sha256"],
        },
        "category_coverage": coverage,
        "cosine_matrix": matrix,
        "claim_narrowing": narrowing,
        "f9_lexical_specificity": "not_met",
        "probe_exceeds_replaced_by_ci_flag": True,
    }
