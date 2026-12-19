"""IPR-01-F-N2: distinguish routing magnitude from discriminant-pattern specificity.

Observational (T012) operationalization — not causal. Locked before examining
new associations on paid routing extracts.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def mean_expert_mass(
    expert_indices: np.ndarray,
    routing_weights: np.ndarray,
    *,
    n_experts: int,
) -> np.ndarray:
    """Aggregate token-level top-k weights into a length-N expert mass vector."""
    indices = np.asarray(expert_indices, dtype=np.int64).reshape(-1)
    weights = np.asarray(routing_weights, dtype=np.float64).reshape(-1)
    if indices.shape != weights.shape:
        raise ValueError("expert_indices and routing_weights size mismatch")
    mass = np.zeros(n_experts, dtype=np.float64)
    np.add.at(mass, indices, weights)
    total = float(mass.sum())
    if total <= 0:
        return mass
    return mass / total


def total_variation_distance(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if p.shape != q.shape:
        raise ValueError("TVD requires equal shapes")
    return 0.5 * float(np.abs(p - q).sum())


def expert_mass_profile_cosine(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    pn = float(np.linalg.norm(p))
    qn = float(np.linalg.norm(q))
    if pn <= 0 or qn <= 0:
        return 0.0
    return float(np.dot(p, q) / (pn * qn))


def magnitude_versus_discriminant_spec() -> dict[str, Any]:
    """Prespecified F-N2 wording for observational T012 (finalize for T013 causal)."""
    return {
        "ipR01_f_n2": True,
        "setting": "observational_t012",
        "magnitude_superiority": {
            "definition": (
                "Affect-linked change in routing *size* — primary metric TVD "
                "between mean expert-mass distributions of contrast arms "
                "(or abs Spearman of scalar projection vs routing-magnitude "
                "summary). Magnitude alone is insufficient for affect-specific "
                "claims."
            ),
            "primary_metric": "total_variation_distance_of_mean_expert_mass",
            "association_metric": (
                "topic_clustered_spearman_|projection_t|_vs_routing_tvd_proxy"
            ),
            "controls_that_must_be_exceeded_in_causal_H1": (
                "isotropic_random",
                "covariance_shaped_random_discovery_only",
                "non_affective_semantic",
            ),
            "observational_note": (
                "T012 reports observational associations only; control-relative "
                "causal magnitude superiority is deferred to T013+ interventions."
            ),
        },
        "discriminant_pattern_specificity": {
            "definition": (
                "Affect-linked change in routing *pattern* — expert-mass profile "
                "shape distinctness across contrasts (cosine of mass profiles) "
                "and natural correspondence of routing shifts to the matched "
                "affect contrast. Discriminant affective directions are not "
                "required to be beaten on magnitude alone."
            ),
            "primary_metric": "cosine_of_expert_mass_profiles_across_contrasts",
            "natural_correspondence": (
                "Same router window (layers 8–10), iteration t+1, and last-token "
                "policy as the projection measurement at end-of-core iteration t."
            ),
            "distinctness_rule": (
                "Contrast A vs B mass-profile cosine below "
                "discriminant_pattern_distinctness_cosine_max indicates "
                "pattern-level separation (prespecified)."
            ),
        },
        "forbidden_collapse": (
            "Do not treat a large TVD alone as discriminant-pattern specificity. "
            "Do not treat pattern cosine alone as magnitude superiority."
        ),
    }


def summarize_contrast_routing(
    arm_a_masses: list[np.ndarray],
    arm_b_masses: list[np.ndarray],
) -> dict[str, Any]:
    """Compute magnitude (TVD) and pattern (cosine) summaries for two arms."""
    if not arm_a_masses or not arm_b_masses:
        raise ValueError("empty arm masses")
    mean_a = np.mean(np.stack(arm_a_masses, axis=0), axis=0)
    mean_b = np.mean(np.stack(arm_b_masses, axis=0), axis=0)
    return {
        "magnitude_tvd": total_variation_distance(mean_a, mean_b),
        "discriminant_pattern_cosine": expert_mass_profile_cosine(mean_a, mean_b),
        "n_arm_a": len(arm_a_masses),
        "n_arm_b": len(arm_b_masses),
    }
