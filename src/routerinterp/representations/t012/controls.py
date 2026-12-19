"""Prespecified observational controls for T012 (locked before paid analysis)."""

from __future__ import annotations

from typing import Any

from routerinterp.representations.t012.spec import (
    ACCEPTANCE,
    CLAIM_BOUNDARIES,
    CONTRASTS,
)


def control_specifications() -> dict[str, Any]:
    """Topic, lexical, semantic, recurrence-depth, and previous-routing controls."""
    return {
        "locked_before_examining_associations": True,
        "partition": "discovery_only",
        "contrasts": list(CONTRASTS),
        "controls": {
            "topic": {
                "role": "clustering_unit_for_uncertainty",
                "implementation": (
                    "Topic-clustered bootstrap; paired records within a topic "
                    "stay together across arms."
                ),
                "covariate_adjustment": (
                    "Primary estimands are within the topic-clustered design; "
                    "optional residualization on topic indicators is reporting-"
                    "only and not a gate."
                ),
            },
            "lexical_tfidf": {
                "role": "surface_form_confound",
                "implementation": (
                    "Reuse T011 lexical TF-IDF residualization machinery on "
                    "discovery texts; report projection↔routing associations "
                    "before/after residualizing projections on TF-IDF PCs."
                ),
                "gate_status": "prespecified_reporting_plus_sensitivity",
            },
            "semantic_non_affect": {
                "role": "non_affective_semantic_direction_control",
                "implementation": (
                    "Project activations onto discovery-only non-affective "
                    "semantic directions (topic/style) and compare association "
                    "magnitudes to affect directions. Observational analogue of "
                    "F-N2 non-affective semantic ensemble (causal H1 deferred)."
                ),
            },
            "recurrence_depth": {
                "role": "iteration_index_confound",
                "implementation": (
                    "Stratify or residualize associations by source iteration t; "
                    "require consistency of sign across a majority of t∈VALID_T_RANGE."
                ),
            },
            "previous_routing": {
                "role": "autoregressive_routing_confound",
                "implementation": (
                    "Partial out routing magnitude/profile at iteration t when "
                    "predicting routing at t+1 from projection at t; report "
                    "incremental association beyond previous-routing baseline."
                ),
            },
        },
        "negative_controls": {
            name: {"prespecified": True, "expected_near_null": True}
            for name in ACCEPTANCE["negative_controls_prespecified"]
        },
        "temporal_diagnostics": {
            name: {
                "prespecified": True,
                "expected_near_null": False,
                "role": "timing_structure_diagnostic_not_negative_control",
            }
            for name in ACCEPTANCE["temporal_diagnostics_prespecified"]
        },
        "claim_boundaries": CLAIM_BOUNDARIES,
        "acceptance_controls_list": list(ACCEPTANCE["controls_prespecified"]),
        "estimand_resolution_id": "T012-B-ESTIMAND-01",
    }
