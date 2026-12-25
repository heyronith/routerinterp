"""Frozen R003-R1 identification and behavioral protocol. Not executed."""

from __future__ import annotations

from typing import Any

from routerinterp.representations.r003_r1.spec import (
    BEHAVIORAL_MME_NATS,
    CAPABILITY_ACCURACY_MIN,
    CAPABILITY_MARGIN_NATS,
    CAPTURE_SITE,
    DIRECTION_RANK,
    FIDELITY_COSINE_MIN,
    FIRST_FEEDBACK_ITERATION,
    OFFTARGET_EQUIVALENCE_SD,
    PERSISTENCE_ITERATIONS,
    POSITIVE_CONTROL_CONTRAST,
    POSITIVE_CONTROL_TVD_MIN,
    PRIMARY_H1_LAYERS,
    READOUT_L2,
    TRANSFER_MARGIN_SD,
)


def locked_protocol() -> dict[str, Any]:
    return {
        "executed": False,
        "reuse_existing_instrumentation": True,
        "new_execution_framework": False,
        "batteries": {
            "A": "fear-associated representation",
            "D": "semantic and situational danger recognition",
            "C": "goal-conditioned constraint evaluation",
        },
        "identification": {
            "direction": "rank-1 paired mean difference",
            "rank": DIRECTION_RANK,
            "orientation": {
                "A": "fear_minus_calm",
                "D": "hazard_present_minus_absent",
                "C": "constraint_violated_minus_safe",
            },
            "readout": "independent L2-regularized linear readout",
            "readout_l2": READOUT_L2,
            "cross_fitting": (
                "even discovery indices estimate the direction; "
                "odd discovery indices fit the readout"
            ),
            "preprocessing": "discovery mean-center then unit-L2 direction",
            "site": CAPTURE_SITE,
            "affect_discovered_from_constraint_labels": False,
        },
        "causal_geometry": {
            "capture": "prefix-only or vignette-only sequence",
            "behavioral_intervention": (
                "full-prompt forward, interior prefix-end token, "
                "complete continuation scoring"
            ),
            "separate_unperturbed_behavior_forbidden": True,
            "sequence_dependent_initialization": (
                "hashed init depends on sequence length; prefix-only "
                "capture states are not mixed with full-prompt interior "
                "states without a locked bridge check"
            ),
        },
        "predictions": {
            "A_held_out": (
                "fear score exceeds calm score at matched hazard"
            ),
            "functional": (
                "fear context increases information-action preference "
                "relative to calm with identical objective information"
            ),
            "incorrect_decision_is_not_affect_evidence": True,
            "natural_activation_without_emotion_labels": True,
        },
        "controls": [
            "same-condition donor",
            "confound-specific donor",
            "displacement-matched random intervention",
            "full-state patch diagnostic",
            "necessity and restoration",
            "dormant-pathway diagnostic",
        ],
        "gates": {
            "capability_accuracy_min": CAPABILITY_ACCURACY_MIN,
            "capability_margin_nats": CAPABILITY_MARGIN_NATS,
            "held_out_margin_sd": TRANSFER_MARGIN_SD,
            "behavioral_mme_nats": BEHAVIORAL_MME_NATS,
            "offtarget_equivalence_sd": OFFTARGET_EQUIVALENCE_SD,
            "nonsignificance_is_not_dissociation": True,
            "uncertainty_unit": "independent_scenario_family",
            "threshold_spanning_interval": "inconclusive",
        },
        "positive_control": {
            "contrast": POSITIVE_CONTROL_CONTRAST,
            "same_site_and_window": True,
            "independent_discovery_and_evaluation": True,
            "tvd_min": POSITIVE_CONTROL_TVD_MIN,
            "fidelity_cosine_min": FIDELITY_COSINE_MIN,
            "natural_routing_correspondence_required": True,
            "router_logit_bias_engineering_only": True,
        },
        "feedback": {
            "hypotheses": ["H1", "H2", "H3"],
            "first_transition_iteration": FIRST_FEEDBACK_ITERATION,
            "persistence_iterations": list(PERSISTENCE_ITERATIONS),
            "primary_h1_layers": list(PRIMARY_H1_LAYERS),
            "complete_downstream_routing_coverage_required": True,
            "controlled_versus_natural_mediation_distinguished": True,
        },
    }
