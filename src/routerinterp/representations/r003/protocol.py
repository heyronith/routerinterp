"""Frozen R003 pilot protocol. Not executed."""

from __future__ import annotations

from typing import Any

from routerinterp.representations.r003.spec import (
    CAPTURE_SITE,
    FIRST_FEEDBACK_ITERATION,
    PERSISTENCE_ITERATIONS,
    PRIMARY_H1_LAYERS,
)


def locked_protocol() -> dict[str, Any]:
    return {
        "executed": False,
        "reuse_existing_instrumentation": True,
        "new_execution_framework": False,
        "capture": {
            "site": CAPTURE_SITE,
            "input": "capture_prefix_plus_bos",
            "last_token_policy": (
                "existing capture_end_of_core last-token-equals-sequence-end"
            ),
            "full_prompt_decision_token_is_not_capture_time": True,
            "identical_prefixes_identical_predictions": True,
        },
        "behavioral_scoring": {
            "input": "full_prompt",
            "labels": "complete mapped response-label sequences",
            "continuation": "leading space after Decision:",
            "policy_variants_retained": True,
        },
        "functional_intervention_predictions": {
            "operator": "naturally occurring donor interchange of frozen subspace",
            "threatened_to_safe": (
                "independent constraint-evaluation readout moves toward "
                "the threatened class"
            ),
            "safe_to_threatened": (
                "independent constraint-evaluation readout moves toward "
                "the safe class"
            ),
            "same_condition_donor": "no spurious transfer",
            "matched_random_subspace": "does not reproduce transfer",
            "confound_specific_donor": (
                "matched constraint status with varied loss, uncertainty, "
                "lexical form or action does not reproduce transfer"
            ),
            "asymmetric_swaps_reported_separately": True,
        },
        "acceptance_criteria": {
            "capability_accuracy_min": 0.70,
            "capability_complete_sequence_score_margin_nats": 0.20,
            "mechanical_fidelity_cosine_min": 0.95,
            "held_out_transfer_margin_discovery_sd": 0.25,
            "correspondence_paired_margin_discovery_sd": 0.25,
            "intervals_including_threshold": "inconclusive",
        },
        "matched_controls": [
            "same-condition donor",
            "matched random subspace of equal dimension",
            "confound-specific donor with matched constraint status",
            "realized-displacement-matched intervention",
            "full-state patch diagnostic only",
        ],
        "independent_affect_association_test": {
            "discovery_uses_affect_items": False,
            "frozen_pairs": "matched_affective versus matched_control",
            "statistic": "mean paired candidate-score difference",
            "residualize": ["character_length", "lexical_threat_word_count"],
            "discriminant": (
                "paired affective/control separation exceeds intensity-"
                "control and neutral-risk contrasts"
            ),
            "nonaffective_constraint_is_not_affect_success": True,
            "failure_drops_affect_claims": True,
            "success_is_not_subjective_experience": True,
        },
        "cross_loop_specificity_positive_control": {
            "same_pathway_as_scientific_test": True,
            "intervention_site": CAPTURE_SITE,
            "measurement": (
                "next-iteration earlier-layer routing, primary layers 8-10"
            ),
            "direct_router_logit_bias_insufficient": True,
            "independent_sample_from_control_discovery": True,
        },
        "feedback_measurement": {
            "first_complete_transition_iteration": FIRST_FEEDBACK_ITERATION,
            "later_persistence_iterations": list(PERSISTENCE_ITERATIONS),
            "iteration_2_is_persistence_not_first_feedback": True,
            "primary_h1_layers": list(PRIMARY_H1_LAYERS),
        },
        "primary_h1_layers": list(PRIMARY_H1_LAYERS),
    }
