"""Assembled exploratory design, acceptance criteria and go/no-go rules."""

from __future__ import annotations

from typing import Any

from routerinterp.representations.ipr03_a.costs import (
    ensemble_size_scan,
    exploratory_cost_estimate,
)
from routerinterp.representations.ipr03_a.dose import lock_exploratory_dose
from routerinterp.representations.ipr03_a.packaging import verify_remote_packaging
from routerinterp.representations.ipr03_a.readout import mean_probe_steering_cosine
from routerinterp.representations.ipr03_a.sampling import select_exploratory_sample
from routerinterp.representations.ipr03_a.spec import (
    BASELINE,
    CAMPAIGN_ID,
    EXPLORATORY_ENSEMBLE_SIZE,
    INTERVENTION_ITERATION,
    INTERVENTION_SITE,
    IPR03_CLEARED,
    MEASUREMENT_ITERATION,
    N_EXPERTS,
    NUMERICAL_POLICY,
    ORIGINAL_PROSPECTIVE_SPEND_USD,
    PAID_EXECUTION_AUTHORIZED,
    PINNED_PATH_C_IMAGE_ID,
    POSITIVE_CONTROL_PATHWAY_SUSPENDED,
    RELATIVE_DOSE_SPEND_USD,
    ROUTING_MEASUREMENT_LAYERS,
    SEALED_TEST_ACCESSED,
    T013_STARTED,
    TARGET_DIRECTION_NAME,
    TASK_ID,
    TOKEN_POLICY_LOCK,
)

CLAIM_LIMITATIONS = (
    "T012 observational association remains inconclusive.",
    "T012 discriminant-pattern distinctness failed.",
    "F9 lexical specificity was not met.",
    "The frozen direction is desperation-associated, not a validated affect construct.",
    "Generic routing sensitivity is not affect specificity.",
    "A nonsignificant result is not evidence of equivalence.",
)


def exploratory_design() -> dict[str, Any]:
    sample = select_exploratory_sample()
    dose = lock_exploratory_dose()
    cost = exploratory_cost_estimate()
    packaging = verify_remote_packaging()
    cosine = mean_probe_steering_cosine()
    return {
        "ok": True,
        "task": TASK_ID,
        "campaign_id": CAMPAIGN_ID,
        "baseline": BASELINE,
        "proposed_amendment": True,
        "research_protocol_finalized": False,
        "paid_execution_authorized": PAID_EXECUTION_AUTHORIZED,
        "t013_started": T013_STARTED,
        "sealed_test_accessed": SEALED_TEST_ACCESSED,
        "ipr03_cleared": IPR03_CLEARED,
        "positive_control_pathway_suspended": POSITIVE_CONTROL_PATHWAY_SUSPENDED,
        "model": {
            "checkpoint": "locked Huginn-500B Path-C checkpoint",
            "numerical_policy": NUMERICAL_POLICY,
            "image_id": PINNED_PATH_C_IMAGE_ID,
            "gpu": "L40S",
            "batch_size": 1,
        },
        "target": {
            "direction": TARGET_DIRECTION_NAME,
            "construct_limitations": list(CLAIM_LIMITATIONS),
        },
        "intervention": {
            "site": INTERVENTION_SITE,
            "iteration": INTERVENTION_ITERATION,
            "physical_layer": 19,
            "token_policy": TOKEN_POLICY_LOCK,
            "mode": "single_shot_amplification_and_suppression",
            "plus_k": "amplification",
            "before_input_reinjection": True,
        },
        "routing_window": {
            "iteration": MEASUREMENT_ITERATION,
            "layers": list(ROUTING_MEASUREMENT_LAYERS),
            "n_experts": N_EXPERTS,
            "clamp_and_replay_layers": "all_recurrent_core_moe_layers",
            "h2_h3_readout_iteration": 2,
        },
        "sample": sample,
        "dose": dose,
        "controls": {
            "ensemble_size_per_family": EXPLORATORY_ENSEMBLE_SIZE,
            "families": [
                "isotropic",
                "covariance_shaped_discovery_only",
                "lexical_control_desperation",
                "lexical_control_relaxation",
                "non_affective_semantic",
            ],
            "discriminants": [
                "calmness_versus_other_affect",
                "frustration_versus_other_affect",
                "anxiety_versus_other_affect",
                "fear_versus_other_affect",
            ],
            "match_on": "realized_delta_norm",
            "subset_rule": (
                "first k frozen members of each 32-draw ensemble, indices 00..k-1"
            ),
        },
        "measurements": {
            "T013_T014": [
                "routing distributions across all 25 experts at "
                "next-iteration layers 8-10",
                "baseline-relative TVD",
                "signed routing shifts",
                "expert-selection changes",
                "natural correspondence",
                "matched-control contrasts",
            ],
            "T015": [
                "conditions A, B and C",
                "routing clamp fidelity",
                "downstream coverage",
                "controlled computational effects B-C and C-A",
            ],
            "T016": [
                "condition D altered-route replay",
                "independent readout trajectories",
                "H3 odd/even decomposition",
                "directional reinforcement, suppression and sign-independent effects",
            ],
        },
        "independent_readout": {
            "source": "execution_records/t011/probes.json",
            "method": "l2_logistic_regression",
            "iteration": 2,
            "token": "last_story_token",
            "activation_space_cosine": cosine,
            "distinctness_coordinates": "coef / standardize_scale",
        },
        "inference": {
            "unit": "topic",
            "n_topics": 12,
            "primary_uncertainty": "topic_level_student_t",
            "bootstrap": 2000,
            "bootstrap_role": "sensitivity_only",
            "cluster": "topic",
            "isotropic_sensitivity_tvd": 0.02,
            "do_not_treat_prompts_within_topic_as_independent_topics": True,
            "confirmatory_significance_claimed": False,
        },
        "cost": cost,
        "ensemble_scan": ensemble_size_scan(),
        "packaging": {
            "ok": packaging["ok"],
            "n_required_files": packaging["n_required_files"],
            "n_calibration_carried_chunks": packaging["n_calibration_carried_chunks"],
        },
        "historical_expenditure_usd": {
            "ipr_03_prospective": ORIGINAL_PROSPECTIVE_SPEND_USD,
            "ipr_03_relative": RELATIVE_DOSE_SPEND_USD,
            "not_pooled_into_this_planning_ceiling": True,
        },
    }


def acceptance_and_go_nogo() -> dict[str, Any]:
    return {
        "minimal_acceptance": {
            "integrity": [
                "clean committed execution SHA",
                "complete remote packaging including 16 calibration "
                "carried-state chunks",
                "sealed-test paths absent",
                "T013 remains uninitiated until a later authorized task",
            ],
            "numerical": [
                "realized cosine >= 0.95",
                "realized-norm ratio >= 0.95",
                "controls matched on realized delta norm",
                "live Path-C preflight on calibration states before "
                "validation analysis",
            ],
            "causal_manipulation": [
                "single-shot intervention at end-of-core carried state, iteration 0",
                "condition C clamp-to-self identity",
                "condition D replay-to-self identity",
                "clamp-window coverage >= 0.80",
                "tokens_per_expert recomputed after clamp or replay",
            ],
            "instrumentation": [
                "all 25 experts recorded at next-iteration layers 8-10",
                "independent readout distinct from the intervention direction",
                "H3 odd and even components reported separately",
            ],
        },
        "scientific_go_nogo": {
            "go_interpret_t013_t014": (
                "Integrity, provenance, P2-F2 fidelity and routing-window "
                "coverage pass. Report control-relative effects. Do not claim "
                "affect specificity from generic routing change."
            ),
            "go_t015_t016": (
                "T013-T014 integrity passed and remaining budget covers C and D "
                "without dropping a control family. T016 additionally requires "
                "replay-fidelity checks."
            ),
            "nogo_scientific_claim": [
                "P2-F2 failure",
                "packaging or provenance failure",
                "clamp or replay identity failure",
                "sealed-test access",
                "treating nonsignificance as equivalence",
                "treating generic routing sensitivity as affect specificity",
            ],
            "nogo_confirmatory": (
                "This exploratory pilot cannot open the sealed test partition, "
                "cannot lock confirmatory endpoints, and cannot clear IPR-03."
            ),
            "stopping_rules": [
                "Stop analysis if numerical fidelity fails.",
                "Stop before launch if packaging or provenance is incomplete.",
                "Stop if remaining projected spend would exceed $4.",
                "Do not automatically relaunch after failure.",
                "Do not stop early because an effect is null or nonsignificant.",
                "Do not inspect sealed-test data.",
            ],
        },
        "exclusions": [
            "partition mismatch",
            "missing routing-window measurements",
            "failed realized-norm matching for that pack",
            "truncated prompts",
            "Do not exclude prompts because the intervention effect is large or small.",
        ],
    }
