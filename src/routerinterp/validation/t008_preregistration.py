"""Statistical preregistration for T008 instrumentation validation (before GPU).

Replaces the prospectively retired per-site 2× benign-floor criterion with a
prompt-clustered pooled routing-disagreement analysis. Does **not** reinstate
the retired 2× rule or impose a universal 6% detection floor.
"""

from __future__ import annotations

from typing import Any

from routerinterp.instrumentation.positive_control import (
    ENGINEERING_POSITIVE_CONTROL_ID,
    T008_ACCEPTANCE_CRITERIA,
    engineering_positive_control_spec,
)

PREREG_ID = "T008-instrumentation-validation-prereg-v1"
STUDY_SEED = 20261215
N_PROMPTS = 32
N_REPEATS_ROUTING_STABILITY = 5
SEQUENCE_LENGTHS: tuple[int, ...] = (32, 64, 128, 256)
COMPLETED_RECURRENCES_SET: tuple[int, ...] = (2, 4, 6)
SEQ_BINS = SEQUENCE_LENGTHS


def engineering_intervention_window_doc() -> dict[str, Any]:
    """Document the engineering intervention window (frozen recipe)."""
    spec = engineering_positive_control_spec()
    return {
        "control_id": ENGINEERING_POSITIVE_CONTROL_ID,
        "target_expert_id": 0,
        "logit_bias": 5.0,
        "end_of_core_physical_layer": 19,
        "measurement_layers": list(spec["site"]["measurement_layers"]),
        "apply_at": spec["site"]["apply_at"],
        "window_description": (
            "Single-shot engineering router-logit bias is applied on recurrent "
            "iterations after the intervention boundary at the end-of-core site "
            "(physical layer 19). Routing and downstream hidden-state effects "
            "are measured on primary window layers 8–10 in subsequent "
            "iterations. Identity reproduction uses A↔C (clean) and B↔D "
            "(engineered) under indices_and_weights clamping."
        ),
        "independent_of_scientific_dataset": True,
        "parameters_frozen": True,
        "bias_magnitude_may_not_change_without_new_prereg": True,
    }


def zero_denominator_policy() -> dict[str, Any]:
    """Exact-zero handling when a numerical-floor denominator is zero."""
    return {
        "rule_id": "T008-zero-denominator-exact-zero",
        "when_floor_rate_is_zero": (
            "observed_disagreement_rate must be exactly 0.0"
        ),
        "when_token_count_is_zero": "inconclusive_do_not_pass",
        "no_epsilon_cushion": True,
        "no_post_hoc_threshold_relaxation": True,
        "retired_per_site_2x_not_reinstated": True,
        "universal_6pct_detection_floor_forbidden": True,
    }


def pooled_routing_disagreement_analysis() -> dict[str, Any]:
    """Prompt-clustered pooled routing-disagreement (replaces per-site 2×)."""
    return {
        "analysis_id": "T008-prompt-clustered-pooled-routing-disagreement-v1",
        "unit_of_analysis": "prompt",
        "within_prompt": {
            "pool": "sum_unordered_top2_disagreements_over_routing_sites",
            "denominator": "sum_token_site_observations_over_routing_sites",
            "rate": "pooled_disagreements / pooled_denominator",
            "zero_denominator": "inconclusive_for_that_prompt",
        },
        "across_prompts": {
            "clustering": "prompt_id",
            "summary": "mean_of_prompt_pooled_rates",
            "dispersion": "prompt_level_sd_and_percentile_band",
            "primary_test": (
                "prompt-clustered comparison of treatment pooled rate vs "
                "matched numerical-floor pooled rate"
            ),
        },
        "acceptance": {
            "identity_contrasts": "pooled_rate_must_be_exactly_0",
            "numerical_floor_contrasts": (
                "treatment_pooled_rate <= floor_pooled_rate when floor > 0; "
                "exact 0 when floor == 0 (see zero_denominator_policy)"
            ),
            "no_per_site_2x_multiplier": True,
            "no_universal_6pct_floor": True,
        },
        "replaces": "ITR-01-F2-2x-benign-floor (prospectively retired)",
        "historical_2x_results_unchanged": True,
    }


def primary_measurement_metrics() -> dict[str, Any]:
    return {
        "hooked_vs_unhooked": {
            "logits_max_abs": "exact_identity_required",
            "hidden_max_abs": "exact_identity_required",
            "routing_indices_equal": True,
            "routing_scores_equal": True,
        },
        "routing_stability_B1": {
            "metric": "unordered_top2_disagreement_rate_across_repeats",
            "require_exact_identity_across_repeats": True,
        },
        "clamp_replay_identity": {
            "clamp_to_self": "hidden_and_logits_exact",
            "replay_to_self": "hidden_and_logits_exact",
        },
        "causal_pack_A_D": {
            "estimands": ["B-A", "C-A", "B-C", "D-A", "(B-C)-(D-A)"],
            "require_complete_finite_records": True,
        },
        "reinjection_equation": {
            "equation": "h' = exp(-dt*a)*h + dt*(W e)",
            "metric": "max_abs_err_vs_captured_after",
        },
        "engineering_positive_control": dict(T008_ACCEPTANCE_CRITERIA),
        "prefix_cache": {
            "kinds": ["h1_three_layer", "h2_full_tail"],
            "require_exact_agreement": True,
            "diverse_natural_text": True,
            "multiple_recurrence_boundaries": list(COMPLETED_RECURRENCES_SET),
        },
        "throughput_memory": {
            "hooked_tokens_per_sec": True,
            "unhooked_tokens_per_sec": True,
            "peak_gpu_memory_gib": True,
        },
    }


def identity_requirements() -> dict[str, Any]:
    return {
        "hooked_equals_unhooked": "bit_identical_or_exact_tensor_equality",
        "clamp_to_self": "exact",
        "replay_to_self": "exact",
        "A_C_clean_reproduction": "exact_hidden_and_logits",
        "B_D_engineered_reproduction": "exact_hidden_and_logits",
        "routing_stability_repeats": "exact_indices_and_scores",
        "prefix_cache_vs_uncached": "exact_indices_weights_logits_hidden",
        "zero_bias_negative_control": "exact_zero_downstream_hidden_delta",
    }


def positive_control_acceptance() -> dict[str, Any]:
    return {
        "control_id": ENGINEERING_POSITIVE_CONTROL_ID,
        "target_expert_id": 0,
        "logit_bias": 5.0,
        "criteria": dict(T008_ACCEPTANCE_CRITERIA),
        "require_downstream_hidden_state_effect": True,
        "require_zero_bias_negative_control": True,
        "require_exceed_matched_random_controls": True,
        "zero_bias_bypass_forbidden": True,
    }


def failure_and_stopping_rules() -> dict[str, Any]:
    return {
        "stop_on": [
            "preflight_fail",
            "non_finite_measurement_record",
            "identity_contrast_nonzero_disagreement",
            "zero_bias_negative_control_fail",
            "positive_control_undetected",
            "prefix_cache_nonexact_on_expanded_configs",
            "L40S_or_BF16_or_FlashAttention_gate_fail",
            "checkpoint_pin_mismatch",
            "authorization_or_termination_gate_fail",
        ],
        "no_automatic_retries": True,
        "no_post_hoc_threshold_adjustment": True,
        "do_not_reinterpret_historical_2x_failures": True,
        "intervention_batching_remains_disabled": True,
        "on_stop": (
            "persist durable failure evidence; verify Modal termination; "
            "do not launch T009 or H1–H3"
        ),
    }


def prompt_selection_spec() -> dict[str, Any]:
    per_bin = N_PROMPTS // len(SEQ_BINS)
    return {
        "n_prompts": N_PROMPTS,
        "seed": STUDY_SEED,
        "seq_bins": list(SEQ_BINS),
        "prompts_per_bin": per_bin,
        "source": (
            "diverse natural-text English paragraphs "
            "(not the sealed scientific affect dataset)"
        ),
        "tokenizer": "pinned Huginn tokenizer",
        "scientific_dataset_access": False,
        "per_bin_minimum": per_bin,
        "require_distinct_prompts_per_bin": True,
        "archive_prompt_identities_and_token_hashes": True,
        "routing_stability_repeats": N_REPEATS_ROUTING_STABILITY,
        "completed_recurrences_for_prefix_cache": list(COMPLETED_RECURRENCES_SET),
    }


def statistical_preregistration() -> dict[str, Any]:
    """Full preregistration artifact — lock before any GPU execution."""
    return {
        "prereg_id": PREREG_ID,
        "task_id": "T008",
        "prepare_task_id": "T008-A",
        "locked_before_gpu_execution": True,
        "gpu_execution_authorized_in_t008_a": False,
        "prompt_selection": prompt_selection_spec(),
        "primary_measurement_metrics": primary_measurement_metrics(),
        "exact_identity_requirements": identity_requirements(),
        "pooled_routing_disagreement_analysis": pooled_routing_disagreement_analysis(),
        "zero_denominator_handling": zero_denominator_policy(),
        "positive_control_acceptance": positive_control_acceptance(),
        "engineering_intervention_window": engineering_intervention_window_doc(),
        "failure_and_stopping_rules": failure_and_stopping_rules(),
        "retired_per_site_2x_criterion_reinstated": False,
        "universal_6pct_detection_floor_imposed": False,
        "intervention_batching_enabled": False,
        "ok": True,
    }
