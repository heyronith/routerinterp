"""Quantitative numerical and behavioral fidelity acceptance thresholds.

Locked **before** paid fidelity execution (T005-S2-A). Self-consistency is
recorded but is not independent numerical validation.
"""

from __future__ import annotations

from typing import Any


def fidelity_acceptance_thresholds() -> dict[str, Any]:
    """Return pre-execution acceptance thresholds for numerical + behavioral gates."""
    numerical = {
        "F1_rmsnorm_fp32_max_abs": {
            "metric": "max_abs_err",
            "dtype": "float32",
            "pass_if_le": 1e-5,
        },
        "F2_rope_fp32_bit_exact_before_cast": {
            "metric": "bit_exact",
            "dtype": "float32",
            "pass_if": True,
        },
        "F3_router_indices_exact": {
            "metric": "indices_equal",
            "pass_if": True,
        },
        "F3_router_scores_fp32_max_abs": {
            "metric": "max_abs_err",
            "dtype": "float32",
            "pass_if_le": 1e-6,
        },
        "F4_swiglu_synthetic_max_abs": {
            "metric": "max_abs_err",
            "pass_if_le": 1e-5,
        },
        "F5_diagonal_injection_max_abs": {
            "metric": "max_abs_err",
            "pass_if_le": 1e-5,
        },
        "F6_hashed_state_b1_max_abs": {
            "metric": "max_abs_err",
            "pass_if_le": 1e-5,
        },
        "F7_schedule_length": {
            "metric": "logical_layer_executions",
            "pass_if_eq": 112,
        },
        "F8_self_consistency_short_prompt": {
            "metric": "repeated_run_identity",
            "pass_if": True,
            "independent_validation": False,
            "note": (
                "Required engineering check; does NOT count as independent "
                "xLLM/reference validation"
            ),
        },
        "BF16_rmsnorm_max_abs": {
            "metric": "max_abs_err",
            "dtype": "bfloat16",
            "pass_if_le": 2e-2,
            "note": "Provisional BF16 bound pending flip-floor lock",
        },
    }
    behavioral = {
        "B1_hellaswag_val_0shot_acc": {
            "metric": "accuracy",
            "split": "validation",
            "n_full": 10042,
            "max_text_len": 256,
            "absolute_tolerance_pp": 1.0,
            "published_target_status": (
                "must_lock_from_pinned_citation_before_execution"
            ),
            "pass_rule": (
                "abs(measured_acc_pp - locked_target_pp) <= 1.0"
            ),
        },
        "B2_arc_easy_frozen_expert": {
            "metric": "accuracy_delta_vs_baseline",
            "benchmark": "arc_easy",
            "absolute_tolerance_pp": 1.5,
            "published_delta_status": (
                "must_lock_from_appendix_c_before_execution"
            ),
            "pass_rule": (
                "abs(measured_delta_pp - locked_delta_pp) <= 1.5"
            ),
            "sign_must_match_published": True,
        },
    }
    return {
        "task_id": "T005-S2-A-THRESH",
        "locked_before_execution": True,
        "numerical": numerical,
        "behavioral": behavioral,
        "independent_reference_required": True,
        "self_consistency_is_independent": False,
        "gpu_substitutions_forbidden": True,
        "custom_cuda_forbidden": True,
    }
