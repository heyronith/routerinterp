"""Quantitative numerical and behavioral fidelity acceptance thresholds.

Behavioral targets locked from arXiv 2610.23036 (T005-S2-B).
Self-consistency is recorded but is not independent numerical validation.
"""

from __future__ import annotations

from typing import Any

from routerinterp.fidelity.targets import (
    ARC_EASY_FROZEN_DELTA_PP,
    ARC_EASY_FROZEN_SOURCE,
    HELLASWAG_PUBLISHED_ACC_PP,
    HELLASWAG_SOURCE,
    locked_behavioral_targets,
)


def fidelity_acceptance_thresholds() -> dict[str, Any]:
    """Return acceptance thresholds for numerical + behavioral gates."""
    targets = locked_behavioral_targets()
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
            "published_target_pp": HELLASWAG_PUBLISHED_ACC_PP,
            "absolute_tolerance_pp": 1.0,
            "published_target_status": "locked_from_primary_source",
            "source": HELLASWAG_SOURCE,
            "pass_rule": (
                f"abs(measured_acc_pp - {HELLASWAG_PUBLISHED_ACC_PP}) <= 1.0"
            ),
        },
        "B2_arc_easy_frozen_expert": {
            "metric": "accuracy_delta_vs_baseline",
            "benchmark": "arc_easy",
            "published_delta_pp": ARC_EASY_FROZEN_DELTA_PP,
            "absolute_tolerance_pp": 1.5,
            "published_delta_status": "locked_from_primary_source",
            "source": ARC_EASY_FROZEN_SOURCE,
            "pass_rule": (
                f"abs(measured_delta_pp - ({ARC_EASY_FROZEN_DELTA_PP})) <= 1.5"
            ),
            "sign_must_match_published": True,
        },
    }
    return {
        "task_id": "T005-S2-B-THRESH",
        "locked_before_execution": True,
        "numerical": numerical,
        "behavioral": behavioral,
        "locked_targets": targets,
        "independent_reference_required": True,
        "self_consistency_is_independent": False,
        "gpu_substitutions_forbidden": True,
        "custom_cuda_forbidden": True,
    }
