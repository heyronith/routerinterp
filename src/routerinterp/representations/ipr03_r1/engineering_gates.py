"""Executable P2-F1 / P2-F2 engineering gates (prep; not T013 science)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from routerinterp.representations.ipr03_r1.spec import (
    N_ISOTROPIC_CONTROLS_P2F1,
    P2F1_MIN_DOSES,
    P2F1_MIN_PROMPTS,
    REALIZED_COSINE_MIN,
    REALIZED_NORM_RATIO_MIN,
)


def expert_targeted_direction(
    activations: np.ndarray,
    routed_to_expert: np.ndarray,
) -> np.ndarray:
    """Discovery/engineering-only direction: states routed to e vs not."""
    pos = activations[routed_to_expert.astype(bool)]
    neg = activations[~routed_to_expert.astype(bool)]
    if pos.shape[0] < 2 or neg.shape[0] < 2:
        raise ValueError("need ≥2 positive and negative states for expert direction")
    d = pos.mean(axis=0) - neg.mean(axis=0)
    # The Euclidean norm uses an exactly rounded sum of squares. np.linalg.norm
    # uses the linked BLAS kernel, which on Linux arm64 returned a value one
    # unit in the last place below the correctly rounded norm and changed the
    # normalized direction bytes.
    nrm = math.sqrt(math.fsum(float(value) * float(value) for value in np.ravel(d)))
    return d / nrm if nrm > 0 else d


def simulate_realized_perturbation(
    requested: np.ndarray,
    *,
    bf16_quantize: bool = True,
    seed: int = 0,
) -> dict[str, Any]:
    """Measure realized/requested norm ratio and directional cosine (P2-F2)."""
    req = np.asarray(requested, dtype=np.float64)
    realized = req.copy()
    if bf16_quantize:
        # Approximate BF16: cast via float16 round-trip as stand-in for prep tests
        realized = req.astype(np.float16).astype(np.float64)
    req_n = float(np.linalg.norm(req))
    real_n = float(np.linalg.norm(realized))
    ratio = real_n / req_n if req_n > 0 else 0.0
    cos = (
        float(np.dot(req, realized) / (req_n * real_n))
        if req_n > 0 and real_n > 0
        else 0.0
    )
    accepted = ratio >= REALIZED_NORM_RATIO_MIN and cos >= REALIZED_COSINE_MIN
    return {
        "ok": True,
        "requested_norm": req_n,
        "realized_norm": real_n,
        "realized_over_requested": ratio,
        "directional_cosine": cos,
        "accepted_dose": accepted,
        "thresholds": {
            "realized_over_requested_min": REALIZED_NORM_RATIO_MIN,
            "directional_cosine_min": REALIZED_COSINE_MIN,
        },
        "seed": seed,
        "bf16_quantize_approx": bf16_quantize,
    }


def p2f1_experiment_spec() -> dict[str, Any]:
    return {
        "gate": "P2-F1",
        "kind": "expert_targeted_representation_positive_control",
        "not_t013_science": True,
        "requirements": {
            "n_prompts_min": P2F1_MIN_PROMPTS,
            "n_doses_min": P2F1_MIN_DOSES,
            "n_isotropic_controls_min": N_ISOTROPIC_CONTROLS_P2F1,
            "match_controls_on": "realized_norm",
            "inference": "prompt_clustered_95ci_excludes_0",
            "report": [
                "reinjection_survival",
                "B_minus_C",
                "D_minus_A",
                "interaction",
            ],
            "comparisons": ["A", "B", "C", "D"],
        },
        "layers": [8, 9, 10],
        "iteration_policy": "t_plus_1_signed_expert_weight_shift",
        "executable_prep": True,
        "paid_execution_authorized": False,
    }


def p2f2_experiment_spec() -> dict[str, Any]:
    return {
        "gate": "P2-F2",
        "kind": "bf16_numerical_realization",
        "not_t013_science": True,
        "archive_per_intervention": [
            "realized_l2_norm",
            "cosine_with_intended_direction",
        ],
        "pre_register_minimum_dose": {
            "realized_over_requested": REALIZED_NORM_RATIO_MIN,
            "directional_cosine": REALIZED_COSINE_MIN,
        },
        "match_all_controls_on_realized_delta": True,
        "executable_prep": True,
        "paid_execution_authorized": False,
    }


def natural_value_patching_spec() -> dict[str, Any]:
    """F11 advisory — prepared as additional intervention control."""
    return {
        "id": "F11-natural-value-patching",
        "kind": "set_projection_to_natural_high_or_low_within_range",
        "alongside": "additive_steering",
        "report": ["per_prompt_effect_distributions", "means"],
        "status": "prepared_control_not_t013_execution",
        "paid_execution_authorized": False,
    }


def run_engineering_prep_smoke(*, dim: int = 64, seed: int = 0) -> dict[str, Any]:
    """CPU smoke: expert direction + realization thresholds (no Modal)."""
    rng = np.random.Generator(np.random.PCG64(seed))
    acts = rng.normal(size=(40, dim))
    routed = rng.random(40) > 0.5
    direction = expert_targeted_direction(acts, routed)
    doses = [0.05, 0.25, 0.5, 1.0, 2.0]
    realizations = []
    for i, dose in enumerate(doses):
        delta = direction * dose
        realizations.append(
            {"dose": dose, **simulate_realized_perturbation(delta, seed=seed + i)}
        )
    accepted = [r for r in realizations if r["accepted_dose"]]
    return {
        "ok": True,
        "p2f1": p2f1_experiment_spec(),
        "p2f2": p2f2_experiment_spec(),
        "natural_value_patching": natural_value_patching_spec(),
        "smoke": {
            "direction_dim": dim,
            "direction_norm": float(np.linalg.norm(direction)),
            "realizations": realizations,
            "accepted_doses": [r["dose"] for r in accepted],
            "n_prompts_placeholder": P2F1_MIN_PROMPTS,
            "n_isotropic_controls_placeholder": N_ISOTROPIC_CONTROLS_P2F1,
        },
        "paid_refused": True,
    }
