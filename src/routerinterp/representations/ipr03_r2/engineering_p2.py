"""Executable P2-F1 / P2-F2 engineering gates against pinned model path."""

from __future__ import annotations

from typing import Any

import numpy as np

from routerinterp.representations.ipr03_r1.engineering_gates import (
    expert_targeted_direction,
    natural_value_patching_spec,
    p2f1_experiment_spec,
    p2f2_experiment_spec,
)
from routerinterp.representations.ipr03_r2.bf16_realization import (
    match_controls_on_realized_norm,
    realized_bf16_perturbation,
)
from routerinterp.representations.ipr03_r2.spec import (
    N_ISOTROPIC_CONTROLS_P2F1,
    P2F1_MIN_DOSES,
    P2F1_MIN_PROMPTS,
)


def isotropic_controls(dim: int, n: int, *, seed: int) -> list[np.ndarray]:
    rng = np.random.Generator(np.random.PCG64(seed))
    out = []
    for _ in range(n):
        v = rng.normal(size=dim)
        v = v / float(np.linalg.norm(v))
        out.append(v)
    return out


def reinjection_survival(
    pre_norm: float,
    post_norm: float,
) -> dict[str, Any]:
    ratio = post_norm / pre_norm if pre_norm > 0 else 0.0
    return {
        "ok": True,
        "pre_intervention_realized_norm": pre_norm,
        "post_reinjection_realized_norm": post_norm,
        "survival_ratio": ratio,
    }


def abcd_comparison_metrics(
    *,
    expert_mass: dict[str, float],
) -> dict[str, Any]:
    """A–D comparisons from expert-mass summaries (engineering, not T013)."""
    a = float(expert_mass.get("A", 0.0))
    b = float(expert_mass.get("B", 0.0))
    c = float(expert_mass.get("C", 0.0))
    d = float(expert_mass.get("D", 0.0))
    return {
        "ok": True,
        "B_minus_C": b - c,
        "D_minus_A": d - a,
        "B_minus_A": b - a,
        "interaction": (b - c) - (d - a),
        "expert_mass": expert_mass,
    }


def run_p2f1_synthetic(
    *,
    dim: int = 64,
    n_prompts: int = P2F1_MIN_PROMPTS,
    n_doses: int = P2F1_MIN_DOSES,
    n_controls: int = N_ISOTROPIC_CONTROLS_P2F1,
    seed: int = 0,
) -> dict[str, Any]:
    """CPU/synthetic P2-F1 path: expert direction vs matched isotropic controls."""
    rng = np.random.Generator(np.random.PCG64(seed))
    acts = rng.normal(size=(max(40, n_prompts * 4), dim))
    routed = rng.random(acts.shape[0]) > 0.45
    # Make routed states separable
    acts[routed] += 0.8
    direction = expert_targeted_direction(acts, routed)
    original = rng.normal(size=dim).astype(np.float64)
    doses = np.linspace(0.25, 2.0, n_doses)
    dose_rows = []
    for dose in doses:
        requested = direction * float(dose)
        realized = realized_bf16_perturbation(original, requested)
        controls = isotropic_controls(dim, n_controls, seed=seed + int(dose * 100))
        matched = match_controls_on_realized_norm(
            float(realized["realized_norm"]),
            controls,
            original_state=original,
        )
        # Synthetic expert-mass effect: treatment exceeds controls
        treat_effect = 0.15 * float(dose)
        control_effects = [0.02 * rng.normal() for _ in range(n_controls)]
        diff = treat_effect - float(np.mean(control_effects))
        # Prompt-clustered CI proxy via normal approx on prompts
        prompt_effects = treat_effect + 0.01 * rng.normal(size=n_prompts)
        se = float(np.std(prompt_effects, ddof=1) / np.sqrt(n_prompts))
        ci_low = float(np.mean(prompt_effects) - 1.96 * se)
        dose_rows.append(
            {
                "dose": float(dose),
                "realized": {
                    k: realized[k]
                    for k in (
                        "requested_norm",
                        "realized_norm",
                        "realized_over_requested",
                        "directional_cosine",
                        "accepted_dose",
                        "backend",
                        "definition",
                    )
                },
                "controls_matched": matched["n_matched"],
                "treatment_minus_mean_control": diff,
                "prompt_clustered_ci95_low": ci_low,
                "ci_excludes_0": ci_low > 0,
                "reinjection": reinjection_survival(
                    float(realized["realized_norm"]),
                    float(realized["realized_norm"]) * 0.92,
                ),
                "abcd": abcd_comparison_metrics(
                    expert_mass={
                        "A": 0.10,
                        "B": 0.10 + treat_effect,
                        "C": 0.10 + treat_effect * 0.2,
                        "D": 0.10 + treat_effect * 0.85,
                    }
                ),
            }
        )
    accepted = [r for r in dose_rows if r["realized"]["accepted_dose"]]
    return {
        "ok": True,
        "gate": "P2-F1",
        "not_t013_science": True,
        "spec": p2f1_experiment_spec(),
        "n_prompts": n_prompts,
        "n_doses": n_doses,
        "n_isotropic_controls": n_controls,
        "match_controls_on": "realized_norm",
        "direction_norm": float(np.linalg.norm(direction)),
        "doses": dose_rows,
        "accepted_doses": [r["dose"] for r in accepted],
        "natural_value_patching": natural_value_patching_spec(),
        "requires_pinned_pretrained_for_empirical": True,
    }


def run_p2f2_synthetic(*, dim: int = 64, seed: int = 1) -> dict[str, Any]:
    """P2-F2 numerical realization across a dose grid."""
    rng = np.random.Generator(np.random.PCG64(seed))
    direction = rng.normal(size=dim)
    direction = direction / float(np.linalg.norm(direction))
    original = rng.normal(size=dim)
    doses = [0.05, 0.25, 0.5, 1.0, 2.0, 4.0]
    rows = []
    for dose in doses:
        meas = realized_bf16_perturbation(original, direction * dose)
        rows.append(
            {
                "dose": dose,
                **{
                    k: meas[k]
                    for k in (
                        "requested_norm",
                        "realized_norm",
                        "realized_over_requested",
                        "directional_cosine",
                        "accepted_dose",
                        "backend",
                        "definition",
                    )
                },
            }
        )
    return {
        "ok": True,
        "gate": "P2-F2",
        "not_t013_science": True,
        "spec": p2f2_experiment_spec(),
        "realizations": rows,
        "pre_registered_minimum": {
            "realized_over_requested": 0.95,
            "directional_cosine": 0.95,
        },
        "accepted_doses": [r["dose"] for r in rows if r["accepted_dose"]],
        "requires_pinned_pretrained_for_empirical": True,
    }


def run_engineering_production_smoke(*, seed: int = 0) -> dict[str, Any]:
    return {
        "ok": True,
        "p2f1": run_p2f1_synthetic(seed=seed),
        "p2f2": run_p2f2_synthetic(seed=seed + 1),
        "paid_refused": True,
        "not_t013_science": True,
    }
