"""P2-F1 / P2-F2 engineering helpers — no hardcoded scientific effects."""

from __future__ import annotations

from typing import Any

import numpy as np

from routerinterp.representations.ipr03_r1.engineering_gates import (
    natural_value_patching_spec,
    p2f1_experiment_spec,
    p2f2_experiment_spec,
)
from routerinterp.representations.ipr03_r2.bf16_realization import (
    realized_bf16_perturbation,
)


def isotropic_controls(dim: int, n: int, *, seed: int) -> list[np.ndarray]:
    rng = np.random.Generator(np.random.PCG64(seed))
    out = []
    for _ in range(n):
        v = rng.normal(size=dim)
        v = v / float(np.linalg.norm(v))
        out.append(v)
    return out


def reinjection_survival(pre_norm: float, post_norm: float) -> dict[str, Any]:
    ratio = post_norm / pre_norm if pre_norm > 0 else 0.0
    return {
        "ok": True,
        "pre_intervention_realized_norm": pre_norm,
        "post_reinjection_realized_norm": post_norm,
        "survival_ratio": ratio,
    }


def abcd_comparison_metrics(*, expert_mass: dict[str, float]) -> dict[str, Any]:
    a = float(expert_mass["A"])
    b = float(expert_mass["B"])
    c = float(expert_mass["C"])
    d = float(expert_mass["D"])
    return {
        "ok": True,
        "B_minus_C": b - c,
        "D_minus_A": d - a,
        "B_minus_A": b - a,
        "interaction": (b - c) - (d - a),
        "expert_mass": expert_mass,
    }


def natural_value_patching_prep() -> dict[str, Any]:
    return natural_value_patching_spec()


def run_engineering_production_smoke(*, seed: int = 0) -> dict[str, Any]:
    """Fixture-only smoke for CI unit tests — not a production entry point."""
    rng = np.random.Generator(np.random.PCG64(seed))
    dim = 32
    direction = rng.normal(size=dim)
    direction /= float(np.linalg.norm(direction))
    original = rng.normal(size=dim)
    real = realized_bf16_perturbation(original, direction * 1.0)
    return {
        "ok": True,
        "fixture_only": True,
        "not_production_entry_point": True,
        "not_t013_science": True,
        "paid_refused": True,
        "p2f1": {
            "gate": "P2-F1",
            "not_t013_science": True,
            "match_controls_on": "realized_norm",
            "spec": p2f1_experiment_spec(),
        },
        "p2f2": {
            "gate": "P2-F2",
            "realization_smoke": {
                k: real[k]
                for k in (
                    "realized_over_requested",
                    "directional_cosine",
                    "definition",
                    "accepted_dose",
                )
            },
            "spec": p2f2_experiment_spec(),
        },
    }
