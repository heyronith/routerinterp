"""H1, H2 and H3 exploratory estimands."""

from __future__ import annotations

from typing import Any


def h2_contrasts(
    *,
    readout_a: float,
    readout_b: float,
    readout_c: float,
    readout_d: float,
    control_bc: list[float],
    control_da: list[float],
) -> dict[str, Any]:
    """H2 uses the downstream iteration-2 readout, not routing TVD."""
    bc = float(readout_b) - float(readout_c)
    da = float(readout_d) - float(readout_a)
    ca = float(readout_c) - float(readout_a)
    mean_bc = float(sum(control_bc) / len(control_bc)) if control_bc else 0.0
    mean_da = float(sum(control_da) / len(control_da)) if control_da else 0.0
    return {
        "B_minus_C": bc,
        "D_minus_A": da,
        "C_minus_A_secondary": ca,
        "control_mean_B_minus_C": mean_bc,
        "control_mean_D_minus_A": mean_da,
        "control_relative_B_minus_C": bc - mean_bc,
        "control_relative_D_minus_A": da - mean_da,
        "primary": ["B_minus_C", "D_minus_A"],
        "outcome": "iteration_2_independent_readout",
    }


def h3_odd_even(m_plus: float, m_minus: float) -> dict[str, float]:
    plus = float(m_plus)
    minus = float(m_minus)
    return {
        "M_plus": plus,
        "M_minus": minus,
        "odd": 0.5 * (plus - minus),
        "even": 0.5 * (plus + minus),
    }


def control_relative_feedback(
    treatment: dict[str, float],
    control_odds: list[float],
    control_evens: list[float],
) -> dict[str, Any]:
    mean_odd = float(sum(control_odds) / len(control_odds)) if control_odds else 0.0
    mean_even = float(sum(control_evens) / len(control_evens)) if control_evens else 0.0
    return {
        "treatment_odd": treatment["odd"],
        "treatment_even": treatment["even"],
        "control_mean_odd": mean_odd,
        "control_mean_even": mean_even,
        "control_relative_odd": treatment["odd"] - mean_odd,
        "control_relative_even": treatment["even"] - mean_even,
        "odd_orientation": "positive_toward_reinforcement",
        "even_is_sign_independent_bias": True,
    }
