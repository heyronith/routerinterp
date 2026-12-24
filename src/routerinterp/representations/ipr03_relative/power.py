"""Reuse original statistical gates with relative-dose labeling."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from routerinterp.representations.ipr03_prospective.power import (
    assess_evaluation_power,
)
from routerinterp.representations.ipr03_relative.spec import (
    ORIGINAL_ABSOLUTE_DOSES,
    RELATIVE_DOSES,
)


def assess_relative_evaluation_power(
    *,
    n_evaluation_topics: int,
    expansion_feasible: bool,
    n_discovery_unique_topics: int = 60,
    root: Path | None = None,
) -> dict[str, Any]:
    power = assess_evaluation_power(
        n_evaluation_topics=n_evaluation_topics,
        expansion_feasible=expansion_feasible,
        n_discovery_unique_topics=n_discovery_unique_topics,
        root=root,
    )
    mapping = [
        {
            "original_absolute_dose": float(absolute),
            "relative_dose": float(rho),
        }
        for absolute, rho in zip(ORIGINAL_ABSOLUTE_DOSES, RELATIVE_DOSES, strict=True)
    ]
    scenarios = []
    for row in power["dose_scenarios"]:
        absolute = float(row["dose"])
        rho = next(
            item["relative_dose"]
            for item in mapping
            if item["original_absolute_dose"] == absolute
        )
        scenarios.append({**row, "relative_dose": rho, "absolute_dose_label": absolute})
    return {
        **power,
        "dose_scenarios": scenarios,
        "relative_to_absolute_correspondence": mapping,
        "power_scenarios_are_assumptions_not_measurements": True,
        "success_gate_power_is_conditional_on_numerical_and_integrity_success": True,
        "original_and_successor_power_not_pooled": True,
        "reason": (
            "Statistical gates are unchanged. Scenario power is labeled by the "
            "relative doses that correspond to the original median absolute "
            "doses. These figures remain assumptions, not measurements of the "
            "frozen Jacobian direction."
        ),
    }
