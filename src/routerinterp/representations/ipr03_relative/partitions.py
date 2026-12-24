"""Frozen evaluation partitions with reuse disclosure."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from routerinterp.representations.ipr03_prospective.partitions import (
    load_frozen_partitions as load_prospective_partitions,
)
from routerinterp.representations.ipr03_relative.spec import (
    N_PROSPECTIVE_EVALUATION_PROMPTS,
)


def load_frozen_partitions(root: Path | None = None) -> dict[str, Any]:
    partitions = load_prospective_partitions(root)
    return {
        **partitions,
        "n_evaluation_prompts": N_PROSPECTIVE_EVALUATION_PROMPTS,
        "retain_all_48_evaluation_prompts": True,
        "reuse_of_original_evaluation_prompts": True,
        "prior_numerical_state_exposure": True,
        "prior_routing_outcome_exposure": False,
        "routing_outcomes_were_never_computed_on_these_prompts": True,
        "reuse_disclosure": (
            "The 48 evaluation prompts retain prior exposure to their "
            "condition-A numerical states from the original prospective "
            "preflight. That exposure is distinct from routing-outcome "
            "exposure. No P2-F1 or A-D routing quantities were observed."
        ),
        "diagnostic_relative_dose_fidelity_on_retired_states_is_not_a_gate": True,
    }
