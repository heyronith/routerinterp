"""Itemized relative-dose successor expenditure."""

from __future__ import annotations

from typing import Any

from routerinterp.representations.ipr03_prospective.costs import (
    prospective_cost_estimate,
)
from routerinterp.representations.ipr03_relative.spec import (
    N_PROMPTS_PER_INVOCATION,
    N_PROSPECTIVE_EVALUATION_PROMPTS,
    ORIGINAL_PROSPECTIVE_CLOSEOUT,
    PROPOSED_CEILING_USD,
)


def n_evaluation_invocations() -> int:
    import math

    return int(
        math.ceil(N_PROSPECTIVE_EVALUATION_PROMPTS / N_PROMPTS_PER_INVOCATION)
    )


def relative_cost_estimate() -> dict[str, Any]:
    cost = prospective_cost_estimate()
    return {
        **cost,
        "scope": "relative_dose_successor_only",
        "campaign_id": "IPR-03-relative",
        "original_prospective_spend_not_pooled": True,
        "original_prospective_closeout": ORIGINAL_PROSPECTIVE_CLOSEOUT,
        "original_prospective_measured_usd_historical": 0.05078277,
        "relative_dose_does_not_change_forward_counts": True,
        "condition_a_reused_from_preflight_without_dropping_pack_forwards": False,
        "baseline_forward_caching": False,
        "proposed_ceiling_usd": float(PROPOSED_CEILING_USD),
        "ceiling_preserved_from_original_proposal": True,
        "revised_expenditure_verification_required": True,
        "paid_execution_authorized": False,
        "itemization": (
            "Same sequential 13-invocation structure as the original "
            "prospective campaign: one numerical-preflight invocation covering "
            "48 condition-A forwards and 4,752 perturbations, then 12 "
            "evaluation GPU invocations of at most 4 prompts. Relative dosing "
            "does not change the registered forward counts. The $16 proposed "
            "ceiling is preserved pending revised expenditure verification."
        ),
    }
