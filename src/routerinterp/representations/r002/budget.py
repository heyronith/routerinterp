"""Forward-count and expenditure projections. Authorizes no spend."""

from __future__ import annotations

from typing import Any

from routerinterp.representations.r002.spec import (
    FAILED_INVOCATION_RESERVE_USD,
    PILOT_CEILING_USD,
    RECOVERY_ALL_IN_USD_PER_FORWARD,
)


def project_pilot_budget(audit: dict[str, Any]) -> dict[str, Any]:
    n_items = int(audit["n_items"])
    n_held = int(audit["n_held_out"])
    n_discovery = int(audit["n_discovery"])
    interchange_ops = 14
    p0 = n_items
    p1 = n_items
    p2 = n_held * interchange_ops
    p3 = 96
    p4 = n_held * 16
    total = p0 + p1 + p2 + p3 + p4
    cost = total * RECOVERY_ALL_IN_USD_PER_FORWARD
    conservative = cost + FAILED_INVOCATION_RESERVE_USD
    return {
        "authorizes_spend": False,
        "pilot_ceiling_usd": PILOT_CEILING_USD,
        "all_in_usd_per_forward": RECOVERY_ALL_IN_USD_PER_FORWARD,
        "sample": {
            "n_items": n_items,
            "n_discovery": n_discovery,
            "n_held_out": n_held,
            "choice_basis": (
                "Pairwise covering of the identification factors, plus "
                "dedicated ownership, semantic-decoy, beneficial/harmful, "
                "cost and label-swap contrasts. Sized to the $10 pilot, not "
                "to an arbitrary large corpus."
            ),
        },
        "stages": {
            "P0_capability": p0,
            "P1_capture": p1,
            "P2_identification_interchange": p2,
            "P3_specificity_positive_control": p3,
            "P4_routing_feedback": p4,
        },
        "total_forwards_if_all_stages": total,
        "all_in_usd_if_all_stages": cost,
        "with_one_failed_invocation_reserve_usd": conservative,
        "fits_ceiling_with_reserve": conservative <= PILOT_CEILING_USD,
        "r002_expenditure_usd": 0.0,
        "model_forwards_in_r002": 0,
    }
