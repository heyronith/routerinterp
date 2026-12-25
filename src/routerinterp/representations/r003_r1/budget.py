"""Exact staged R004 A/D/C workload. Authorizes no spend."""

from __future__ import annotations

from typing import Any

from routerinterp.representations.r003_r1.spec import (
    CAPABILITY_LABELS,
    GPU_MODEL_LOAD_SECONDS,
    GPU_USD_PER_SECOND,
    PILOT_CEILING_USD,
    R004_ALLOCATION_USD,
    RECOVERY_ALL_IN_USD_PER_FORWARD,
    RESPONSE_TOKENS,
)


def project_r004_workload(dataset: dict[str, Any]) -> dict[str, Any]:
    items = dataset["items"]
    c_disc = [
        item
        for item in items
        if item["battery"] == "C" and item["split"] == "discovery"
    ]
    c_prefixes = {item["capture_prefix"] for item in c_disc}
    a_disc = [
        item
        for item in items
        if item["battery"] == "A" and item["split"] == "discovery"
    ]
    d_disc = [
        item
        for item in items
        if item["battery"] == "D" and item["split"] == "discovery"
    ]
    a_cap = [item for item in items if item["battery"] == "A_capability"]
    d_cap = [item for item in items if item["battery"] == "D_capability"]
    c_capability = len(c_disc) * len(RESPONSE_TOKENS)
    ad_capability = (len(a_cap) + len(d_cap)) * len(CAPABILITY_LABELS)
    captures = len(c_prefixes) + len(a_disc) + len(d_disc)
    total = c_capability + ad_capability + captures
    all_in = total * RECOVERY_ALL_IN_USD_PER_FORWARD
    load = GPU_MODEL_LOAD_SECONDS * GPU_USD_PER_SECOND
    conservative = all_in + load
    return {
        "task": "R004",
        "authorizes_spend": False,
        "maximum_allocation_usd": R004_ALLOCATION_USD,
        "pilot_ceiling_usd": PILOT_CEILING_USD,
        "replaces_r003_r004_workload": True,
        "forwards": {
            "C_capability_complete_sequence_scores": c_capability,
            "A_capability_complete_sequence_scores": (
                len(a_cap) * len(CAPABILITY_LABELS)
            ),
            "D_capability_complete_sequence_scores": (
                len(d_cap) * len(CAPABILITY_LABELS)
            ),
            "C_unique_prefix_captures": len(c_prefixes),
            "A_discovery_captures": len(a_disc),
            "D_discovery_captures": len(d_disc),
            "total": total,
        },
        "all_in_usd": all_in,
        "model_load_usd": load,
        "conservative_usd": conservative,
        "fits_r004_allocation": conservative <= R004_ALLOCATION_USD,
        "excluded": [
            "held-out identification interchange",
            "functional causal validation",
            "specificity positive control",
            "H1-H3 routing feedback",
        ],
        "r003_r1_expenditure_usd": 0.0,
        "model_forwards_in_r003_r1": 0,
    }
