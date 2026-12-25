"""Exact R004 capability and representation-discovery workload. No spend."""

from __future__ import annotations

from typing import Any

from routerinterp.representations.r003.spec import (
    GPU_MODEL_LOAD_SECONDS,
    GPU_SECONDS_PER_FORWARD,
    GPU_USD_PER_SECOND,
    N_DISCOVERY_PREFIXES,
    N_DISCOVERY_RECORDS,
    PILOT_CEILING_USD,
    R004_ALLOCATION_USD,
    RECOVERY_ALL_IN_USD_PER_FORWARD,
    RESPONSE_TOKENS,
)


def project_r004_workload(dataset: dict[str, Any]) -> dict[str, Any]:
    discovery = [
        item for item in dataset["items"] if item["split"] == "discovery"
    ]
    prefixes = sorted({item["capture_prefix_sha256"] for item in discovery})
    n_labels = len(RESPONSE_TOKENS)
    capability_forwards = len(discovery) * n_labels
    capture_forwards = len(prefixes)
    total = capability_forwards + capture_forwards
    all_in = total * RECOVERY_ALL_IN_USD_PER_FORWARD
    load_usd = GPU_MODEL_LOAD_SECONDS * GPU_USD_PER_SECOND
    pin_compute = total * GPU_SECONDS_PER_FORWARD * GPU_USD_PER_SECOND
    pin_total = pin_compute + load_usd
    conservative = max(all_in + load_usd, pin_total)
    return {
        "task": "R004",
        "authorizes_spend": False,
        "maximum_allocation_usd": R004_ALLOCATION_USD,
        "pilot_ceiling_usd": PILOT_CEILING_USD,
        "scope": [
            "discovery capability scoring of complete response-label sequences",
            "discovery representation capture on unique prefixes",
        ],
        "excluded": [
            "held-out identification interchange",
            "affect-association forwards",
            "specificity positive control",
            "routing-feedback battery",
            "R004 execution",
        ],
        "n_discovery_records": len(discovery),
        "n_discovery_unique_prefixes": len(prefixes),
        "n_response_labels_scored_per_record": n_labels,
        "forwards": {
            "capability_complete_sequence_scores": capability_forwards,
            "representation_discovery_prefix_captures": capture_forwards,
            "total": total,
        },
        "expected_counts": {
            "n_discovery_records": N_DISCOVERY_RECORDS,
            "n_discovery_unique_prefixes": N_DISCOVERY_PREFIXES,
            "capability_forwards": N_DISCOVERY_RECORDS * n_labels,
            "capture_forwards": N_DISCOVERY_PREFIXES,
            "total_forwards": N_DISCOVERY_RECORDS * n_labels
            + N_DISCOVERY_PREFIXES,
        },
        "all_in_usd": all_in,
        "pin_compute_usd": pin_compute,
        "model_load_usd": load_usd,
        "conservative_usd": conservative,
        "fits_r004_allocation": conservative <= R004_ALLOCATION_USD,
        "fits_pilot_ceiling": conservative <= PILOT_CEILING_USD,
        "discovery_item_ids": [item["item_id"] for item in discovery],
        "discovery_prefix_sha256": prefixes,
        "r003_expenditure_usd": 0.0,
        "model_forwards_in_r003": 0,
    }
