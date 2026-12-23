"""Natural routing contrasts computed from authenticated integrated traces."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_prelaunch.natural import (
    discovery_records_for_matching,
    length_sensitivity_for_pairs,
)
from routerinterp.representations.ipr03_prelaunch.spec import SELECTED_ITERATION
from routerinterp.representations.ipr03_r4.natural_contrasts import (
    NATURAL_PAIRS,
    compute_natural_contrasts,
)


def pair_routing_tvd(signed_difference: Any) -> float:
    """Total variation distance of a signed expert-mass difference.

    Dense expert weights sum to one, so the mean of a signed mass difference
    cancels by construction and cannot measure routing change. Window profiles
    are layer-by-expert; the reported scalar is the mean layer TVD.
    """
    diff = np.asarray(signed_difference, dtype=np.float64)
    if diff.ndim == 1:
        return float(0.5 * np.abs(diff).sum())
    if diff.ndim != 2:
        raise PreflightError(
            "signed routing difference must be a vector or layer-by-expert matrix"
        )
    layer_tvd = 0.5 * np.abs(diff).sum(axis=1)
    return float(np.mean(layer_tvd))


def _pair_routing_scalars(contrast: dict[str, Any]) -> list[float]:
    values = []
    for row in contrast.get("pairs") or []:
        if row.get("routing_status") != "paired":
            continue
        values.append(pair_routing_tvd(row["signed_difference"]))
    return values


def compute_integrated_natural_contrasts(trace_dir: Path) -> dict[str, Any]:
    trace_dir = Path(trace_dir)
    manifest = trace_dir / "integrated_routing_manifest.json"
    if not manifest.is_file():
        raise PreflightError("authenticated integrated routing traces are missing")
    records, _token_ids = discovery_records_for_matching()
    texts = [str(record.get("raw_text") or "") for record in records]
    computed = compute_natural_contrasts(
        records,
        texts,
        fixture_inputs=False,
        trace_dir=trace_dir,
        intervention_iteration=SELECTED_ITERATION,
    )
    paired = computed.get("matched_pair_routing") or {}
    contrasts = paired.get("contrasts") or {}
    expected = [f"{positive}_versus_{negative}" for positive, negative in NATURAL_PAIRS]
    missing = [name for name in expected if name not in contrasts]
    if missing:
        raise PreflightError(f"natural routing contrasts missing: {missing}")
    length_reports = {}
    empirical = {}
    for name in expected:
        row = contrasts[name]
        if row.get("status") != "computed_from_matched_pairs":
            raise PreflightError(
                f"{name} routing contrast was not computed from integrated traces"
            )
        if row.get("signed_routing_difference") is None:
            raise PreflightError(f"{name} lacks an empirical routing difference")
        matching_pairs = [
            {
                "positive_index": next(
                    i
                    for i, record in enumerate(records)
                    if record["record_id"] == pair["positive_record_id"]
                ),
                "negative_index": next(
                    i
                    for i, record in enumerate(records)
                    if record["record_id"] == pair["negative_record_id"]
                ),
            }
            for pair in row.get("pairs") or []
            if pair.get("routing_status") == "paired"
        ]
        scalars = _pair_routing_scalars(row)
        length_reports[name] = length_sensitivity_for_pairs(
            matching_pairs, records, scalars
        )
        length_reports[name]["routing_scalar"] = "pair_total_variation_distance"
        length_reports[name]["signed_expert_mass_mean_cancels"] = True
        empirical[name] = {
            "status": row["status"],
            "signed_routing_difference": row["signed_routing_difference"],
            "n_pairs_with_routing": row["n_pairs_with_routing"],
            "n_topic_token_matched_pairs": row["n_topic_token_matched_pairs"],
            "overlap": row.get("overlap"),
            "coverage": row.get("coverage"),
            "matching_attrition": row.get("matching_attrition"),
            "n_unmatched_records": row.get("n_unmatched_records"),
            "length_sensitivity": length_reports[name],
        }
    if computed.get("routing_status") == "routing_traces_not_available_locally":
        raise PreflightError("matching metadata cannot substitute for routing traces")
    return {
        "ok": True,
        "partition": "discovery_only",
        "n_contrasts": len(empirical),
        "contrasts": empirical,
        "routing_status": computed.get("routing_status"),
        "natural_contrast_sha256": computed.get("natural_contrast_sha256"),
        "matching_metadata_substituted": False,
        "length_sensitivity": length_reports,
        "source_manifest": str(manifest),
        "source_manifest_sha256": json.loads(manifest.read_text(encoding="utf-8")).get(
            "original_manifest_sha256"
        ),
    }
