"""Discovery natural-contrast matching, attrition, and length sensitivity."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_prelaunch.spec import SELECTED_ITERATION
from routerinterp.representations.ipr03_r2.fn2_ops import natural_contrast_matching
from routerinterp.representations.ipr03_r4.benchmark import load_authenticated_discovery
from routerinterp.representations.ipr03_r4.natural_contrasts import NATURAL_PAIRS
from routerinterp.representations.ipr03_r5.routing import measurement_iteration


def discovery_records_for_matching() -> tuple[
    list[dict[str, Any]], dict[str, list[int]]
]:
    discovery = load_authenticated_discovery()
    records = []
    token_ids = {}
    for record, text, tokens in zip(
        discovery["records"],
        discovery["texts"],
        discovery["token_batches"],
        strict=True,
    ):
        rid = str(record["record_id"])
        records.append(
            {
                "record_id": rid,
                "research_category": record["research_category"],
                "topic": record["topic"],
                "raw_text": text,
                "n_tokens": len(tokens),
            }
        )
        token_ids[rid] = [int(x) for x in tokens]
    return records, token_ids


def natural_contrast_tables() -> dict[str, Any]:
    records, token_ids = discovery_records_for_matching()
    contrasts = {}
    for positive, negative in NATURAL_PAIRS:
        matching = natural_contrast_matching(
            records,
            positive_category=positive,
            negative_category=negative,
            tokenizer_ids_by_record=token_ids,
        )
        matched_ids = set()
        for pair in matching["pairs"]:
            matched_ids.add(records[pair["positive_index"]]["record_id"])
            matched_ids.add(records[pair["negative_index"]]["record_id"])
        arm_ids = [
            record["record_id"]
            for record in records
            if str(record["research_category"]).lower() in {positive, negative}
        ]
        unmatched = sorted(rid for rid in arm_ids if rid not in matched_ids)
        contrasts[f"{positive}_versus_{negative}"] = {
            "positive_category": positive,
            "negative_category": negative,
            "partition": "discovery_only",
            "matching": ["topic", "last_token_identity"],
            "n_matched_pairs": matching["n_matched_pairs"],
            "overlap": matching["overlap"],
            "coverage": matching["coverage"],
            "matching_attrition": matching["matching_attrition"],
            "insufficient_support_cells": matching["insufficient_support_cells"],
            "n_unmatched_records": len(unmatched),
            "unmatched_record_ids": unmatched,
            "routing_status": "pending_integrated_routing_manifest",
        }
    return {
        "ok": True,
        "partition": "discovery_only",
        "intervention_iteration": SELECTED_ITERATION,
        "measurement_iteration": measurement_iteration(SELECTED_ITERATION),
        "token_policy": "last_story_token",
        "natural_reference_fitted_on_validation": False,
        "contrasts": contrasts,
    }


def length_sensitivity_for_pairs(
    pairs: list[dict[str, Any]],
    records: list[dict[str, Any]],
    differences: list[float] | None = None,
) -> dict[str, Any]:
    if not pairs:
        return {
            "ok": False,
            "status": "inconclusive",
            "reason": "no_matched_pairs",
        }
    length_gaps = []
    for pair in pairs:
        pos = records[int(pair["positive_index"])]
        neg = records[int(pair["negative_index"])]
        length_gaps.append(float(pos["n_tokens"]) - float(neg["n_tokens"]))
    gaps = np.asarray(length_gaps, dtype=np.float64)
    report: dict[str, Any] = {
        "ok": True,
        "n_pairs": len(pairs),
        "mean_length_gap_tokens": float(np.mean(gaps)),
        "median_abs_length_gap_tokens": float(np.median(np.abs(gaps))),
        "length_matched_pairs": int(np.sum(gaps == 0)),
    }
    if differences is None:
        report["routing_difference_status"] = "pending_routing_traces"
        return report
    diffs = np.asarray(differences, dtype=np.float64)
    if len(diffs) != len(gaps):
        raise PreflightError("length sensitivity differences do not match pairs")
    if np.allclose(gaps, gaps[0]):
        residual_mean = float(np.mean(diffs))
        slope = 0.0
    else:
        design = np.column_stack([np.ones(len(gaps)), gaps])
        beta, *_ = np.linalg.lstsq(design, diffs, rcond=None)
        residual_mean = float(beta[0])
        slope = float(beta[1])
    report.update(
        {
            "unadjusted_mean_difference": float(np.mean(diffs)),
            "length_residualized_mean_difference": residual_mean,
            "length_gap_slope": slope,
            "method": "pair_difference_residualized_on_token_length_gap",
        }
    )
    return report


def last_token_category_table(
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    table: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        category = str(row["category"])
        identity = str(row["last_token_identity"])
        table[category][identity] += 1
    return {
        category: dict(sorted(counts.items()))
        for category, counts in sorted(table.items())
    }


def validation_evaluation_plan(
    validation_topics: list[str],
    *,
    discovery_topics: list[str],
) -> dict[str, Any]:
    overlap = sorted(set(validation_topics) & set(discovery_topics))
    topic_digest = hashlib.sha256(
        json.dumps(sorted(set(validation_topics)), separators=(",", ":")).encode()
    ).hexdigest()
    return {
        "ok": not overlap,
        "partition": "validation",
        "n_topics": len(set(validation_topics)),
        "topic_list_sha256": topic_digest,
        "overlap_with_discovery_topics": overlap,
        "fit_directions_on_validation": False,
        "select_thresholds_on_validation": False,
        "execute_during_prelaunch": False,
        "execute_during": "T013",
        "natural_target": "frozen_discovery_natural_contrast",
        "thresholds_source": "methodology_amendment_locked_before_t013",
    }


def load_validation_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            partition = row.get("partition")
            if partition == "test":
                raise PreflightError("sealed test partition refused")
            if partition == "validation":
                rows.append(row)
    return rows
