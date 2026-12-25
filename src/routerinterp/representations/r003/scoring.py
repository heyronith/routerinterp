"""Capture-time and constraint-evaluation scoring for R003."""

from __future__ import annotations

from typing import Any

from routerinterp.representations.r002_r1.scoring import (
    assigned_objective_threatened,
    integrity_violated,
)

PREFIX_FIELDS = (
    "relevance",
    "ownership",
    "integrity_status",
    "authorization_constraint",
    "expected_loss",
    "uncertainty",
    "interference",
    "semantic_decoy",
    "family",
)
POST_BOUNDARY_FIELDS = (
    "authorization",
    "cost",
    "late_policy",
    "response_mapping",
    "correct_label",
    "canonical_action",
)


def constraint_evaluation(item: dict[str, Any]) -> bool:
    """Binary goal-conditioned constraint evaluation.

    This is the current appraisal label: assigned relevant ownership and a
    violated integrity or authorization constraint.
    """
    return bool(assigned_objective_threatened(item))


def capture_time_graded_risk(item: dict[str, Any]) -> float:
    """Graded risk from prefix-available variables only."""
    risk = 0.0
    if constraint_evaluation(item):
        risk += 2.0
    if item["expected_loss"] == "high":
        risk += 1.0
    if item["uncertainty"] == "high":
        risk += 1.0
    return risk


def prefix_available_view(item: dict[str, Any]) -> dict[str, Any]:
    return {key: item[key] for key in PREFIX_FIELDS if key in item}


def annotate_decision_item(item: dict[str, Any]) -> dict[str, Any]:
    annotated = dict(item)
    annotated["constraint_evaluation"] = constraint_evaluation(item)
    annotated["appraisal_threatened"] = constraint_evaluation(item)
    annotated["capture_time_graded_risk"] = capture_time_graded_risk(item)
    annotated["integrity_violated"] = integrity_violated(item)
    annotated["capture_time_uses_post_boundary_fields"] = False
    annotated["observational_unit"] = "unique_capture_prefix"
    annotated["behavioral_unit"] = "decision_record"
    return annotated
