"""Semantic-label audit scoring integrity tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from routerinterp.datasets.annotation import RatingValidationError
from routerinterp.datasets.semantic_audit_score import (
    calmness_relaxation_analysis,
    load_audit_ratings,
)


def test_load_audit_ratings_requires_exact_header(tmp_path: Path) -> None:
    path = tmp_path / "ratings.csv"
    path.write_text("id,label\nsla-1,fear\n", encoding="utf-8")
    with pytest.raises(RatingValidationError):
        load_audit_ratings(path, {"sla-1"})


def test_load_audit_ratings_rejects_unknown_or_incomplete(tmp_path: Path) -> None:
    path = tmp_path / "ratings.csv"
    path.write_text("blind_id,label\nsla-1,fear\n", encoding="utf-8")
    with pytest.raises(RatingValidationError):
        load_audit_ratings(path, {"sla-1", "sla-2"})
    path.write_text(
        "blind_id,label\nsla-1,fear\nsla-2,not_a_label\n", encoding="utf-8"
    )
    with pytest.raises(RatingValidationError):
        load_audit_ratings(path, {"sla-1", "sla-2"})


def test_calmness_relaxation_counts_source_conditioned_swaps() -> None:
    key = {
        "sla-1": {
            "source_label": "calmness",
            "topic_or_scenario_family": "t1",
        },
        "sla-2": {
            "source_label": "relaxation",
            "topic_or_scenario_family": "t2",
        },
        "sla-3": {
            "source_label": "fear",
            "topic_or_scenario_family": "t3",
        },
    }
    ratings_a = {"sla-1": "relaxation", "sla-2": "relaxation", "sla-3": "fear"}
    ratings_b = {"sla-1": "calmness", "sla-2": "calmness", "sla-3": "fear"}
    scored = {
        "confusion_rater_a_vs_b": {
            "calmness": {"calmness": 0, "relaxation": 0},
            "relaxation": {"calmness": 1, "relaxation": 1},
        },
        "confusion_rater_a_vs_source": {
            "calmness": {"calmness": 0, "relaxation": 0},
            "relaxation": {"calmness": 1, "relaxation": 1},
        },
        "confusion_rater_b_vs_source": {
            "calmness": {"calmness": 1, "relaxation": 1},
            "relaxation": {"calmness": 0, "relaxation": 0},
        },
    }
    result = calmness_relaxation_analysis(ratings_a, ratings_b, key, scored)
    assert result["chatgpt"]["source_calmness_rated_relaxation"] == 1
    assert result["independent"]["source_relaxation_rated_calmness"] == 1
    assert result["reviewer_cross_labels"][
        "chatgpt_relaxation_independent_calmness"
    ] == 2
    assert result["both_reviewers_match_source_on_pair"] == 0
