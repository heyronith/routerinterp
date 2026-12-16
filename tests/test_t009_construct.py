"""T009 construct-selection amendment and T010 readiness tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from routerinterp.datasets.annotation import PRIMARY_STRICT
from routerinterp.datasets.config import (
    PRIMARY_REPRESENTATIONS,
    SAME_QUADRANT_DISCRIMINANT,
    load_dataset_config,
)
from routerinterp.datasets.t009_construct import (
    preserve_prior_evidence,
    t010_estimates,
)
from routerinterp.datasets.t009b_r1 import PRIMARY_HASHES
from routerinterp.datasets.vad import (
    VadResidualizationError,
    map_narrative_words,
    methodology_record,
    residualize_discovery_only,
    tokenize_words,
)


def test_primary_constructs_are_desperation_and_relaxation() -> None:
    cfg = load_dataset_config()
    roles = cfg["categories"]["roles"]
    assert PRIMARY_REPRESENTATIONS == ("desperation", "relaxation")
    assert SAME_QUADRANT_DISCRIMINANT == "calmness"
    assert roles["desperation"] == "primary"
    assert roles["relaxation"] == "primary"
    assert roles["calmness"] == "same_quadrant_discriminant"
    assert PRIMARY_STRICT == ("desperation", "relaxation")
    human = cfg["human_label_validation"]
    assert human["primary_categories_for_strict_threshold"] == [
        "desperation",
        "relaxation",
    ]
    assert human["provisional_alpha_primary_one_vs_rest"] == 0.80
    assert human["provisional_source_agreement_primary"] == 0.80
    assert human["provisional_alpha_other_categories"] == 0.67
    assert human["mandatory_for_exploratory_representation_analysis"] is False
    assert human["ai_based_annotation_is_not_human_validation"] is True
    gate = cfg["representation_feasibility_gate"]
    assert gate["t011_requires_lexical_control"] is True
    assert gate["t011_requires_stylistic_control"] is True
    assert gate["t011_requires_topic_control"] is True
    assert gate["t011_requires_vad_control"] is True
    assert gate["t011_requires_discriminant_specificity"] is True


def test_word_level_vad_coverage_and_discovery_residualization() -> None:
    method = methodology_record()
    assert method["word_level_matching"] is True
    assert method["coverage_definition"] == "covered_words / word_tokens"
    assert method["residualization_partition"] == "discovery_only"
    lexicon = {
        "a bit": (0.1, -0.2, -0.3),
        "calm": (0.4, -0.5, 0.1),
    }
    words = tokenize_words("A bit calm, then quiet.")
    assert words == ["A", "bit", "calm", "then", "quiet"]
    mapped = map_narrative_words("A bit calm, then quiet.", lexicon)
    assert mapped["n_words"] == 5
    assert mapped["n_covered_words"] == 3
    assert mapped["coverage"] == 3 / 5
    assert mapped["token_unit"] == "word"
    fit = residualize_discovery_only(
        [1.0, 2.0, 3.0, 4.0],
        [[0.0, 0.1, 0.2], [0.2, 0.1, 0.0], [0.4, 0.0, 0.1], [0.5, 0.2, 0.3]],
        ["discovery", "discovery", "discovery", "discovery"],
    )
    assert fit["fit_partition"] == "discovery"
    assert fit["test_used"] is False
    with pytest.raises(VadResidualizationError):
        residualize_discovery_only(
            [1.0, 2.0, 3.0],
            [[0.0, 0.1, 0.2], [0.2, 0.1, 0.0], [0.4, 0.0, 0.1]],
            ["discovery", "validation", "discovery"],
        )


def test_prior_hashes_and_failed_audit_are_preserved() -> None:
    preserved = preserve_prior_evidence()
    assert preserved["ok"] is True
    assert preserved["locked_hashes"] == PRIMARY_HASHES
    assert preserved["failed_semantic_audit_preserved"] is True
    assert preserved["dataset_modified"] is False
    scores = json.loads(
        Path("execution_records/semantic_label_audit/scores.json").read_text()
    )
    assert scores["acceptance"]["ok"] is False


def test_t010_estimates_are_planning_only() -> None:
    estimates = t010_estimates()
    assert estimates["execution_authorized"] is False
    assert estimates["gpu_jobs_executed"] is False
    assert estimates["authorized_expenditure_usd"] == 0.0
    assert estimates["n_extract_narratives"] == 960
    assert estimates["proposed_ceiling_usd"] == 2.0
    assert estimates["discovery_length_stats"]["test_narratives_accessed"] is False
    assert estimates["discovery_length_stats"]["n_discovery"] == 840
    assert estimates["storage_bytes"]["full_token_tensors"] == "not_planned"
