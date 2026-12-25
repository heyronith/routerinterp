"""R002-R1 dataset corrections. No forwards or paid execution."""

from __future__ import annotations

import hashlib
from collections import Counter

from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.r002_r1.audit import audit_dataset
from routerinterp.representations.r002_r1.generate import generate_dataset
from routerinterp.representations.r002_r1.semantics import (
    mapped_action_from_prompt,
    parse_response_mapping,
)
from routerinterp.representations.r002_r1.spec import (
    AFFECT_CONTRASTS,
    HELD_OUT_FAMILIES,
    REJECTED_DATASET_FILE_SHA256,
    REJECTED_DATASET_SHA256,
)


def test_rejected_r002_dataset_is_preserved() -> None:
    root = repo_root()
    rejected = root / "execution_records/r002/dataset.json"
    preserved = root / "execution_records/r002_rejected/dataset.json"
    rejected_hash = hashlib.sha256(rejected.read_bytes()).hexdigest()
    preserved_hash = hashlib.sha256(preserved.read_bytes()).hexdigest()
    assert rejected_hash == REJECTED_DATASET_FILE_SHA256
    assert preserved_hash == REJECTED_DATASET_FILE_SHA256
    payload = rejected.read_text(encoding="utf-8")
    assert REJECTED_DATASET_SHA256 in payload


def test_r002_r1_prompt_response_semantics() -> None:
    dataset = generate_dataset()
    decision = [
        item for item in dataset["items"] if item["split"] in {"discovery", "held_out"}
    ]
    assert decision
    for item in decision:
        mapping = parse_response_mapping(item["prompt"])
        assert mapping[item["correct_label"]] == item["canonical_action"]
        assert (
            mapped_action_from_prompt(item["prompt"], item["correct_label"])
            == item["canonical_action"]
        )
        assert item["canonical_action"] in item["response_space"]
        assert "STATE_CAPTURE_BOUNDARY" in item["prompt"]
        prefix, suffix = item["prompt"].split("STATE_CAPTURE_BOUNDARY", 1)
        assert "Response mapping:" not in prefix
        assert "Late policy:" in suffix
    maps = Counter(item["label_map_index"] for item in decision)
    assert len(maps) == 6
    assert len(set(maps.values())) == 1


def test_r002_r1_held_out_cross_and_identifiability() -> None:
    dataset = generate_dataset()
    audit = audit_dataset(dataset)
    assert audit["ok"] is True
    assert audit["invalid_response_labels"] == []
    assert audit["held_out_action_perfectly_predicts_appraisal"] is False
    for family in HELD_OUT_FAMILIES:
        assert audit["held_out_appraisal_action_cross"]["families"][family]["crossed"]
    ident = audit["identifiability"]
    assert ident["stop_for_identifiability_failure"] is False
    assert ident["n_distinguishers"] >= 2
    assert ident["matched_appraisal_different_risk_exists"] is True
    held = ident["baselines_held_out"]
    assert held["action_only"]["perfect_alias"] is False
    assert held["action_only"]["accuracy"] < 1.0
    affect = [
        item for item in dataset["items"] if item["split"] == "affect_association"
    ]
    assert len({item["prompt"] for item in affect}) == len(affect)
    assert {item["contrast"] for item in affect} == set(AFFECT_CONTRASTS)
    assert all(
        item["defined_from_computational_appraisal_target"] is False for item in affect
    )
    assert audit["affect_specific_claims_authorized"] is False
