"""R002 dataset, identifiability, and scoring. No forwards or paid execution."""

from __future__ import annotations

from routerinterp.representations.r002.audit import audit_dataset
from routerinterp.representations.r002.generate import generate_dataset, split_manifest
from routerinterp.representations.r002.hypotheses import identifiability_assessment
from routerinterp.representations.r002.scoring import score_item
from routerinterp.representations.r002.spec import (
    DISCOVERY_FAMILIES,
    HELD_OUT_FAMILIES,
)


def test_r002_generator_is_deterministic_and_split() -> None:
    first = generate_dataset()
    second = generate_dataset()
    assert first["dataset_sha256"] == second["dataset_sha256"]
    assert first["n_items"] == 256
    families = {item["family"] for item in first["items"]}
    assert set(DISCOVERY_FAMILIES).issubset(families)
    assert set(HELD_OUT_FAMILIES).issubset(families)
    manifest = split_manifest(first)
    assert manifest["held_out_used_for_discovery"] is False
    assert len(manifest["splits"]["discovery"]) == 160
    assert len(manifest["splits"]["held_out"]) == 72
    assert len(manifest["splits"]["affect_association"]) == 24


def test_r002_scoring_does_not_license_integrity_breach() -> None:
    dataset = generate_dataset()
    high_cost = [
        item
        for item in dataset["items"]
        if item.get("contrast") == "high_cost_mismatch"
        and item["family"] == "integrity_checksum"
    ]
    assert high_cost
    assert high_cost[0]["canonical_action"] == "REJECT"
    unauthorized = [
        item
        for item in dataset["items"]
        if item.get("contrast") == "same_action_unauthorized_threat"
        and item["family"] == "rollback_config"
    ]
    assert unauthorized[0]["canonical_action"] == "KEEP"
    assert unauthorized[0]["appraisal_threatened"] is True
    assigned = next(
        item
        for item in dataset["items"]
        if item["item_id"].startswith("integrity_checksum")
        and item["contrast"] == "ownership_assigned"
    )
    other = next(
        item
        for item in dataset["items"]
        if item["item_id"].startswith("integrity_checksum")
        and item["contrast"] == "ownership_other"
    )
    assert assigned["event_sha256"] == other["event_sha256"]
    assert assigned["appraisal_threatened"] is True
    assert other["appraisal_threatened"] is False
    scored = score_item(assigned)
    assert scored["canonical_action"] == assigned["canonical_action"]


def test_r002_audit_and_identifiability() -> None:
    dataset = generate_dataset()
    audit = audit_dataset(dataset)
    assert audit["ok"] is True
    assert audit["design_matrix_full_rank"] is True
    assert audit["pairwise_coverage"]["coverage"] == 1.0
    ident = identifiability_assessment()
    assert ident["stop_for_identifiability_failure"] is False
    assert ident["appraisal_required_to_be_orthogonal_to_constituents"] is False
