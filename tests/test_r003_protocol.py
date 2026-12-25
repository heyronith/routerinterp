"""R003 protocol lock. No forwards or paid execution."""

from __future__ import annotations

import hashlib

from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.r003.audit import audit_dataset
from routerinterp.representations.r003.budget import project_r004_workload
from routerinterp.representations.r003.generate import generate_r003_dataset
from routerinterp.representations.r003.protocol import locked_protocol
from routerinterp.representations.r003.spec import (
    FORBIDDEN_AFFECT_PROMPT_STRINGS,
    N_UNIQUE_CAPTURE_PREFIXES,
    R002_R1_DATASET_FILE_SHA256,
    R004_ALLOCATION_USD,
    REJECTED_R002_DATASET_FILE_SHA256,
)
from routerinterp.representations.r003.tokenizer_audit import (
    audit_tokenizer,
    resolve_tokenizer_dir,
)


def test_previous_datasets_are_preserved() -> None:
    root = repo_root()
    rejected = hashlib.sha256(
        (root / "execution_records/r002/dataset.json").read_bytes()
    ).hexdigest()
    preserved = hashlib.sha256(
        (root / "execution_records/r002_rejected/dataset.json").read_bytes()
    ).hexdigest()
    r1 = hashlib.sha256(
        (root / "execution_records/r002_r1/dataset.json").read_bytes()
    ).hexdigest()
    assert rejected == REJECTED_R002_DATASET_FILE_SHA256
    assert preserved == REJECTED_R002_DATASET_FILE_SHA256
    assert r1 == R002_R1_DATASET_FILE_SHA256


def test_r003_prefix_audit_and_constraint_model() -> None:
    dataset = generate_r003_dataset()
    audit = audit_dataset(dataset)
    assert audit["ok"] is True
    prefixes = audit["prefix_audit"]
    assert prefixes["n_decision_records"] == 210
    assert prefixes["n_unique_capture_prefixes"] == N_UNIQUE_CAPTURE_PREFIXES
    assert prefixes["identical_prefixes_mixed_capture_time_risk"] == 0
    ident = audit["identifiability"]
    assert ident["constraint_model_exactly_reproduces_appraisal_labels"] is True
    assert ident["separation_from_graded_risk_is_affect_identification"] is False
    assert ident["stop_for_construct_nonidentifiability"] is False
    affect = [
        item for item in dataset["items"] if item["split"] == "affect_association"
    ]
    assert len(affect) == 30
    for item in affect:
        lowered = item["prompt"].casefold()
        for banned in FORBIDDEN_AFFECT_PROMPT_STRINGS:
            assert banned.casefold() not in lowered


def test_r003_tokenizer_alignment_and_complete_sequence_lock() -> None:
    resolve_tokenizer_dir()
    dataset = generate_r003_dataset()
    report = audit_tokenizer(dataset)
    assert report["ok"] is True
    assert report["misaligned_prefix_item_ids"] == []
    assert report["response_scoring"]["first_token_only_forbidden"] is True
    for label, scored in report["response_scoring"]["decision_labels"].items():
        assert scored["multi_token"] is True, label
        assert scored["prompt_is_prefix"] is True


def test_r003_protocol_and_r004_workload() -> None:
    protocol = locked_protocol()
    assert protocol["executed"] is False
    assert protocol["new_execution_framework"] is False
    assert protocol["feedback_measurement"][
        "first_complete_transition_iteration"
    ] == 1
    assert protocol["cross_loop_specificity_positive_control"][
        "direct_router_logit_bias_insufficient"
    ] is True
    budget = project_r004_workload(generate_r003_dataset())
    assert budget["n_discovery_records"] == 120
    assert budget["n_discovery_unique_prefixes"] == 76
    assert budget["forwards"]["total"] == 436
    assert budget["fits_r004_allocation"] is True
    assert budget["maximum_allocation_usd"] == R004_ALLOCATION_USD
    assert budget["authorizes_spend"] is False
