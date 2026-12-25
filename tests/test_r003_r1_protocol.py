"""R003-R1 independent identification lock. No forwards."""

from __future__ import annotations

import hashlib
import json

from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.r003_r1.audit import (
    audit_dataset,
    audit_rejected_r003,
)
from routerinterp.representations.r003_r1.budget import project_r004_workload
from routerinterp.representations.r003_r1.generate import generate_dataset
from routerinterp.representations.r003_r1.protocol import locked_protocol
from routerinterp.representations.r003_r1.spec import (
    R003_DATASET_FILE_SHA256,
    R004_ALLOCATION_USD,
)
from routerinterp.representations.r003_r1.tokenizer_audit import audit_tokenizer


def test_rejected_r003_fails_corrected_audit() -> None:
    root = repo_root()
    path = root / "execution_records/r003/dataset.json"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == R003_DATASET_FILE_SHA256
    rejected = json.loads(path.read_text(encoding="utf-8"))
    report = audit_rejected_r003(rejected)
    assert report["ok"] is False
    assert report["fails_corrected_audit"] is True
    assert report["label_order_aliased_with_condition"] is True
    assert report["danger_versus_routine_confound"] is True


def test_r003_r1_batteries_and_identifiability() -> None:
    dataset = generate_dataset()
    audit = audit_dataset(dataset)
    assert audit["ok"] is True
    ident = audit["identifiability"]
    assert ident["stop_for_construct_nonidentifiability"] is False
    assert ident["affect_not_inferred_from_constraint_labels"] is True
    assert ident["fear_calm_contrasts_at_both_hazard_levels"] is True
    assert ident["held_out_a_emotion_word_free"] is True
    a_items = [item for item in dataset["items"] if item["battery"] == "A"]
    assert all(item["uses_response_labels"] is False for item in a_items)


def test_r003_r1_tokenizer_geometry_and_protocol() -> None:
    dataset = generate_dataset()
    tokenizer = audit_tokenizer(dataset)
    assert tokenizer["ok"] is True
    protocol = locked_protocol()
    assert protocol["identification"]["rank"] == 1
    assert protocol["causal_geometry"][
        "separate_unperturbed_behavior_forbidden"
    ] is True
    assert protocol["gates"]["nonsignificance_is_not_dissociation"] is True
    budget = project_r004_workload(dataset)
    assert budget["fits_r004_allocation"] is True
    assert budget["maximum_allocation_usd"] == R004_ALLOCATION_USD
    assert budget["authorizes_spend"] is False
