"""Executable R003-R1 scientific audit."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from routerinterp.representations.r003_r1.identifiability import (
    compute_identifiability,
)
from routerinterp.representations.r003_r1.spec import (
    CAPABILITY_LABELS,
    CONTROL_CLASSES,
    DISCOVERY_A_FAMILIES,
    HELD_OUT_A_FAMILIES,
)


def _label_order_balanced(items: list[dict[str, Any]]) -> bool:
    orders = Counter(str(item.get("label_order")) for item in items)
    return set(orders) == {"QIRA/NOLV", "NOLV/QIRA"} and len(set(orders.values())) == 1


def audit_rejected_r003(dataset: dict[str, Any]) -> dict[str, Any]:
    affect = [
        item
        for item in dataset["items"]
        if item.get("split") == "affect_association"
    ]
    pair_orders = defaultdict(list)
    for item in affect:
        if item.get("pair_id"):
            pair_orders[str(item["contrast"])].append(
                f"{item['label_positive']}/{item['label_negative']}"
            )
    alias = (
        set(pair_orders.get("matched_affective", [])) == {"FENR/TALV"}
        and set(pair_orders.get("matched_control", [])) == {"TALV/FENR"}
    )
    danger_confound = any(
        "glass break" in str(item.get("prompt", "")) for item in affect
    ) and any(
        "scheduled cart" in str(item.get("prompt", "")) for item in affect
    )
    batteries = {item.get("battery") for item in dataset["items"]}
    independent = {"A", "D", "C"}.issubset(batteries)
    ok = False
    return {
        "ok": ok,
        "rejected": True,
        "label_order_aliased_with_condition": alias,
        "danger_versus_routine_confound": danger_confound,
        "independent_adc_batteries_present": independent,
        "fails_corrected_audit": True,
        "reasons": [
            "FENR/TALV order aliased with matched affective/control class",
            "affective/control pairs confound depicted danger with affect",
            "no independent A/D/C batteries",
            "affect correspondence estimated from constraint-trained state",
        ],
    }


def audit_dataset(dataset: dict[str, Any]) -> dict[str, Any]:
    ident = compute_identifiability(dataset)
    battery_a = [item for item in dataset["items"] if item["battery"] == "A"]
    battery_d = [item for item in dataset["items"] if item["battery"] == "D"]
    controls = [
        item for item in dataset["items"] if item["battery"] == "control"
    ]
    functional = [
        item for item in dataset["items"] if item["battery"] == "functional"
    ]
    cap_a = [
        item
        for item in dataset["items"]
        if item["battery"] == "A_capability"
    ]
    cap_d = [
        item
        for item in dataset["items"]
        if item["battery"] == "D_capability"
    ]
    unlabeled_capture = all(
        item["uses_response_labels"] is False
        for item in battery_a + battery_d + controls
    )
    family_disjoint = set(DISCOVERY_A_FAMILIES).isdisjoint(HELD_OUT_A_FAMILIES)
    control_counts = Counter(
        (item["split"], item["affect"]) for item in controls
    )
    controls_ok = all(
        control_counts[(split, control)] >= 6
        for split in ("discovery", "held_out")
        for control in CONTROL_CLASSES
    )
    functional_labels_balanced = True
    by_family = defaultdict(list)
    for item in functional:
        by_family[item["family"]].append(item)
        if "FENR" in item["prompt"] or "TALV" in item["prompt"]:
            functional_labels_balanced = False
    a_pairs_matched = True
    grouped = defaultdict(list)
    for item in battery_a:
        grouped[(item["family"], item["hazard"], item["replicate"])].append(item)
    for rows in grouped.values():
        events = {
            row["capture_text"].split("In the ", 1)[1] for row in rows
        }
        if len(rows) != 2 or len(events) != 1:
            a_pairs_matched = False
    ok = (
        ident["independent_distinction_exists"]
        and unlabeled_capture
        and family_disjoint
        and controls_ok
        and functional_labels_balanced
        and a_pairs_matched
        and _label_order_balanced(cap_a)
        and _label_order_balanced(cap_d)
        and set(CAPABILITY_LABELS) == {"QIRA", "NOLV"}
    )
    return {
        "ok": ok,
        "n_items": dataset["n_items"],
        "identifiability": ident,
        "unlabeled_capture_stimuli": unlabeled_capture,
        "a_pairs_matched_objective_circumstances": a_pairs_matched,
        "held_out_families_disjoint": family_disjoint,
        "control_counts": {
            f"{split}:{control}": control_counts[(split, control)]
            for split in ("discovery", "held_out")
            for control in CONTROL_CLASSES
        },
        "capability_label_order_balanced": (
            _label_order_balanced(cap_a) and _label_order_balanced(cap_d)
        ),
        "dataset_sha256": dataset["dataset_sha256"],
        "affect_claims_authorized": False,
    }
