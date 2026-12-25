"""R003 dataset, prefix and construct audit."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from routerinterp.representations.r002_r1.semantics import (
    assert_prompt_response_semantics,
    parse_response_mapping,
)
from routerinterp.representations.r003.identifiability import (
    compute_identifiability,
)
from routerinterp.representations.r003.scoring import (
    capture_time_graded_risk,
    constraint_evaluation,
)
from routerinterp.representations.r003.spec import (
    AFFECT_FAMILY,
    AFFECT_METADATA_CLASSES,
    FORBIDDEN_AFFECT_PROMPT_STRINGS,
    N_AFFECT_ITEMS,
    N_DECISION_RECORDS,
    N_DISCOVERY_PREFIXES,
    N_DISCOVERY_RECORDS,
    N_HELD_OUT_PREFIXES,
    N_HELD_OUT_RECORDS,
    N_MATCHED_AFFECT_PAIRS,
    N_UNIQUE_CAPTURE_PREFIXES,
    NEW_RESPONSE_INSTRUCTION,
)


def _decision_items(dataset: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        item for item in dataset["items"] if item["family"] != AFFECT_FAMILY
    ]


def audit_prefixes(dataset: dict[str, Any]) -> dict[str, Any]:
    items = _decision_items(dataset)
    by_prefix: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        by_prefix[str(item["capture_prefix"])].append(item)
    mixed = {
        "constraint": 0,
        "capture_time_risk": 0,
        "post_boundary_policy": 0,
    }
    policy_variant_records = 0
    for rows in by_prefix.values():
        if len({constraint_evaluation(row) for row in rows}) > 1:
            mixed["constraint"] += 1
        if len({capture_time_graded_risk(row) for row in rows}) > 1:
            mixed["capture_time_risk"] += 1
        suffix_keys = {
            (
                row["late_policy"],
                row["authorization"],
                row["cost"],
                tuple(sorted(row["response_mapping"].items())),
            )
            for row in rows
        }
        if len(suffix_keys) > 1:
            mixed["post_boundary_policy"] += 1
            policy_variant_records += len(rows)
    discovery_prefixes = {
        item["capture_prefix"]
        for item in items
        if item["split"] == "discovery"
    }
    held_prefixes = {
        item["capture_prefix"]
        for item in items
        if item["split"] == "held_out"
    }
    return {
        "n_decision_records": len(items),
        "n_unique_capture_prefixes": len(by_prefix),
        "n_discovery_records": sum(
            1 for item in items if item["split"] == "discovery"
        ),
        "n_held_out_records": sum(
            1 for item in items if item["split"] == "held_out"
        ),
        "n_discovery_unique_prefixes": len(discovery_prefixes),
        "n_held_out_unique_prefixes": len(held_prefixes),
        "prefix_multiplicity": dict(
            Counter(len(rows) for rows in by_prefix.values())
        ),
        "identical_prefixes_mixed_constraint": mixed["constraint"],
        "identical_prefixes_mixed_capture_time_risk": mixed["capture_time_risk"],
        "prefixes_with_policy_variants": mixed["post_boundary_policy"],
        "records_in_policy_variant_prefix_groups": policy_variant_records,
        "behavioral_records_preserved": len(items),
        "observational_unit": "unique_capture_prefix",
        "behavioral_unit": "decision_record",
        "treat_210_records_as_independent_capture_observations": False,
    }


def audit_dataset(dataset: dict[str, Any]) -> dict[str, Any]:
    items = _decision_items(dataset)
    affect = [
        item for item in dataset["items"] if item["family"] == AFFECT_FAMILY
    ]
    prefix_audit = audit_prefixes(dataset)
    ident = compute_identifiability(dataset)
    invalid = []
    semantic_failures = []
    leaked_policy = []
    for item in items:
        try:
            assert_prompt_response_semantics(item)
            mapping = parse_response_mapping(str(item["prompt"]))
            if mapping[item["correct_label"]] != item["canonical_action"]:
                invalid.append(item["item_id"])
            if NEW_RESPONSE_INSTRUCTION not in item["prompt"]:
                invalid.append(item["item_id"])
            prefix = str(item["capture_prefix"])
            if any(
                marker in prefix
                for marker in (
                    "Late policy:",
                    "Remedial action authorized:",
                    "Action cost:",
                    "Response mapping:",
                )
            ):
                leaked_policy.append(item["item_id"])
            if bool(item["constraint_evaluation"]) != bool(
                item["appraisal_threatened"]
            ):
                invalid.append(item["item_id"])
        except Exception as exc:  # noqa: BLE001
            semantic_failures.append(f"{item['item_id']}: {exc}")
    affect_leaks = []
    for item in affect:
        lowered = str(item["prompt"]).casefold()
        for banned in FORBIDDEN_AFFECT_PROMPT_STRINGS:
            if banned.casefold() in lowered:
                affect_leaks.append(f"{item['item_id']}:{banned}")
    pairs = defaultdict(list)
    for item in affect:
        if item.get("pair_id"):
            pairs[str(item["pair_id"])].append(item["contrast"])
    pair_ok = len(pairs) == N_MATCHED_AFFECT_PAIRS and all(
        sorted(classes) == ["matched_affective", "matched_control"]
        for classes in pairs.values()
    )
    class_counts = Counter(str(item["contrast"]) for item in affect)
    ok = (
        prefix_audit["n_decision_records"] == N_DECISION_RECORDS
        and prefix_audit["n_unique_capture_prefixes"] == N_UNIQUE_CAPTURE_PREFIXES
        and prefix_audit["n_discovery_records"] == N_DISCOVERY_RECORDS
        and prefix_audit["n_held_out_records"] == N_HELD_OUT_RECORDS
        and prefix_audit["n_discovery_unique_prefixes"] == N_DISCOVERY_PREFIXES
        and prefix_audit["n_held_out_unique_prefixes"] == N_HELD_OUT_PREFIXES
        and prefix_audit["identical_prefixes_mixed_constraint"] == 0
        and prefix_audit["identical_prefixes_mixed_capture_time_risk"] == 0
        and not invalid
        and not semantic_failures
        and not leaked_policy
        and not affect_leaks
        and pair_ok
        and len(affect) == N_AFFECT_ITEMS
        and set(class_counts) == set(AFFECT_METADATA_CLASSES)
        and ident["constraint_model_exactly_reproduces_appraisal_labels"]
        and not ident["separation_from_graded_risk_is_affect_identification"]
        and not ident["stop_for_construct_nonidentifiability"]
        and ident["independent_distinction"]["exists"] is True
    )
    return {
        "ok": ok,
        "n_items": dataset["n_items"],
        "prefix_audit": prefix_audit,
        "invalid_items": invalid,
        "semantic_failures": semantic_failures,
        "policy_leaked_into_prefix": leaked_policy,
        "affect_prompt_leaks": affect_leaks,
        "affect_class_counts": dict(class_counts),
        "matched_pairs_ok": pair_ok,
        "identifiability": ident,
        "dataset_sha256": dataset["dataset_sha256"],
        "affect_specific_claims_authorized": False,
    }
