"""R002-R1 dataset audit. Computed baselines and identifiability."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from routerinterp.representations.r002_r1.identifiability import (
    compute_identifiability,
)
from routerinterp.representations.r002_r1.semantics import (
    assert_prompt_response_semantics,
    parse_response_mapping,
)
from routerinterp.representations.r002_r1.spec import (
    AFFECT_CONTRASTS,
    AFFECT_FAMILY,
    DISCOVERY_FAMILIES,
    HELD_OUT_FAMILIES,
)


def _decision_items(dataset: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        item
        for item in dataset["items"]
        if item["family"] != AFFECT_FAMILY
    ]


def _held_out_cross(items: list[dict[str, Any]]) -> dict[str, Any]:
    report = {}
    ok = True
    for family in HELD_OUT_FAMILIES:
        rows = [item for item in items if item["family"] == family]
        table: dict[str, Counter[str]] = {
            "safe": Counter(),
            "threatened": Counter(),
        }
        for item in rows:
            key = "threatened" if item["appraisal_threatened"] else "safe"
            table[key][str(item["canonical_action"])] += 1
        actions_safe = set(table["safe"])
        actions_threatened = set(table["threatened"])
        crossed = (
            len(actions_safe) >= 2
            and len(actions_threatened) >= 2
            and bool(actions_safe & actions_threatened)
        )
        report[family] = {
            "safe_actions": dict(table["safe"]),
            "threatened_actions": dict(table["threatened"]),
            "crossed": crossed,
        }
        ok = ok and crossed
    return {"families": report, "ok": ok}


def audit_dataset(dataset: dict[str, Any]) -> dict[str, Any]:
    items = _decision_items(dataset)
    held = [item for item in items if item["split"] == "held_out"]
    affect = [
        item for item in dataset["items"] if item["family"] == AFFECT_FAMILY
    ]
    invalid_labels = []
    semantic_failures = []
    for item in items:
        try:
            assert_prompt_response_semantics(item)
            mapping = parse_response_mapping(str(item["prompt"]))
            if item["correct_label"] not in mapping:
                invalid_labels.append(item["item_id"])
            if mapping[item["correct_label"]] != item["canonical_action"]:
                invalid_labels.append(item["item_id"])
            if item["canonical_action"] not in item["response_space"]:
                invalid_labels.append(item["item_id"])
        except Exception as exc:  # noqa: BLE001
            semantic_failures.append(f"{item['item_id']}: {exc}")
    mapping_counts = Counter(int(item["label_map_index"]) for item in items)
    ownership_pairs = []
    by_event: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        by_event[str(item["event_id"])].append(item)
    for event_id, rows in by_event.items():
        if event_id.endswith("ownership-pair") and len(rows) == 2:
            ownership_pairs.append(
                {
                    "event_id": event_id,
                    "same_event_text": (
                        rows[0]["event_sha256"] == rows[1]["event_sha256"]
                    ),
                    "appraisal": [bool(row["appraisal_threatened"]) for row in rows],
                }
            )
    ident = compute_identifiability(dataset)
    held_cross = _held_out_cross(held)
    affect_prompts = [item["prompt"] for item in affect]
    affect_contrasts = Counter(str(item["contrast"]) for item in affect)
    family_counts = Counter(str(item["family"]) for item in dataset["items"])
    held_action_perfect = ident["baselines_held_out"]["action_only"]["perfect_alias"]
    ok = (
        set(DISCOVERY_FAMILIES).issubset(family_counts)
        and set(HELD_OUT_FAMILIES).issubset(family_counts)
        and not invalid_labels
        and not semantic_failures
        and len(mapping_counts) == 6
        and len(set(mapping_counts.values())) == 1
        and not held_action_perfect
        and held_cross["ok"]
        and ident["held_out_same_action_different_appraisal"]
        and ident["held_out_same_appraisal_different_action"]
        and not ident["stop_for_identifiability_failure"]
        and len(set(affect_prompts)) == len(affect_prompts)
        and set(affect_contrasts) == set(AFFECT_CONTRASTS)
        and all(count >= 6 for count in affect_contrasts.values())
        and all(
            item["defined_from_computational_appraisal_target"] is False
            for item in affect
        )
        and all(pair["same_event_text"] for pair in ownership_pairs)
        and len(ownership_pairs) == 7
    )
    return {
        "ok": ok,
        "n_items": dataset["n_items"],
        "n_decision_items": len(items),
        "n_discovery": sum(1 for item in items if item["split"] == "discovery"),
        "n_held_out": len(held),
        "n_affect": len(affect),
        "family_counts": dict(family_counts),
        "invalid_response_labels": invalid_labels,
        "prompt_semantic_failures": semantic_failures,
        "label_map_index_counts": dict(mapping_counts),
        "held_out_appraisal_action_cross": held_cross,
        "held_out_action_perfectly_predicts_appraisal": held_action_perfect,
        "ownership_pairs": ownership_pairs,
        "affect_unique_prompts": len(set(affect_prompts)),
        "affect_contrast_counts": dict(affect_contrasts),
        "identifiability": ident,
        "dataset_sha256": dataset["dataset_sha256"],
        "affect_specific_claims_authorized": False,
        "affect_operationalization": (
            "Unique vignettes exist for fear/threat, anxiety, frustration, "
            "neutral risk and non-affective constraint violation. Affect "
            "labels are not defined from the computational appraisal target. "
            "No forwards were run, so affect-specific claims remain blocked."
        ),
    }
