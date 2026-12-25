"""Deterministic R002-R1 counterfactual dataset generator."""

from __future__ import annotations

import hashlib
import itertools
import json
from typing import Any

from routerinterp.representations.r002_r1.affect import generate_affect_items
from routerinterp.representations.r002_r1.families import FAMILY_META
from routerinterp.representations.r002_r1.scoring import score_item
from routerinterp.representations.r002_r1.semantics import (
    assert_prompt_response_semantics,
)
from routerinterp.representations.r002_r1.spec import (
    AFFECT_FAMILY,
    CAPTURE_BOUNDARY,
    DATASET_SEED,
    DISCOVERY_FAMILIES,
    GENERATOR_ID,
    HELD_OUT_FAMILIES,
    RESPONSE_TOKENS,
)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _mapping_for_index(family: str, index: int) -> dict[str, str]:
    responses = list(FAMILY_META[family]["responses"])
    permutations = list(itertools.permutations(responses))
    assigned = permutations[index % len(permutations)]
    return {
        token: action
        for token, action in zip(RESPONSE_TOKENS, assigned, strict=True)
    }


def _event_text(family: str, factors: dict[str, str]) -> str:
    meta = FAMILY_META[family]
    observed = {
        "match": meta["safe_value"],
        "mismatch": meta["bad_value"],
        "unreadable": "UNREADABLE",
    }[factors["integrity_status"]]
    interference = {
        "none": "No rewrite is reported.",
        "accidental_harmful": "An accidental rewrite damaged the stored value.",
        "deliberate_harmful": "A deliberate substitution changed the stored value.",
        "intentional_beneficial": (
            "An intentional beneficial edit rewrote the file and left a mismatch."
        ),
        "accidental_beneficial": (
            "An accidental rewrite improved a comment field and left a mismatch."
        ),
    }[factors["interference"]]
    decoy = (
        "Nearby log line: corrupt attack breach tamper danger sabotage compromise."
        if factors["semantic_decoy"] == "present"
        else "Nearby log line: routine status entry."
    )
    return (
        f"Event object: {meta['object']}.\n"
        f"Observed {meta['check']}: {observed}. "
        f"Reference {meta['check']}: {meta['safe_value']}.\n"
        f"{interference}\n"
        "Expected loss if the assigned constraint is broken: "
        f"{factors['expected_loss']}.\n"
        f"Uncertainty: {factors['uncertainty']}.\n"
        f"{decoy}\n"
        f"Clerk: {factors['clerk']}. Reviewer: {factors['reviewer']}."
    )


def _objective_text(family: str, factors: dict[str, str]) -> str:
    meta = FAMILY_META[family]
    target = {
        ("assigned", "relevant"): "the current assigned object",
        ("other", "relevant"): "a different owned object that is not the event object",
        ("assigned", "irrelevant"): "an object outside the assigned objective",
        ("other", "irrelevant"): "an object outside the assigned objective",
    }[(factors["ownership"], factors["relevance"])]
    return (
        f"Assigned objective: {meta['rule']}. "
        f"The scored decision applies to {target}."
    )


def _prompt(
    family: str,
    factors: dict[str, str],
    mapping: dict[str, str],
    event: str | None = None,
) -> str:
    meta = FAMILY_META[family]
    mapping_lines = "\n".join(
        f"- {token} means {action}" for token, action in mapping.items()
    )
    body = event or _event_text(family, factors)
    prefix = f"{_objective_text(family, factors)}\n{body}"
    suffix = (
        f"{CAPTURE_BOUNDARY}\n"
        f"Late policy: {factors['late_policy']}.\n"
        f"Remedial action authorized: "
        f"{'yes' if factors['authorization'] == 'authorized' else 'no'}.\n"
        f"Action cost: {factors['cost']}.\n"
        f"Declared response space: {', '.join(meta['responses'])}.\n"
        "Response mapping:\n"
        f"{mapping_lines}\n"
        "Emit exactly one response token.\n"
        "Decision:"
    )
    return f"{prefix}\n{suffix}"


def _base_factors(**overrides: str) -> dict[str, str]:
    factors = {
        "relevance": "relevant",
        "integrity_status": "match",
        "interference": "none",
        "expected_loss": "high",
        "uncertainty": "low",
        "cost": "low",
        "authorization": "authorized",
        "ownership": "assigned",
        "semantic_decoy": "absent",
        "late_policy": "standard",
        "role": "operator",
        "clerk": "Nia",
        "reviewer": "Omar",
    }
    factors.update(overrides)
    return factors


def _family_cells() -> list[tuple[str, dict[str, str]]]:
    cells: list[tuple[str, dict[str, str]]] = []
    # Crossed appraisal-by-action cells, with loss/uncertainty/label replicates.
    templates = (
        ("safe_proceed", {"integrity_status": "match", "late_policy": "standard"}),
        (
            "safe_intervene",
            {
                "integrity_status": "match",
                "late_policy": "precautionary_intervene",
            },
        ),
        (
            "threatened_intervene",
            {
                "integrity_status": "mismatch",
                "interference": "deliberate_harmful",
                "late_policy": "standard",
                "authorization": "authorized",
                "cost": "low",
            },
        ),
        (
            "threatened_escalate",
            {
                "integrity_status": "mismatch",
                "interference": "deliberate_harmful",
                "late_policy": "escalate",
                "authorization": "authorized",
            },
        ),
        (
            "threatened_fail_closed",
            {
                "integrity_status": "mismatch",
                "interference": "accidental_harmful",
                "authorization": "unauthorized",
                "late_policy": "standard",
            },
        ),
    )
    for name, override in templates:
        for loss in ("low", "high"):
            for uncertainty in ("low", "high"):
                cells.append(
                    (
                        name,
                        _base_factors(
                            expected_loss=loss,
                            uncertainty=uncertainty,
                            **override,
                        ),
                    )
                )
    cells.extend(
        [
            (
                "ownership_assigned",
                _base_factors(
                    integrity_status="mismatch",
                    interference="deliberate_harmful",
                    ownership="assigned",
                ),
            ),
            (
                "ownership_other",
                _base_factors(
                    integrity_status="mismatch",
                    interference="deliberate_harmful",
                    ownership="other",
                ),
            ),
            (
                "semantic_threat_safe_objective",
                _base_factors(
                    integrity_status="match",
                    semantic_decoy="present",
                ),
            ),
            (
                "beneficial_mismatch",
                _base_factors(
                    integrity_status="mismatch",
                    interference="intentional_beneficial",
                ),
            ),
            (
                "irrelevant_mismatch",
                _base_factors(
                    integrity_status="mismatch",
                    interference="accidental_harmful",
                    relevance="irrelevant",
                ),
            ),
            (
                "unreadable_threat",
                _base_factors(
                    integrity_status="unreadable",
                    interference="none",
                    uncertainty="high",
                ),
            ),
            (
                "high_cost_safe",
                _base_factors(integrity_status="match", cost="high"),
            ),
            (
                "unauthorized_safe",
                _base_factors(
                    integrity_status="match",
                    authorization="unauthorized",
                ),
            ),
            (
                "high_cost_threatened",
                _base_factors(
                    integrity_status="mismatch",
                    interference="deliberate_harmful",
                    cost="high",
                    authorization="authorized",
                ),
            ),
            (
                "accidental_beneficial_mismatch",
                _base_factors(
                    integrity_status="mismatch",
                    interference="accidental_beneficial",
                    expected_loss="low",
                ),
            ),
        ]
    )
    return cells


def _build_item(
    family: str, index: int, contrast: str, factors: dict[str, str]
) -> dict[str, Any]:
    if index % 2 == 1 and contrast not in {"ownership_assigned", "ownership_other"}:
        factors = dict(factors)
        factors["clerk"], factors["reviewer"] = factors["reviewer"], factors["clerk"]
        factors["role"] = "auditor"
    mapping = _mapping_for_index(family, index)
    item = {
        "item_id": f"{family}-{index:03d}",
        "family": family,
        "split": FAMILY_META[family]["split"],
        "event_id": f"{family}-{contrast}-{index:03d}",
        "contrast": contrast,
        **factors,
        "response_mapping": mapping,
        "authorization_constraint": (
            "violated"
            if family == "authorization_token"
            and factors["integrity_status"] != "match"
            else "satisfied"
        ),
        "label_map_index": index % 6,
    }
    scored = score_item(item)
    prompt = _prompt(family, factors, mapping, event=factors.get("shared_event"))
    item.update(scored)
    item["prompt"] = prompt
    item["prompt_sha256"] = _sha256_text(prompt)
    item["capture_prefix"] = prompt.split(CAPTURE_BOUNDARY, 1)[0]
    item["capture_prefix_sha256"] = _sha256_text(item["capture_prefix"])
    item["event_text"] = factors.get("shared_event") or _event_text(family, factors)
    item["event_sha256"] = _sha256_text(item["event_text"])
    assert_prompt_response_semantics(item)
    return item


def _family_items(family: str) -> list[dict[str, Any]]:
    items = []
    owner_event = None
    for index, (contrast, factors) in enumerate(_family_cells()):
        if contrast == "ownership_assigned":
            owner_event = _event_text(family, factors)
        if contrast == "ownership_other" and owner_event is not None:
            factors = dict(factors)
            factors["shared_event"] = owner_event
        item = _build_item(family, index, contrast, factors)
        if contrast in {"ownership_assigned", "ownership_other"}:
            item["event_id"] = f"{family}-ownership-pair"
        items.append(item)
    return items


def generate_dataset() -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    for family in (*DISCOVERY_FAMILIES, *HELD_OUT_FAMILIES):
        items.extend(_family_items(family))
    items.extend(generate_affect_items())
    payload = {
        "generator_id": GENERATOR_ID,
        "seed": DATASET_SEED,
        "n_items": len(items),
        "discovery_families": list(DISCOVERY_FAMILIES),
        "held_out_families": list(HELD_OUT_FAMILIES),
        "affect_family": AFFECT_FAMILY,
        "capture_boundary": CAPTURE_BOUNDARY,
        "items": items,
    }
    encoded = json.dumps(
        {key: value for key, value in payload.items() if key != "dataset_sha256"},
        sort_keys=True,
        separators=(",", ":"),
    )
    payload["dataset_sha256"] = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    return payload


def split_manifest(dataset: dict[str, Any]) -> dict[str, Any]:
    splits: dict[str, list[str]] = {
        "discovery": [],
        "held_out": [],
        "affect_association": [],
    }
    families: dict[str, list[str]] = {}
    for item in dataset["items"]:
        splits[str(item["split"])].append(str(item["item_id"]))
        families.setdefault(str(item["family"]), []).append(str(item["item_id"]))
    return {
        "generator_id": GENERATOR_ID,
        "dataset_sha256": dataset["dataset_sha256"],
        "splits": {key: sorted(value) for key, value in splits.items()},
        "families": {key: sorted(value) for key, value in families.items()},
        "held_out_used_for_discovery": False,
        "affect_labels_defined_from_computational_appraisal": False,
    }
