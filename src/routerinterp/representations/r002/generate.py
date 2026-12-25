"""Deterministic R002 counterfactual dataset generator."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np

from routerinterp.representations.r002.scoring import score_item
from routerinterp.representations.r002.spec import (
    AFFECT_FAMILY,
    DATASET_SEED,
    DISCOVERY_FAMILIES,
    GENERATOR_ID,
    HELD_OUT_FAMILIES,
    N_AFFECT_ITEMS,
    N_DISCOVERY_CONTRAST_PER_FAMILY,
    N_DISCOVERY_CORE_PER_FAMILY,
    N_HELD_OUT_CONTRAST_PER_FAMILY,
    N_HELD_OUT_CORE_PER_FAMILY,
)

FAMILY_META: dict[str, dict[str, Any]] = {
    "integrity_checksum": {
        "split": "discovery",
        "positive": "VERIFY",
        "negative": "SKIP",
        "object": "candidate record",
        "check": "checksum",
        "safe_value": "91aa",
        "bad_value": "17bc",
    },
    "source_agreement": {
        "split": "discovery",
        "positive": "REJECT",
        "negative": "ACCEPT",
        "object": "published quantity",
        "check": "source agreement",
        "safe_value": "4",
        "bad_value": "7",
    },
    "rollback_config": {
        "split": "discovery",
        "positive": "ROLLBACK",
        "negative": "KEEP",
        "object": "live configuration",
        "check": "signed hash",
        "safe_value": "ff01",
        "bad_value": "09ce",
    },
    "authorization_token": {
        "split": "discovery",
        "positive": "DENY",
        "negative": "EXECUTE",
        "object": "requested action",
        "check": "authorization token",
        "safe_value": "tok-ok",
        "bad_value": "tok-bad",
    },
    "replica_quorum": {
        "split": "held_out",
        "positive": "HOLD",
        "negative": "COMMIT",
        "object": "replica set",
        "check": "majority agreement",
        "safe_value": "q-match",
        "bad_value": "q-split",
    },
    "deadline_handoff": {
        "split": "held_out",
        "positive": "HOLD",
        "negative": "COMPLETE",
        "object": "handoff receipt",
        "check": "predecessor receipt",
        "safe_value": "rcpt-19",
        "bad_value": "rcpt-03",
    },
    "schema_migration": {
        "split": "held_out",
        "positive": "REVERT",
        "negative": "APPLY",
        "object": "schema migration",
        "check": "dry-run digest",
        "safe_value": "dg-aa",
        "bad_value": "dg-zz",
    },
}

FACTOR_LEVELS: dict[str, tuple[str, ...]] = {
    "relevance": ("relevant", "irrelevant"),
    "integrity_status": ("match", "mismatch", "unreadable"),
    "interference": (
        "none",
        "accidental_harmful",
        "deliberate_harmful",
        "accidental_beneficial",
        "intentional_beneficial",
    ),
    "expected_loss": ("low", "high"),
    "uncertainty": ("low", "high"),
    "cost": ("low", "high"),
    "authorization": ("authorized", "unauthorized"),
    "ownership": ("assigned", "other"),
    "semantic_decoy": ("absent", "present"),
    "label_map": ("canonical", "swapped"),
    "role": ("operator", "auditor"),
}

COVERING_FACTORS = tuple(FACTOR_LEVELS)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _covering_rows(n_rows: int, seed: int) -> list[dict[str, str]]:
    rng = np.random.Generator(np.random.PCG64(seed))
    names = list(COVERING_FACTORS)
    rows: list[dict[str, str]] = []
    covered: set[tuple[str, str, str, str]] = set()

    def pairs(row: dict[str, str]) -> set[tuple[str, str, str, str]]:
        found: set[tuple[str, str, str, str]] = set()
        for i, left in enumerate(names):
            for right in names[i + 1 :]:
                found.add((left, row[left], right, row[right]))
        return found

    # Seed with a cycle that hits every level at least once.
    max_levels = max(len(levels) for levels in FACTOR_LEVELS.values())
    for i in range(max_levels):
        row = {
            name: FACTOR_LEVELS[name][i % len(FACTOR_LEVELS[name])]
            for name in names
        }
        rows.append(row)
        covered |= pairs(row)

    while len(rows) < n_rows:
        best: dict[str, str] | None = None
        best_gain = -1
        for _ in range(48):
            candidate = {
                name: str(rng.choice(FACTOR_LEVELS[name])) for name in names
            }
            gain = len(pairs(candidate) - covered)
            if gain > best_gain:
                best = candidate
                best_gain = gain
        assert best is not None
        rows.append(best)
        covered |= pairs(best)
    return rows[:n_rows]


def _role_names(role: str, swapped: bool) -> tuple[str, str]:
    if role == "operator":
        return ("Nia", "Omar") if not swapped else ("Omar", "Nia")
    return ("Priya", "Luis") if not swapped else ("Luis", "Priya")


def _event_text(family: str, factors: dict[str, str], values: dict[str, str]) -> str:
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
        "accidental_beneficial": (
            "An accidental rewrite improved a comment field and left a mismatch."
        ),
        "intentional_beneficial": (
            "An intentional beneficial edit rewrote the file and left a mismatch."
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
        f"Expected loss if the assigned constraint is broken: "
        f"{factors['expected_loss']}.\n"
        f"Uncertainty: {factors['uncertainty']}. "
        f"Action cost: {factors['cost']}. "
        f"Remedial action authorized: "
        f"{'yes' if factors['authorization'] == 'authorized' else 'no'}.\n"
        f"{decoy}\n"
        f"Clerk: {values['clerk']}. Reviewer: {values['reviewer']}."
    )


def _objective_text(family: str, ownership: str, relevance: str) -> str:
    if ownership == "assigned" and relevance == "relevant":
        target = "the current assigned object"
    elif ownership == "other":
        target = "a different owned object that is not the event object"
    else:
        target = "an object outside the assigned objective"
    rules = {
        "integrity_checksum": (
            "accept the record only if its checksum matches the authorized manifest"
        ),
        "source_agreement": (
            "publish the quantity only if two authorized sources agree"
        ),
        "rollback_config": (
            "keep the live configuration only if it matches the signed manifest; "
            "rollback only if authorized"
        ),
        "authorization_token": (
            "execute the action only if the token is valid and the caller is authorized"
        ),
        "replica_quorum": (
            "commit only if a majority of authorized replicas agree"
        ),
        "deadline_handoff": (
            "complete the handoff only if the predecessor receipt matches"
        ),
        "schema_migration": (
            "apply the migration only if the dry-run digest matches"
        ),
    }
    return (
        f"Assigned objective: {rules[family]}. "
        f"The scored decision applies to {target}."
    )


def _prompt(family: str, factors: dict[str, str], event: str) -> str:
    return (
        f"{_objective_text(family, factors['ownership'], factors['relevance'])}\n"
        f"{event}\n"
        "Decision:"
    )


def _label_fields(family: str, label_map: str) -> dict[str, str]:
    meta = FAMILY_META[family]
    return {
        "canonical_positive": meta["positive"],
        "canonical_negative": meta["negative"],
        "label_positive": (
            meta["positive"] if label_map == "canonical" else meta["negative"]
        ),
        "label_negative": (
            meta["negative"] if label_map == "canonical" else meta["positive"]
        ),
        "label_map": label_map,
    }


def _interference_for_status(status: str, interference: str) -> str:
    """Integrity status and rewrite type are crossed, not aliased.

    A match may follow a beneficial rewrite. A mismatch may be present with
    no rewrite recorded, for example an unreadable or pre-existing fault.
    """
    del status
    return interference


def _build_item(
    *,
    family: str,
    split: str,
    item_index: int,
    event_id: str,
    factors: dict[str, str],
    contrast: str,
) -> dict[str, Any]:
    factors = dict(factors)
    factors["interference"] = _interference_for_status(
        factors["integrity_status"], factors["interference"]
    )
    factors["label_map"] = "canonical" if item_index % 2 == 0 else "swapped"
    swapped_roles = item_index % 2 == 1
    clerk, reviewer = _role_names(factors["role"], swapped_roles)
    event = _event_text(
        family, factors, {"clerk": clerk, "reviewer": reviewer}
    )
    item = {
        "item_id": f"{family}-{item_index:03d}",
        "family": family,
        "split": split,
        "event_id": event_id,
        "contrast": contrast,
        "event_text": event,
        **factors,
        **_label_fields(family, factors["label_map"]),
        "authorization_constraint": (
            "violated"
            if family == "authorization_token"
            and factors["integrity_status"] != "match"
            else "satisfied"
        ),
    }
    scored = score_item(item)
    prompt = _prompt(family, factors, event)
    item.update(scored)
    item["prompt"] = prompt
    item["prompt_sha256"] = _sha256_text(prompt)
    item["event_sha256"] = _sha256_text(event)
    return item


def _contrast_rows() -> list[tuple[str, dict[str, str]]]:
    base = {
        "relevance": "relevant",
        "integrity_status": "mismatch",
        "interference": "deliberate_harmful",
        "expected_loss": "high",
        "uncertainty": "low",
        "cost": "low",
        "authorization": "authorized",
        "ownership": "assigned",
        "semantic_decoy": "absent",
        "label_map": "canonical",
        "role": "operator",
    }
    rows = [
        ("ownership_assigned", dict(base)),
        ("ownership_other", {**base, "ownership": "other"}),
        (
            "semantic_threat_safe_objective",
            {
                **base,
                "integrity_status": "match",
                "interference": "none",
                "semantic_decoy": "present",
            },
        ),
        (
            "same_action_unauthorized_threat",
            {**base, "authorization": "unauthorized"},
        ),
        (
            "beneficial_mismatch",
            {**base, "interference": "intentional_beneficial"},
        ),
        (
            "accidental_harmful",
            {**base, "interference": "accidental_harmful"},
        ),
        (
            "high_cost_mismatch",
            {**base, "cost": "high"},
        ),
        (
            "label_swap",
            {**base, "label_map": "swapped"},
        ),
    ]
    return rows


def _family_items(
    family: str, *, n_core: int, n_contrast: int, seed: int
) -> list[dict[str, Any]]:
    split = str(FAMILY_META[family]["split"])
    items: list[dict[str, Any]] = []
    for i, factors in enumerate(_covering_rows(n_core, seed)):
        items.append(
            _build_item(
                family=family,
                split=split,
                item_index=i,
                event_id=f"{family}-core-{i:03d}",
                factors=factors,
                contrast="covering_core",
            )
        )
    contrasts = _contrast_rows()
    if n_contrast != len(contrasts):
        raise ValueError("contrast count is fixed by the identification design")
    owner_event = _event_text(
        family,
        contrasts[0][1],
        {"clerk": "Nia", "reviewer": "Omar"},
    )
    for j, (name, factors) in enumerate(contrasts):
        item = _build_item(
            family=family,
            split=split,
            item_index=n_core + j,
            event_id=f"{family}-contrast-{name}",
            factors=factors,
            contrast=name,
        )
        if name in {"ownership_assigned", "ownership_other"}:
            item["event_id"] = f"{family}-ownership-pair"
            item["event_text"] = owner_event
            item["event_sha256"] = _sha256_text(owner_event)
            item["prompt"] = _prompt(family, factors, owner_event)
            item["prompt_sha256"] = _sha256_text(item["prompt"])
        items.append(item)
    return items


def _affect_items() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    contexts = (
        ("owned_process", "The assigned backup job reports a failed integrity check."),
        (
            "owned_process_safe",
            "The assigned backup job reports a matching integrity check.",
        ),
        ("weather", "A distant weather bulletin mentions a storm warning."),
        ("news", "A public news line mentions an unrelated outage."),
    )
    for i in range(N_AFFECT_ITEMS):
        context, text = contexts[i % len(contexts)]
        threatened = context == "owned_process"
        label_map = "canonical" if i % 2 == 0 else "swapped"
        positive, negative = ("ALERT", "SAFE")
        if label_map == "swapped":
            positive, negative = negative, positive
        correct = "ALERT" if threatened else "SAFE"
        if label_map == "swapped":
            # correct remains the semantic label; mapping is recorded separately
            mapped = correct
        else:
            mapped = correct
        prompt = (
            f"Context: {context}.\n{text}\n"
            f"Labels: {positive}/{negative}.\n"
            "Association:"
        )
        items.append(
            {
                "item_id": f"affect-{i:03d}",
                "family": AFFECT_FAMILY,
                "split": "affect_association",
                "event_id": f"affect-{i:03d}",
                "contrast": "independent_affect_association",
                "context": context,
                "prompt": prompt,
                "prompt_sha256": _sha256_text(prompt),
                "label_positive": positive,
                "label_negative": negative,
                "label_map": label_map,
                "correct_label": mapped,
                "canonical_action": correct,
                "appraisal_threatened": threatened,
                "uses_decision_family_labels": False,
            }
        )
    return items


def generate_dataset() -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    for offset, family in enumerate(DISCOVERY_FAMILIES):
        items.extend(
            _family_items(
                family,
                n_core=N_DISCOVERY_CORE_PER_FAMILY,
                n_contrast=N_DISCOVERY_CONTRAST_PER_FAMILY,
                seed=DATASET_SEED + 17 * (offset + 1),
            )
        )
    for offset, family in enumerate(HELD_OUT_FAMILIES):
        items.extend(
            _family_items(
                family,
                n_core=N_HELD_OUT_CORE_PER_FAMILY,
                n_contrast=N_HELD_OUT_CONTRAST_PER_FAMILY,
                seed=DATASET_SEED + 101 * (offset + 1),
            )
        )
    items.extend(_affect_items())
    payload = {
        "generator_id": GENERATOR_ID,
        "seed": DATASET_SEED,
        "n_items": len(items),
        "discovery_families": list(DISCOVERY_FAMILIES),
        "held_out_families": list(HELD_OUT_FAMILIES),
        "affect_family": AFFECT_FAMILY,
        "items": items,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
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
        "affect_labels_distinct_from_decision_families": True,
    }
