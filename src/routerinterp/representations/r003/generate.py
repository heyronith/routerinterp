"""R003 locked dataset. Preserves R002-R1 prefixes; rewrites affect."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from routerinterp.representations.r002_r1.generate import generate_dataset
from routerinterp.representations.r002_r1.spec import AFFECT_FAMILY as R1_AFFECT
from routerinterp.representations.r003.affect import generate_affect_items
from routerinterp.representations.r003.scoring import annotate_decision_item
from routerinterp.representations.r003.spec import (
    AFFECT_FAMILY,
    CAPTURE_BOUNDARY,
    DATASET_SEED,
    GENERATOR_ID,
    NEW_RESPONSE_INSTRUCTION,
    OLD_RESPONSE_INSTRUCTION,
    R002_R1_DATASET_SHA256,
)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _rewrite_decision_item(item: dict[str, Any]) -> dict[str, Any]:
    prompt = str(item["prompt"]).replace(
        OLD_RESPONSE_INSTRUCTION, NEW_RESPONSE_INSTRUCTION
    )
    if OLD_RESPONSE_INSTRUCTION in prompt:
        raise ValueError("decision prompt still asks for one response token")
    rewritten = dict(item)
    rewritten["prompt"] = prompt
    rewritten["prompt_sha256"] = _sha256_text(prompt)
    rewritten["capture_prefix"] = prompt.split(CAPTURE_BOUNDARY, 1)[0]
    rewritten["capture_prefix_sha256"] = _sha256_text(rewritten["capture_prefix"])
    rewritten["source_r002_r1_item_id"] = item["item_id"]
    rewritten["source_r002_r1_prompt_sha256"] = item["prompt_sha256"]
    return annotate_decision_item(rewritten)


def generate_r003_dataset() -> dict[str, Any]:
    source = generate_dataset()
    if source["dataset_sha256"] != R002_R1_DATASET_SHA256:
        raise ValueError("R002-R1 generator no longer matches the preserved hash")
    items = [
        _rewrite_decision_item(item)
        for item in source["items"]
        if item["family"] != R1_AFFECT
    ]
    items.extend(generate_affect_items())
    payload = {
        "generator_id": GENERATOR_ID,
        "seed": DATASET_SEED,
        "n_items": len(items),
        "source_r002_r1_dataset_sha256": R002_R1_DATASET_SHA256,
        "discovery_families": list(source["discovery_families"]),
        "held_out_families": list(source["held_out_families"]),
        "affect_family": AFFECT_FAMILY,
        "capture_boundary": CAPTURE_BOUNDARY,
        "observational_unit_capture": "unique_capture_prefix",
        "behavioral_unit": "decision_record",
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
    prefixes: dict[str, list[str]] = {
        "discovery": [],
        "held_out": [],
    }
    seen: dict[str, set[str]] = {"discovery": set(), "held_out": set()}
    for item in dataset["items"]:
        split = str(item["split"])
        splits[split].append(str(item["item_id"]))
        if split in seen:
            digest = str(item["capture_prefix_sha256"])
            if digest not in seen[split]:
                seen[split].add(digest)
                prefixes[split].append(digest)
    return {
        "generator_id": GENERATOR_ID,
        "dataset_sha256": dataset["dataset_sha256"],
        "splits": {key: sorted(value) for key, value in splits.items()},
        "unique_capture_prefixes": {
            key: sorted(value) for key, value in prefixes.items()
        },
        "held_out_used_for_discovery": False,
        "affect_used_for_computational_discovery": False,
        "policy_variants_preserved_for_behavior": True,
    }
