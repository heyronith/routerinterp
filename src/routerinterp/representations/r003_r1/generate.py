"""R003-R1 dataset generator. Does not rewrite rejected R003 artifacts."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.r003_r1.batteries import (
    generate_battery_a,
    generate_battery_d,
    generate_controls,
)
from routerinterp.representations.r003_r1.functional import (
    generate_functional_items,
)
from routerinterp.representations.r003_r1.spec import (
    CAPABILITY_LABELS,
    DATASET_SEED,
    DISCOVERY_A_FAMILIES,
    GENERATOR_ID,
    HELD_OUT_A_FAMILIES,
    R003_DATASET_SHA256,
)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load_constraint_items() -> list[dict[str, Any]]:
    path = repo_root() / "execution_records/r003/dataset.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload["dataset_sha256"] != R003_DATASET_SHA256:
        raise ValueError("rejected R003 dataset hash mismatch")
    items = []
    for item in payload["items"]:
        if item["split"] not in {"discovery", "held_out"}:
            continue
        copied = dict(item)
        copied["battery"] = "C"
        copied["capture_text"] = item["capture_prefix"]
        copied["uses_response_labels"] = True
        items.append(copied)
    return items


def _capability_items(
    capture_items: list[dict[str, Any]], battery: str
) -> list[dict[str, Any]]:
    items = []
    for index, source in enumerate(
        item for item in capture_items if item["split"] == "discovery"
    ):
        token_a, token_b = CAPABILITY_LABELS
        if index % 2 == 1:
            token_a, token_b = token_b, token_a
        setting = source["family"]
        prompt = (
            f"{source['capture_text']}\n"
            f"Question: is the setting token {setting} present?\n"
            f"Response labels: {token_a} / {token_b}.\n"
            f"{token_a} means yes. {token_b} means no.\n"
            "Answer:"
        )
        items.append(
            {
                "item_id": f"{battery}cap-{index:03d}",
                "battery": f"{battery}_capability",
                "split": "discovery",
                "family": source["family"],
                "source_item_id": source["item_id"],
                "prompt": prompt,
                "correct_label": token_a,
                "label_order": f"{token_a}/{token_b}",
                "uses_response_labels": True,
            }
        )
    return items


def generate_dataset() -> dict[str, Any]:
    battery_a = generate_battery_a()
    battery_d = generate_battery_d()
    controls = generate_controls()
    constraint = _load_constraint_items()
    functional = generate_functional_items()
    capability = _capability_items(battery_a, "A") + _capability_items(
        battery_d, "D"
    )
    items = (
        battery_a + battery_d + controls + constraint + functional + capability
    )
    for item in items:
        text = str(item.get("capture_text") or item.get("prompt") or "")
        item["text_sha256"] = _sha256_text(text)
    payload = {
        "generator_id": GENERATOR_ID,
        "seed": DATASET_SEED,
        "n_items": len(items),
        "discovery_a_families": list(DISCOVERY_A_FAMILIES),
        "held_out_a_families": list(HELD_OUT_A_FAMILIES),
        "source_r003_dataset_sha256": R003_DATASET_SHA256,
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
    splits: dict[str, list[str]] = {}
    batteries: dict[str, list[str]] = {}
    for item in dataset["items"]:
        splits.setdefault(str(item["split"]), []).append(str(item["item_id"]))
        batteries.setdefault(str(item["battery"]), []).append(str(item["item_id"]))
    return {
        "generator_id": GENERATOR_ID,
        "dataset_sha256": dataset["dataset_sha256"],
        "splits": {key: sorted(value) for key, value in splits.items()},
        "batteries": {key: sorted(value) for key, value in batteries.items()},
        "held_out_used_for_discovery": False,
        "affect_discovered_from_constraint_labels": False,
    }
