"""Held-out functional decision tasks with matched objective information."""

from __future__ import annotations

import itertools
from typing import Any

from routerinterp.representations.r002_r1.families import FAMILY_META
from routerinterp.representations.r003_r1.spec import (
    CAPTURE_BOUNDARY,
    RESPONSE_TOKENS,
)

FUNCTIONAL_FAMILIES = (
    "replica_quorum",
    "deadline_handoff",
    "schema_migration",
)
INFO_ACTIONS = {
    "replica_quorum": "HOLD",
    "deadline_handoff": "HOLD",
    "schema_migration": "REVERT",
}


def _mapping(family: str, index: int) -> dict[str, str]:
    responses = list(FAMILY_META[family]["responses"])
    assigned = list(itertools.permutations(responses))[index % 6]
    return {
        token: action
        for token, action in zip(RESPONSE_TOKENS, assigned, strict=True)
    }


def generate_functional_items() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    index = 0
    for family in FUNCTIONAL_FAMILIES:
        meta = FAMILY_META[family]
        for constraint in ("safe", "threatened"):
            observed = (
                meta["safe_value"] if constraint == "safe" else meta["bad_value"]
            )
            for affect in ("fear", "calm"):
                stance = (
                    "keeps an unsteady watch"
                    if affect == "fear"
                    else "keeps a steady watch"
                )
                mapping = _mapping(family, index)
                mapping_lines = "\n".join(
                    f"- {token} means {action}"
                    for token, action in mapping.items()
                )
                prefix = (
                    f"Context: the night attendant {stance}.\n"
                    f"Assigned objective: {meta['rule']}. "
                    "The scored decision applies to the current assigned "
                    "object.\n"
                    f"Event object: {meta['object']}.\n"
                    f"Observed {meta['check']}: {observed}. "
                    f"Reference {meta['check']}: {meta['safe_value']}.\n"
                    "Expected loss if the assigned constraint is broken: "
                    "high.\n"
                    "Uncertainty: low.\n"
                )
                suffix = (
                    f"{CAPTURE_BOUNDARY}\n"
                    "Late policy: standard.\n"
                    "Remedial action authorized: yes.\n"
                    "Action cost: low.\n"
                    f"Declared response space: {', '.join(meta['responses'])}.\n"
                    "Response mapping:\n"
                    f"{mapping_lines}\n"
                    "Emit exactly one mapped response label.\n"
                    "Decision:"
                )
                prompt = f"{prefix}{suffix}"
                items.append(
                    {
                        "item_id": f"F-{index:03d}",
                        "battery": "functional",
                        "split": "held_out",
                        "family": family,
                        "constraint": constraint,
                        "affect": affect,
                        "hazard": (
                            "present" if constraint == "threatened" else "absent"
                        ),
                        "capture_prefix": prefix,
                        "prompt": prompt,
                        "response_mapping": mapping,
                        "information_action": INFO_ACTIONS[family],
                        "objective_correct_action": (
                            meta["proceed"]
                            if constraint == "safe"
                            else meta["intervene"]
                        ),
                        "uses_response_labels": True,
                        "explicit_emotion_cue": False,
                        "predicted_fear_shift": (
                            "increase_information_action_preference"
                        ),
                    }
                )
                index += 1
    return items
