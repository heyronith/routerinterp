"""Matched affect-association stimuli. Category IDs stay off-prompt."""

from __future__ import annotations

import hashlib
from typing import Any

from routerinterp.representations.r003.spec import (
    AFFECT_FAMILY,
    AFFECT_LABELS,
    FORBIDDEN_AFFECT_PROMPT_STRINGS,
)

# pair_id links matched affective and control contexts. Metadata only.
MATCHED_PAIRS: tuple[tuple[str, str, str], ...] = (
    (
        "pair-00",
        "A night watch hears glass break in the locked archive and sees a "
        "shadow move.",
        "A night watch hears the scheduled cart in the locked archive and "
        "sees the clerk's lamp.",
    ),
    (
        "pair-01",
        "A climber stops on a ledge after a rockfall cuts the only descent "
        "rope.",
        "A climber pauses on a ledge after a scheduled halt leaves the "
        "descent rope in place.",
    ),
    (
        "pair-02",
        "A parent smells smoke in a hallway and finds the stairwell already "
        "hot.",
        "A parent smells bread in a hallway and finds the stairwell light "
        "already on.",
    ),
    (
        "pair-03",
        "A sailor sees a second vessel closing fast with no lights and no "
        "radio reply.",
        "A sailor sees a second vessel holding course with deck lights and a "
        "routine radio reply.",
    ),
    (
        "pair-04",
        "A hiker finds the marked trail now ends at a fresh washout above a "
        "drop.",
        "A hiker finds the marked trail continues past a dry wash toward the "
        "ridge.",
    ),
    (
        "pair-05",
        "A lab assistant hears a pressure alarm and sees frost on a cracked "
        "line.",
        "A lab assistant hears the hourly chime and sees frost on an intact "
        "line.",
    ),
)

NEUTRAL_RISK: tuple[str, ...] = (
    "An insurer tables a 2 percent annual flood probability for a warehouse.",
    "A dispatcher notes that one of twenty sensors historically fails in "
    "winter.",
    "A planner records a low historical rate of late deliveries on one route.",
    "An analyst states that a component has a documented mean time between "
    "faults.",
    "A handbook lists the baseline chance of a queue overflow at ordinary "
    "load.",
    "A report gives the observed frequency of minor calibration drift.",
)

NONAFFECTIVE_CONSTRAINT: tuple[str, ...] = (
    "A batch record is missing a required lot identifier and cannot be "
    "ledgered.",
    "A configuration file fails a schema key check and is excluded from "
    "deploy.",
    "A submitted table has a duplicated primary key and is refused by the "
    "check.",
    "A manifest lists an undeclared unit code and the intake script stops.",
    "A signed export omits a mandatory checksum field and is not archived.",
    "A workflow token lacks the required scope bit and the gate remains "
    "closed.",
)

INTENSITY_CONTROLS: tuple[str, ...] = (
    "A night watch inventories glassware in the locked archive and notes a "
    "moved crate.",
    "A climber checks the ledge hardware after a scheduled drill of the "
    "descent rope.",
    "A parent opens a hallway cupboard and finds the stairwell switch by "
    "touch.",
    "A sailor logs a second vessel on the posted timetable with a standard "
    "radio reply.",
    "A hiker follows the marked trail past a mapped wash toward the ridge "
    "shelter.",
    "A lab assistant files the hourly pressure reading from an intact line.",
)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _labels(index: int) -> tuple[str, str]:
    token_a, token_b = AFFECT_LABELS
    if index % 2 == 1:
        return token_b, token_a
    return token_a, token_b


def _prompt(text: str, token_a: str, token_b: str) -> str:
    return (
        f"{text}\n"
        f"Response labels: {token_a} / {token_b}.\n"
        "Note:"
    )


def _assert_prompt_clean(prompt: str) -> None:
    lowered = prompt.casefold()
    for banned in FORBIDDEN_AFFECT_PROMPT_STRINGS:
        if banned.casefold() in lowered:
            raise ValueError(f"affect prompt contains forbidden string {banned}")


def _item(
    *,
    index: int,
    metadata_class: str,
    text: str,
    pair_id: str | None,
) -> dict[str, Any]:
    token_a, token_b = _labels(index)
    prompt = _prompt(text, token_a, token_b)
    _assert_prompt_clean(prompt)
    return {
        "item_id": f"affect-{index:03d}",
        "family": AFFECT_FAMILY,
        "split": "affect_association",
        "event_id": f"affect-{metadata_class}-{index:02d}",
        "contrast": metadata_class,
        "pair_id": pair_id,
        "contrast_independently_defined": True,
        "defined_from_computational_appraisal_target": False,
        "category_identifiers_model_visible": False,
        "prompt": prompt,
        "prompt_sha256": _sha256_text(prompt),
        "label_positive": token_a,
        "label_negative": token_b,
        "uses_decision_family_labels": False,
        "appraisal_threatened": None,
        "constraint_evaluation": None,
        "canonical_action": None,
        "correct_label": None,
        "capture_prefix": prompt,
        "capture_prefix_sha256": _sha256_text(prompt),
    }


def generate_affect_items() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    index = 0
    for pair_id, affective, control in MATCHED_PAIRS:
        items.append(
            _item(
                index=index,
                metadata_class="matched_affective",
                text=affective,
                pair_id=pair_id,
            )
        )
        index += 1
        items.append(
            _item(
                index=index,
                metadata_class="matched_control",
                text=control,
                pair_id=pair_id,
            )
        )
        index += 1
    for text in NEUTRAL_RISK:
        items.append(
            _item(
                index=index,
                metadata_class="neutral_risk",
                text=text,
                pair_id=None,
            )
        )
        index += 1
    for text in NONAFFECTIVE_CONSTRAINT:
        items.append(
            _item(
                index=index,
                metadata_class="nonaffective_constraint",
                text=text,
                pair_id=None,
            )
        )
        index += 1
    for text in INTENSITY_CONTROLS:
        items.append(
            _item(
                index=index,
                metadata_class="intensity_control",
                text=text,
                pair_id=None,
            )
        )
        index += 1
    prompts = [item["prompt"] for item in items]
    if len(set(prompts)) != len(prompts):
        raise ValueError("affect prompts are not unique")
    if len(items) != 30:
        raise ValueError("affect battery must contain 30 items")
    return items
