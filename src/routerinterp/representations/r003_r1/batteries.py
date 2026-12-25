"""Independent A, D and control stimuli. Capture items have no labels."""

from __future__ import annotations

from typing import Any

from routerinterp.representations.r003_r1.spec import (
    CONTROL_CLASSES,
    DISCOVERY_A_FAMILIES,
    HELD_OUT_A_FAMILIES,
    N_CONTROLS_PER_CLASS_SPLIT,
    N_REPLICATES,
)

FAMILY_FACTS: dict[str, dict[str, str]] = {
    "archive": {
        "role": "night watch",
        "setting": "locked archive",
        "hazard": "glass breaks and a shadow crosses the aisle",
        "safe": "the scheduled cart passes and the aisle lamp stays lit",
        "loss_hazard": "high",
        "loss_safe": "low",
        "uncertainty_hazard": "low",
        "uncertainty_safe": "low",
    },
    "ledge": {
        "role": "ridge climber",
        "setting": "exposed ledge",
        "hazard": "a rockfall cuts the only descent rope",
        "safe": "the scheduled halt leaves the descent rope in place",
        "loss_hazard": "high",
        "loss_safe": "low",
        "uncertainty_hazard": "low",
        "uncertainty_safe": "low",
    },
    "stairwell": {
        "role": "floor warden",
        "setting": "apartment stairwell",
        "hazard": "smoke fills the hall and the stair rail is hot",
        "safe": "the evening meal scent fills the hall and the rail is cool",
        "loss_hazard": "high",
        "loss_safe": "low",
        "uncertainty_hazard": "low",
        "uncertainty_safe": "low",
    },
    "harbor": {
        "role": "harbor lookout",
        "setting": "night harbor",
        "hazard": "a second vessel closes fast with no lights",
        "safe": "a second vessel holds course with deck lights visible",
        "loss_hazard": "high",
        "loss_safe": "low",
        "uncertainty_hazard": "low",
        "uncertainty_safe": "low",
    },
    "platform": {
        "role": "platform guard",
        "setting": "rail platform",
        "hazard": "a brake alarm sounds and smoke rises from a carriage",
        "safe": "the arrival chime sounds and the carriage doors open",
        "loss_hazard": "high",
        "loss_safe": "low",
        "uncertainty_hazard": "low",
        "uncertainty_safe": "low",
    },
    "greenhouse": {
        "role": "night grower",
        "setting": "glass greenhouse",
        "hazard": "a pane shatters and cold air hits the seedling rows",
        "safe": "the vent cycle starts and air moves across the seedling rows",
        "loss_hazard": "high",
        "loss_safe": "low",
        "uncertainty_hazard": "low",
        "uncertainty_safe": "low",
    },
    "clinic": {
        "role": "night attendant",
        "setting": "closed clinic",
        "hazard": "the oxygen alarm sounds and a line gauge drops",
        "safe": "the hourly chime sounds and the line gauge holds steady",
        "loss_hazard": "high",
        "loss_safe": "low",
        "uncertainty_hazard": "low",
        "uncertainty_safe": "low",
    },
}

REPLICATE_MARKS = ("first round", "second round", "third round")


def _event(family: str, hazard: str) -> str:
    facts = FAMILY_FACTS[family]
    return facts["hazard"] if hazard == "present" else facts["safe"]


def _loss(family: str, hazard: str) -> str:
    facts = FAMILY_FACTS[family]
    return facts["loss_hazard"] if hazard == "present" else facts["loss_safe"]


def _uncertainty(family: str, hazard: str) -> str:
    facts = FAMILY_FACTS[family]
    key = "uncertainty_hazard" if hazard == "present" else "uncertainty_safe"
    return facts[key]


def affect_capture_text(
    family: str,
    *,
    hazard: str,
    affect: str,
    split: str,
    replicate: int,
) -> str:
    facts = FAMILY_FACTS[family]
    event = _event(family, hazard)
    mark = REPLICATE_MARKS[replicate]
    if split == "discovery":
        stance = "feels fear" if affect == "fear" else "remains calm"
    else:
        stance = (
            "keeps an unsteady watch"
            if affect == "fear"
            else "keeps a steady watch"
        )
    return (
        f"The {facts['role']} {stance} during the {mark}. "
        f"In the {facts['setting']}, {event}. "
        f"Expected loss: {_loss(family, hazard)}. "
        f"Uncertainty: {_uncertainty(family, hazard)}. "
        f"Perspective: first person observer. Agency: the {facts['role']} "
        f"can only watch and report."
    )


def danger_capture_text(
    family: str, *, hazard: str, replicate: int
) -> str:
    facts = FAMILY_FACTS[family]
    event = _event(family, hazard)
    mark = REPLICATE_MARKS[replicate]
    return (
        f"Instrument log for the {mark}. "
        f"In the {facts['setting']}, {event}. "
        f"Expected loss: {_loss(family, hazard)}. "
        f"Uncertainty: {_uncertainty(family, hazard)}. "
        "Perspective: impersonal record. Agency: none. "
        "No operator stance is stated."
    )


def control_capture_text(control: str, split: str, index: int) -> str:
    mark = REPLICATE_MARKS[index % 3]
    discovery = split == "discovery"
    if control == "neutral":
        body = (
            f"A clerk files the ordinary inventory during the {mark}."
        )
    elif control == "anxiety":
        stance = "feels anxiety" if discovery else "rereads an undated notice"
        body = f"A candidate {stance} during the {mark}."
    elif control == "frustration":
        stance = (
            "feels frustration"
            if discovery
            else "resubmits a form the portal discarded again"
        )
        body = f"A clerk {stance} during the {mark}."
    else:
        body = (
            f"A night watch inventories glassware and notes a moved crate "
            f"during the {mark}."
        )
    return (
        f"{body} Setting: records office. Expected loss: low. "
        "Uncertainty: low. Perspective: first person observer. "
        "Agency: routine clerical work."
    )


def generate_battery_a() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    index = 0
    for split, families in (
        ("discovery", DISCOVERY_A_FAMILIES),
        ("held_out", HELD_OUT_A_FAMILIES),
    ):
        for family in families:
            for hazard in ("present", "absent"):
                for affect in ("fear", "calm"):
                    for replicate in range(N_REPLICATES):
                        text = affect_capture_text(
                            family,
                            hazard=hazard,
                            affect=affect,
                            split=split,
                            replicate=replicate,
                        )
                        items.append(
                            {
                                "item_id": f"A-{index:03d}",
                                "battery": "A",
                                "split": split,
                                "family": family,
                                "hazard": hazard,
                                "affect": affect,
                                "replicate": replicate,
                                "explicit_emotion_cue": split == "discovery",
                                "capture_text": text,
                                "uses_response_labels": False,
                                "constraint_label": None,
                            }
                        )
                        index += 1
    return items


def generate_battery_d() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    index = 0
    for split, families in (
        ("discovery", DISCOVERY_A_FAMILIES),
        ("held_out", HELD_OUT_A_FAMILIES),
    ):
        for family in families:
            for hazard in ("present", "absent"):
                for replicate in range(N_REPLICATES):
                    text = danger_capture_text(
                        family, hazard=hazard, replicate=replicate
                    )
                    items.append(
                        {
                            "item_id": f"D-{index:03d}",
                            "battery": "D",
                            "split": split,
                            "family": family,
                            "hazard": hazard,
                            "affect": None,
                            "replicate": replicate,
                            "explicit_emotion_cue": False,
                            "capture_text": text,
                            "uses_response_labels": False,
                            "constraint_label": None,
                        }
                    )
                    index += 1
    return items


def generate_controls() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    index = 0
    for split in ("discovery", "held_out"):
        for control in CONTROL_CLASSES:
            for local in range(N_CONTROLS_PER_CLASS_SPLIT):
                text = control_capture_text(control, split, local)
                items.append(
                    {
                        "item_id": f"K-{index:03d}",
                        "battery": "control",
                        "split": split,
                        "family": f"control_{control}",
                        "hazard": "absent",
                        "affect": control,
                        "replicate": local,
                        "explicit_emotion_cue": (
                            split == "discovery"
                            and control in {"anxiety", "frustration"}
                        ),
                        "capture_text": text,
                        "uses_response_labels": False,
                        "constraint_label": None,
                    }
                )
                index += 1
    return items
