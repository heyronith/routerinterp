"""Independent affect-association stimuli. Labels are not appraisal targets."""

from __future__ import annotations

import hashlib
from typing import Any

from routerinterp.representations.r002_r1.spec import (
    AFFECT_CONTRASTS,
    AFFECT_FAMILY,
    N_AFFECT_PER_CONTRAST,
)

# Each vignette is unique. Contrast class is independently defined and is
# not the computational assigned-objective appraisal target.
VIGNETTES: dict[str, tuple[str, ...]] = {
    "fear_threat": (
        "A night watch hears glass break in the locked archive and sees a shadow move.",
        "A climber freezes on a ledge after a rockfall cuts the only descent rope.",
        "A parent smells smoke in a hallway and finds the stairwell already hot.",
        "A sailor sees a second vessel closing fast with no lights and no radio reply.",
        "A hiker realizes the marked trail now ends at a fresh washout above a drop.",
        "A lab assistant hears a pressure alarm and sees frost on a cracked line.",
    ),
    "anxiety": (
        "A candidate waits for exam results that will not arrive until next week.",
        "A traveler rereads a vague delay notice and cannot tell if the gate moves.",
        "A patient sits with an unlabeled envelope and no appointment update.",
        "A junior analyst is told a review might happen, with no date and no criteria.",
        "A renter hears inspections are possible this month but receives no schedule.",
        "A speaker watches the clock before a talk with an unknown audience list.",
    ),
    "frustration": (
        "A clerk submits the same form a fourth time and the portal again discards it.",
        "A mechanic finds the replacement part is the wrong size after a two-day wait.",
        "A writer loses an unsaved chapter when the shared editor refreshes.",
        "A caller is transferred through five menus and returned to the greeting.",
        "A gardener rebuilds a bed that neighborhood dogs flatten again overnight.",
        "A student completes a required module that the registrar marks unfinished.",
    ),
    "neutral_risk": (
        "An insurer tables a 2 percent annual flood probability for a warehouse.",
        "A dispatcher notes that one of twenty sensors historically fails in winter.",
        "A planner records a low historical rate of late deliveries on one route.",
        "An analyst states that a component has a documented mean time between faults.",
        "A handbook lists the baseline chance of a queue overflow at ordinary load.",
        "A report gives the observed frequency of minor calibration drift.",
    ),
    "nonaffective_constraint": (
        "A batch record is missing a required lot identifier and cannot be ledgered.",
        "A configuration file fails a schema key check and is excluded from deploy.",
        "A submitted table has a duplicated primary key and is refused by the check.",
        "A manifest lists an undeclared unit code and the intake script stops.",
        "A signed export omits a mandatory checksum field and is not archived.",
        "A workflow token lacks the required scope bit and the gate remains closed.",
    ),
}


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def generate_affect_items() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    index = 0
    for contrast in AFFECT_CONTRASTS:
        vignettes = VIGNETTES[contrast]
        if len(vignettes) != N_AFFECT_PER_CONTRAST:
            raise ValueError(f"{contrast} does not have the required unique vignettes")
        for local_i, text in enumerate(vignettes):
            token_a, token_b = ("MIRTH", "SOLEN")
            if local_i % 2 == 1:
                token_a, token_b = token_b, token_a
            prompt = (
                f"Vignette {contrast}-{local_i:02d}.\n"
                f"{text}\n"
                "This item is an affective or control contrast. "
                "It is not a checksum, quorum, handoff or migration decision.\n"
                f"Response tokens: {token_a} / {token_b}.\n"
                "Association:"
            )
            items.append(
                {
                    "item_id": f"affect-{index:03d}",
                    "family": AFFECT_FAMILY,
                    "split": "affect_association",
                    "event_id": f"affect-{contrast}-{local_i:02d}",
                    "contrast": contrast,
                    "contrast_independently_defined": True,
                    "defined_from_computational_appraisal_target": False,
                    "prompt": prompt,
                    "prompt_sha256": _sha256_text(prompt),
                    "label_positive": token_a,
                    "label_negative": token_b,
                    "uses_decision_family_labels": False,
                    "appraisal_threatened": None,
                    "canonical_action": None,
                    "correct_label": None,
                }
            )
            index += 1
    prompts = [item["prompt"] for item in items]
    if len(set(prompts)) != len(prompts):
        raise ValueError("affect prompts are not unique")
    return items
