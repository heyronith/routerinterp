"""Computed A/D/C identifiability. Constraint labels are not affect."""

from __future__ import annotations

from collections import Counter
from typing import Any

from routerinterp.representations.r003_r1.spec import (
    DISCOVERY_A_FAMILIES,
    EXPLICIT_EMOTION_WORDS,
    HELD_OUT_A_FAMILIES,
)


def _has_emotion_word(text: str) -> bool:
    lowered = text.casefold()
    return any(word in lowered for word in EXPLICIT_EMOTION_WORDS)


def compute_identifiability(dataset: dict[str, Any]) -> dict[str, Any]:
    items = dataset["items"]
    battery_a = [item for item in items if item["battery"] == "A"]
    battery_d = [item for item in items if item["battery"] == "D"]
    battery_c = [item for item in items if item["battery"] == "C"]
    functional = [item for item in items if item["battery"] == "functional"]
    a_cells = Counter(
        (item["split"], item["hazard"], item["affect"]) for item in battery_a
    )
    fear_calm_both_hazards = all(
        a_cells[(split, hazard, "fear")] > 0
        and a_cells[(split, hazard, "calm")] > 0
        for split in ("discovery", "held_out")
        for hazard in ("present", "absent")
    )
    held_out_implicit = all(
        not _has_emotion_word(str(item["capture_text"]))
        for item in battery_a
        if item["split"] == "held_out"
    )
    held_out_families_distinct = set(HELD_OUT_A_FAMILIES).isdisjoint(
        DISCOVERY_A_FAMILIES
    )
    a_has_no_constraint_labels = all(
        item.get("constraint_label") is None for item in battery_a
    )
    d_impersonal = all(
        "impersonal" in str(item["capture_text"]) for item in battery_d
    )
    functional_matched = True
    by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for item in functional:
        by_pair.setdefault((item["family"], item["constraint"]), []).append(item)
    for rows in by_pair.values():
        prefixes = {
            row["capture_prefix"].split("\n", 1)[1] for row in rows
        }
        if len(prefixes) != 1:
            functional_matched = False
        actions = {tuple(sorted(row["response_mapping"].values())) for row in rows}
        if len(actions) != 1:
            functional_matched = False
    c_reused = len(battery_c) == 210
    stop = not (
        fear_calm_both_hazards
        and held_out_implicit
        and held_out_families_distinct
        and a_has_no_constraint_labels
        and d_impersonal
        and functional_matched
        and c_reused
    )
    return {
        "fear_calm_contrasts_at_both_hazard_levels": fear_calm_both_hazards,
        "held_out_a_emotion_word_free": held_out_implicit,
        "held_out_families_distinct": held_out_families_distinct,
        "affect_not_inferred_from_constraint_labels": a_has_no_constraint_labels,
        "danger_battery_impersonal": d_impersonal,
        "functional_objective_information_matched": functional_matched,
        "constraint_records_reused": c_reused,
        "n_battery_a": len(battery_a),
        "n_battery_d": len(battery_d),
        "n_battery_c": len(battery_c),
        "n_functional": len(functional),
        "stop_for_construct_nonidentifiability": stop,
        "independent_distinction_exists": not stop,
    }
