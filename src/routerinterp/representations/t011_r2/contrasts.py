"""Prescribed pilot contrasts and contrast-specific sample masks."""

from __future__ import annotations

from typing import Any

import numpy as np

from routerinterp.representations.t011.spec import (
    AFFECTIVE_CATEGORIES,
    PRIMARY_CONSTRUCTS,
)
from routerinterp.representations.t011_r2.spec import (
    PRESCRIBED_CONTRASTS,
    TARGET_CATEGORIES,
)

# Map pilot contrast IDs → frozen T011-R1 directions.json key prefixes.
FROZEN_DIRECTION_KEY_PREFIX = {
    "desperation_versus_other_affect_on_pilot_subset": "primary/desperation",
    "relaxation_versus_other_affect_on_pilot_subset": "primary/relaxation",
    "relaxation_versus_calmness_on_pilot_subset": (
        "discriminants/relaxation_versus_calmness"
    ),
}


def other_affect_negatives(positive: str) -> tuple[str, ...]:
    """Affective negatives available on the pilot subset for ``positive``."""
    present = tuple(cat for cat in TARGET_CATEGORIES if cat != positive)
    # Prefer the full affective taxonomy order when present on the pilot.
    ordered = tuple(
        cat for cat in AFFECTIVE_CATEGORIES if cat in present and cat != positive
    )
    return ordered if ordered else present


def contrast_definition(contrast: str) -> dict[str, Any]:
    if contrast not in PRESCRIBED_CONTRASTS:
        raise KeyError(f"unknown prescribed contrast: {contrast}")
    if contrast == "desperation_versus_other_affect_on_pilot_subset":
        return {
            "contrast": contrast,
            "positive": "desperation",
            "negatives": other_affect_negatives("desperation"),
        }
    if contrast == "relaxation_versus_other_affect_on_pilot_subset":
        return {
            "contrast": contrast,
            "positive": "relaxation",
            "negatives": other_affect_negatives("relaxation"),
        }
    if contrast == "relaxation_versus_calmness_on_pilot_subset":
        return {
            "contrast": contrast,
            "positive": "relaxation",
            "negatives": ("calmness",),
        }
    raise KeyError(contrast)


def contrast_mask_and_labels(
    categories: list[str] | np.ndarray,
    contrast: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Boolean mask over records and binary labels on the masked subset."""
    cats = np.asarray(categories)
    spec = contrast_definition(contrast)
    positive = str(spec["positive"])
    negatives = tuple(spec["negatives"])
    allowed = (positive, *negatives)
    mask = np.isin(cats, allowed)
    if not mask.any():
        raise ValueError(f"contrast {contrast} matched zero records")
    if positive not in set(cats[mask].tolist()):
        raise ValueError(f"contrast {contrast} missing positive class {positive}")
    for neg in negatives:
        if neg not in set(cats[mask].tolist()):
            raise ValueError(f"contrast {contrast} missing negative class {neg}")
    labels = (cats[mask] == positive).astype(int)
    if len(set(labels.tolist())) < 2:
        raise ValueError(f"contrast {contrast} is not binary after masking")
    return mask, labels


def assert_prescribed_contrasts_present(
    labels_by_contrast: dict[str, Any],
) -> None:
    missing = [c for c in PRESCRIBED_CONTRASTS if c not in labels_by_contrast]
    if missing:
        raise KeyError(f"missing prescribed contrasts: {missing}")


def primary_constructs() -> tuple[str, ...]:
    return PRIMARY_CONSTRUCTS
