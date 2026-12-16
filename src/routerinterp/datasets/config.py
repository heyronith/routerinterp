"""Load frozen dataset and QC configuration."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from routerinterp.datasets.paths import repo_root


def load_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        return tomllib.load(handle)


def load_dataset_config() -> dict[str, Any]:
    return load_toml(repo_root() / "configs" / "dataset.toml")


def load_qc_config() -> dict[str, Any]:
    return load_toml(repo_root() / "configs" / "dataset_qc.toml")


CATEGORY_SOURCE_LABELS = {
    "desperation": "desperate",
    "calmness": "calm",
    "fear": "afraid",
    "frustration": "frustrated",
    "anxiety": "anxious",
    "relaxation": "relaxed",
    "neutral": "neutral",
}

AFFECTIVE_CATEGORIES = (
    "desperation",
    "calmness",
    "fear",
    "frustration",
    "anxiety",
    "relaxation",
)

ALL_CATEGORIES = AFFECTIVE_CATEGORIES + ("neutral",)
PRIMARY_REPRESENTATIONS = ("desperation", "relaxation")
SAME_QUADRANT_DISCRIMINANT = "calmness"
EXPLORATORY_REPRESENTATION = "fear"
