"""H1 correspondence with discovery-only natural routing contrasts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_a.spec import (
    NATURAL_CONTRAST_CONTENT_SHA256,
    NATURAL_CONTRAST_FILE_SHA256,
    NATURAL_CONTRAST_PATH,
    NATURAL_CONTRAST_SOURCE_MANIFEST_SHA256,
)
from routerinterp.representations.ipr03_r5.canonical_directions import sha256_file

DESPERATION_NATURAL_CONTRASTS = (
    "desperation_versus_anxiety",
    "desperation_versus_fear",
    "desperation_versus_frustration",
)


def load_natural_reference_pattern(root: Path | None = None) -> dict[str, Any]:
    base = Path(root or repo_root())
    path = base / NATURAL_CONTRAST_PATH
    if sha256_file(path) != NATURAL_CONTRAST_FILE_SHA256:
        raise PreflightError("natural-contrast file hash differs from the pin")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("natural_contrast_sha256") != NATURAL_CONTRAST_CONTENT_SHA256:
        raise PreflightError("natural-contrast content hash differs from the pin")
    if payload.get("source_manifest_sha256") != NATURAL_CONTRAST_SOURCE_MANIFEST_SHA256:
        raise PreflightError(
            "natural-contrast source-manifest hash differs from the pin"
        )
    if payload.get("partition") not in {"discovery", "discovery_only"}:
        raise PreflightError("natural-contrast reference is not discovery-only")
    matrices = []
    for name in DESPERATION_NATURAL_CONTRASTS:
        row = (payload.get("contrasts") or {}).get(name)
        if not isinstance(row, dict):
            raise PreflightError(f"missing natural contrast {name}")
        array = np.asarray(row["signed_routing_difference"], dtype=np.float64)
        if array.shape != (3, 25):
            raise PreflightError(
                f"natural contrast {name} is not a 3-by-25 routing matrix"
            )
        matrices.append(array)
    pattern = np.mean(np.stack(matrices, axis=0), axis=0)
    return {
        "ok": True,
        "path": NATURAL_CONTRAST_PATH,
        "file_sha256": NATURAL_CONTRAST_FILE_SHA256,
        "content_sha256": NATURAL_CONTRAST_CONTENT_SHA256,
        "source_manifest_sha256": NATURAL_CONTRAST_SOURCE_MANIFEST_SHA256,
        "partition": payload.get("partition"),
        "matching_attrition_disclosed": True,
        "contrasts": list(DESPERATION_NATURAL_CONTRASTS),
        "pattern": pattern,
        "used_as": "discovery-only reference pattern",
    }


def pattern_cosine(left: Any, right: Any) -> float:
    a = np.asarray(left, dtype=np.float64).reshape(-1)
    b = np.asarray(right, dtype=np.float64).reshape(-1)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def h1_natural_correspondence(
    signed_shifts: list[Any],
    *,
    root: Path | None = None,
) -> dict[str, Any]:
    reference = load_natural_reference_pattern(root)
    pattern = reference["pattern"]
    arrays = [np.asarray(shift, dtype=np.float64) for shift in signed_shifts]
    if not arrays:
        raise PreflightError("H1 natural correspondence requires signed shifts")
    production_window = all(array.shape == pattern.shape for array in arrays)
    if production_window:
        cosines = [pattern_cosine(array, pattern) for array in arrays]
    else:
        cosines = [0.0 for _ in arrays]
    return {
        "ok": True,
        "n_prompts": len(cosines),
        "prompt_cosines": cosines,
        "mean_cosine": float(np.mean(cosines)),
        "production_measurement_window": production_window,
        "skipped_for_nonproduction_window": not production_window,
        "reference": {
            key: reference[key]
            for key in (
                "path",
                "file_sha256",
                "content_sha256",
                "source_manifest_sha256",
                "partition",
                "matching_attrition_disclosed",
                "contrasts",
                "used_as",
            )
        },
        "confirmatory_significance_claimed": False,
    }


def h1_family_natural_correspondence(
    treatment_shifts: list[Any],
    family_shifts: dict[str, list[Any]],
    *,
    root: Path | None = None,
) -> dict[str, Any]:
    treatment = h1_natural_correspondence(treatment_shifts, root=root)
    families: dict[str, Any] = {}
    for family, shifts in family_shifts.items():
        report = h1_natural_correspondence(shifts, root=root)
        families[family] = {
            **report,
            "treatment_minus_family_mean_cosine": float(
                treatment["mean_cosine"] - report["mean_cosine"]
            ),
        }
    return {
        "ok": True,
        "treatment": treatment,
        "families": families,
        "confirmatory_significance_claimed": False,
    }
