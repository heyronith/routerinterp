"""Contrast masks for the nine missing T011-R1 contrasts (AC2.1)."""

from __future__ import annotations

from typing import Any

import numpy as np

from routerinterp.representations.ipr03_r1.spec import MISSING_CONTRASTS

OTHER_AFFECT = frozenset(
    {
        "desperation",
        "relaxation",
        "calmness",
        "frustration",
        "anxiety",
        "fear",
    }
)
NEUTRAL_ALIASES = frozenset({"neutral", "primary_neutral", "denoising_neutral"})


def _cat(record: dict[str, Any]) -> str:
    return str(
        record.get("research_category")
        or record.get("category")
        or record.get("label")
        or ""
    ).strip().lower()


def contrast_mask(
    records: list[dict[str, Any]],
    contrast: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (include_mask, binary_labels) for a named contrast.

    Labels are 1 for the first named arm, 0 for the comparison arm.
    """
    if contrast not in MISSING_CONTRASTS and contrast not in {
        "desperation_versus_other_affect",
        "relaxation_versus_other_affect",
        "relaxation_versus_calmness",
    }:
        raise ValueError(f"unknown contrast: {contrast}")

    cats = [_cat(r) for r in records]
    n = len(cats)
    include = np.zeros(n, dtype=bool)
    labels = np.zeros(n, dtype=np.int64)

    def _set(pos: str, neg: set[str] | frozenset[str]) -> None:
        for i, c in enumerate(cats):
            if c == pos:
                include[i] = True
                labels[i] = 1
            elif c in neg:
                include[i] = True
                labels[i] = 0

    if contrast == "fear_versus_other_affect":
        _set("fear", OTHER_AFFECT - {"fear"})
    elif contrast.startswith("desperation_versus_"):
        target = contrast.split("desperation_versus_", 1)[1]
        if target == "other_affect":
            _set("desperation", OTHER_AFFECT - {"desperation"})
        elif target == "primary_neutral":
            _set("desperation", NEUTRAL_ALIASES)
        else:
            _set("desperation", {target})
    elif contrast.startswith("relaxation_versus_"):
        target = contrast.split("relaxation_versus_", 1)[1]
        if target == "other_affect":
            _set("relaxation", OTHER_AFFECT - {"relaxation"})
        elif target == "primary_neutral":
            _set("relaxation", NEUTRAL_ALIASES)
        elif target == "calmness":
            _set("relaxation", {"calmness"})
        else:
            _set("relaxation", {target})
    else:
        raise ValueError(f"unhandled contrast: {contrast}")

    return include, labels


def audit_category_coverage(
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Per-category counts for session-provenance audit (AC2 / F1)."""
    counts: dict[str, int] = {}
    sessions: dict[str, set[str]] = {}
    for r in records:
        c = _cat(r)
        counts[c] = counts.get(c, 0) + 1
        sid = str(r.get("session") or r.get("extraction_session") or "unknown")
        sessions.setdefault(c, set()).add(sid)
    return {
        "ok": True,
        "n_records": len(records),
        "category_counts": dict(sorted(counts.items())),
        "sessions_per_category": {k: sorted(v) for k, v in sorted(sessions.items())},
        "t011_r2_scope_warning": (
            "T011-R2 validates reproducibility only for categories present in "
            "its paired Path-C pilot sample; do not assume validation outside "
            "that sampled scope."
        ),
    }
