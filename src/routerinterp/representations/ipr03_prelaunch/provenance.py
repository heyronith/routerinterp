"""Extraction-session provenance across discovery categories."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_prelaunch.spec import (
    DISCOVERY_CATEGORIES,
    T011_R2_REEXTRACTED_CATEGORIES,
)
from routerinterp.representations.ipr03_r4.integrity import (
    load_committed_discovery_evidence,
)

PILOT_SAMPLE = Path("execution_records/t011_r2/sample_pilot.json")


def extraction_session_audit(root: Path | None = None) -> dict[str, Any]:
    evidence = load_committed_discovery_evidence()
    counts = Counter(
        str(row.get("research_category") or "").lower() for row in evidence.values()
    )
    pilot = json.loads(
        (Path(root or repo_root()) / PILOT_SAMPLE).read_text(encoding="utf-8")
    )
    pilot_counts = Counter(
        str(row.get("research_category") or "").lower()
        for row in pilot.get("records") or []
    )
    categories = []
    for category in DISCOVERY_CATEGORIES:
        independently_reextracted = category in T011_R2_REEXTRACTED_CATEGORIES
        categories.append(
            {
                "category": category,
                "n_discovery_records": int(counts.get(category, 0)),
                "discovery_extraction_session": "t010_b_primary_discovery",
                "t011_r2_pilot_records": int(pilot_counts.get(category, 0)),
                "independent_reextraction_evidence": independently_reextracted,
                "status": (
                    "previously_validated_by_t011_r2_paired_reextraction"
                    if independently_reextracted
                    else "no_independent_reextraction_evidence"
                ),
            }
        )
    missing = [row["category"] for row in categories if row["n_discovery_records"] == 0]
    return {
        "ok": not missing and sum(counts.values()) == 840,
        "n_discovery_records": int(sum(counts.values())),
        "shared_discovery_session": True,
        "session_does_not_separate_category": True,
        "t011_r2_validates_only_pilot_categories": True,
        "previously_validated_categories": list(T011_R2_REEXTRACTED_CATEGORIES),
        "categories_without_independent_reextraction": [
            category
            for category in DISCOVERY_CATEGORIES
            if category not in T011_R2_REEXTRACTED_CATEGORIES
        ],
        "categories": categories,
        "missing_categories": missing,
        "claim": (
            "T011-R2 paired Path-C re-extraction covers calmness, desperation, "
            "frustration and relaxation only. Anxiety, fear and neutral lack "
            "independent re-extraction evidence."
        ),
    }
