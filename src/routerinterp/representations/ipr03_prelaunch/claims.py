"""Claim reporting from stored statistical units. Does not recompute units."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_prelaunch.spec import (
    F9_LEXICAL_SPECIFICITY,
    PRIMARY_LEXICAL_CONTRASTS,
    SELECTED_ITERATION,
)

UNIT_AUDIT = Path("execution_records/ipr_03_readiness/statistical_unit_audit.json")


def joint_ac12_rule(ci95_low: float | None, permutation_p: float | None) -> bool:
    """AC1.2 requires residualized CI lower bound > 0.5 and p ≤ 0.05."""
    if ci95_low is None or permutation_p is None:
        return False
    return float(ci95_low) > 0.5 and float(permutation_p) <= 0.05


def load_stored_unit_audit(root: Path | None = None) -> dict[str, Any]:
    path = Path(root or repo_root()) / UNIT_AUDIT
    return json.loads(path.read_text(encoding="utf-8"))


def claim_report(root: Path | None = None) -> dict[str, Any]:
    audit = load_stored_unit_audit(root)
    rows = []
    disagreements = []
    selected = []
    for unit in audit["units"]:
        if unit.get("supplement"):
            continue
        resid = unit.get("residualized_direction") or {}
        stored_ci = bool(resid.get("stored_meets_ac12_ci_rule"))
        joint = joint_ac12_rule(resid.get("ci95_low"), resid.get("permutation_p"))
        stored_joint = resid.get(
            "joint_ac12_rule_ci_lower_above_0_5_and_p_at_most_0_05"
        )
        if stored_joint is not None and bool(stored_joint) != joint:
            disagreements.append(unit["unit_id"])
        row = {
            "unit_id": unit["unit_id"],
            "ci95_low": resid.get("ci95_low"),
            "permutation_p": resid.get("permutation_p"),
            "stored_meets_ac12_ci_rule": stored_ci,
            "joint_ac12": joint,
            "ci_only_flag_is_not_the_joint_rule": stored_ci and not joint,
            "length_auroc": (unit.get("length_sensitivity") or {}).get("length_auroc"),
            "length_residual_auroc": (unit.get("length_sensitivity") or {}).get(
                "residualized_oof_length_residual_auroc"
            ),
        }
        rows.append(row)
        if str(unit["unit_id"]).endswith(f"__iter_{SELECTED_ITERATION}"):
            selected.append(row)
    primary = []
    for contrast in PRIMARY_LEXICAL_CONTRASTS:
        unit_id = f"{contrast}__iter_{SELECTED_ITERATION}"
        match = next(row for row in selected if row["unit_id"] == unit_id)
        primary.append(
            {
                **match,
                "lexical_specificity": F9_LEXICAL_SPECIFICITY,
            }
        )
    relaxation_fear = next(
        row
        for row in selected
        if row["unit_id"] == "relaxation_versus_fear__iter_0"
    )
    return {
        "ok": not disagreements and len(rows) == 105,
        "n_statistical_units": len(rows),
        "units_recomputed": False,
        "selected_iteration": SELECTED_ITERATION,
        "joint_rule": "ci95_low > 0.5 and permutation_p <= 0.05",
        "stored_meets_ac12_ci_rule_is_ci_only": True,
        "joint_disagreements_with_stored_audit": disagreements,
        "selected_iteration_units": selected,
        "primary_lexical_contrasts": primary,
        "f9_lexical_specificity": F9_LEXICAL_SPECIFICITY,
        "relaxation_versus_fear_iter_0_joint_ac12": relaxation_fear["joint_ac12"],
        "source_labelled_terminology": True,
        "established_affect_specificity_claimed": False,
        "claim_labels": {
            "desperation": "source-labelled desperation",
            "relaxation": "source-labelled relaxation",
        },
        "units": rows,
    }
