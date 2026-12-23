"""T013 analysis path. Enforces the amended lock and refuses T013 execution."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_integration.inference import (
    decide_family,
    family_magnitude_inference,
    pattern_inference,
    router_logit_matched_secondary,
)
from routerinterp.representations.ipr03_integration.pins import (
    load_methodology_amendment_expected_sha256,
)
from routerinterp.representations.ipr03_prelaunch.locks import (
    enforce_methodology_amendment,
)
from routerinterp.representations.ipr03_prelaunch.spec import NATURAL_SD_STRENGTH_GRID
from routerinterp.representations.ipr03_r2.fn2_ops import enforce_fn2_lock

AMENDMENT = Path(
    "execution_records/ipr_03_prelaunch/methodology_lock_amendment.json"
)
HISTORICAL_LOCK = Path("execution_records/ipr_03_r4_1/methodology_lock.json")
T013_EXECUTION_AUTHORIZED = False


def refuse_t013_execution() -> None:
    if not T013_EXECUTION_AUTHORIZED:
        raise PreflightError("T013 execution is not authorized")


def enforce_t013_locks(root: Path | None = None) -> dict[str, Any]:
    base = Path(root or repo_root())
    historical = enforce_fn2_lock(base / HISTORICAL_LOCK)
    amendment_path = base / AMENDMENT
    amended = enforce_methodology_amendment(
        amendment_path,
        expected_sha256=load_methodology_amendment_expected_sha256(),
    )
    return {
        "ok": True,
        "historical_lock_sha256": historical["lock_sha256"],
        "amendment_lock_sha256": amended["lock_sha256"],
        "historical_requirements_retained": True,
    }


def run_t013_analysis(
    payload: dict[str, Any],
    *,
    root: Path | None = None,
) -> dict[str, Any]:
    """Analyse supplied intervention outputs. Does not execute T013 forwards."""
    if payload.get("execute_t013"):
        refuse_t013_execution()
    locks = enforce_t013_locks(root)
    strengths = payload.get("strengths") or {}
    missing_strengths = [
        str(level)
        for level in NATURAL_SD_STRENGTH_GRID
        if str(level) not in strengths and level not in strengths
    ]
    if missing_strengths:
        return {
            "ok": False,
            "t013_executed": False,
            "status": "inconclusive",
            "reason": "missing_eligible_natural_range_strength",
            "missing_strengths": missing_strengths,
            "locks": locks,
        }
    normalized = {
        str(level): (
            strengths[str(level)] if str(level) in strengths else strengths[level]
        )
        for level in NATURAL_SD_STRENGTH_GRID
    }
    for level, block in normalized.items():
        if block.get("ensembles") is None or block.get("realized_matches") is None:
            return {
                "ok": False,
                "t013_executed": False,
                "status": "inconclusive",
                "reason": "missing_ensemble_or_realized_norm_validation",
                "strength": level,
                "locks": locks,
            }
    family = family_magnitude_inference(
        normalized,
        n_resamples=int(payload.get("n_resamples") or 200),
        seed=int(payload.get("seed") or 20261224),
    )
    pattern = pattern_inference(
        affect_topic_shifts=payload["affect_topic_shifts"],
        discriminant_topic_shifts=payload["discriminant_topic_shifts"],
        random_topic_shifts=payload["random_topic_shifts"],
        natural_target=payload.get("natural_target"),
        n_bootstrap=int(payload.get("n_resamples") or 200),
        seed=int(payload.get("seed") or 20261224),
    )
    decision_strength = str(payload["decision_strength"])
    decision = decide_family(family, pattern, decision_strength=decision_strength)
    secondary = None
    if payload.get("router_logit_secondary") is not None:
        secondary = router_logit_matched_secondary(**payload["router_logit_secondary"])
    return {
        "ok": True,
        "t013_executed": False,
        "locks": locks,
        "family": family,
        "pattern": pattern,
        "decision": decision,
        "router_logit_matched_controls": secondary
        or {
            "role": "secondary_geometric_analysis",
            "status": "not_supplied",
            "primary_decision_unchanged": True,
        },
    }
