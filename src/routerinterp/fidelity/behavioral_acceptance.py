"""Behavioral threshold evaluation without destroying raw results (T005-S2-I)."""

from __future__ import annotations

from typing import Any

from routerinterp.fidelity.thresholds import fidelity_acceptance_thresholds


def hellaswag_acceptance_range_pp() -> tuple[float, float, float]:
    thr = fidelity_acceptance_thresholds()["behavioral"]["B1_hellaswag_val_0shot_acc"]
    target = float(thr["published_target_pp"])
    tol = float(thr["absolute_tolerance_pp"])
    return target - tol, target + tol, target


def arc_easy_delta_acceptance_range_pp() -> tuple[float, float, float]:
    thr = fidelity_acceptance_thresholds()["behavioral"]["B2_arc_easy_frozen_expert"]
    target = float(thr["published_delta_pp"])
    tol = float(thr["absolute_tolerance_pp"])
    return target - tol, target + tol, target


def evaluate_hellaswag_behavioral(acc_pp: float) -> dict[str, Any]:
    lo, hi, target = hellaswag_acceptance_range_pp()
    measured = float(acc_pp)
    ok = lo - 1e-12 <= measured <= hi + 1e-12
    return {
        "metric": "B1_hellaswag_val_0shot_acc",
        "measured_acc_pp": measured,
        "published_target_pp": target,
        "absolute_tolerance_pp": 1.0,
        "acceptance_range_pp": [lo, hi],
        "ok": ok,
        "thresholds_relaxed": False,
    }


def evaluate_arc_easy_behavioral(delta_pp: float) -> dict[str, Any]:
    lo, hi, target = arc_easy_delta_acceptance_range_pp()
    measured = float(delta_pp)
    ok = lo - 1e-12 <= measured <= hi + 1e-12
    sign_ok = (measured < 0) == (target < 0)
    return {
        "metric": "B2_arc_easy_frozen_expert",
        "measured_delta_pp": measured,
        "published_delta_pp": target,
        "absolute_tolerance_pp": 1.5,
        "acceptance_range_pp": [lo, hi],
        "sign_must_match_published": True,
        "sign_ok": sign_ok,
        "ok": ok and sign_ok,
        "thresholds_relaxed": False,
    }
