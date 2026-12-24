"""Preregistered PASS / INCONCLUSIVE / FAIL classification."""

from __future__ import annotations

from typing import Any


def classify_prospective_outcome(
    *,
    numerical_ok: bool,
    integrity_ok: bool,
    directional_ok: bool,
    superiority_ok: bool,
    dominance_ok: bool,
    mean_paired_positive: bool,
) -> dict[str, Any]:
    if not numerical_ok:
        outcome = "FAIL"
        failure_class = "numerical_failure"
    elif not integrity_ok:
        outcome = "FAIL"
        failure_class = "integrity_failure"
    elif not directional_ok:
        outcome = "FAIL"
        failure_class = "scientific_failure"
    elif superiority_ok and dominance_ok:
        outcome = "PASS"
        failure_class = None
    elif mean_paired_positive:
        outcome = "INCONCLUSIVE"
        failure_class = None
    else:
        outcome = "FAIL"
        failure_class = "scientific_failure"
    return {
        "ok": outcome == "PASS",
        "outcome": outcome,
        "failure_class": failure_class,
        "numerical_ok": bool(numerical_ok),
        "integrity_ok": bool(integrity_ok),
        "directional_ok": bool(directional_ok),
        "superiority_ok": bool(superiority_ok),
        "dominance_ok": bool(dominance_ok),
        "mean_paired_positive": bool(mean_paired_positive),
        "rules": {
            "PASS": (
                "All numerical, integrity, superiority and dominance gates pass."
            ),
            "INCONCLUSIVE": (
                "Technically valid results with positive but insufficiently "
                "supported effects."
            ),
            "FAIL": (
                "Numerical, integrity or directional-effect requirements are "
                "not met. Numerical failure is distinct from scientific failure."
            ),
        },
        "forbidden_after_unblinding": [
            "reruns",
            "dose_changes",
            "prompt_substitutions",
            "direction_optimization",
        ],
    }
