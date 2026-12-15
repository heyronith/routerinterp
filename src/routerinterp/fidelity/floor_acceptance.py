"""Executable 2× benign-floor acceptance gates (ITR-01-R1-A / F2).

Site-specific. Exact-zero floor ⇒ absolute disagreement must be exactly 0.
Insufficient samples ⇒ inconclusive (do not pass). No post-hoc relaxation.
"""

from __future__ import annotations

from typing import Any


def site_floor_acceptance(
    *,
    disagreement_rate: float,
    benign_floor_rate: float | None,
    n_tokens: int,
    min_tokens: int = 1,
) -> dict[str, Any]:
    """Apply the preregistered 2× floor rule at one routing site.

    Parameters
    ----------
    disagreement_rate
        Unordered top-2 identity disagreement rate of locked runtime vs path D
        at this site (fraction in [0, 1]).
    benign_floor_rate
        Same-path B=1 vs B=2 (identical_batch_init) disagreement rate, or None
        if undefined.
    n_tokens
        Token count contributing to the site aggregate.
    """
    if n_tokens < min_tokens or benign_floor_rate is None:
        return {
            "status": "inconclusive",
            "passed": False,
            "reason": "insufficient_samples_or_undefined_floor",
            "disagreement_rate": float(disagreement_rate),
            "benign_floor_rate": benign_floor_rate,
            "n_tokens": int(n_tokens),
            "threshold": None,
        }

    floor = float(benign_floor_rate)
    disag = float(disagreement_rate)
    if floor < 0.0 or disag < 0.0:
        raise ValueError("rates must be non-negative")
    if floor == 0.0:
        passed = disag == 0.0
        return {
            "status": "evaluated",
            "passed": passed,
            "reason": (
                "zero_floor_requires_exact_zero_disagreement"
                if passed
                else "zero_floor_but_nonzero_disagreement"
            ),
            "disagreement_rate": disag,
            "benign_floor_rate": floor,
            "threshold": 0.0,
            "n_tokens": int(n_tokens),
            "rule": "disagreement_rate == 0 when floor == 0",
        }

    threshold = 2.0 * floor
    passed = disag <= threshold + 0.0  # no epsilon cushion
    return {
        "status": "evaluated",
        "passed": passed,
        "reason": "within_2x_floor" if passed else "exceeds_2x_floor",
        "disagreement_rate": disag,
        "benign_floor_rate": floor,
        "threshold": threshold,
        "n_tokens": int(n_tokens),
        "rule": "disagreement_rate <= 2 * benign_floor_rate",
    }


def aggregate_site_floor_results(
    site_results: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate per-site floor gates; any failure or inconclusive blocks pass."""
    n = len(site_results)
    n_pass = sum(1 for r in site_results.values() if r.get("passed") is True)
    n_fail = sum(
        1
        for r in site_results.values()
        if r.get("status") == "evaluated" and r.get("passed") is False
    )
    n_inconclusive = sum(
        1 for r in site_results.values() if r.get("status") == "inconclusive"
    )
    return {
        "n_sites": n,
        "n_passed": n_pass,
        "n_failed": n_fail,
        "n_inconclusive": n_inconclusive,
        "all_sites_passed": (
            n > 0 and n_pass == n and n_fail == 0 and n_inconclusive == 0
        ),
        "post_hoc_threshold_adjustment_forbidden": True,
        "ok": n > 0 and n_pass == n and n_fail == 0 and n_inconclusive == 0,
    }
