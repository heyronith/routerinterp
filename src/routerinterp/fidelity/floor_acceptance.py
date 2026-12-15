"""Executable 2× benign-floor acceptance gates (ITR-01-R1-A / R1-B).

Site-specific. Exact-zero floor ⇒ absolute disagreement must be exactly 0.
Insufficient samples ⇒ inconclusive (do not pass). No post-hoc relaxation.
R1-B: require matched token denominators between disagreement and floor rates.
"""

from __future__ import annotations

from typing import Any


def site_floor_acceptance(
    *,
    disagreement_rate: float,
    benign_floor_rate: float | None,
    n_tokens: int,
    min_tokens: int = 1,
    floor_n_tokens: int | None = None,
) -> dict[str, Any]:
    """Apply the preregistered 2× floor rule at one routing site.

    ``floor_n_tokens`` must match ``n_tokens`` when provided (matched
    denominators). Mismatch ⇒ inconclusive (do not pass).
    """
    if (
        floor_n_tokens is not None
        and int(floor_n_tokens) != int(n_tokens)
    ):
        return {
            "status": "inconclusive",
            "passed": False,
            "reason": "token_denominator_mismatch",
            "disagreement_rate": float(disagreement_rate),
            "benign_floor_rate": benign_floor_rate,
            "n_tokens": int(n_tokens),
            "floor_n_tokens": int(floor_n_tokens),
            "threshold": None,
        }

    if n_tokens < min_tokens or benign_floor_rate is None:
        return {
            "status": "inconclusive",
            "passed": False,
            "reason": "insufficient_samples_or_undefined_floor",
            "disagreement_rate": float(disagreement_rate),
            "benign_floor_rate": benign_floor_rate,
            "n_tokens": int(n_tokens),
            "floor_n_tokens": floor_n_tokens,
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
            "floor_n_tokens": (
                int(floor_n_tokens) if floor_n_tokens is not None else int(n_tokens)
            ),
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
        "floor_n_tokens": (
            int(floor_n_tokens) if floor_n_tokens is not None else int(n_tokens)
        ),
        "rule": "disagreement_rate <= 2 * benign_floor_rate",
    }


def aggregate_site_floor_results(
    site_results: dict[str, dict[str, Any]],
    *,
    expected_n_sites: int | None = None,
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
    coverage_ok = expected_n_sites is None or n == int(expected_n_sites)
    # Scientific gates are independent of dataset / site-count coverage (ITR-01-R2).
    ok_scientific = (
        n > 0 and n_pass == n and n_fail == 0 and n_inconclusive == 0
    )
    ok_coverage = coverage_ok
    all_passed = ok_scientific and ok_coverage
    return {
        "n_sites": n,
        "expected_n_sites": expected_n_sites,
        "routing_key_coverage_complete": coverage_ok,
        "n_passed": n_pass,
        "n_failed": n_fail,
        "n_inconclusive": n_inconclusive,
        "all_sites_passed": all_passed,
        "ok_scientific": ok_scientific,
        "ok_coverage": ok_coverage,
        "post_hoc_threshold_adjustment_forbidden": True,
        "ok": all_passed,
    }
