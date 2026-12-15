"""Item-level predictions, paired effects, and confidence intervals (T005-S2-D)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any


def wilson_score_interval(
    successes: int,
    n: int,
    *,
    z: float = 1.96,
) -> dict[str, float]:
    """Wilson score CI for a binomial proportion (reported as percentage points)."""
    if n < 1:
        raise ValueError("n must be positive")
    if successes < 0 or successes > n:
        raise ValueError("successes out of range")
    phat = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (phat + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt(phat * (1.0 - phat) / n + z2 / (4.0 * n * n))
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    return {
        "n": float(n),
        "successes": float(successes),
        "proportion": phat,
        "acc_pp": phat * 100.0,
        "ci_low_pp": lo * 100.0,
        "ci_high_pp": hi * 100.0,
        "z": z,
        "method": "wilson",
    }


def accuracy_ci_from_details(details: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Build Wilson CI from per-item Acc (0 or 100)."""
    if not details:
        raise ValueError("empty details")
    successes = sum(1 for d in details if float(d.get("acc", 0.0)) >= 100.0)
    n = len(details)
    ci = wilson_score_interval(successes, n)
    return {
        "n": n,
        "n_correct": successes,
        "acc_pp": ci["acc_pp"],
        "wilson_ci_95_pp": {
            "low": ci["ci_low_pp"],
            "high": ci["ci_high_pp"],
        },
        "method": "wilson",
    }


def item_level_rows(
    details: Sequence[dict[str, Any]],
    *,
    index_key: str = "index",
) -> list[dict[str, Any]]:
    """Normalize per-example prediction rows for evidence dumps."""
    rows: list[dict[str, Any]] = []
    for i, d in enumerate(details):
        item_id = d.get("item_id", d.get(index_key, i))
        rows.append(
            {
                "item_id": item_id,
                "index": int(d.get(index_key, i)),
                "label": int(d["label"]),
                "pred": int(d["pred"]),
                "correct": bool(float(d.get("acc", 0.0)) >= 100.0),
                "acc_pp": float(d.get("acc", 0.0)),
                "nll": list(d.get("nll") or []),
                "frozen": d.get("frozen"),
            }
        )
    return rows


def verify_paired_item_alignment(
    baseline_details: Sequence[dict[str, Any]],
    treatment_details: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Require identical original item IDs in identical order for paired scoring."""
    if len(baseline_details) != len(treatment_details):
        return {
            "ok": False,
            "reason": "length_mismatch",
            "n_baseline": len(baseline_details),
            "n_treatment": len(treatment_details),
        }
    mismatches: list[dict[str, Any]] = []
    for i, (b, t) in enumerate(zip(baseline_details, treatment_details, strict=True)):
        b_id = b.get("item_id", b.get("index"))
        t_id = t.get("item_id", t.get("index"))
        if b_id != t_id or b.get("index") != t.get("index"):
            mismatches.append(
                {
                    "position": i,
                    "baseline_item_id": b_id,
                    "treatment_item_id": t_id,
                    "baseline_index": b.get("index"),
                    "treatment_index": t.get("index"),
                }
            )
    return {
        "ok": not mismatches,
        "n": len(baseline_details),
        "mismatches": mismatches[:20],
        "n_mismatches": len(mismatches),
    }


def _binom_pmf(n: int, k: int) -> float:
    """Binomial(n, 0.5) PMF without SciPy."""
    if k < 0 or k > n:
        return 0.0
    # C(n,k) / 2^n via multiplicative formula
    if k > n - k:
        k = n - k
    num = 1.0
    for i in range(k):
        num *= (n - i) / (i + 1)
    return num / (2.0**n)


def mcnemar_exact_two_sided(b_only: int, t_only: int) -> dict[str, Any]:
    """Exact two-sided McNemar (binomial mid-null on discordant pairs).

    Under H0 of equal marginal correctness, discordant outcomes are fair coin
    flips. Uses the standard two-sided exact binomial sum over outcomes at
    least as extreme as the observed split.
    """
    if b_only < 0 or t_only < 0:
        raise ValueError("discordant counts must be non-negative")
    n_disc = b_only + t_only
    if n_disc == 0:
        return {
            "n_discordant": 0,
            "baseline_only": b_only,
            "treatment_only": t_only,
            "statistic_chi2_continuity": None,
            "p_exact_two_sided": 1.0,
            "method": "exact_binomial_discordant",
            "note": "no_discordant_pairs",
        }
    # Continuity-corrected McNemar chi-square (Edwards 1948).
    chi2 = (abs(b_only - t_only) - 1) ** 2 / n_disc
    # Exact two-sided McNemar: 2 * sum_{k=0}^{min(b,c)} Binom(n, k) / 2^n.
    k_min = min(b_only, t_only)
    tail = sum(_binom_pmf(n_disc, k) for k in range(k_min + 1))
    p_value = min(1.0, 2.0 * tail)
    return {
        "n_discordant": n_disc,
        "baseline_only": b_only,
        "treatment_only": t_only,
        "statistic_chi2_continuity": chi2,
        "p_exact_two_sided": p_value,
        "method": "exact_binomial_discordant",
        "chi2_method": "edwards_continuity_correction",
    }


def paired_intervention_effects(
    baseline_details: Sequence[dict[str, Any]],
    treatment_details: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Paired item-level baseline vs treatment (e.g. ARC-Easy frozen).

    Reports McNemar discordant counts / exact test and a normal-approx CI on
    the paired accuracy delta treated as a mean of per-item {−100,0,+100}
    changes.
    """
    if len(baseline_details) != len(treatment_details):
        raise ValueError("baseline/treatment length mismatch")
    if not baseline_details:
        raise ValueError("empty paired details")
    n = len(baseline_details)
    b_correct = [float(d.get("acc", 0.0)) >= 100.0 for d in baseline_details]
    t_correct = [float(d.get("acc", 0.0)) >= 100.0 for d in treatment_details]
    both = sum(1 for b, t in zip(b_correct, t_correct, strict=True) if b and t)
    neither = sum(
        1 for b, t in zip(b_correct, t_correct, strict=True) if (not b) and (not t)
    )
    b_only = sum(1 for b, t in zip(b_correct, t_correct, strict=True) if b and not t)
    t_only = sum(1 for b, t in zip(b_correct, t_correct, strict=True) if t and not b)
    baseline_acc = 100.0 * sum(b_correct) / n
    treatment_acc = 100.0 * sum(t_correct) / n
    delta_pp = treatment_acc - baseline_acc
    # Approximate CI on mean per-item delta in {−100,0,+100}.
    item_deltas = [
        (100.0 if t else 0.0) - (100.0 if b else 0.0)
        for b, t in zip(b_correct, t_correct, strict=True)
    ]
    mean = sum(item_deltas) / n
    var = sum((x - mean) ** 2 for x in item_deltas) / max(n - 1, 1)
    se = math.sqrt(var / n)
    z = 1.96
    mcnemar = {
        "both_correct": both,
        "neither_correct": neither,
        "baseline_only": b_only,
        "treatment_only": t_only,
        "test": mcnemar_exact_two_sided(b_only, t_only),
    }
    return {
        "n": n,
        "baseline_acc_pp": baseline_acc,
        "treatment_acc_pp": treatment_acc,
        "delta_pp": delta_pp,
        "mcnemar": mcnemar,
        "delta_ci_95_pp": {
            "low": mean - z * se,
            "high": mean + z * se,
            "method": "normal_approx_paired_item_deltas",
            "se_pp": se,
            "mean_pp": mean,
        },
        "item_deltas_pp": item_deltas,
    }


def pilot_report_bundle(
    *,
    hellaswag: dict[str, Any] | None,
    arc_easy_delta: dict[str, Any] | None,
) -> dict[str, Any]:
    """Assemble item-level + CI report for the diagnostic pilot."""
    out: dict[str, Any] = {
        "task_id": "T005-S2-D-REPORT",
        "diagnostic_pilot_only": True,
        "not_full_benchmark_equivalence": True,
        "hellaswag": None,
        "arc_easy": None,
    }
    if hellaswag is not None:
        details = list(hellaswag.get("details") or [])
        out["hellaswag"] = {
            "aggregate": {
                "acc_pp": hellaswag.get("acc"),
                "n": hellaswag.get("n"),
            },
            "confidence": accuracy_ci_from_details(details) if details else None,
            "items": item_level_rows(details) if details else [],
        }
    if arc_easy_delta is not None:
        baseline = arc_easy_delta.get("baseline") or {}
        frozen = arc_easy_delta.get("frozen") or {}
        b_details = list(baseline.get("details") or [])
        f_details = list(frozen.get("details") or [])
        alignment = (
            verify_paired_item_alignment(b_details, f_details)
            if b_details and f_details
            else {"ok": False, "reason": "missing_details"}
        )
        paired = (
            paired_intervention_effects(b_details, f_details)
            if b_details and f_details and alignment.get("ok")
            else None
        )
        out["arc_easy"] = {
            "baseline": {
                "acc_pp": baseline.get("acc"),
                "n": baseline.get("n"),
                "confidence": (
                    accuracy_ci_from_details(b_details) if b_details else None
                ),
                "items": item_level_rows(b_details) if b_details else [],
            },
            "frozen": {
                "acc_pp": frozen.get("acc"),
                "n": frozen.get("n"),
                "confidence": (
                    accuracy_ci_from_details(f_details) if f_details else None
                ),
                "items": item_level_rows(f_details) if f_details else [],
            },
            "paired_item_alignment": alignment,
            "paired_intervention": paired,
            "delta_pp": arc_easy_delta.get("delta_pp"),
            "published_delta_pp": arc_easy_delta.get("published_delta_pp"),
        }
    return out
