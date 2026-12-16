"""Prompt-clustered pooled routing-disagreement calculations (T008-A-R1).

Implements the preregistered analysis that replaces the retired per-site 2×
criterion. Does not reinstate 2× multipliers or impose a universal 6% floor.
"""

from __future__ import annotations

import math
from typing import Any

from torch import Tensor

from routerinterp.fidelity.differential_harness import site_identity_disagreement_rate
from routerinterp.runtime.huginn import RoutingIndex
from routerinterp.runtime.moe import RoutingTrace
from routerinterp.validation.t008_preregistration import (
    pooled_routing_disagreement_analysis,
    zero_denominator_policy,
)


def pool_routing_disagreement_within_prompt(
    routing_a: dict[RoutingIndex, RoutingTrace],
    routing_b: dict[RoutingIndex, RoutingTrace],
) -> dict[str, Any]:
    """Sum unordered top-2 disagreements over sites; divide by pooled tokens."""
    if set(routing_a.keys()) != set(routing_b.keys()):
        return {
            "ok": False,
            "status": "inconclusive",
            "reason": "routing_key_set_mismatch",
            "pooled_disagreements": None,
            "pooled_denominator": None,
            "pooled_rate": None,
        }
    n_dis = 0
    n_tok = 0
    per_site: dict[str, Any] = {}
    for key in sorted(routing_a.keys(), key=lambda k: (k[0], k[1], k[2])):
        label = f"{key[0]}|{key[1]}|{key[2]}"
        d = site_identity_disagreement_rate(
            routing_a[key].indices, routing_b[key].indices
        )
        n_dis += int(d["n_disagree"])
        n_tok += int(d["n_tokens"])
        per_site[label] = d
    if n_tok == 0:
        return {
            "ok": False,
            "status": "inconclusive",
            "reason": "zero_denominator",
            "pooled_disagreements": n_dis,
            "pooled_denominator": 0,
            "pooled_rate": None,
            "per_site": per_site,
            "zero_denominator_policy": zero_denominator_policy(),
        }
    rate = n_dis / n_tok
    return {
        "ok": True,
        "status": "evaluated",
        "pooled_disagreements": n_dis,
        "pooled_denominator": n_tok,
        "pooled_rate": rate,
        "n_sites": len(per_site),
        "per_site": per_site,
        "analysis": pooled_routing_disagreement_analysis()["within_prompt"],
    }


def compare_to_numerical_floor(
    *,
    treatment_pooled_rate: float | None,
    floor_pooled_rate: float | None,
    treatment_denominator: int | None,
    floor_denominator: int | None,
    identity_contrast: bool = False,
) -> dict[str, Any]:
    """Apply preregistered floor comparison with exact-zero handling.

    Identity contrasts require pooled_rate == 0.
    Numerical-floor contrasts: when floor == 0 require treatment == 0;
    when floor > 0 require treatment <= floor (no 2× multiplier).
    """
    if (
        treatment_pooled_rate is None
        or floor_pooled_rate is None
        or treatment_denominator is None
        or floor_denominator is None
        or int(treatment_denominator) == 0
        or int(floor_denominator) == 0
    ):
        return {
            "status": "inconclusive",
            "passed": False,
            "reason": "zero_denominator_or_undefined_rate",
            "treatment_pooled_rate": treatment_pooled_rate,
            "floor_pooled_rate": floor_pooled_rate,
            "per_site_2x_multiplier_applied": False,
            "universal_6pct_floor_applied": False,
        }

    treat = float(treatment_pooled_rate)
    floor = float(floor_pooled_rate)
    if treat < 0.0 or floor < 0.0:
        raise ValueError("rates must be non-negative")

    if identity_contrast:
        passed = treat == 0.0
        return {
            "status": "evaluated",
            "passed": passed,
            "reason": (
                "identity_requires_exact_zero"
                if passed
                else "identity_nonzero_disagreement"
            ),
            "treatment_pooled_rate": treat,
            "floor_pooled_rate": floor,
            "threshold": 0.0,
            "per_site_2x_multiplier_applied": False,
            "universal_6pct_floor_applied": False,
            "rule": "identity_pooled_rate == 0",
        }

    if floor == 0.0:
        passed = treat == 0.0
        return {
            "status": "evaluated",
            "passed": passed,
            "reason": (
                "zero_floor_requires_exact_zero_disagreement"
                if passed
                else "zero_floor_but_nonzero_disagreement"
            ),
            "treatment_pooled_rate": treat,
            "floor_pooled_rate": floor,
            "threshold": 0.0,
            "per_site_2x_multiplier_applied": False,
            "universal_6pct_floor_applied": False,
            "rule": "treatment_rate == 0 when floor_rate == 0",
            "zero_denominator_policy": zero_denominator_policy(),
        }

    # No 2× multiplier: treatment must not exceed the matched floor rate.
    passed = treat <= floor + 0.0
    return {
        "status": "evaluated",
        "passed": passed,
        "reason": "within_floor_rate" if passed else "exceeds_floor_rate",
        "treatment_pooled_rate": treat,
        "floor_pooled_rate": floor,
        "threshold": floor,
        "per_site_2x_multiplier_applied": False,
        "universal_6pct_floor_applied": False,
        "rule": "treatment_pooled_rate <= floor_pooled_rate (no 2x)",
    }


def aggregate_prompt_clustered_rates(
    prompt_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Mean / SD of prompt-level pooled rates; cluster unit = prompt_id."""
    rates: list[float] = []
    inconclusive = 0
    for row in prompt_rows:
        rate = row.get("pooled_rate")
        if rate is None or row.get("status") == "inconclusive":
            inconclusive += 1
            continue
        rates.append(float(rate))
    if not rates:
        return {
            "ok": False,
            "n_prompts": len(prompt_rows),
            "n_evaluated": 0,
            "n_inconclusive": inconclusive,
            "mean_pooled_rate": None,
            "sd_pooled_rate": None,
            "clustering": "prompt_id",
        }
    mean = sum(rates) / len(rates)
    if len(rates) == 1:
        sd = 0.0
    else:
        var = sum((r - mean) ** 2 for r in rates) / (len(rates) - 1)
        sd = math.sqrt(var)
    sorted_rates = sorted(rates)
    lo = sorted_rates[0]
    hi = sorted_rates[-1]
    return {
        "ok": inconclusive == 0,
        "n_prompts": len(prompt_rows),
        "n_evaluated": len(rates),
        "n_inconclusive": inconclusive,
        "mean_pooled_rate": mean,
        "sd_pooled_rate": sd,
        "min_pooled_rate": lo,
        "max_pooled_rate": hi,
        "clustering": "prompt_id",
        "summary": "mean_of_prompt_pooled_rates",
        "per_site_2x_multiplier_applied": False,
        "universal_6pct_floor_applied": False,
    }


def prompt_clustered_floor_comparison(
    treatment_rows: list[dict[str, Any]],
    floor_rows: list[dict[str, Any]],
    *,
    identity_contrast: bool = False,
) -> dict[str, Any]:
    """Pair prompt-level treatment vs floor rows; aggregate acceptance."""
    by_id_t = {r["prompt_id"]: r for r in treatment_rows}
    by_id_f = {r["prompt_id"]: r for r in floor_rows}
    if set(by_id_t) != set(by_id_f):
        return {
            "ok": False,
            "reason": "prompt_id_set_mismatch",
            "passed": False,
        }
    site_results: dict[str, dict[str, Any]] = {}
    for pid in sorted(by_id_t):
        t = by_id_t[pid]
        f = by_id_f[pid]
        site_results[pid] = compare_to_numerical_floor(
            treatment_pooled_rate=t.get("pooled_rate"),
            floor_pooled_rate=f.get("pooled_rate"),
            treatment_denominator=t.get("pooled_denominator"),
            floor_denominator=f.get("pooled_denominator"),
            identity_contrast=identity_contrast,
        )
    n_pass = sum(1 for r in site_results.values() if r.get("passed") is True)
    n_fail = sum(
        1
        for r in site_results.values()
        if r.get("status") == "evaluated" and r.get("passed") is False
    )
    n_inc = sum(
        1 for r in site_results.values() if r.get("status") == "inconclusive"
    )
    treat_agg = aggregate_prompt_clustered_rates(treatment_rows)
    floor_agg = aggregate_prompt_clustered_rates(floor_rows)
    ok = n_pass == len(site_results) and n_fail == 0 and n_inc == 0
    return {
        "ok": ok,
        "passed": ok,
        "n_prompts": len(site_results),
        "n_passed": n_pass,
        "n_failed": n_fail,
        "n_inconclusive": n_inc,
        "per_prompt": site_results,
        "treatment_aggregate": treat_agg,
        "floor_aggregate": floor_agg,
        "per_site_2x_multiplier_applied": False,
        "universal_6pct_floor_applied": False,
        "identity_contrast": identity_contrast,
        "analysis_id": pooled_routing_disagreement_analysis()["analysis_id"],
    }


def pool_observed_repeat_floor(
    routing_repeats: list[dict[RoutingIndex, RoutingTrace]],
) -> dict[str, Any]:
    """Pool observed repeated-forward disagreements against the first forward.

    The numerical floor is the observed repeat-vs-baseline disagreement count
    and token-site denominator. Synthetic zero floors are not substituted.
    """
    if len(routing_repeats) < 2:
        return {
            "ok": False,
            "status": "inconclusive",
            "reason": "insufficient_repeats_for_observed_floor",
            "n_repeats": len(routing_repeats),
            "pooled_disagreements": None,
            "pooled_denominator": None,
            "pooled_rate": None,
            "synthetic_zero_floor": False,
        }
    base = routing_repeats[0]
    n_dis = 0
    n_tok = 0
    per_repeat: list[dict[str, Any]] = []
    for i, routing in enumerate(routing_repeats[1:], start=1):
        pool = pool_routing_disagreement_within_prompt(base, routing)
        if pool.get("status") != "evaluated":
            return {
                "ok": False,
                "status": "inconclusive",
                "reason": pool.get("reason") or "repeat_pool_inconclusive",
                "n_repeats": len(routing_repeats),
                "failed_repeat": i,
                "pooled_disagreements": None,
                "pooled_denominator": None,
                "pooled_rate": None,
                "synthetic_zero_floor": False,
                "per_repeat": per_repeat + [{"repeat": i, "pool": pool}],
            }
        n_dis += int(pool["pooled_disagreements"])
        n_tok += int(pool["pooled_denominator"])
        per_repeat.append(
            {
                "repeat": i,
                "pooled_disagreements": int(pool["pooled_disagreements"]),
                "pooled_denominator": int(pool["pooled_denominator"]),
                "pooled_rate": pool["pooled_rate"],
            }
        )
    if n_tok == 0:
        return {
            "ok": False,
            "status": "inconclusive",
            "reason": "zero_denominator",
            "n_repeats": len(routing_repeats),
            "pooled_disagreements": n_dis,
            "pooled_denominator": 0,
            "pooled_rate": None,
            "per_repeat": per_repeat,
            "synthetic_zero_floor": False,
            "zero_denominator_policy": zero_denominator_policy(),
        }
    return {
        "ok": True,
        "status": "evaluated",
        "n_repeats": len(routing_repeats),
        "n_pairwise_vs_baseline": len(routing_repeats) - 1,
        "pooled_disagreements": n_dis,
        "pooled_denominator": n_tok,
        "pooled_rate": n_dis / n_tok,
        "per_repeat": per_repeat,
        "synthetic_zero_floor": False,
        "source": "observed_repeated_forward_disagreement",
        "analysis": pooled_routing_disagreement_analysis()["within_prompt"],
    }


def pooled_disagreement_from_index_tensors(
    indices_a: Tensor,
    indices_b: Tensor,
) -> dict[str, Any]:
    """Convenience single-site pool (used in unit tests)."""
    d = site_identity_disagreement_rate(indices_a, indices_b)
    denom = int(d["n_tokens"])
    if denom == 0:
        return {
            "ok": False,
            "status": "inconclusive",
            "reason": "zero_denominator",
            "pooled_disagreements": int(d["n_disagree"]),
            "pooled_denominator": 0,
            "pooled_rate": None,
        }
    return {
        "ok": True,
        "status": "evaluated",
        "pooled_disagreements": int(d["n_disagree"]),
        "pooled_denominator": denom,
        "pooled_rate": float(d["rate"]),
    }
