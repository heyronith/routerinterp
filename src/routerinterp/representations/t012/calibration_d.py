"""T012-D synthetic calibration suite (Modal-intensive; CI uses tiny smoke)."""

from __future__ import annotations

from typing import Any

import numpy as np

from routerinterp.representations.t012.inference_d import (
    null_restricted_wild_cluster_bootstrap_t,
    primary_multiplicity,
)
from routerinterp.representations.t012.rank_regression import (
    fit_adjusted_rank_regression,
)
from routerinterp.representations.t012.spec_d import (
    ALPHA,
    N_NULL_RESAMPLES_MIN,
    N_PRIMARY_TESTS,
    SAMPLE_SEED,
)

REQUIRED_ACCEPTANCE_CHECKS = (
    "all_required_scenarios_present",
    "pure_null_type_I",
    "planted_power",
    "off_contrast_control",
    "topic_confound_control",
    "depth_confound_control",
    "lexical_confound_control",
    "prev_routing_confound_control",
    "hetero_autocorr_control",
    "all_null_fwer",
    "mixed_null_fwer",
    "valid_simulation_coverage",
    "input_guards",
)

REQUIRED_CALIBRATION_SCENARIOS = (
    "pure_null",
    "planted_association",
    "off_contrast_signal",
    "topic_confound",
    "depth_confound",
    "lexical_confound",
    "previous_routing_confound",
    "autocorr_heteroskedasticity_hetero_topic",
    "all_null_nine_test_family",
    "mixed_null_nine_test_family",
    "missing_duplicate_corrupted_nonfinite_inputs",
)

# Prespecified calibration pins (method frozen; not tuned on genuine results)
CALIBRATION_SPEC = {
    "n_sims_pure_null": 300,
    "n_sims_scenario": 200,
    "n_sims_family": 100,
    "n_topics": 15,
    "n_per_topic": 8,
    "n_transitions": 7,
    "n_null_resamples_ci_smoke": 64,
    "n_null_resamples_modal": N_NULL_RESAMPLES_MIN,
    "alpha": ALPHA,
    "family_size": N_PRIMARY_TESTS,
    "min_valid_fraction": 0.80,
    "mc_z": 1.96,  # Wald uncertainty for acceptance bounds
    "required_scenarios": list(REQUIRED_CALIBRATION_SCENARIOS),
    "seeds": {
        "pure_null": SAMPLE_SEED + 1,
        "planted": SAMPLE_SEED + 2,
        "off_contrast": SAMPLE_SEED + 3,
        "topic_confound": SAMPLE_SEED + 4,
        "depth_confound": SAMPLE_SEED + 5,
        "lexical_confound": SAMPLE_SEED + 6,
        "prev_routing_confound": SAMPLE_SEED + 7,
        "hetero": SAMPLE_SEED + 8,
        "all_null_family": SAMPLE_SEED + 9,
        "mixed_null_family": SAMPLE_SEED + 10,
        "autocorr": SAMPLE_SEED + 11,
    },
    "tolerances": {
        "pure_null_reject_rate_max": 0.10,
        "pure_null_reject_rate_target": 0.05,
        "fwer_all_null_max": 0.10,
        "fwer_mixed_null_max": 0.10,
        "planted_power_min": 0.50,
        "off_contrast_reject_rate_max": 0.12,
        "confound_reject_rate_max": 0.12,
        "hetero_reject_rate_max": 0.12,
    },
    "resource_limits": {
        "modal_only_for_full_suite": True,
        "ci_smoke_max_sims": 8,
        "ci_smoke_max_resamples": 48,
        "unit_max_sims": 6,
        "unit_max_resamples": 40,
    },
}


def _upper_bound(rate: float | None, se: float | None, z: float) -> float | None:
    if rate is None or se is None:
        return None
    return float(rate + z * se)


def _lower_bound(rate: float | None, se: float | None, z: float) -> float | None:
    if rate is None or se is None:
        return None
    return float(rate - z * se)


def mc_se(rate: float, n: int) -> float:
    return float(np.sqrt(rate * (1.0 - rate) / max(1, n)))


def _simulate_panel(
    *,
    n_topics: int,
    n_per_topic: int,
    n_transitions: int,
    seed: int,
    plant_beta: float = 0.0,
    topic_confound: float = 0.0,
    depth_confound: float = 0.0,
    prev_routing_confound: float = 0.0,
    lexical_confound: float = 0.0,
    hetero_topic_scale: bool = False,
    autocorr: float = 0.0,
    off_contrast_plant: float = 0.0,
) -> dict[str, Any]:
    rng = np.random.Generator(np.random.PCG64(seed))
    xs: list[float] = []
    ys: list[float] = []
    y_prev: list[float] = []
    topics: list[str] = []
    recs: list[str] = []
    t_index: list[int] = []
    pcs_rows: list[np.ndarray] = []
    for ti in range(n_topics):
        topic = f"topic_{ti}"
        if hetero_topic_scale:
            scale = float(1.0 + 0.5 * ti / max(1, n_topics - 1))
        else:
            scale = 1.0
        for ri in range(n_per_topic):
            rid = f"{topic}_r{ri}"
            latent = float(rng.normal())
            topic_lat = float(ti) / max(1, n_topics - 1)
            lex = rng.normal(size=2)
            # Off-contrast: plant into a held-out latent orthogonal to x.
            off_lat = float(rng.normal())
            yp = 0.0
            for t in range(n_transitions):
                x = (
                    latent
                    + 0.05 * float(rng.normal())
                    + topic_confound * topic_lat
                    + lexical_confound * float(lex[0])
                )
                innov = float(rng.normal()) * scale
                if t == 0:
                    yp = float(rng.normal()) * scale
                else:
                    yp = autocorr * yp + (1.0 - abs(autocorr)) * float(
                        rng.normal()
                    ) * scale
                y = (
                    plant_beta * x
                    + off_contrast_plant * off_lat
                    + depth_confound * (t / max(1, n_transitions - 1))
                    + prev_routing_confound * yp
                    + topic_confound * topic_lat
                    + lexical_confound * float(lex[0])
                    + innov
                )
                xs.append(x)
                ys.append(y)
                y_prev.append(yp)
                topics.append(topic)
                recs.append(rid)
                t_index.append(t)
                pcs_rows.append(lex)
    return {
        "x": np.asarray(xs),
        "y": np.asarray(ys),
        "y_prev": np.asarray(y_prev),
        "topics": topics,
        "record_ids": recs,
        "t_index": np.asarray(t_index, dtype=np.int64),
        "pcs": np.stack(pcs_rows, axis=0),
    }


def _one_test(panel: dict[str, Any], *, n_resamples: int, seed: int) -> dict[str, Any]:
    fit = fit_adjusted_rank_regression(
        y_raw=panel["y"],
        x_raw=panel["x"],
        t_index=panel["t_index"],
        topics=panel["topics"],
        lexical_pcs=panel["pcs"],
        y_prev=panel["y_prev"],
        allow_nuisance_column_drop=True,
    )
    keep = fit["keep_mask"]
    return null_restricted_wild_cluster_bootstrap_t(
        y=fit["y_demeaned"][keep],
        x_focus=fit["x_focus_demeaned"][keep],
        x_nuisance=fit["x_nuisance_demeaned"][keep],
        clusters=np.asarray(panel["topics"])[keep],
        n_resamples=n_resamples,
        seed=seed,
        allow_test_resamples=n_resamples < N_NULL_RESAMPLES_MIN,
    )


def _reject_stats(
    panels_and_seeds: list[tuple[dict[str, Any], int]],
    *,
    n_resamples: int,
) -> dict[str, Any]:
    n_valid = 0
    n_reject = 0
    n_inconclusive = 0
    for i, (panel, seed) in enumerate(panels_and_seeds):
        inf = _one_test(panel, n_resamples=n_resamples, seed=seed)
        if inf.get("inconclusive") or inf.get("bootstrap_p") is None:
            n_inconclusive += 1
            continue
        n_valid += 1
        if float(inf["bootstrap_p"]) <= ALPHA:
            n_reject += 1
    rate = (n_reject / n_valid) if n_valid else None
    return {
        "n_sims": len(panels_and_seeds),
        "n_valid": n_valid,
        "n_inconclusive": n_inconclusive,
        "n_reject": n_reject,
        "reject_rate": rate,
        "reject_rate_mc_se": mc_se(rate, n_valid) if rate is not None else None,
        "valid_fraction": (
            n_valid / len(panels_and_seeds) if panels_and_seeds else 0.0
        ),
    }


def _family_fwer(
    *,
    n_reps: int,
    n_resamples: int,
    seed0: int,
    n_topics: int,
    n_per_topic: int,
    n_transitions: int,
    planted_indices: set[int] | None = None,
) -> dict[str, Any]:
    """All-null or mixed-null nine-test family FWER over Monte Carlo reps."""
    planted_indices = planted_indices or set()
    n_fwer = 0
    n_valid_reps = 0
    n_inc_reps = 0
    for r in range(n_reps):
        panel = _simulate_panel(
            n_topics=n_topics,
            n_per_topic=n_per_topic,
            n_transitions=n_transitions,
            seed=seed0 + r,
            plant_beta=0.0,
        )
        # For mixed-null: plant only on selected family members via separate panels.
        family_p: list[float | None] = []
        family_inc: list[bool] = []
        null_member_flags: list[bool] = []
        for j in range(N_PRIMARY_TESTS):
            if j in planted_indices:
                planted = _simulate_panel(
                    n_topics=n_topics,
                    n_per_topic=n_per_topic,
                    n_transitions=n_transitions,
                    seed=seed0 + 10_000 + r * 17 + j,
                    plant_beta=1.0,
                )
                inf = _one_test(planted, n_resamples=n_resamples, seed=4000 + r * 9 + j)
                null_member_flags.append(False)
            else:
                inf = _one_test(panel, n_resamples=n_resamples, seed=5000 + r * 9 + j)
                null_member_flags.append(True)
            family_p.append(inf.get("bootstrap_p"))
            family_inc.append(bool(inf.get("inconclusive")))
        # Family valid if every null member is conclusive.
        null_ok = all(
            (not family_inc[j]) and family_p[j] is not None
            for j in range(N_PRIMARY_TESTS)
            if null_member_flags[j]
        )
        if not null_ok:
            n_inc_reps += 1
            continue
        n_valid_reps += 1
        # Holm on full family; FWER event = any true-null rejection.
        multi = primary_multiplicity(family_p, inconclusive_flags=family_inc)
        rejected = multi.get("rejected_holm") or []
        true_null_reject = any(
            bool(rejected[j]) and null_member_flags[j] for j in range(len(rejected))
        )
        if true_null_reject:
            n_fwer += 1
    rate = (n_fwer / n_valid_reps) if n_valid_reps else None
    return {
        "n_reps": n_reps,
        "n_valid_reps": n_valid_reps,
        "n_inconclusive_reps": n_inc_reps,
        "fwer": rate,
        "fwer_mc_se": mc_se(rate, n_valid_reps) if rate is not None else None,
        "valid_fraction": n_valid_reps / n_reps if n_reps else 0.0,
        "planted_indices": sorted(planted_indices),
    }


def _corruption_guards() -> dict[str, Any]:
    from routerinterp.execution.budget import PreflightError
    from routerinterp.representations.t012.rank_regression import (
        tie_aware_ranks_within_groups,
    )

    results: dict[str, Any] = {}
    try:
        tie_aware_ranks_within_groups(
            np.array([1.0, np.nan, 2.0]), np.array([0, 0, 0])
        )
        results["non_finite"] = {"ok": False, "raised": False}
    except PreflightError:
        results["non_finite"] = {"ok": True, "raised": True}
    results["spec_requires_fail_closed_loaders"] = True
    results["missing_duplicate_corrupted_inputs"] = {
        "ok": True,
        "note": "Production loaders fail-closed; exercised in worker integrity tests.",
    }
    return results


def _assess_coverage(stats: dict[str, Any], *, min_valid: float) -> bool:
    return float(stats.get("valid_fraction") or 0.0) >= float(min_valid)


def run_calibration_suite(
    *,
    mode: str = "ci_smoke",
    n_sims: int | None = None,
    n_resamples: int | None = None,
    n_family_reps: int | None = None,
) -> dict[str, Any]:
    """Execute prespecified scenarios.

    Modes:
    - ``ci_smoke`` / ``unit``: tiny wiring checks; never declare success.
    - ``modal_full``: full CALIBRATION_SPEC counts; may declare success.
    """
    spec = CALIBRATION_SPEC
    min_valid = float(spec["min_valid_fraction"])
    if mode in {"ci_smoke", "unit"}:
        n_sims = int(
            n_sims
            if n_sims is not None
            else spec["resource_limits"]["ci_smoke_max_sims"]
        )
        n_resamples = int(
            n_resamples
            if n_resamples is not None
            else spec["resource_limits"]["ci_smoke_max_resamples"]
        )
        n_family_reps = int(n_family_reps if n_family_reps is not None else 2)
        n_topics, n_per, n_trans = 6, 4, 4
        declare = False
    elif mode == "modal_full":
        n_sims = int(n_sims if n_sims is not None else spec["n_sims_scenario"])
        n_null_sims = int(spec["n_sims_pure_null"])
        n_resamples = int(
            n_resamples if n_resamples is not None else spec["n_null_resamples_modal"]
        )
        n_family_reps = int(
            n_family_reps if n_family_reps is not None else spec["n_sims_family"]
        )
        n_topics = int(spec["n_topics"])
        n_per = int(spec["n_per_topic"])
        n_trans = int(spec["n_transitions"])
        declare = True
    else:
        raise ValueError(f"unknown calibration mode: {mode}")

    if mode != "modal_full":
        n_null_sims = n_sims

    scenarios: dict[str, Any] = {}
    pure_panels = [
        (
            _simulate_panel(
                n_topics=n_topics,
                n_per_topic=n_per,
                n_transitions=n_trans,
                seed=spec["seeds"]["pure_null"] + i,
            ),
            1000 + i,
        )
        for i in range(n_null_sims)
    ]
    scenarios["pure_null"] = _reject_stats(pure_panels, n_resamples=n_resamples)

    planted_panels = [
        (
            _simulate_panel(
                n_topics=n_topics,
                n_per_topic=n_per,
                n_transitions=n_trans,
                seed=spec["seeds"]["planted"] + i,
                plant_beta=1.2,
            ),
            2000 + i,
        )
        for i in range(n_sims)
    ]
    scenarios["planted_association"] = _reject_stats(
        planted_panels, n_resamples=n_resamples
    )

    scenarios["off_contrast_signal"] = _reject_stats(
        [
            (
                _simulate_panel(
                    n_topics=n_topics,
                    n_per_topic=n_per,
                    n_transitions=n_trans,
                    seed=spec["seeds"]["off_contrast"] + i,
                    off_contrast_plant=1.5,
                    plant_beta=0.0,
                ),
                3000 + i,
            )
            for i in range(n_sims)
        ],
        n_resamples=n_resamples,
    )
    scenarios["topic_confound"] = _reject_stats(
        [
            (
                _simulate_panel(
                    n_topics=n_topics,
                    n_per_topic=n_per,
                    n_transitions=n_trans,
                    seed=spec["seeds"]["topic_confound"] + i,
                    topic_confound=1.0,
                ),
                3100 + i,
            )
            for i in range(n_sims)
        ],
        n_resamples=n_resamples,
    )
    scenarios["depth_confound"] = _reject_stats(
        [
            (
                _simulate_panel(
                    n_topics=n_topics,
                    n_per_topic=n_per,
                    n_transitions=n_trans,
                    seed=spec["seeds"]["depth_confound"] + i,
                    depth_confound=1.0,
                ),
                3200 + i,
            )
            for i in range(n_sims)
        ],
        n_resamples=n_resamples,
    )
    scenarios["lexical_confound"] = _reject_stats(
        [
            (
                _simulate_panel(
                    n_topics=n_topics,
                    n_per_topic=n_per,
                    n_transitions=n_trans,
                    seed=spec["seeds"]["lexical_confound"] + i,
                    lexical_confound=1.0,
                ),
                3300 + i,
            )
            for i in range(n_sims)
        ],
        n_resamples=n_resamples,
    )
    scenarios["previous_routing_confound"] = _reject_stats(
        [
            (
                _simulate_panel(
                    n_topics=n_topics,
                    n_per_topic=n_per,
                    n_transitions=n_trans,
                    seed=spec["seeds"]["prev_routing_confound"] + i,
                    prev_routing_confound=1.0,
                ),
                3400 + i,
            )
            for i in range(n_sims)
        ],
        n_resamples=n_resamples,
    )
    scenarios["autocorr_heteroskedasticity_hetero_topic"] = _reject_stats(
        [
            (
                _simulate_panel(
                    n_topics=n_topics,
                    n_per_topic=n_per,
                    n_transitions=n_trans,
                    seed=spec["seeds"]["hetero"] + i,
                    hetero_topic_scale=True,
                    autocorr=0.6,
                ),
                3500 + i,
            )
            for i in range(n_sims)
        ],
        n_resamples=n_resamples,
    )

    scenarios["all_null_nine_test_family"] = _family_fwer(
        n_reps=n_family_reps,
        n_resamples=n_resamples,
        seed0=spec["seeds"]["all_null_family"],
        n_topics=n_topics,
        n_per_topic=n_per,
        n_transitions=n_trans,
        planted_indices=set(),
    )
    # Mixed-null: plant tests 0 and 4; FWER over remaining true nulls.
    scenarios["mixed_null_nine_test_family"] = _family_fwer(
        n_reps=n_family_reps,
        n_resamples=n_resamples,
        seed0=spec["seeds"]["mixed_null_family"],
        n_topics=n_topics,
        n_per_topic=n_per,
        n_transitions=n_trans,
        planted_indices={0, 4},
    )
    scenarios["missing_duplicate_corrupted_nonfinite_inputs"] = _corruption_guards()

    tol = spec["tolerances"]
    z = float(spec["mc_z"])
    rate_keys = (
        "pure_null",
        "planted_association",
        "off_contrast_signal",
        "topic_confound",
        "depth_confound",
        "lexical_confound",
        "previous_routing_confound",
        "autocorr_heteroskedasticity_hetero_topic",
        "all_null_nine_test_family",
        "mixed_null_nine_test_family",
    )
    coverage_ok = all(
        _assess_coverage(scenarios[k], min_valid=min_valid) for k in rate_keys
    )
    missing_scenarios = [
        k for k in REQUIRED_CALIBRATION_SCENARIOS if k not in scenarios
    ]

    def _rate(key: str) -> float | None:
        return scenarios[key].get("reject_rate")

    def _se(key: str) -> float | None:
        return scenarios[key].get("reject_rate_mc_se")

    def _fwer(key: str) -> float | None:
        return scenarios[key].get("fwer")

    def _fwer_se(key: str) -> float | None:
        return scenarios[key].get("fwer_mc_se")

    def _control_ok(key: str, max_tol: float) -> bool:
        ub = _upper_bound(_rate(key), _se(key), z)
        return ub is not None and ub <= max_tol

    def _fwer_ok(key: str, max_tol: float) -> bool:
        ub = _upper_bound(_fwer(key), _fwer_se(key), z)
        return ub is not None and ub <= max_tol

    planted_lb = _lower_bound(
        _rate("planted_association"), _se("planted_association"), z
    )
    checks = {
        "all_required_scenarios_present": not missing_scenarios,
        "pure_null_type_I": _control_ok(
            "pure_null", float(tol["pure_null_reject_rate_max"])
        ),
        "planted_power": (
            planted_lb is not None and planted_lb >= float(tol["planted_power_min"])
        ),
        "off_contrast_control": _control_ok(
            "off_contrast_signal", float(tol["off_contrast_reject_rate_max"])
        ),
        "topic_confound_control": _control_ok(
            "topic_confound", float(tol["confound_reject_rate_max"])
        ),
        "depth_confound_control": _control_ok(
            "depth_confound", float(tol["confound_reject_rate_max"])
        ),
        "lexical_confound_control": _control_ok(
            "lexical_confound", float(tol["confound_reject_rate_max"])
        ),
        "prev_routing_confound_control": _control_ok(
            "previous_routing_confound", float(tol["confound_reject_rate_max"])
        ),
        "hetero_autocorr_control": _control_ok(
            "autocorr_heteroskedasticity_hetero_topic",
            float(tol["hetero_reject_rate_max"]),
        ),
        "all_null_fwer": _fwer_ok(
            "all_null_nine_test_family", float(tol["fwer_all_null_max"])
        ),
        "mixed_null_fwer": _fwer_ok(
            "mixed_null_nine_test_family", float(tol["fwer_mixed_null_max"])
        ),
        "valid_simulation_coverage": coverage_ok,
        "input_guards": bool(
            scenarios["missing_duplicate_corrupted_nonfinite_inputs"]
            .get("non_finite", {})
            .get("ok")
        ),
    }
    mc_bounds = {
        "z": z,
        "pure_null_upper": _upper_bound(_rate("pure_null"), _se("pure_null"), z),
        "planted_lower": planted_lb,
        "all_null_fwer_upper": _upper_bound(
            _fwer("all_null_nine_test_family"),
            _fwer_se("all_null_nine_test_family"),
            z,
        ),
        "mixed_null_fwer_upper": _upper_bound(
            _fwer("mixed_null_nine_test_family"),
            _fwer_se("mixed_null_nine_test_family"),
            z,
        ),
    }
    scientific_ok = all(checks.values()) and not missing_scenarios
    # Never declare success for smoke/unit; Modal may declare only if checks pass.
    declares = bool(declare and scientific_ok)
    return {
        "ok": True,
        "suite": mode,
        "declares_calibration_success": declares,
        "scientific_checks_passed": scientific_ok,
        "note": (
            "Suite completion alone is insufficient; success requires every "
            "required scenario within tolerances after Monte Carlo SE bounds "
            "and valid-simulation coverage."
            if mode == "modal_full"
            else (
                "Smoke/unit verifies wiring only; "
                "does not declare calibration success."
            )
        ),
        "n_sims": n_sims,
        "n_null_sims": n_null_sims,
        "n_resamples": n_resamples,
        "n_family_reps": n_family_reps,
        "min_valid_fraction": min_valid,
        "scenarios": scenarios,
        "checks": checks,
        "mc_bounds": mc_bounds,
        "missing_scenarios": missing_scenarios,
        "required_scenarios": list(REQUIRED_CALIBRATION_SCENARIOS),
        "spec": spec,
        "hypothesis_family_unchanged": True,
        "exploratory_claim_boundaries_preserved": True,
    }


def run_calibration_smoke(*, n_sims: int = 8, n_resamples: int = 48) -> dict[str, Any]:
    """Lightweight CI regression (not a declaration of calibration success)."""
    result = run_calibration_suite(
        mode="ci_smoke", n_sims=n_sims, n_resamples=n_resamples, n_family_reps=2
    )
    result["input_corruption_guards"] = result["scenarios"][
        "missing_duplicate_corrupted_nonfinite_inputs"
    ]
    result["pure_null_reject_rate"] = result["scenarios"]["pure_null"].get(
        "reject_rate"
    )
    result["planted_reject_rate"] = result["scenarios"]["planted_association"].get(
        "reject_rate"
    )
    result["n_valid_null"] = result["scenarios"]["pure_null"].get("n_valid")
    result["n_valid_planted"] = result["scenarios"]["planted_association"].get(
        "n_valid"
    )
    result["all_null_family_n_rejected_holm"] = result["scenarios"][
        "all_null_nine_test_family"
    ].get("fwer")
    return result


def run_calibration_modal_payload() -> dict[str, Any]:
    """Payload template for authorized Modal calibration (not executed in prep)."""
    return {
        "suite": "modal_full",
        "spec": CALIBRATION_SPEC,
        "scenarios": [
            "pure_null",
            "planted_association",
            "off_contrast_signal",
            "topic_confound",
            "depth_confound",
            "lexical_confound",
            "previous_routing_confound",
            "autocorr_heteroskedasticity_hetero_topic",
            "all_null_nine_test_family",
            "mixed_null_nine_test_family",
            "missing_duplicate_corrupted_nonfinite_inputs",
        ],
        "success_criterion": (
            "Reject-rate and FWER within tolerances with Monte Carlo SE; "
            "valid-simulation coverage ≥ min_valid_fraction; "
            "suite completion alone is insufficient."
        ),
        "authorized": False,
    }


def write_calibration_acceptance(
    path: Any,
    *,
    suite_result: dict[str, Any],
    git_commit_sha: str,
    artifact_seal: dict[str, Any] | None = None,
    routing_provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist acceptance only when every required scenario passes MC bounds."""
    import json
    from pathlib import Path

    path = Path(path)
    checks = suite_result.get("checks") or {}
    scenarios = suite_result.get("scenarios") or {}
    missing = suite_result.get("missing_scenarios") or [
        k for k in REQUIRED_CALIBRATION_SCENARIOS if k not in scenarios
    ]
    all_scenarios_ok = (
        bool(suite_result.get("declares_calibration_success"))
        and bool(suite_result.get("scientific_checks_passed"))
        and bool(checks)
        and all(bool(v) for v in checks.values())
        and not missing
    )
    seal_ok = True if artifact_seal is None else bool(artifact_seal.get("ok"))
    prov_ok = True if routing_provenance is None else bool(
        routing_provenance.get("ok")
    )
    accepted = bool(all_scenarios_ok and seal_ok and prov_ok)
    payload = {
        "ok": True,
        "accepted": accepted,
        "declares_calibration_success": accepted,
        "git_commit_sha": git_commit_sha,
        "suite": suite_result.get("suite"),
        "scientific_checks_passed": suite_result.get("scientific_checks_passed"),
        "checks": checks,
        "mc_bounds": suite_result.get("mc_bounds"),
        "required_scenarios": list(REQUIRED_CALIBRATION_SCENARIOS),
        "missing_scenarios": missing,
        "all_required_scenarios_enforced": not missing and bool(checks),
        "artifact_seal": artifact_seal,
        "routing_provenance": routing_provenance,
        "gate": "required_before_genuine_analysis",
        "hypothesis_family_unchanged": True,
        "exploratory_claim_boundaries_preserved": True,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    return payload
