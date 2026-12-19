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

# Prespecified calibration pins (method frozen; not tuned on genuine results)
CALIBRATION_SPEC = {
    "n_sims_pure_null": 300,
    "n_sims_scenario": 200,
    "n_topics": 15,
    "n_per_topic": 8,
    "n_transitions": 7,
    "n_null_resamples_ci_smoke": 64,
    "n_null_resamples_modal": N_NULL_RESAMPLES_MIN,
    "alpha": ALPHA,
    "family_size": N_PRIMARY_TESTS,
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
    },
    "tolerances": {
        "pure_null_reject_rate_max": 0.10,
        "pure_null_reject_rate_target": 0.05,
        "fwer_all_null_max": 0.10,
        "planted_power_min": 0.50,
    },
    "resource_limits": {
        "modal_only_for_full_suite": True,
        "ci_smoke_max_sims": 8,
        "ci_smoke_max_resamples": 48,
    },
}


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
    hetero_topic_scale: bool = False,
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
            for t in range(n_transitions):
                x = latent + 0.05 * float(rng.normal()) + topic_confound * topic_lat
                yp = float(rng.normal()) * scale
                y = (
                    plant_beta * x
                    + depth_confound * (t / max(1, n_transitions - 1))
                    + prev_routing_confound * yp
                    + topic_confound * topic_lat
                    + float(rng.normal()) * scale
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


def run_calibration_smoke(*, n_sims: int = 8, n_resamples: int = 48) -> dict[str, Any]:
    """Lightweight CI regression (not a declaration of calibration success)."""
    spec = CALIBRATION_SPEC
    reject_null = 0
    reject_planted = 0
    n_valid_null = 0
    n_valid_planted = 0
    for i in range(n_sims):
        null_p = _simulate_panel(
            n_topics=6,
            n_per_topic=4,
            n_transitions=4,
            seed=spec["seeds"]["pure_null"] + i,
        )
        planted_p = _simulate_panel(
            n_topics=6,
            n_per_topic=4,
            n_transitions=4,
            seed=spec["seeds"]["planted"] + i,
            plant_beta=1.2,
        )
        inf_n = _one_test(null_p, n_resamples=n_resamples, seed=1000 + i)
        inf_p = _one_test(planted_p, n_resamples=n_resamples, seed=2000 + i)
        if not inf_n.get("inconclusive") and inf_n.get("bootstrap_p") is not None:
            n_valid_null += 1
            if inf_n["bootstrap_p"] <= ALPHA:
                reject_null += 1
        if not inf_p.get("inconclusive") and inf_p.get("bootstrap_p") is not None:
            n_valid_planted += 1
            if inf_p["bootstrap_p"] <= ALPHA:
                reject_planted += 1
    family_p = []
    family_inc = []
    panel = _simulate_panel(
        n_topics=6,
        n_per_topic=4,
        n_transitions=4,
        seed=spec["seeds"]["all_null_family"],
    )
    for j in range(N_PRIMARY_TESTS):
        inf = _one_test(panel, n_resamples=n_resamples, seed=3000 + j)
        family_p.append(inf.get("bootstrap_p"))
        family_inc.append(bool(inf.get("inconclusive")))
    multi = primary_multiplicity(family_p, inconclusive_flags=family_inc)
    return {
        "ok": True,
        "suite": "ci_smoke",
        "declares_calibration_success": False,
        "note": (
            "Smoke verifies executability and wiring only. Full false-rejection "
            "and FWER assessment requires Modal suite under CALIBRATION_SPEC."
        ),
        "n_sims": n_sims,
        "n_resamples": n_resamples,
        "pure_null_reject_rate": (
            reject_null / n_valid_null if n_valid_null else None
        ),
        "planted_reject_rate": (
            reject_planted / n_valid_planted if n_valid_planted else None
        ),
        "n_valid_null": n_valid_null,
        "n_valid_planted": n_valid_planted,
        "all_null_family_n_rejected_holm": multi["n_rejected_holm"],
        "spec": spec,
        "input_corruption_guards": _corruption_guards(),
    }


def _corruption_guards() -> dict[str, Any]:
    """Missing/duplicate/non-finite inputs must fail closed."""
    from routerinterp.execution.budget import PreflightError
    from routerinterp.representations.t012.rank_regression import (
        tie_aware_ranks_within_groups,
    )

    results = {}
    try:
        tie_aware_ranks_within_groups(
            np.array([1.0, np.nan, 2.0]), np.array([0, 0, 0])
        )
        results["non_finite"] = {"ok": False, "raised": False}
    except PreflightError:
        results["non_finite"] = {"ok": True, "raised": True}
    results["spec_requires_fail_closed_loaders"] = True
    return results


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
            "suite completion alone is insufficient."
        ),
        "authorized": False,
    }


def mc_se(rate: float, n: int) -> float:
    return float(np.sqrt(rate * (1 - rate) / max(1, n)))
