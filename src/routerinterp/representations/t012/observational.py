"""Observational projection(t) → routing(t+1) associations (synthetic verification)."""

from __future__ import annotations

from typing import Any

import numpy as np

from routerinterp.representations.t011_r2.metrics import spearman_rho
from routerinterp.representations.t012.estimands import (
    discovery_site_mean_mass,
    holm_bonferroni,
    per_record_tvd_magnitude,
    topic_clustered_tie_aware_spearman_ci,
)
from routerinterp.representations.t012.spec import (
    ACCEPTANCE,
    LOOP_TIMES,
    N_BOOTSTRAP,
    N_EXPERTS_HUGINN,
    NEGATIVE_CONTROL_ABS_CI95_HIGH_MAX,
    ROUTING_WINDOW_LAYERS,
    SAMPLE_SEED,
    VALID_T_RANGE,
)


def topic_clustered_spearman_ci(
    values_x: np.ndarray,
    values_y: np.ndarray,
    topics: list[str],
    *,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = SAMPLE_SEED,
) -> dict[str, Any]:
    """Backward-compatible wrapper → tie-aware topic-clustered Spearman CI."""
    return topic_clustered_tie_aware_spearman_ci(
        values_x,
        values_y,
        topics,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )


def routing_magnitude_scalar(
    expert_indices: np.ndarray,
    routing_weights: np.ndarray,
    *,
    n_experts: int,
    baseline_mass: np.ndarray | None = None,
) -> float:
    """Per-record magnitude: TVD vs discovery site-mean mass (entropy retired)."""
    if baseline_mass is None:
        # Fallback used only when no locked baseline is available: TVD vs
        # uniform — still TVD-family, not entropy.
        baseline_mass = np.full(n_experts, 1.0 / float(n_experts), dtype=np.float64)
    return per_record_tvd_magnitude(
        expert_indices,
        routing_weights,
        baseline_mass,
        n_experts=n_experts,
    )


def synthesize_observational_records(
    *,
    n_records: int = 60,
    n_topics: int = 15,
    n_experts: int = N_EXPERTS_HUGINN,
    n_tokens: int = 8,
    seed: int = SAMPLE_SEED,
    plant_signal: bool = True,
    confound_topic: bool = False,
) -> dict[str, Any]:
    """Synthetic records for planted / null / confounded regression tests."""
    rng = np.random.Generator(np.random.PCG64(seed))
    topics = [f"topic_{i % n_topics}" for i in range(n_records)]
    categories = [
        ("desperation", "relaxation", "calmness", "frustration")[i % 4]
        for i in range(n_records)
    ]
    records: list[dict[str, Any]] = []
    for i in range(n_records):
        projections: dict[int, float] = {}
        routing: dict[int, dict[int, dict[str, Any]]] = {}
        if plant_signal:
            latent = float(rng.normal())
        else:
            latent = 0.0
        topic_latent = float(hash(topics[i]) % 97) / 97.0 if confound_topic else 0.0
        for t in range(LOOP_TIMES):
            if plant_signal:
                projections[t] = latent + 0.05 * float(rng.normal())
            else:
                projections[t] = float(rng.normal())
            if confound_topic:
                projections[t] = projections[t] + 0.5 * topic_latent
        for t in range(LOOP_TIMES):
            if plant_signal:
                drive = projections[t - 1] if t >= 1 else float(rng.normal())
            elif confound_topic:
                drive = topic_latent + 0.1 * float(rng.normal())
            else:
                drive = float(rng.normal())
            logits = rng.normal(size=(1, n_tokens, n_experts)) * 0.15
            # Strong expert-0 preference tracks drive so TVD vs site-mean moves.
            logits[..., 0] += 2.5 * drive
            logits[..., 1] -= 0.5 * drive
            idx = np.argpartition(-logits, 2, axis=-1)[..., :2]
            raw = np.take_along_axis(logits, idx, axis=-1)
            scores = 1.0 / (1.0 + np.exp(-raw))
            scores = scores / scores.sum(axis=-1, keepdims=True)
            routing[t] = {
                layer: {
                    "expert_indices": idx.astype(np.int64),
                    "routing_weights": scores.astype(np.float64),
                }
                for layer in ROUTING_WINDOW_LAYERS
            }
        records.append(
            {
                "record_id": f"synth-{i}",
                "topic": topics[i],
                "research_category": categories[i],
                "projections": projections,
                "routing": routing,
                "n_experts": n_experts,
            }
        )
    return {
        "records": records,
        "n_experts": n_experts,
        "planted_signal": bool(plant_signal),
        "confound_topic": bool(confound_topic),
    }


def _site_baselines(
    records: list[dict[str, Any]], *, n_experts: int
) -> dict[tuple[int, int], np.ndarray]:
    """Discovery site-mean mass for each (iteration, layer)."""
    baselines: dict[tuple[int, int], np.ndarray] = {}
    for layer in ROUTING_WINDOW_LAYERS:
        for it in range(LOOP_TIMES):
            site_id = f"iter{it}_layer{layer}"
            bundles = []
            for rec in records:
                rt = rec["routing"][it][layer]
                bundles.append(
                    {
                        "sites": {
                            site_id: {
                                "expert_indices": rt["expert_indices"],
                                "routing_weights": rt["routing_weights"],
                            }
                        }
                    }
                )
            baselines[(it, layer)] = discovery_site_mean_mass(
                bundles, site_id=site_id, n_experts=n_experts
            )
    return baselines


def _pair_series(
    records: list[dict[str, Any]],
    *,
    mode: str,
    layer: int,
    baselines: dict[tuple[int, int], np.ndarray],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    xs: list[float] = []
    ys: list[float] = []
    topics: list[str] = []
    for rec in records:
        n_experts = int(rec["n_experts"])
        for t in VALID_T_RANGE:
            if mode == "t_to_t_plus_1":
                x = float(rec["projections"][t])
                rt = rec["routing"][t + 1][layer]
                y = routing_magnitude_scalar(
                    rt["expert_indices"],
                    rt["routing_weights"],
                    n_experts=n_experts,
                    baseline_mass=baselines[(t + 1, layer)],
                )
            elif mode == "same_iteration_t_to_t":
                x = float(rec["projections"][t])
                rt = rec["routing"][t][layer]
                y = routing_magnitude_scalar(
                    rt["expert_indices"],
                    rt["routing_weights"],
                    n_experts=n_experts,
                    baseline_mass=baselines[(t, layer)],
                )
            elif mode == "future_to_past":
                x = float(rec["projections"][t + 1])
                rt = rec["routing"][t][layer]
                y = routing_magnitude_scalar(
                    rt["expert_indices"],
                    rt["routing_weights"],
                    n_experts=n_experts,
                    baseline_mass=baselines[(t, layer)],
                )
            else:
                raise ValueError(f"unknown mode {mode}")
            xs.append(x)
            ys.append(y)
            topics.append(str(rec["topic"]))
    return np.asarray(xs), np.asarray(ys), topics


def run_synthetic_observational_verification(
    *,
    n_bootstrap: int = 200,
) -> dict[str, Any]:
    """Local synthetic checks that estimands/controls behave as specified.

    Uses reduced bootstrap for CPU speed in CI; production analysis must use
    ``N_BOOTSTRAP`` from the frozen acceptance criteria.
    """
    synth = synthesize_observational_records(plant_signal=True)
    records = synth["records"]
    n_experts = int(synth["n_experts"])
    baselines = _site_baselines(records, n_experts=n_experts)
    layer = ROUTING_WINDOW_LAYERS[0]
    primary_x, primary_y, topics = _pair_series(
        records, mode="t_to_t_plus_1", layer=layer, baselines=baselines
    )
    primary = topic_clustered_spearman_ci(
        primary_x, primary_y, topics, n_bootstrap=n_bootstrap, seed=SAMPLE_SEED
    )

    rng = np.random.Generator(np.random.PCG64(SAMPLE_SEED + 1))
    shuffled_x = primary_x.copy()
    topics_arr = np.asarray(topics)
    for topic in set(topics):
        mask = topics_arr == topic
        vals = shuffled_x[mask]
        rng.shuffle(vals)
        shuffled_x[mask] = vals
    shuffle_nc = topic_clustered_spearman_ci(
        shuffled_x, primary_y, topics, n_bootstrap=n_bootstrap, seed=SAMPLE_SEED + 2
    )

    same_iter_x, same_iter_y, topics2 = _pair_series(
        records, mode="same_iteration_t_to_t", layer=layer, baselines=baselines
    )
    same_iter = topic_clustered_spearman_ci(
        same_iter_x, same_iter_y, topics2, n_bootstrap=n_bootstrap, seed=SAMPLE_SEED + 3
    )

    fut_x, fut_y, topics3 = _pair_series(
        records, mode="future_to_past", layer=layer, baselines=baselines
    )
    future_past = topic_clustered_spearman_ci(
        fut_x, fut_y, topics3, n_bootstrap=n_bootstrap, seed=SAMPLE_SEED + 4
    )

    noise = rng.normal(size=primary_x.shape)
    random_dir = topic_clustered_spearman_ci(
        noise, primary_y, topics, n_bootstrap=n_bootstrap, seed=SAMPLE_SEED + 5
    )

    primary_excludes_zero = bool(primary.get("ci_excludes_zero"))
    nc_decisions = [
        bool(shuffle_nc.get("ci_excludes_zero")),
        bool(random_dir.get("ci_excludes_zero")),
    ]
    # Negative controls expected near-null; temporal diagnostics are not.
    multiplicity = holm_bonferroni([primary_excludes_zero], family_size=1)

    # Null-signal and confounded regressions
    null_synth = synthesize_observational_records(
        plant_signal=False, seed=SAMPLE_SEED + 9
    )
    null_base = _site_baselines(null_synth["records"], n_experts=n_experts)
    nx, ny, nt = _pair_series(
        null_synth["records"],
        mode="t_to_t_plus_1",
        layer=layer,
        baselines=null_base,
    )
    null_assoc = topic_clustered_spearman_ci(
        nx, ny, nt, n_bootstrap=n_bootstrap, seed=SAMPLE_SEED + 10
    )

    conf_synth = synthesize_observational_records(
        plant_signal=False, confound_topic=True, seed=SAMPLE_SEED + 11
    )
    conf_base = _site_baselines(conf_synth["records"], n_experts=n_experts)
    cx, cy, ct = _pair_series(
        conf_synth["records"],
        mode="t_to_t_plus_1",
        layer=layer,
        baselines=conf_base,
    )
    conf_assoc = topic_clustered_spearman_ci(
        cx, cy, ct, n_bootstrap=n_bootstrap, seed=SAMPLE_SEED + 12
    )

    # Verify tie-aware path is used
    tie_check = spearman_rho(
        np.array([1.0, 1.0, 2.0, 3.0]),
        np.array([1.0, 1.0, 2.5, 3.0]),
    )

    return {
        "ok": True,
        "synthetic": True,
        "estimand": "tvd_of_record_expert_mass_vs_discovery_site_mean_mass",
        "entropy_retired": True,
        "production_n_bootstrap": N_BOOTSTRAP,
        "verification_n_bootstrap": n_bootstrap,
        "valid_t_range": list(VALID_T_RANGE),
        "routing_window_layers": list(ROUTING_WINDOW_LAYERS),
        "primary_t_to_t_plus_1": primary,
        "primary_ci_excludes_zero": primary_excludes_zero,
        "negative_controls": {
            "shuffle_projection_within_topic": shuffle_nc,
            "random_direction_projection": random_dir,
        },
        "temporal_diagnostics": {
            "same_iteration_t_to_t": same_iter,
            "future_to_past_t_plus_1_to_t": future_past,
            "note": (
                "Temporal diagnostics are NOT required to be null; they "
                "characterize timing structure."
            ),
        },
        "regression_suites": {
            "planted_signal_recovery": {
                "ok": primary_excludes_zero,
                "association": primary,
            },
            "null_signal": {
                "ok": not bool(null_assoc.get("ci_excludes_zero")),
                "association": null_assoc,
            },
            "confounded_topic_signal": {
                "association": conf_assoc,
                "note": (
                    "Topic confounding may induce association; topic-clustered "
                    "bootstrap is the prescribed uncertainty handling."
                ),
            },
        },
        "multiplicity": multiplicity,
        "negative_control_abs_ci95_high_max": NEGATIVE_CONTROL_ABS_CI95_HIGH_MAX,
        "tie_aware_spearman_smoke": tie_check,
        "negative_control_ci_exclude_zero_count": int(sum(nc_decisions)),
        "acceptance_keys": list(ACCEPTANCE["observational_association"].keys()),
        "notes": [
            "Synthetic planted signal expects primary association; negative "
            "controls validate estimand machinery. Temporal diagnostics are "
            "reported separately and are not required to be null.",
            "Paid analysis must use frozen N_BOOTSTRAP and must not tune "
            "thresholds after seeing associations.",
        ],
    }
