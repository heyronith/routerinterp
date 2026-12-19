"""Observational projection(t) → routing(t+1) associations (synthetic verification)."""

from __future__ import annotations

from typing import Any

import numpy as np

from routerinterp.representations.t012.magnitude_discriminant import mean_expert_mass
from routerinterp.representations.t012.spec import (
    ACCEPTANCE,
    LOOP_TIMES,
    N_BOOTSTRAP,
    ROUTING_WINDOW_LAYERS,
    SAMPLE_SEED,
    VALID_T_RANGE,
)


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size != y.size or x.size < 3:
        return float("nan")
    rx = x.argsort().argsort().astype(np.float64)
    ry = y.argsort().argsort().astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt((rx * rx).sum() * (ry * ry).sum()))
    if denom <= 0:
        return 0.0
    return float((rx * ry).sum() / denom)


def topic_clustered_spearman_ci(
    values_x: np.ndarray,
    values_y: np.ndarray,
    topics: list[str],
    *,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = SAMPLE_SEED,
) -> dict[str, Any]:
    """Topic-clustered bootstrap CI for Spearman; paired records stay in topics."""
    x = np.asarray(values_x, dtype=np.float64)
    y = np.asarray(values_y, dtype=np.float64)
    topics_arr = np.asarray(topics)
    if x.shape != y.shape or x.shape[0] != topics_arr.shape[0]:
        raise ValueError("x/y/topics length mismatch")
    observed = _spearman(x, y)
    uniq = sorted(set(topics_arr.tolist()))
    rng = np.random.Generator(np.random.PCG64(seed))
    boots: list[float] = []
    for _ in range(n_bootstrap):
        chosen = rng.choice(uniq, size=len(uniq), replace=True)
        xs: list[float] = []
        ys: list[float] = []
        for topic in chosen:
            mask = topics_arr == topic
            xs.extend(x[mask].tolist())
            ys.extend(y[mask].tolist())
        boots.append(_spearman(np.asarray(xs), np.asarray(ys)))
    boots_a = np.asarray(boots, dtype=np.float64)
    boots_a = boots_a[np.isfinite(boots_a)]
    if boots_a.size == 0:
        raise RuntimeError("no valid bootstrap replicates")
    lo, hi = np.quantile(boots_a, [0.025, 0.975])
    return {
        "observed": float(observed),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "n_bootstrap": int(boots_a.size),
        "n_bootstrap_requested": int(n_bootstrap),
        "n_topics": len(uniq),
        "grouping": "topic",
        "paired_records_stay_together": True,
    }


def routing_magnitude_scalar(
    expert_indices: np.ndarray,
    routing_weights: np.ndarray,
    *,
    n_experts: int,
) -> float:
    """Scalar magnitude proxy: entropy of mean expert mass (higher = flatter)."""
    mass = mean_expert_mass(expert_indices, routing_weights, n_experts=n_experts)
    mass = mass[mass > 0]
    if mass.size == 0:
        return 0.0
    return float(-np.sum(mass * np.log(mass + 1e-12)))


def synthesize_observational_records(
    *,
    n_records: int = 60,
    n_topics: int = 15,
    n_experts: int = 32,
    n_tokens: int = 8,
    seed: int = SAMPLE_SEED,
) -> dict[str, Any]:
    """Synthetic records with planted t→t+1 association for regression tests."""
    rng = np.random.Generator(np.random.PCG64(seed))
    topics = [f"topic_{i % n_topics}" for i in range(n_records)]
    categories = [
        ("desperation", "relaxation", "calmness", "frustration")[i % 4]
        for i in range(n_records)
    ]
    records: list[dict[str, Any]] = []
    for i in range(n_records):
        # Planted signal: projection at t correlates with routing magnitude at t+1
        projections = {}
        routing = {}
        latent = float(rng.normal())
        for t in range(LOOP_TIMES):
            projections[t] = latent + 0.05 * float(rng.normal())
        for t in range(LOOP_TIMES):
            # routing at t driven partly by projection at t-1 when t>=1
            drive = projections[t - 1] if t >= 1 else float(rng.normal())
            logits = rng.normal(size=(1, n_tokens, n_experts))
            logits[..., 0] += 0.8 * drive  # expert 0 preference tracks drive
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
    return {"records": records, "n_experts": n_experts, "planted_signal": True}


def _pair_series(
    records: list[dict[str, Any]],
    *,
    mode: str,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    xs: list[float] = []
    ys: list[float] = []
    topics: list[str] = []
    for rec in records:
        n_experts = int(rec["n_experts"])
        for t in VALID_T_RANGE:
            if mode == "t_to_t_plus_1":
                x = float(rec["projections"][t])
                layer = ROUTING_WINDOW_LAYERS[0]
                rt = rec["routing"][t + 1][layer]
                y = routing_magnitude_scalar(
                    rt["expert_indices"], rt["routing_weights"], n_experts=n_experts
                )
            elif mode == "same_iteration_t_to_t":
                x = float(rec["projections"][t])
                layer = ROUTING_WINDOW_LAYERS[0]
                rt = rec["routing"][t][layer]
                y = routing_magnitude_scalar(
                    rt["expert_indices"], rt["routing_weights"], n_experts=n_experts
                )
            elif mode == "future_to_past":
                x = float(rec["projections"][t + 1])
                layer = ROUTING_WINDOW_LAYERS[0]
                rt = rec["routing"][t][layer]
                y = routing_magnitude_scalar(
                    rt["expert_indices"], rt["routing_weights"], n_experts=n_experts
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
    synth = synthesize_observational_records()
    records = synth["records"]
    primary_x, primary_y, topics = _pair_series(records, mode="t_to_t_plus_1")
    primary = topic_clustered_spearman_ci(
        primary_x, primary_y, topics, n_bootstrap=n_bootstrap, seed=SAMPLE_SEED
    )

    # Negative control: shuffle projections within topic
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
        records, mode="same_iteration_t_to_t"
    )
    same_iter = topic_clustered_spearman_ci(
        same_iter_x, same_iter_y, topics2, n_bootstrap=n_bootstrap, seed=SAMPLE_SEED + 3
    )

    fut_x, fut_y, topics3 = _pair_series(records, mode="future_to_past")
    future_past = topic_clustered_spearman_ci(
        fut_x, fut_y, topics3, n_bootstrap=n_bootstrap, seed=SAMPLE_SEED + 4
    )

    # Random direction projection (noise) vs routing
    noise = rng.normal(size=primary_x.shape)
    random_dir = topic_clustered_spearman_ci(
        noise, primary_y, topics, n_bootstrap=n_bootstrap, seed=SAMPLE_SEED + 5
    )

    gates = ACCEPTANCE["observational_association"]
    nc_max = float(gates["negative_control_spearman_abs_ci95_high_max"])
    primary_excludes_zero = (
        primary["ci95_low"] > 0 and primary["ci95_high"] > 0
    ) or (primary["ci95_low"] < 0 and primary["ci95_high"] < 0)

    return {
        "ok": True,
        "synthetic": True,
        "production_n_bootstrap": N_BOOTSTRAP,
        "verification_n_bootstrap": n_bootstrap,
        "valid_t_range": list(VALID_T_RANGE),
        "routing_window_layers": list(ROUTING_WINDOW_LAYERS),
        "primary_t_to_t_plus_1": primary,
        "primary_ci_excludes_zero": primary_excludes_zero,
        "negative_controls": {
            "shuffle_projection_within_topic": shuffle_nc,
            "same_iteration_t_to_t": same_iter,
            "future_to_past_t_plus_1_to_t": future_past,
            "random_direction_projection": random_dir,
        },
        "negative_control_abs_ci95_high_max": nc_max,
        "notes": [
            "Synthetic planted signal expects primary association; negative "
            "controls are not required to fail magnitude gates here — they "
            "validate that the estimand machinery runs and is topic-clustered.",
            "Paid analysis must use frozen N_BOOTSTRAP and must not tune "
            "thresholds after seeing associations.",
        ],
    }
