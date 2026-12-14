"""Preliminary effect-threshold simulations for H1/H2 (T005-P-R1; labeled T005-M).

These are **not** complete inferential power estimates. They probe whether
assumed effect sizes clear simple thresholds under topic clustering. Calibrated
statistical tests and null simulations are required before T017.

Local Monte Carlo only (stdlib RNG). Does not access sealed test narratives.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class H1SimConfig:
    n_topics: int = 20  # confirmatory test topics (design)
    stories_per_topic_category: int = 2  # sealed design; do not read test rows
    n_strengths: int = 4  # e.g. ±0.5,±1,±2 natural SDs (paired +/- handled in effect)
    n_control_ensembles: int = 3  # isotropic, cov-shaped, semantic
    control_draws: int = 32
    affect_effect_tvd: float = 0.08
    control_mean_tvd: float = 0.03
    residual_sd: float = 0.04
    topic_sd: float = 0.025  # topic-level random effect
    superiority_margin: float = 0.02  # affect must beat each control mean by this
    n_simulations: int = 2000
    seed: int = 20261214


@dataclass(frozen=True)
class H2SimConfig:
    n_topics: int = 20
    stories_per_topic_category: int = 2
    true_bc: float = 0.06  # routing-mediated contrast magnitude
    true_da: float = 0.05  # replay contrast magnitude
    control_bc: float = 0.02
    control_da: float = 0.02
    residual_sd: float = 0.035
    topic_sd: float = 0.02
    min_effect: float = 0.025
    n_simulations: int = 2000
    seed: int = 20261214


@dataclass(frozen=True)
class PowerResult:
    hypothesis: str
    power: float
    n_simulations: int
    config: dict[str, Any]
    notes: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _topic_means(
    rng: random.Random,
    n_topics: int,
    mean: float,
    topic_sd: float,
) -> list[float]:
    return [mean + rng.gauss(0.0, topic_sd) for _ in range(n_topics)]


def _expand_topics(
    topic_means: list[float],
    stories_per: int,
    rng: random.Random,
    residual_sd: float,
) -> list[float]:
    out: list[float] = []
    for mu in topic_means:
        for _ in range(stories_per):
            out.append(mu + rng.gauss(0.0, residual_sd))
    return out


def simulate_h1_power(config: H1SimConfig | None = None) -> PowerResult:
    """Approximate H1 magnitude-superiority power under topic clustering.

    Decision (simplified planning rule): for each strength, mean affect TVD must
    exceed each control-ensemble mean by ``superiority_margin``. Natural
    correspondence / discriminant pattern tests are **not** fully simulated here;
    this bounds the magnitude component only.
    """
    cfg = config or H1SimConfig()
    rng = random.Random(cfg.seed)
    wins = 0
    for _ in range(cfg.n_simulations):
        ok = True
        for _strength in range(cfg.n_strengths):
            topic_affect = _topic_means(
                rng, cfg.n_topics, cfg.affect_effect_tvd, cfg.topic_sd
            )
            affect = _expand_topics(
                topic_affect,
                cfg.stories_per_topic_category,
                rng,
                cfg.residual_sd,
            )
            affect_mean = _mean(affect)
            for _ens in range(cfg.n_control_ensembles):
                topic_ctrl = _topic_means(
                    rng, cfg.n_topics, cfg.control_mean_tvd, cfg.topic_sd
                )
                draws: list[float] = []
                for _d in range(cfg.control_draws):
                    ctrl = _expand_topics(
                        topic_ctrl,
                        cfg.stories_per_topic_category,
                        rng,
                        cfg.residual_sd,
                    )
                    draws.append(_mean(ctrl))
                ctrl_mean = _mean(draws)
                if affect_mean < ctrl_mean + cfg.superiority_margin:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            wins += 1
    power = wins / cfg.n_simulations
    return PowerResult(
        hypothesis="H1_magnitude_component",
        power=power,
        n_simulations=cfg.n_simulations,
        config=asdict(cfg),
        notes=(
            "PRELIMINARY effect-threshold simulation — not inferential power. "
            "Magnitude component only; discriminant/natural-correspondence "
            "gates omitted. Cell size "
            f"{cfg.stories_per_topic_category} stories/topic×category; "
            "sealed test text not read."
        ),
    )


def simulate_h2_power(config: H2SimConfig | None = None) -> PowerResult:
    """Approximate H2 power requiring both B−C and D−A vs controls."""
    cfg = config or H2SimConfig()
    rng = random.Random(cfg.seed)
    wins = 0
    for _ in range(cfg.n_simulations):
        topic_bc = _topic_means(rng, cfg.n_topics, cfg.true_bc, cfg.topic_sd)
        topic_da = _topic_means(rng, cfg.n_topics, cfg.true_da, cfg.topic_sd)
        bc = _expand_topics(
            topic_bc, cfg.stories_per_topic_category, rng, cfg.residual_sd
        )
        da = _expand_topics(
            topic_da, cfg.stories_per_topic_category, rng, cfg.residual_sd
        )
        topic_cbc = _topic_means(rng, cfg.n_topics, cfg.control_bc, cfg.topic_sd)
        topic_cda = _topic_means(rng, cfg.n_topics, cfg.control_da, cfg.topic_sd)
        cbc = _expand_topics(
            topic_cbc, cfg.stories_per_topic_category, rng, cfg.residual_sd
        )
        cda = _expand_topics(
            topic_cda, cfg.stories_per_topic_category, rng, cfg.residual_sd
        )
        bc_ok = _mean(bc) >= _mean(cbc) + cfg.min_effect
        da_ok = _mean(da) >= _mean(cda) + cfg.min_effect
        if bc_ok and da_ok:
            wins += 1
    power = wins / cfg.n_simulations
    return PowerResult(
        hypothesis="H2_BC_and_DA",
        power=power,
        n_simulations=cfg.n_simulations,
        config=asdict(cfg),
        notes=(
            "PRELIMINARY effect-threshold simulation — not inferential power. "
            "Requires both B−C and D−A vs control minima. H2 gated on H1. "
            "Replay-fidelity (F-N3) and calibrated nulls deferred to pre-T017."
        ),
    )


def evaluate_test_cell_design() -> dict[str, Any]:
    """Report sealed design cell size without accessing test data."""
    return {
        "test_topics": 20,
        "categories": 7,
        "stories_per_topic_category_cell": 2,
        "test_narratives_total": 280,
        "independent_topics_for_inference": 20,
        "within_cell_replication": 2,
        "sealed_test_accessed": False,
        "repartition_without_approval": False,
        "implication": (
            "Power is driven by topic-level N=20, not 280 pseudo-independent "
            "stories. Increasing stories/cell without more topics yields limited "
            "gain under the topic-clustered model."
        ),
    }


def run_power_report(
    *,
    h1: H1SimConfig | None = None,
    h2: H2SimConfig | None = None,
) -> dict[str, Any]:
    h1_res = simulate_h1_power(h1)
    h2_res = simulate_h2_power(h2)
    return {
        "status": "PRELIMINARY_effect_threshold_simulations",
        "not_inferential_power": True,
        "calibrated_tests_required_before": "T017",
        "test_cell_design": evaluate_test_cell_design(),
        "h1": h1_res.as_dict(),
        "h2": h2_res.as_dict(),
        "binding_decisions": {
            "h1": "confirmatory_subject_to_power",
            "h2": "confirmatory_gated_on_h1",
            "h3": "pre_registered_exploratory",
            "replication": "deferred",
        },
    }
