"""T011-R2-A protocol finalization regression tests ($0; no GPU)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.t011_r2.analysis import (
    run_synthetic_reproducibility_analysis,
)
from routerinterp.representations.t011_r2.budget import (
    require_zero_budget_or_authorized,
)
from routerinterp.representations.t011_r2.metrics import (
    decide_threshold_with_precision,
    topic_clustered_bootstrap_median,
)
from routerinterp.representations.t011_r2.preflight import run_dry_run_preflight
from routerinterp.representations.t011_r2.session_lifecycle import (
    assert_independent_lifecycles,
    build_session_launch_plans,
    simulate_independent_lifecycles_for_tests,
)
from routerinterp.representations.t011_r2.spec import (
    ACCEPTANCE_CRITERIA,
    AGGREGATION_RULES,
    DIRECTION_MODES,
    EXTRACTION_PINS,
    HARDWARE_PINS,
    PAIRWISE_COMPARES,
    PILOT_N_RECORDS,
    PILOT_PLANNING_CEILING_USD,
    TASK_ID,
)


def test_session_probe_uses_upper_ci_not_lower() -> None:
    assert ACCEPTANCE_CRITERIA["balanced_session_probe_auroc_ci95_high_max"] == 0.60
    assert "balanced_session_probe_auroc_ci95_low_max" not in ACCEPTANCE_CRITERIA


def test_insufficient_precision_is_inconclusive() -> None:
    decision = decide_threshold_with_precision(
        observed=0.97,
        ci95_low=0.80,
        ci95_high=0.99,
        minimum=0.95,
        max_width=0.20,
    )
    assert decision == "inconclusive"


def test_session_probe_pass_requires_upper_ci() -> None:
    assert (
        decide_threshold_with_precision(
            observed=0.55,
            ci95_low=0.45,
            ci95_high=0.58,
            maximum_high=0.60,
            max_width=0.20,
            min_clusters=10,
            n_clusters=15,
        )
        == "pass"
    )
    assert (
        decide_threshold_with_precision(
            observed=0.62,
            ci95_low=0.55,
            ci95_high=0.70,
            maximum_high=0.60,
            max_width=0.20,
            min_clusters=10,
            n_clusters=15,
        )
        == "inconclusive"
    )
    assert (
        decide_threshold_with_precision(
            observed=0.70,
            ci95_low=0.65,
            ci95_high=0.80,
            maximum_high=0.60,
            max_width=0.20,
            min_clusters=10,
            n_clusters=15,
        )
        == "fail"
    )


def test_topic_bootstrap_keeps_pairs_together() -> None:
    # Two records per topic; resampling a topic must keep both values.
    values = np.asarray([0.1, 0.2, 0.9, 1.0], dtype=float)
    topics = ["t0", "t0", "t1", "t1"]
    boot = topic_clustered_bootstrap_median(values, topics, seed=1, n_bootstrap=50)
    assert boot["n_topics"] == 2
    assert boot["observed_median"] is not None


def test_pairwise_and_direction_modes_prespecified() -> None:
    assert PAIRWISE_COMPARES == (
        "historical_versus_session_a",
        "historical_versus_session_b",
        "session_a_versus_session_b",
    )
    assert "identical_sample" in DIRECTION_MODES
    assert "full_discovery_frozen" in DIRECTION_MODES
    assert AGGREGATION_RULES["session_probe"]["cv_grouping"] == "topic"
    assert AGGREGATION_RULES["session_probe"]["paired_records_stay_together"] is True
    assert AGGREGATION_RULES["historical_discrepancy_reporting"]["stratify_by"] == [
        "original_extraction_session",
        "research_category",
    ]


def test_pins_include_checkpoint_tokenizer_hardware() -> None:
    for key in (
        "checkpoint_id",
        "checkpoint_hash",
        "tokenizer_revision",
        "tokenizer_json_sha256",
        "dtype",
        "policy_id",
        "independent_process_per_session",
        "independent_model_initialization_per_session",
    ):
        assert key in EXTRACTION_PINS
    assert HARDWARE_PINS["gpu"] == "L40S"
    assert PILOT_N_RECORDS == 120
    assert PILOT_PLANNING_CEILING_USD == 15.0
    assert TASK_ID == "T011-R2-A-R5"


def test_budget_safeguard_blocks_paid_spend() -> None:
    ok = require_zero_budget_or_authorized(projected_usd=0.0)
    assert ok["ok"] is True
    with pytest.raises(PreflightError, match="not authorized"):
        require_zero_budget_or_authorized(projected_usd=0.01)


def test_session_lifecycle_independence() -> None:
    plans = build_session_launch_plans()
    assert len(plans) == 2
    observed = simulate_independent_lifecycles_for_tests()
    check = assert_independent_lifecycles(observed)
    assert check["distinct_pids"] is True
    assert check["distinct_model_init_ids"] is True


def test_dry_run_preflight(tmp_path: Path) -> None:
    # Use repo root via a shallow check: preflight needs a real git repo.
    from routerinterp.datasets.paths import repo_root

    report = run_dry_run_preflight(
        repo_root=repo_root(),
        projected_usd=0.0,
        require_clean_tree=False,
    )
    assert report["ok"] is True
    assert report["restrictions"]["no_gpu_allocation"] is True
    assert (
        report["science"]["acceptance_criteria"][
            "balanced_session_probe_auroc_ci95_high_max"
        ]
        == 0.60
    )


def test_synthetic_reproducibility_pipeline() -> None:
    from routerinterp.representations.t011_r2.spec import (
        N_ITERATIONS,
        PRESCRIBED_CONTRASTS,
    )

    n_topics = 12
    n_iter = N_ITERATIONS
    dim = 8
    rng = np.random.Generator(np.random.PCG64(7))
    record_ids = []
    topics = []
    categories = []
    original_sessions = []
    base = {}
    cats = (
        "desperation",
        "relaxation",
        "calmness",
        "frustration",
    )
    for t in range(n_topics):
        topic = f"topic-{t:02d}"
        for cat in cats:
            rid = f"{cat}-{t}"
            record_ids.append(rid)
            topics.append(topic)
            categories.append(cat)
            original_sessions.append(
                "t010_b_recovered_primary"
                if cat in {"desperation", "calmness"}
                else "t010_b_r1_new_extraction"
            )
            base[rid] = rng.normal(size=(n_iter, dim))
    activations = {
        "historical": {rid: base[rid].copy() for rid in record_ids},
        "session_a": {
            rid: base[rid] + rng.normal(scale=0.02, size=(n_iter, dim))
            for rid in record_ids
        },
        "session_b": {
            rid: base[rid] + rng.normal(scale=0.02, size=(n_iter, dim))
            for rid in record_ids
        },
    }
    report = run_synthetic_reproducibility_analysis(
        record_ids=record_ids,
        topics=topics,
        categories=categories,
        original_sessions=original_sessions,
        activations=activations,
        seed=11,
        n_bootstrap=32,
    )
    for pair in PAIRWISE_COMPARES:
        assert pair in report["activation_comparisons"]
    for contrast in PRESCRIBED_CONTRASTS:
        assert contrast in report["projection_comparisons"]["by_contrast"]
    hist_a = report["activation_comparisons"]["historical_versus_session_a"]
    assert hist_a["historical_discrepancy_by_original_session_and_category"]
    assert "gate" in report["session_probe"]
    assert report["session_probe"]["grouping"] == "topic"
    assert report["direction_comparisons"]["estimate_on"].startswith("identical")
    assert "unified_decision" in report
