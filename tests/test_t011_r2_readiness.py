"""T011-R2-A-R1 execution readiness regression tests ($0; no GPU)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from routerinterp.datasets.paths import repo_root
from routerinterp.execution.budget import PreflightError
from routerinterp.representations.t011_r2.analysis import (
    compare_activation_pairs,
    estimate_directions_all_contrasts_iterations,
    run_reproducibility_analysis,
)
from routerinterp.representations.t011_r2.budget import (
    require_zero_budget_or_authorized,
    validate_budget_inputs,
)
from routerinterp.representations.t011_r2.contrasts import (
    contrast_definition,
    contrast_mask_and_labels,
)
from routerinterp.representations.t011_r2.execute_modal import (
    expected_runtime_identity,
    launch_modal_extraction,
    make_mock_extract,
    preflight_modal_extraction,
    run_paired_sessions,
)
from routerinterp.representations.t011_r2.execute_readiness import run_mocked_end_to_end
from routerinterp.representations.t011_r2.frozen_directions import (
    load_frozen_full_directions,
)
from routerinterp.representations.t011_r2.metrics import spearman_rho, unify_decisions
from routerinterp.representations.t011_r2.pins import verify_runtime_identity
from routerinterp.representations.t011_r2.session_lifecycle import (
    simulate_independent_lifecycles_for_tests,
)
from routerinterp.representations.t011_r2.spec import (
    N_ITERATIONS,
    PILOT_N_RECORDS,
    PRESCRIBED_CONTRASTS,
    PROPOSED_SESSION_A,
    PROPOSED_SESSION_B,
    TASK_ID,
)


def _balanced_records(
    n_topics: int = 12,
) -> tuple[list[str], list[str], list[str], list[str]]:
    cats = ("desperation", "relaxation", "calmness", "frustration")
    record_ids: list[str] = []
    topics: list[str] = []
    categories: list[str] = []
    sessions: list[str] = []
    for t in range(n_topics):
        topic = f"topic-{t:02d}"
        for cat in cats:
            record_ids.append(f"{cat}-{t}")
            topics.append(topic)
            categories.append(cat)
            sessions.append(
                "t010_b_recovered_primary"
                if cat in {"desperation", "calmness"}
                else "t010_b_r1_new_extraction"
            )
    return record_ids, topics, categories, sessions


def _near_identical_activations(
    record_ids: list[str],
    *,
    dim: int = 8,
    seed: int = 1,
    corrupt_category: str | None = None,
    corrupt_scale: float = 5.0,
) -> dict[str, dict[str, np.ndarray]]:
    rng = np.random.Generator(np.random.PCG64(seed))
    base = {
        rid: rng.normal(size=(N_ITERATIONS, dim)).astype(np.float64)
        for rid in record_ids
    }
    hist = {rid: arr.copy() for rid, arr in base.items()}
    if corrupt_category is not None:
        for rid in record_ids:
            if rid.startswith(corrupt_category):
                hist[rid] = hist[rid] + corrupt_scale
    return {
        "historical": hist,
        "session_a": {
            rid: base[rid] + rng.normal(scale=0.01, size=(N_ITERATIONS, dim))
            for rid in record_ids
        },
        "session_b": {
            rid: base[rid] + rng.normal(scale=0.01, size=(N_ITERATIONS, dim))
            for rid in record_ids
        },
    }


def test_tie_aware_spearman_handles_ties() -> None:
    x = np.asarray([1.0, 1.0, 2.0, 3.0, 3.0, 4.0])
    y = np.asarray([10.0, 10.0, 20.0, 30.0, 30.0, 40.0])
    rho = spearman_rho(x, y)
    assert rho is not None
    assert abs(rho - 1.0) < 1e-9
    # Ordinal ties with imperfect monotone relation.
    y2 = np.asarray([1.0, 2.0, 2.0, 2.0, 3.0, 4.0])
    rho2 = spearman_rho(x, y2)
    assert rho2 is not None
    assert -1.0 <= rho2 <= 1.0


def test_contrast_masks_are_contrast_specific() -> None:
    categories = [
        "desperation",
        "relaxation",
        "calmness",
        "frustration",
        "desperation",
        "relaxation",
    ]
    mask_rvc, labels_rvc = contrast_mask_and_labels(
        categories, "relaxation_versus_calmness_on_pilot_subset"
    )
    assert set(np.asarray(categories)[mask_rvc].tolist()) == {
        "relaxation",
        "calmness",
    }
    assert set(labels_rvc.tolist()) == {0, 1}
    mask_des, labels_des = contrast_mask_and_labels(
        categories, "desperation_versus_other_affect_on_pilot_subset"
    )
    assert "desperation" in set(np.asarray(categories)[mask_des].tolist())
    assert "frustration" in set(np.asarray(categories)[mask_des].tolist())
    assert labels_des.sum() == 2
    # Incorrect mask: forcing calmness-only for desperation contrast must fail.
    with pytest.raises(ValueError, match="missing positive"):
        contrast_mask_and_labels(
            ["calmness", "calmness"],
            "desperation_versus_other_affect_on_pilot_subset",
        )


def test_missing_prescribed_contrast_raises() -> None:
    with pytest.raises(KeyError):
        contrast_definition("not_a_real_contrast")


def test_directions_cover_all_contrasts_and_iterations() -> None:
    record_ids, topics, categories, sessions = _balanced_records(10)
    acts = _near_identical_activations(record_ids, seed=3)
    hist = np.stack([acts["historical"][rid] for rid in record_ids], axis=0)
    dirs = estimate_directions_all_contrasts_iterations(hist, categories)
    assert set(dirs) == set(PRESCRIBED_CONTRASTS)
    for contrast in PRESCRIBED_CONTRASTS:
        assert set(dirs[contrast]) == set(range(N_ITERATIONS))


def test_category_specific_corruption_fails_historical_primary_gate() -> None:
    record_ids, topics, categories, sessions = _balanced_records(12)
    acts = _near_identical_activations(
        record_ids, seed=5, corrupt_category="desperation", corrupt_scale=10.0
    )
    report = run_reproducibility_analysis(
        record_ids=record_ids,
        topics=topics,
        categories=categories,
        original_sessions=sessions,
        activations=acts,
        seed=5,
        n_bootstrap=32,
    )
    hist_a = report["activation_comparisons"]["historical_versus_session_a"]
    # Aggregate may still look decent on other categories, but desperation fails.
    assert hist_a["primary_construct_medians"]["desperation"] < 0.95
    assert hist_a["decision"] == "fail"


def test_historical_session_strata_reported() -> None:
    record_ids, topics, categories, sessions = _balanced_records(8)
    acts = _near_identical_activations(record_ids, seed=9)
    left = np.stack([acts["historical"][rid] for rid in record_ids], axis=0)
    right = np.stack([acts["session_a"][rid] for rid in record_ids], axis=0)
    report = compare_activation_pairs(
        left,
        right,
        topics=topics,
        categories=categories,
        original_sessions=sessions,
        pair_name="historical_versus_session_a",
        seed=9,
        n_bootstrap=16,
    )
    strata = report["historical_discrepancy_by_original_session_and_category"]
    assert strata is not None
    assert any("t010_b_recovered_primary|desperation" in k for k in strata)
    assert any("t010_b_r1_new_extraction|relaxation" in k for k in strata)


def test_unify_decisions() -> None:
    assert unify_decisions({"a": "pass", "b": "pass"}) == "pass"
    assert unify_decisions({"a": "pass", "b": "fail"}) == "fail"
    assert unify_decisions({"a": "pass", "b": "inconclusive"}) == "inconclusive"


def test_budget_rejects_missing_and_nonfinite() -> None:
    with pytest.raises(PreflightError, match="Missing"):
        validate_budget_inputs(projected_usd=None)
    with pytest.raises(PreflightError, match="Non-finite"):
        validate_budget_inputs(projected_usd=math.nan)
    with pytest.raises(PreflightError, match="Non-finite"):
        require_zero_budget_or_authorized(projected_usd=math.inf)
    with pytest.raises(PreflightError, match="not authorized"):
        require_zero_budget_or_authorized(projected_usd=0.5)


def test_runtime_identity_pin_verification() -> None:
    identity = expected_runtime_identity()
    assert verify_runtime_identity(identity)["ok"] is True
    bad = dict(identity)
    bad["checkpoint_hash"] = "0" * 64
    with pytest.raises(PreflightError, match="pin mismatch"):
        verify_runtime_identity(bad)
    missing = dict(identity)
    del missing["gpu"]
    with pytest.raises(PreflightError, match="missing fields"):
        verify_runtime_identity(missing)


def test_modal_preflight_and_launch_refused() -> None:
    report = preflight_modal_extraction(
        projected_usd=0.0,
        runtime_identity=expected_runtime_identity(),
        git_commit_sha="abc123",
        working_tree="clean",
    )
    assert report["ok"] is True
    assert report["task"] == TASK_ID
    with pytest.raises(PreflightError):
        launch_modal_extraction(root=repo_root(), projected_usd=0.0)
    with pytest.raises(PreflightError, match="clean committed working tree"):
        preflight_modal_extraction(
            projected_usd=0.0,
            git_commit_sha="abc123",
            working_tree="dirty",
        )


def test_paired_mock_extraction_independent_lifecycles() -> None:
    from routerinterp.representations.t011_r2.spec import REQUIRED_MODEL_DIM

    records = [
        {
            "record_id": f"r{i}",
            "research_category": cat,
            "topic": f"t{i // 4}",
        }
        for i, cat in enumerate(
            ["desperation", "relaxation", "calmness", "frustration"] * 30
        )
    ]
    assert len(records) == PILOT_N_RECORDS
    lifecycles = simulate_independent_lifecycles_for_tests()
    for sid in lifecycles:
        lifecycles[sid]["model_initialization"] = "cold_load_from_pinned_checkpoint"
    out = run_paired_sessions(
        records=records,
        extract_fn=make_mock_extract(dim=REQUIRED_MODEL_DIM, seed=2),
        observed_lifecycles=lifecycles,
        runtime_identity=expected_runtime_identity(),
        require_independent_processes=False,
    )
    assert out["ok"] is True
    assert out["sessions"][PROPOSED_SESSION_A]["n_records"] == PILOT_N_RECORDS
    assert out["sessions"][PROPOSED_SESSION_B]["n_iterations"] == N_ITERATIONS


def test_load_frozen_t011_r1_directions() -> None:
    frozen = load_frozen_full_directions(repo_root())
    assert set(frozen) == set(PRESCRIBED_CONTRASTS)
    for contrast in PRESCRIBED_CONTRASTS:
        assert set(frozen[contrast]) == set(range(N_ITERATIONS))
        assert frozen[contrast][7].ndim == 1


def test_mocked_end_to_end_120_record_pipeline() -> None:
    from routerinterp.representations.t011_r2.spec import REQUIRED_MODEL_DIM

    payload = run_mocked_end_to_end(
        repo_root(), dim=REQUIRED_MODEL_DIM, n_bootstrap=16, seed=20261217
    )
    assert payload["paired_extraction"]["n_records"] == PILOT_N_RECORDS
    analysis = payload["analysis"]
    assert analysis["n_iterations"] == N_ITERATIONS
    assert set(analysis["prescribed_contrasts"]) == set(PRESCRIBED_CONTRASTS)
    assert "unified_decision" in analysis
    assert analysis["frozen_t011_r1_projection_diagnostics"] is not None
    for contrast in PRESCRIBED_CONTRASTS:
        by_c = analysis["direction_comparisons"]["pairwise_identical_sample"][
            "session_a_versus_session_b"
        ]["by_contrast"][contrast]
        assert len(by_c["per_iteration"]) == N_ITERATIONS
        proj = analysis["projection_comparisons"]["by_contrast"][contrast]
        assert proj["mask_n"] > 0
