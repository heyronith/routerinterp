"""IPR-03-R2 compatibility smokes (superseded by test_ipr03_r3_acceptance.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r1.lexical_controls import (
    build_lexical_control_ensemble,
)
from routerinterp.representations.ipr03_r2.authorization import refuse_paid_execution
from routerinterp.representations.ipr03_r2.bf16_realization import (
    realized_bf16_perturbation,
)
from routerinterp.representations.ipr03_r2.cost_model import resource_envelopes_derived
from routerinterp.representations.ipr03_r2.engineering_p2 import (
    run_engineering_production_smoke,
)
from routerinterp.representations.ipr03_r2.fn2_ops import (
    apply_decision_table,
    enforce_fn2_lock,
    natural_contrast_matching,
    window_tvd,
    write_methodology_lock,
)
from routerinterp.representations.ipr03_r2.residual_direction import (
    nested_residualized_direction,
)
from routerinterp.representations.ipr03_r2.spec import (
    BASELINE,
    MISSING_CONTRASTS,
    PAID_EXECUTION_AUTHORIZED,
)


def test_auth_off_and_baseline() -> None:
    assert BASELINE.startswith("f57c5cd")
    assert PAID_EXECUTION_AUTHORIZED is False
    assert refuse_paid_execution()["refused"] is True
    assert len(MISSING_CONTRASTS) == 9


def test_residual_maps_to_activation_space() -> None:
    rng = np.random.Generator(np.random.PCG64(0))
    n, dim = 60, 24
    features = rng.normal(size=(n, dim))
    labels = np.asarray([i % 2 for i in range(n)], dtype=np.int64)
    features[labels == 1] += 0.6
    topics = [f"t{i % 6}" for i in range(n)]
    texts = [f"shared narrative token alpha beta {i % 3} gamma " * 4 for i in range(n)]
    out = nested_residualized_direction(
        features=features, labels=labels, topics=topics, texts=texts, n_bootstrap=32
    )
    assert out["maps_standardized_to_activation_space"] is True
    assert abs(np.linalg.norm(out["steering_vector"]) - 1.0) < 1e-6


def test_bf16_and_engineering_smoke() -> None:
    rng = np.random.Generator(np.random.PCG64(2))
    original = rng.normal(size=32)
    direction = rng.normal(size=32)
    direction /= np.linalg.norm(direction)
    meas = realized_bf16_perturbation(original, direction * 2.0)
    assert meas["definition"] == "modified_bf16_state_minus_original_bf16_state"
    eng = run_engineering_production_smoke(seed=0)
    assert eng["fixture_only"] is True


def test_fn2_matching_and_decision() -> None:
    records = []
    tok_ids = {}
    for topic in ("a", "b"):
        for cat in ("desperation", "anxiety"):
            for i in range(3):
                rid = f"{cat}-{topic}-{i}"
                records.append(
                    {
                        "record_id": rid,
                        "research_category": cat,
                        "topic": topic,
                        "raw_text": f"{cat} body tok{i % 2}",
                    }
                )
                tok_ids[rid] = [10, 20, i % 2]
    m = natural_contrast_matching(
        records,
        positive_category="desperation",
        negative_category="anxiety",
        tokenizer_ids_by_record=tok_ids,
    )
    assert m["n_matched_pairs"] >= 1
    rng = np.random.Generator(np.random.PCG64(0))
    a = rng.normal(size=(3, 25))
    d = apply_decision_table(
        affect_tvd=window_tvd(a),
        lexical_tvd=0.01,
        random_tvd=0.02,
        semantic_tvd=0.02,
        pattern_corresponds=True,
        pattern_distinct_from_random=True,
    )
    assert d["decision"] in {
        "supported",
        "generic_sensitivity",
        "inconclusive",
        "contradicted",
    }


def test_fn2_lock_enforcement(tmp_path: Path) -> None:
    import routerinterp.representations.ipr03_r2.fn2_ops as fn2_ops

    path = tmp_path / "fn2.json"
    ens = __import__("hashlib").sha256(b"ens").hexdigest()
    out = write_methodology_lock(path, lexical_ensemble_sha256=ens)
    fn2_ops.METHODOLOGY_LOCK_EXPECTED_SHA256 = out["methodology_lock_sha256"]
    assert enforce_fn2_lock(path)["ok"] is True
    path.write_text(path.read_text().replace("last_story_token", "tampered"))
    with pytest.raises(PreflightError):
        enforce_fn2_lock(path)


def test_cost_model_not_fixed_envelope() -> None:
    env = resource_envelopes_derived()
    assert env["fixed_6_25_usd_not_assumed"] is True
    assert env["fixed_43_usd_not_assumed"] is True


def test_launchers_refuse_when_unauthorized() -> None:
    from modal_jobs.ipr03_r2_cpu_analysis import launch_detached_cpu_analysis
    from modal_jobs.ipr03_r2_gpu_engineering import launch_detached_gpu_engineering

    with pytest.raises(PreflightError):
        launch_detached_cpu_analysis({})
    with pytest.raises(PreflightError):
        launch_detached_gpu_engineering({})


def test_lexical_controls_within_category() -> None:
    rng = np.random.Generator(np.random.PCG64(0))
    n = 80
    texts = [" ".join(rng.choice(list("abcdefg"), 20)) for _ in range(n)]
    # diversify
    texts = [t + f" unique{i} words" * 3 for i, t in enumerate(texts)]
    labels = np.asarray([i % 2 for i in range(n)])
    feats = rng.normal(size=(n, 32))
    mask = labels == 1
    lex = build_lexical_control_ensemble(
        features=feats, texts=texts, labels=labels, category_mask=mask, n_directions=32
    )
    assert lex["n_directions"] >= 32
