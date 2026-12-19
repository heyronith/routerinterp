"""T012-C statistical integrity correction tests ($0; no Modal)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from routerinterp.datasets.paths import repo_root
from routerinterp.representations.t012.confounds import (
    ensemble_association_summary,
    previous_routing_covariate,
    recurrence_depth_sign_consistency,
    residualize_vector,
    semantic_non_affect_directions,
    tfidf_pc_covariates,
)
from routerinterp.representations.t012.execute_t012_c import (
    cpu_corrected_analysis_permitted,
    refuse_paid_execution,
    run_corrected_analysis_smoke,
    run_t012_c_prep,
)
from routerinterp.representations.t012.inference import (
    holm_bonferroni_on_pvalues,
    percentile_bootstrap_p,
    retire_pseudo_p_document,
    topic_clustered_tie_aware_inference,
)
from routerinterp.representations.t012.spec_c import (
    BASELINE,
    CPU_CORRECTED_ANALYSIS_AUTHORIZED,
    GPU_REEXTRACTION_AUTHORIZED,
    N_PRIMARY_TESTS,
    N_RANDOM_ENSEMBLE,
    PAID_EXECUTION_AUTHORIZED,
    PRIMARY_FAMILY,
    STATISTICAL_AMENDMENT,
    TASK_ID,
)
from routerinterp.representations.t012.verify_integrity import (
    run_integrity_verification,
    verify_original_modal_seal,
)


def test_task_pins_and_auth_off() -> None:
    assert TASK_ID == "T012-C"
    assert BASELINE == "4b523e2f95402a0935a61a35ed96421beeb46feb"
    assert N_PRIMARY_TESTS == 9
    assert len(PRIMARY_FAMILY) == 9
    assert N_RANDOM_ENSEMBLE == 8
    assert CPU_CORRECTED_ANALYSIS_AUTHORIZED is False
    assert PAID_EXECUTION_AUTHORIZED is False
    assert GPU_REEXTRACTION_AUTHORIZED is False
    assert cpu_corrected_analysis_permitted() is False
    assert STATISTICAL_AMENDMENT["id"] == "T012-C-STAT-01"


def test_pseudo_p_retired_and_bootstrap_p_valid() -> None:
    retired = retire_pseudo_p_document()
    assert retired["status"] == "retired_do_not_use_for_scientific_claims"
    # Strong positive association → small p
    rng = np.random.Generator(np.random.PCG64(0))
    x = rng.normal(size=40)
    y = x + 0.05 * rng.normal(size=40)
    topics = [f"t{i % 8}" for i in range(40)]
    inf = topic_clustered_tie_aware_inference(x, y, topics, n_bootstrap=200, seed=1)
    assert inf["pseudo_p"] is False
    assert "bootstrap_p" in inf
    assert 0.0 < inf["bootstrap_p"] <= 1.0
    # Null → p not tiny
    y_null = rng.normal(size=40)
    inf_null = topic_clustered_tie_aware_inference(
        x, y_null, topics, n_bootstrap=200, seed=2
    )
    assert inf_null["bootstrap_p"] >= inf["bootstrap_p"]
    boots = np.array([0.2, 0.1, -0.05, 0.3, 0.15])
    p = percentile_bootstrap_p(boots)
    assert p >= 1.0 / 6.0


def test_holm_on_genuine_pvalues() -> None:
    multi = holm_bonferroni_on_pvalues(
        [0.001, 0.02, 0.04, 0.5, 0.8, 0.9, 0.95, 0.99, 1.0],
        family_size=9,
    )
    assert multi["pseudo_p"] is False
    assert multi["method"] == "holm_bonferroni_on_bootstrap_p_values"
    assert multi["family_size"] == 9
    assert multi["n_rejected_holm"] >= 1
    # Pseudo-p path cannot reject three 0.049 stand-ins under family=3
    # (documented retirement rationale); genuine small p can.


def test_confounds_and_ensembles() -> None:
    texts = [f"desperation story {i} about topic" for i in range(12)] + [
        f"calm narrative {i}" for i in range(12)
    ]
    tfidf = tfidf_pc_covariates(texts, n_pcs=4)
    assert tfidf["n_pcs"] >= 1
    y = np.linspace(-1, 1, 24)
    resid = residualize_vector(y, tfidf["pcs"])
    assert resid.shape == (24,)
    prev = previous_routing_covariate(np.arange(24, dtype=float))
    assert prev.shape == (24, 1)
    depth = recurrence_depth_sign_consistency({0: 0.2, 1: 0.1, 2: -0.05, 3: 0.3})
    assert depth["majority_consistency"] is True
    acts = np.random.Generator(np.random.PCG64(3)).normal(size=(20, 16))
    sem = semantic_non_affect_directions(acts, n_directions=4)
    assert sem["n_directions"] == 4
    summary = ensemble_association_summary(
        [
            {
                "observed": 0.1,
                "ci_excludes_zero": False,
                "bootstrap_p": 0.4,
            },
            {
                "observed": -0.05,
                "ci_excludes_zero": False,
                "bootstrap_p": 0.6,
            },
        ]
    )
    assert summary["n_ensemble"] == 2


def test_original_modal_seal_distinct_from_patch() -> None:
    seal = verify_original_modal_seal(repo_root())
    assert seal["ok"] is True
    assert seal["hash_matches_seal"] is True
    assert seal["retrieved_differs_from_original"] is True
    assert seal["original_sha256"] == (
        "4063a5cf0f68dd27c27beb198c2c428c07f4f479759c18249402d9b213b05b06"
    )
    assert seal["original_n_rejected_holm"] == 0
    assert seal["retrieved_n_rejected_holm"] == 3
    assert seal["retrieved_pseudo_p_when_exclude_zero"] == 0.01


def test_integrity_verification() -> None:
    report = run_integrity_verification(repo_root())
    assert report["ok"] is True
    assert report["gpu_reextraction"] is False
    assert report["checks"]["expenditure_attribution"]["t012_c_prep_spend_usd"] == 0.0
    deviations = report["checks"]["execution_deviations"]["deviations"]
    ids = {d["id"] for d in deviations}
    assert "STAT-PSEUDO-P" in ids
    assert "DISCRIMINANT-PATTERN-FAIL" in ids


def test_corrected_smoke_and_refuse_paid() -> None:
    smoke = run_corrected_analysis_smoke(n_bootstrap=16)
    assert smoke["ok"] is True
    assert smoke["n_primary_keys"] == N_PRIMARY_TESTS
    assert smoke["pseudo_p_retired"] is True
    assert smoke["multiplicity_pseudo_p"] is False
    assert smoke["temporal_diagnostics_present"] is True
    assert smoke["confounding_present"] is True
    assert smoke["ensembles_present"] is True
    refuse = refuse_paid_execution()
    assert refuse["refused"] is True
    assert refuse["gpu_reextraction_authorized"] is False


def test_prep_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Write prep into a temp correction dir by monkeypatching correction_dir
    import routerinterp.representations.t012.execute_t012_c as exec_mod
    import routerinterp.representations.t012.verify_integrity as ver_mod

    root = repo_root()
    # Still read integrity from real production; write prep under tmp
    tmp_corr = tmp_path / "t012_c"
    tmp_corr.mkdir()
    # Copy seal so relative paths still work via real production_dir
    monkeypatch.setattr(
        exec_mod,
        "correction_dir",
        lambda _root=None: tmp_corr,
    )
    # integrity uses real production; only prep out is redirected
    summary = run_t012_c_prep(root=root)
    assert summary["ok"] is True
    assert summary["paid_refused"] is True
    assert summary["t012_c_prep_spend_usd"] == 0.0
    prep = tmp_corr / "corrected_analysis_prep"
    assert (prep / "REPORT.md").is_file()
    assert (prep / "amendment" / "STATISTICAL_AMENDMENT.md").is_file()
    assert (prep / "integrity_verification.json").is_file()
    # Ensure we did not mutate original seal
    seal_path = (
        root
        / "execution_records"
        / "t012"
        / "production"
        / "t012_c"
        / "original_modal_analyze"
        / "analyze.json"
    )
    digest = hashlib.sha256(seal_path.read_bytes()).hexdigest()
    assert digest == (
        "4063a5cf0f68dd27c27beb198c2c428c07f4f479759c18249402d9b213b05b06"
    )
    del ver_mod  # silence unused if linted
