"""T012-A router-visibility preparation tests ($0; synthetic only)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from routerinterp.representations.t012.alignment import (
    synthesize_aligned_routing_bundle,
    verify_routing_alignment,
)
from routerinterp.representations.t012.audit import audit_existing_routing_artifacts
from routerinterp.representations.t012.controls import control_specifications
from routerinterp.representations.t012.envelope import projected_resource_envelope
from routerinterp.representations.t012.execute import run_t012_a_preparation
from routerinterp.representations.t012.magnitude_discriminant import (
    magnitude_versus_discriminant_spec,
    mean_expert_mass,
    summarize_contrast_routing,
    total_variation_distance,
)
from routerinterp.representations.t012.observational import (
    run_synthetic_observational_verification,
    topic_clustered_spearman_ci,
)
from routerinterp.representations.t012.spec import (
    ACCEPTANCE,
    BASELINE,
    CLAIM_BOUNDARIES,
    PAID_EXECUTION_AUTHORIZED,
    ROUTING_WINDOW_LAYERS,
    TASK_ID,
)


def test_task_and_baseline_lock() -> None:
    # T012-B supersedes T012-A preparation package under the same module path.
    assert TASK_ID == "T012-B"
    assert BASELINE == "cc32e203d11785314301a6181da584d70c073812"
    assert PAID_EXECUTION_AUTHORIZED is False
    assert CLAIM_BOUNDARIES["observational_only"] is True


def test_routing_window_matches_t006() -> None:
    assert ROUTING_WINDOW_LAYERS == (8, 9, 10)


def test_alignment_verification_passes() -> None:
    bundle = synthesize_aligned_routing_bundle(n_experts=16, n_tokens=8)
    report = verify_routing_alignment(bundle)
    assert report["ok"] is True
    assert report["n_sites_checked"] == 8 * 3


def test_alignment_detects_weight_renorm_failure() -> None:
    bundle = synthesize_aligned_routing_bundle(n_experts=8, n_tokens=4, seed=1)
    key = next(iter(bundle["sites"]))
    bundle["sites"][key]["routing_weights"] = (
        np.asarray(bundle["sites"][key]["routing_weights"]) * 2.0
    )
    report = verify_routing_alignment(bundle)
    assert report["ok"] is False
    assert any("renormalized" in e for e in report["errors"])


def test_magnitude_vs_discriminant_metrics() -> None:
    idx = np.array([[[0, 1], [0, 2]]])
    w = np.array([[[0.7, 0.3], [0.6, 0.4]]], dtype=np.float64)
    mass = mean_expert_mass(idx, w, n_experts=4)
    assert mass.shape == (4,)
    assert pytest.approx(mass.sum(), abs=1e-9) == 1.0
    tvd = total_variation_distance(mass, mass)
    assert tvd == pytest.approx(0.0)
    spec = magnitude_versus_discriminant_spec()
    assert "magnitude_superiority" in spec
    assert "discriminant_pattern_specificity" in spec
    summary = summarize_contrast_routing([mass], [np.roll(mass, 1)])
    assert summary["magnitude_tvd"] > 0


def test_topic_clustered_spearman_and_observational() -> None:
    x = np.linspace(-1, 1, 30)
    y = x + 0.01 * np.random.default_rng(0).normal(size=30)
    topics = [f"t{i // 2}" for i in range(30)]
    ci = topic_clustered_spearman_ci(x, y, topics, n_bootstrap=50, seed=0)
    assert ci["n_topics"] == 15
    assert ci["observed"] > 0.9
    obs = run_synthetic_observational_verification(n_bootstrap=80)
    assert obs["ok"] is True
    assert "primary_t_to_t_plus_1" in obs
    assert "negative_controls" in obs


def test_controls_prespecified() -> None:
    controls = control_specifications()
    for name in ACCEPTANCE["controls_prespecified"]:
        assert name in controls["controls"]
    for name in ACCEPTANCE["negative_controls_prespecified"]:
        assert name in controls["negative_controls"]
    for name in ACCEPTANCE["temporal_diagnostics_prespecified"]:
        assert name in controls["temporal_diagnostics"]


def test_envelope_refuses_paid_flag() -> None:
    env = projected_resource_envelope()
    assert env["paid_execution_authorized"] is False
    assert env["preparation_budget_usd"] == 0.0
    assert env["extraction_gpu"]["projected_usd"]["conservative_envelope_usd"] >= 4.0


def test_audit_and_full_preparation() -> None:
    from routerinterp.datasets.paths import repo_root

    root = repo_root()
    audit = audit_existing_routing_artifacts(root)
    assert audit["ok"] is True
    assert audit["additional_routing_extraction_necessary"] is True
    assert audit["pilot_sample_present"] is True
    assert audit["frozen_directions_present"] is True

    result = run_t012_a_preparation()
    assert result["ok"] is True
    evidence = Path(result["evidence_dir"])
    for name in (
        "REPORT.md",
        "PROTOCOL.md",
        "artifact_audit.json",
        "alignment_verification.json",
        "magnitude_discriminant_spec.json",
        "controls.json",
        "metrics_and_acceptance_criteria.json",
        "synthetic_observational_verification.json",
        "resource_envelope.json",
        "claim_boundaries.json",
        "summary.json",
        "provenance.json",
        "artifact_hashes.json",
    ):
        assert (evidence / name).is_file(), name
    summary = __import__("json").loads((evidence / "summary.json").read_text())
    assert summary["paid_execution_authorized"] is False
    assert summary["t013_started"] is False
    assert summary["ipr03_started"] is False
