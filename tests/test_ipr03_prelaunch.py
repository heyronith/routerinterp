"""IPR-03 pre-launch regression tests. No paid execution or unit recomputation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_prelaunch.campaign import (
    campaign_plan,
    refuse_paid_launch,
    write_failure_artifact,
)
from routerinterp.representations.ipr03_prelaunch.claims import (
    claim_report,
    joint_ac12_rule,
)
from routerinterp.representations.ipr03_prelaunch.controls import (
    match_control_to_realized_norm,
    select_semantic_topic_pairs,
)
from routerinterp.representations.ipr03_prelaunch.inference import (
    apply_statistical_decision_table,
    magnitude_inference,
    pattern_inference,
)
from routerinterp.representations.ipr03_prelaunch.locks import (
    enforce_methodology_amendment,
)
from routerinterp.representations.ipr03_prelaunch.natural import (
    length_sensitivity_for_pairs,
    validation_evaluation_plan,
)
from routerinterp.representations.ipr03_prelaunch.provenance import (
    extraction_session_audit,
)
from routerinterp.representations.ipr03_prelaunch.residualizer import (
    cached_versus_uncached_equivalence,
    residualizer_is_label_independent,
    residualizer_is_training_fold_only,
)
from routerinterp.representations.ipr03_prelaunch.runtime import runtime_assessment
from routerinterp.representations.ipr03_prelaunch.spec import (
    CANONICAL_MANIFEST_SHA256,
    ENGINEERING_DOSE_GRID,
    F9_LEXICAL_SPECIFICITY,
    MINIMUM_ENGINEERING_DOSE,
)
from routerinterp.representations.ipr03_r2.residual_direction import (
    nested_residualized_direction,
)
from routerinterp.representations.ipr03_r5.canonical_directions import (
    load_canonical_manifest,
    verify_canonical_directions,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "execution_records" / "ipr_03_prelaunch"


def _fixture(seed: int = 0) -> dict[str, object]:
    rng = np.random.Generator(np.random.PCG64(seed))
    n = 48
    topics = [f"topic-{i // 4}" for i in range(n)]
    labels = np.asarray([i % 2 for i in range(n)], dtype=np.int64)
    features = rng.normal(size=(n, 12))
    features[:, 0] += labels * 1.5
    texts = [
        f"story {topic} label {int(label)} token{i % 3}"
        for i, (topic, label) in enumerate(zip(topics, labels, strict=True))
    ]
    return {
        "features": features,
        "labels": labels,
        "topics": topics,
        "texts": texts,
    }


def test_canonical_acceptance_preserves_manifest_hash() -> None:
    manifest = load_canonical_manifest(ROOT)
    verified = verify_canonical_directions(ROOT)
    acceptance = json.loads((OUT / "canonical_acceptance.json").read_text())
    assert verified["manifest_sha256"] == CANONICAL_MANIFEST_SHA256
    assert acceptance["canonical_manifest_sha256"] == CANONICAL_MANIFEST_SHA256
    assert acceptance["accepted"] is True
    assert acceptance["historical_r5_9_seal_rewritten"] is False
    assert manifest["direction_lock_acceptance"].startswith("recommended")


def test_residualizer_cache_properties_and_equivalence() -> None:
    data = _fixture()
    labels_b = 1 - data["labels"]
    independent = residualizer_is_label_independent(
        data["features"],
        data["texts"],
        data["topics"],
        data["labels"],
        labels_b,
    )
    assert independent["residualizer_independent_of_labels"] is True
    assert independent["directions_differ_when_labels_differ"] is True
    train_only = residualizer_is_training_fold_only(
        data["features"], data["texts"], data["topics"]
    )
    assert train_only["training_fold_only"] is True
    observed = nested_residualized_direction(
        features=data["features"],
        labels=data["labels"],
        topics=data["topics"],
        texts=data["texts"],
        n_pcs=4,
        n_bootstrap=16,
    )
    equivalence = cached_versus_uncached_equivalence(
        features=data["features"],
        labels=data["labels"],
        topics=data["topics"],
        texts=data["texts"],
        observed_auroc=float(observed["held_out_auroc"]),
        n_permutations=6,
        seed=3,
        n_pcs=4,
    )
    assert equivalence["equivalent"] is True
    assert equivalence["cached"]["residualizer_cached_across_permutations"] is True
    assert equivalence["production_units_recomputed"] is False


def test_joint_ac12_and_claim_boundaries() -> None:
    assert joint_ac12_rule(0.5026, 0.0547) is False
    assert joint_ac12_rule(0.5367, 0.0050) is True
    report = claim_report(ROOT)
    assert report["n_statistical_units"] == 105
    assert report["units_recomputed"] is False
    assert report["relaxation_versus_fear_iter_0_joint_ac12"] is False
    assert report["f9_lexical_specificity"] == F9_LEXICAL_SPECIFICITY
    assert report["established_affect_specificity_claimed"] is False
    assert all(
        row["lexical_specificity"] == F9_LEXICAL_SPECIFICITY
        for row in report["primary_lexical_contrasts"]
    )


def test_session_provenance_distinguishes_reextraction_evidence() -> None:
    audit = extraction_session_audit(ROOT)
    assert audit["ok"] is True
    assert audit["previously_validated_categories"] == [
        "calmness",
        "desperation",
        "frustration",
        "relaxation",
    ]
    assert audit["categories_without_independent_reextraction"] == [
        "anxiety",
        "fear",
        "neutral",
    ]


def test_semantic_pairs_are_deterministic_and_controls_match_norm() -> None:
    topics = [f"topic-{i}" for i in range(12)]
    first = select_semantic_topic_pairs(topics)
    second = select_semantic_topic_pairs(list(reversed(topics)))
    assert first == second
    assert len(first) == 32
    matched = match_control_to_realized_norm(np.array([3.0, 4.0]), 2.5)
    assert matched["control_delta_norm"] == pytest.approx(2.5)


def test_magnitude_equivalence_and_pattern_inconclusive_rules() -> None:
    topics = [f"t{i}" for i in range(8) for _ in range(2)]
    affect = [0.10] * 16
    close = [0.095] * 16
    far = [0.01] * 16
    magnitude = magnitude_inference(
        affect_prompt_tvd=affect,
        control_prompt_tvd={
            "isotropic": far,
            "covariance_shaped_discovery_only": far,
            "non_affective_semantic": far,
            "lexical_control": far,
        },
        topics=topics,
        n_bootstrap=200,
        seed=1,
    )
    assert magnitude["exceeds_every_registered_ensemble"] is True
    equivalent = magnitude_inference(
        affect_prompt_tvd=close,
        control_prompt_tvd={
            "isotropic": close,
            "covariance_shaped_discovery_only": close,
            "non_affective_semantic": close,
            "lexical_control": close,
        },
        topics=topics,
        n_bootstrap=200,
        seed=1,
    )
    assert equivalent["equivalent_to_random_null"] is True
    inconclusive = pattern_inference(
        affect_topic_shifts={"a": np.ones(4)},
        discriminant_topic_shifts={"a": np.ones(4)},
        random_topic_shifts=[{"a": np.ones(4)}],
        natural_target=np.zeros(4),
        n_bootstrap=20,
    )
    assert inconclusive["status"] == "inconclusive"
    assert inconclusive["reason"] == "zero_norm_target"

    shifts = {
        f"t{i}": np.array([1.0, 0.0, 0.0, 0.0]) for i in range(6)
    }
    disc = {f"t{i}": np.array([0.0, 1.0, 0.0, 0.0]) for i in range(6)}
    randoms = [
        {f"t{i}": np.array([0.0, 0.0, 1.0, 0.0]) for i in range(6)}
        for _ in range(32)
    ]
    pattern = pattern_inference(
        affect_topic_shifts=shifts,
        discriminant_topic_shifts=disc,
        random_topic_shifts=randoms,
        natural_target=np.array([1.0, 0.0, 0.0, 0.0]),
        n_bootstrap=100,
        seed=2,
    )
    assert pattern["unregistered_thresholds_used"] is False
    assert pattern["positive_correspondence"] is True
    decision = apply_statistical_decision_table(magnitude, pattern)
    assert decision["decision"] == "supported"
    contradicted = apply_statistical_decision_table(equivalent, pattern)
    assert contradicted["decision"] == "contradicted"


def test_validation_plan_and_length_sensitivity() -> None:
    plan = validation_evaluation_plan(["v1", "v2"], discovery_topics=["d1"])
    assert plan["fit_directions_on_validation"] is False
    assert plan["select_thresholds_on_validation"] is False
    assert plan["execute_during_prelaunch"] is False
    records = [
        {"n_tokens": 10},
        {"n_tokens": 12},
        {"n_tokens": 11},
        {"n_tokens": 11},
    ]
    pairs = [
        {"positive_index": 0, "negative_index": 1},
        {"positive_index": 2, "negative_index": 3},
    ]
    report = length_sensitivity_for_pairs(pairs, records, [0.2, 0.0])
    assert report["method"] == "pair_difference_residualized_on_token_length_gap"


def test_runtime_campaign_and_amendment_lock() -> None:
    runtime = runtime_assessment()
    assert runtime["ok"] is True
    assert runtime["outstanding_benchmark_required"] is False
    plan = campaign_plan()
    assert [stage["stage"] for stage in plan["stages"]] == [
        "routing_reextraction",
        "integrated_routing_and_natural_contrasts",
        "pretrained_p2_engineering_validation",
        "f1_f4_evidence_assembly",
    ]
    with pytest.raises(PreflightError):
        refuse_paid_launch()
    amendment = json.loads((OUT / "methodology_lock_amendment.json").read_text())
    enforced = enforce_methodology_amendment(
        OUT / "methodology_lock_amendment.json",
        expected_sha256=amendment["lock_sha256"],
    )
    assert enforced["ok"] is True
    assert amendment["f4_engineering"]["minimum_engineering_dose"] == 0.25
    assert tuple(amendment["f4_engineering"]["dose_grid"]) == ENGINEERING_DOSE_GRID
    assert MINIMUM_ENGINEERING_DOSE == 0.25
    historical = json.loads(
        (ROOT / "execution_records/ipr_03_r4_1/methodology_lock.json").read_text()
    )
    assert historical["lock_sha256"] == (
        "794a350dc547f587d603973e5df0b3e9b0439042857f4db64e9f27f8baf4b6c4"
    )


def test_failure_artifact_records_injected_timeout(tmp_path: Path) -> None:
    class FunctionTimeoutError(Exception):
        pass

    payload = write_failure_artifact(
        tmp_path / "failure.json",
        stage="routing_reextraction",
        error=FunctionTimeoutError("injected"),
    )
    assert payload["error_type"] == "FunctionTimeoutError"
    assert (tmp_path / "failure.json").is_file()


def test_committed_control_manifest_has_required_ensembles() -> None:
    manifest = json.loads((OUT / "controls" / "control_manifest.json").read_text())
    required = {
        "isotropic",
        "covariance_shaped_discovery_only",
        "non_affective_semantic",
        "lexical_control_desperation",
        "lexical_control_relaxation",
    }
    assert required <= set(manifest["ensembles"])
    for name in required:
        assert manifest["ensembles"][name]["n_directions"] >= 32
    natural = json.loads((OUT / "natural_contrast_matching.json").read_text())
    assert natural["partition"] == "discovery_only"
    assert "validation" in natural["last_token_by_category"]
    for contrast in natural["contrasts"].values():
        assert "matching_attrition" in contrast
        assert "insufficient_support_cells" in contrast
