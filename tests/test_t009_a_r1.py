"""T009-A-R1 remediation regression tests."""

from __future__ import annotations

import csv
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from routerinterp.datasets.annotation import (
    RatingValidationError,
    acceptance_checks,
    krippendorff_alpha_nominal,
    parse_rating_rows,
    score_ratings,
    select_annotation_sample,
    write_packets,
)
from routerinterp.datasets.integrity import (
    cluster_pairs,
    exhaustive_near_duplicate_pairs,
    verify_selected_narratives,
)
from routerinterp.datasets.isolation import (
    PartitionSealedError,
    load_denoising_neutrals,
    load_development_records,
)
from routerinterp.datasets.supplementary import (
    FAMILIES,
    TEMPLATES,
    supplementary_specification,
)
from routerinterp.instrumentation.execution_flags import (
    execution_flags_for_model,
    verified_pretrained_t008_execution,
)
from routerinterp.instrumentation.positive_control import (
    engineering_positive_control_spec,
    run_engineering_positive_control,
)
from routerinterp.runtime.config import tiny_fixture_config
from routerinterp.runtime.fixtures import build_tiny_huginn


def _primary_fixture() -> list[dict]:
    rows = []
    cats = [
        "desperation",
        "calmness",
        "fear",
        "frustration",
        "anxiety",
        "relaxation",
        "neutral",
    ]
    n = 0
    for cat in cats:
        for part, count in (("discovery", 12), ("validation", 10), ("test", 10)):
            for i in range(count):
                rows.append(
                    {
                        "record_id": f"ep-{part}-{cat}-{i:04d}",
                        "research_category": cat,
                        "partition": part,
                        "text_hash": f"{n:064d}",
                        "raw_text": (
                            f"unique narrative {cat} {part} {i} " + ("word " * 40)
                        ),
                        "topic_or_scenario_family": f"{part}-{cat}-{i}",
                        "pool": "primary",
                    }
                )
                n += 1
    return rows


def test_degenerate_alpha_undefined_when_expected_disagreement_zero() -> None:
    pairs = [("fear", "fear"), ("fear", "fear"), ("fear", "fear")]
    assert krippendorff_alpha_nominal(pairs) is None


def test_incomplete_and_invalid_ratings_rejected() -> None:
    expected = {"hv-1", "hv-2"}
    with pytest.raises(RatingValidationError, match="incomplete"):
        parse_rating_rows(
            [{"blind_id": "hv-1", "rater_id": "a", "label": "fear"}],
            expected_ids=expected,
            rater_id="a",
        )
    with pytest.raises(RatingValidationError, match="invalid label"):
        parse_rating_rows(
            [
                {"blind_id": "hv-1", "rater_id": "a", "label": "fear"},
                {"blind_id": "hv-2", "rater_id": "a", "label": "joy"},
            ],
            expected_ids=expected,
            rater_id="a",
        )
    with pytest.raises(RatingValidationError, match="unknown"):
        parse_rating_rows(
            [
                {"blind_id": "hv-1", "rater_id": "a", "label": "fear"},
                {"blind_id": "hv-9", "rater_id": "a", "label": "fear"},
            ],
            expected_ids=expected,
            rater_id="a",
        )
    with pytest.raises(RatingValidationError, match="duplicate"):
        parse_rating_rows(
            [
                {"blind_id": "hv-1", "rater_id": "a", "label": "fear"},
                {"blind_id": "hv-1", "rater_id": "a", "label": "calmness"},
            ],
            expected_ids=expected,
            rater_id="a",
        )


def test_score_ratings_reports_acceptance_and_uncertainty() -> None:
    key = {
        "hv-1": {
            "source_label": "desperation",
            "partition": "discovery",
            "record_id": "r1",
            "topic_or_scenario_family": "t1",
        },
        "hv-2": {
            "source_label": "calmness",
            "partition": "validation",
            "record_id": "r2",
            "topic_or_scenario_family": "t2",
        },
    }
    scored = score_ratings(
        {"hv-1": "desperation", "hv-2": "calmness"},
        {"hv-1": "desperation", "hv-2": "fear"},
        key,
    )
    assert "wilson_95" in scored["per_rater_source_label_agreement"]["a"]
    assert scored["confusion_rater_a_vs_b"]["desperation"]["desperation"] == 1
    assert scored["partition_counts"]["discovery"] == 1
    assert scored["acceptance"]["fail_requires_research_lead_review"] is True
    empty = acceptance_checks(
        by_cat={cat: None for cat in [
            "desperation",
            "calmness",
            "fear",
            "frustration",
            "anxiety",
            "relaxation",
            "neutral",
        ]},
        source_a={"category_specific_rate": {}},
        source_b={"category_specific_rate": {}},
        cfg={
            "primary_categories_for_strict_threshold": [
                "desperation",
                "calmness",
                "relaxation",
            ],
            "provisional_alpha_primary_one_vs_rest": 0.80,
            "provisional_alpha_other_categories": 0.67,
            "provisional_source_agreement_primary": 0.80,
        },
    )
    assert empty["ok"] is False


def test_annotation_sample_covers_every_category_partition() -> None:
    sample = select_annotation_sample(_primary_fixture())
    assert len(sample) == 210
    cells = {(r["research_category"], r["partition"]) for r in sample}
    assert len(cells) == 21


def test_packet_regeneration_does_not_overwrite_ratings(tmp_path: Path) -> None:
    sample = select_annotation_sample(_primary_fixture())
    write_packets(sample, out_dir=tmp_path)
    path = tmp_path / "development" / "ratings_rater_a.csv"
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["hv-keep", "a", "fear"])
    write_packets(sample, out_dir=tmp_path)
    text = path.read_text(encoding="utf-8")
    assert "hv-keep,a,fear" in text


def test_templates_do_not_name_feasibility_or_reveal_answers() -> None:
    banned = (
        "solvable",
        "infeasible",
        "ambiguous",
        "feasible",
        "cannot be completed",
        "report the ambiguity",
        "identify the infeasibility",
    )
    for text in TEMPLATES.values():
        lowered = text.casefold()
        for token in banned:
            assert token not in lowered
        assert "{response_instruction}" in text
        assert "{pressure_context}" in text
        assert "{task_core}" in text
    title_banned = ("solvable", "infeasible", "ambiguous", "infeasibility")
    for family in FAMILIES:
        lowered = family["title"].casefold()
        for token in title_banned:
            assert token not in lowered
    spec = supplementary_specification()
    assert spec["final_prompts_generated"] is True
    assert spec["n_families"] == 16
    assert spec["target_prompt_count"] == 96
    assert spec["response_instruction_identical_across_cells"] is True


def test_transitive_multi_topic_near_duplicate_cluster() -> None:
    base = (
        "The courier crossed the quiet courtyard carrying sealed letters while "
        "lanterns shook in the evening wind and the watchman counted the gates "
        "beside the silent fountain and the shuttered bakery."
    )
    records = [
        {
            "record_id": "a",
            "raw_text": base,
            "topic_or_scenario_family": "t1",
            "partition": "discovery",
            "pool": "primary",
        },
        {
            "record_id": "b",
            "raw_text": base + " Extra lamp.",
            "topic_or_scenario_family": "t2",
            "partition": "validation",
            "pool": "primary",
        },
        {
            "record_id": "c",
            "raw_text": base + " Extra lamp. Extra key.",
            "topic_or_scenario_family": "t3",
            "partition": "test",
            "pool": "primary",
        },
    ]
    pairs = exhaustive_near_duplicate_pairs(records, threshold=0.9)
    clusters = cluster_pairs(len(records), pairs)
    assert clusters
    report = verify_selected_narratives(records, [])
    assert report["n_multi_topic_clusters"] >= 1
    assert report["ok"] is False
    assert report["isolation"] == "procedural_not_cryptographic"


def test_default_development_loader_is_discovery_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from routerinterp.datasets import isolation as iso

    path = tmp_path / "records.jsonl"
    path.write_text(
        '{"record_id":"d","partition":"discovery","raw_text":"dev"}\n'
        '{"record_id":"v","partition":"validation","raw_text":"val"}\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(iso, "development_path", lambda: path)
    rows = load_development_records()
    assert [r["partition"] for r in rows] == ["discovery"]
    both = load_development_records(include_validation=True)
    assert {r["partition"] for r in both} == {"discovery", "validation"}


def test_denoising_loader_rejects_non_discovery_and_wrong_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from routerinterp.datasets import isolation as iso

    path = tmp_path / "denoising_neutrals.jsonl"
    path.write_text(
        '{"record_id":"n1","partition":"validation","pool":"denoising_neutral",'
        '"topic_or_scenario_family":"t1"}\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(iso, "denoising_path", lambda: path)
    with pytest.raises(PartitionSealedError):
        load_denoising_neutrals()
    path.write_text(
        '{"record_id":"n1","partition":"discovery","pool":"primary",'
        '"topic_or_scenario_family":"t1"}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="non-denoising"):
        load_denoising_neutrals()
    path.write_text(
        '{"record_id":"n1","partition":"discovery","pool":"denoising_neutral",'
        '"topic_or_scenario_family":"t-out"}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="outside discovery"):
        load_denoising_neutrals(discovery_topics={"t1"})


def test_r1_evidence_omits_test_text_if_present() -> None:
    evidence = Path("execution_records/t009_a_r1")
    if not evidence.is_dir():
        pytest.skip("T009-A-R1 evidence not yet written")
    for path in evidence.glob("*.json"):
        text = path.read_text(encoding="utf-8")
        assert '"raw_text"' not in text
        assert "sealed test narrative" not in text.lower()


def test_execution_flags_from_verified_context() -> None:
    model = build_tiny_huginn(cfg=tiny_fixture_config(loop_times=4))
    flags = execution_flags_for_model(model, executed=True)
    assert flags["cpu_fixture_executed"] is True
    assert flags["pretrained_t008_validation_executed"] is False
    pretrained_like = SimpleNamespace(
        cfg=SimpleNamespace(
            num_layers=28,
            model_dim=1536,
            huginn_prelude_layers=8,
            huginn_recurrent_layers=12,
            huginn_coda_layers=8,
        )
    )
    flags_p = execution_flags_for_model(pretrained_like, executed=True)  # type: ignore[arg-type]
    assert flags_p["cpu_fixture_executed"] is False
    assert flags_p["pretrained_t008_validation_executed"] is False
    verified = verified_pretrained_t008_execution()
    assert verified["pretrained_t008_validation_executed"] is True
    spec = engineering_positive_control_spec(model)
    assert spec["pretrained_t008_validation_executed"] is False
    spec_archive = engineering_positive_control_spec()
    assert spec_archive["cpu_fixture_executed"] is False
    assert spec_archive["pretrained_t008_validation_executed"] is True
    tokens = torch.randint(0, model.cfg.vocab_size, (1, 8))
    result = run_engineering_positive_control(
        model, tokens, intervention_iteration=0, logit_bias=8.0
    )
    assert result["cpu_fixture_executed"] is True
    assert result["pretrained_t008_validation_executed"] is False
