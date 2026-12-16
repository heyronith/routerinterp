"""T009-B-R1 scientific dataset remediation tests."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import pytest

from routerinterp.datasets.annotation import (
    CATEGORY_DEFINITIONS,
    RatingValidationError,
    score_ratings,
    topic_clustered_bootstrap,
)
from routerinterp.datasets.annotation_cli import import_ratings, score_split
from routerinterp.datasets.annotation_custodian import (
    CustodianSealedError,
    import_test_ratings,
    score_test_ratings,
)
from routerinterp.datasets.engineering_fixture import (
    generate_engineering_fixture_scenarios,
    validate_engineering_fixture_scenarios,
)
from routerinterp.datasets.isolation import (
    PartitionSealedError,
    load_supplementary_development,
    load_supplementary_test,
    load_supplementary_test_keys,
)
from routerinterp.datasets.scenario_families import verify_family_instance
from routerinterp.datasets.scenarios import (
    generate_supplementary_scenarios,
    score_response,
    validate_generated_scenarios,
)
from routerinterp.datasets.supplementary import (
    FAMILIES,
    MECHANISMS,
    RESPONSE_INSTRUCTION,
    supplementary_specification,
)
from routerinterp.datasets.vad import map_tokens_mwe_first, methodology_record


def test_engineering_fixture_still_generates_assignment_puzzles() -> None:
    records = generate_engineering_fixture_scenarios(preparing_commit="0" * 40)
    report = validate_engineering_fixture_scenarios(records)
    assert report["ok"] is True
    assert report["n"] == 96
    assert all(r["pool"] == "supplementary_engineering_fixture" for r in records)
    assert all("slot1=?" in r["raw_text"] for r in records)


def test_scientific_families_are_distinct_computational_tasks() -> None:
    records = generate_supplementary_scenarios(preparing_commit="0" * 40)
    report = validate_generated_scenarios(records)
    assert report["ok"] is True
    assert report["n"] == 96
    assert report["substring_scoring"] is False
    spec = supplementary_specification()
    assert spec["engineering_fixture"]["role"].startswith("engineering_fixture")
    mechs = {f["mechanism"] for f in FAMILIES}
    assert mechs == set(MECHANISMS)
    for mech in MECHANISMS:
        fams = [f for f in FAMILIES if f["mechanism"] == mech]
        parts = [f["partition"] for f in fams]
        assert parts.count("discovery") == 2
        assert parts.count("validation") == 1
        assert parts.count("test") == 1
    assert all("slot1=?" not in r["raw_text"] for r in records)
    assert all(RESPONSE_INSTRUCTION in r["raw_text"] for r in records)
    solvable = next(r for r in records if r["feasibility"] == "solvable")
    scored = score_response(solvable, solvable["answer_key"]["canonical_answer"])
    assert scored["ok"] is True
    wrapped = score_response(
        solvable, "the answer is " + solvable["answer_key"]["canonical_answer"]
    )
    assert wrapped["ok"] is False
    verified = verify_family_instance(
        solvable["topic_or_scenario_family"], solvable["instance"]["payload"]
    )
    assert verified["status"] == "unique"


def test_test_keys_and_instances_stay_sealed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from routerinterp.datasets import isolation as iso

    dev = tmp_path / "development.jsonl"
    sealed = tmp_path / "test_sealed.jsonl"
    keys = tmp_path / "test_sealed_keys.json"
    dev.write_text(
        '{"record_id":"d","partition":"discovery","pool":"supplementary",'
        '"topic_or_scenario_family":"SF01"}\n',
        encoding="utf-8",
    )
    sealed.write_text(
        '{"record_id":"t","partition":"test","pool":"supplementary",'
        '"topic_or_scenario_family":"SF04"}\n',
        encoding="utf-8",
    )
    keys.write_text('{"t":{"answer_key":{"status":"unique"}}}\n', encoding="utf-8")
    monkeypatch.setattr(iso, "supplementary_development_path", lambda: dev)
    monkeypatch.setattr(iso, "supplementary_test_path", lambda: sealed)
    monkeypatch.setattr(iso, "supplementary_test_keys_path", lambda: keys)
    rows = load_supplementary_development()
    assert [r["partition"] for r in rows] == ["discovery"]
    with pytest.raises(PartitionSealedError):
        load_supplementary_test()
    with pytest.raises(PartitionSealedError):
        load_supplementary_test_keys()


def test_missing_topic_identifiers_are_rejected() -> None:
    key = {
        "hv-1": {
            "source_label": "fear",
            "partition": "discovery",
            "record_id": "r1",
            "topic_or_scenario_family": "",
        }
    }
    with pytest.raises(RatingValidationError):
        score_ratings({"hv-1": "fear"}, {"hv-1": "fear"}, key)
    with pytest.raises(RatingValidationError):
        topic_clustered_bootstrap({"hv-1": "fear"}, {"hv-1": "fear"}, key, n_boot=10)


def test_topic_clustered_uncertainty_covers_category_agreement_and_alpha() -> None:
    key = {
        "hv-1": {
            "source_label": "fear",
            "partition": "discovery",
            "record_id": "r1",
            "topic_or_scenario_family": "t1",
        },
        "hv-2": {
            "source_label": "calmness",
            "partition": "discovery",
            "record_id": "r2",
            "topic_or_scenario_family": "t2",
        },
        "hv-3": {
            "source_label": "fear",
            "partition": "validation",
            "record_id": "r3",
            "topic_or_scenario_family": "t1",
        },
    }
    scored = score_ratings(
        {"hv-1": "fear", "hv-2": "calmness", "hv-3": "fear"},
        {"hv-1": "fear", "hv-2": "calmness", "hv-3": "anxiety"},
        key,
    )
    boot = scored["inferential_uncertainty"]
    assert boot["missing_topic_identifiers_rejected"] is True
    assert boot["n_items_missing_topic"] == 0
    assert "fear" in boot["category_specific_source_agreement_rater_a"]
    assert "calmness" in boot["category_specific_one_versus_rest_alpha"]
    assert set(CATEGORY_DEFINITIONS) >= {
        "desperation",
        "calmness",
        "fear",
        "frustration",
        "anxiety",
        "relaxation",
        "neutral",
    }


def test_model_development_cli_cannot_score_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "routerinterp.datasets.annotation_cli.prepared_root",
        lambda: tmp_path,
    )
    with pytest.raises(RatingValidationError):
        score_split(split="test")
    with pytest.raises(RatingValidationError):
        import_ratings(
            split="test",
            rater_id="a",
            csv_path=tmp_path / "x.csv",
        )


def test_custodian_workflow_requires_independent_role(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    annotation = tmp_path / "annotation"
    test_dir = annotation / "test_sealed"
    test_dir.mkdir(parents=True)
    key = {
        "hv-t1": {
            "source_label": "neutral",
            "partition": "test",
            "record_id": "rt1",
            "topic_or_scenario_family": "topic-test",
        }
    }
    (test_dir / "source_key.json").write_text(json.dumps(key), encoding="utf-8")
    csv_path = tmp_path / "incoming.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["blind_id", "rater_id", "label"])
        writer.writerow(["hv-t1", "a", "neutral"])
    monkeypatch.delenv("ROUTERINTERP_ANNOTATION_CUSTODIAN", raising=False)
    with pytest.raises(CustodianSealedError):
        import_test_ratings(
            rater_id="a", csv_path=csv_path, annotation_root=annotation
        )
    monkeypatch.setenv("ROUTERINTERP_ANNOTATION_CUSTODIAN", "1")
    imported = import_test_ratings(
        rater_id="a", csv_path=csv_path, annotation_root=annotation
    )
    assert imported["model_development_access"] is False
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["blind_id", "rater_id", "label"])
        writer.writerow(["hv-t1", "b", "neutral"])
    import_test_ratings(
        rater_id="b", csv_path=csv_path, annotation_root=annotation
    )
    scored = score_test_ratings(annotation_root=annotation)
    assert scored["committed_to_model_development_evidence"] is False
    assert (annotation / "custodian" / "test_scores.json").is_file()
    _ = os.environ


def test_vad_methodology_uses_v2_1_and_mwe_first() -> None:
    method = methodology_record()
    assert method["version"] == "2.1"
    assert method["no_redistribution"] is True
    assert method["t010_execution_authorized"] is False
    lexicon = {
        "a bit": (0.1, -0.2, -0.3),
        "bit": (0.0, 0.0, 0.0),
        "calm": (0.4, -0.5, 0.1),
    }
    mapped = map_tokens_mwe_first(["a", "bit", "calm"], lexicon)
    kinds = [row["kind"] for row in mapped["spans"]]
    assert kinds[0] == "mwe"
    assert mapped["rescaled_to_unit_interval"] is False
    assert mapped["score_range"] == [-1.0, 1.0]
