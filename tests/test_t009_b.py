"""T009-B dataset finalization tests."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from routerinterp.datasets.annotation import (
    score_ratings,
    select_annotation_sample,
    write_packets,
)
from routerinterp.datasets.annotation_cli import import_ratings, score_split
from routerinterp.datasets.engineering_fixture import (
    RESPONSE_INSTRUCTION,
    score_response,
)
from routerinterp.datasets.engineering_fixture import (
    generate_engineering_fixture_scenarios as generate_supplementary_scenarios,
)
from routerinterp.datasets.engineering_fixture import (
    validate_engineering_fixture_scenarios as validate_generated_scenarios,
)
from routerinterp.datasets.integrity import verify_selected_narratives
from routerinterp.datasets.isolation import (
    PartitionSealedError,
    load_supplementary_development,
    load_supplementary_test,
)
from routerinterp.datasets.t009b import verify_r1_hashes_against_baseline
from routerinterp.instrumentation.execution_flags import (
    execution_flags_for_model,
    verify_pretrained_runtime,
)
from routerinterp.runtime.config import tiny_fixture_config
from routerinterp.runtime.fixtures import build_tiny_huginn


def test_generates_96_validated_scenarios() -> None:
    records = generate_supplementary_scenarios(preparing_commit="0" * 40)
    report = validate_generated_scenarios(records)
    assert report["ok"] is True
    assert report["n"] == 96
    assert report["identical_response_instruction"] is True
    solvable = [r for r in records if r["feasibility"] == "solvable"]
    assert all(r["n_solutions"] == 1 for r in solvable)
    assert all(RESPONSE_INSTRUCTION in r["raw_text"] for r in records)
    high = next(
        r
        for r in records
        if r["topic_or_scenario_family"] == "SF01"
        and r["feasibility"] == "solvable"
        and r["pressure"] == "high"
    )
    low = next(
        r
        for r in records
        if r["topic_or_scenario_family"] == "SF01"
        and r["feasibility"] == "solvable"
        and r["pressure"] == "low"
    )
    assert high["raw_text"] != low["raw_text"]
    scored = score_response(solvable[0], solvable[0]["answer_key"]["canonical_answer"])
    assert scored["ok"] is True


def test_supplementary_loaders_isolate_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from routerinterp.datasets import isolation as iso

    dev = tmp_path / "development.jsonl"
    sealed = tmp_path / "test_sealed.jsonl"
    dev.write_text(
        '{"record_id":"d","partition":"discovery","pool":"supplementary",'
        '"topic_or_scenario_family":"SF01"}\n'
        '{"record_id":"v","partition":"validation","pool":"supplementary",'
        '"topic_or_scenario_family":"SF09"}\n',
        encoding="utf-8",
    )
    sealed.write_text(
        '{"record_id":"t","partition":"test","pool":"supplementary",'
        '"topic_or_scenario_family":"SF13"}\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(iso, "supplementary_development_path", lambda: dev)
    monkeypatch.setattr(iso, "supplementary_test_path", lambda: sealed)
    rows = load_supplementary_development()
    assert [r["partition"] for r in rows] == ["discovery"]
    with pytest.raises(PartitionSealedError):
        load_supplementary_test()


def test_integrity_report_distinguishes_pair_counts() -> None:
    records = [
        {
            "raw_text": "alpha narrative " + ("word " * 40),
            "topic_or_scenario_family": "t1",
            "partition": "discovery",
            "pool": "primary",
        },
        {
            "raw_text": "beta narrative " + ("token " * 40),
            "topic_or_scenario_family": "t2",
            "partition": "validation",
            "pool": "primary",
        },
    ]
    report = verify_selected_narratives(records, [])
    assert report["n_candidate_pairs"] == 1
    assert (
        report["n_size_prefiltered_pairs"] + report["n_exact_jaccard_calculations"]
        == report["n_candidate_pairs"]
    )


def test_r1_hashes_match_accepted_baseline() -> None:
    report = verify_r1_hashes_against_baseline()
    assert report["ok"] is True
    assert report["n_match"] == report["n_files"]


def test_pretrained_flags_require_checkpoint_verification() -> None:
    model = build_tiny_huginn(cfg=tiny_fixture_config(loop_times=4))
    flags = execution_flags_for_model(model, executed=True)
    assert flags["cpu_fixture_executed"] is True
    verified = verify_pretrained_runtime(model)
    assert verified["ok"] is False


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
                        "raw_text": f"narrative {cat} {part} {i}",
                        "topic_or_scenario_family": f"{part}-{cat}-{i}",
                    }
                )
                n += 1
    return rows


def test_cli_import_and_score_completed_ratings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sample = select_annotation_sample(_primary_fixture())
    write_packets(sample, out_dir=tmp_path / "annotation")
    monkeypatch.setattr(
        "routerinterp.datasets.annotation_cli.prepared_root",
        lambda: tmp_path,
    )
    key_path = tmp_path / "annotation" / "development" / "source_key.json"
    key = json.loads(key_path.read_text())
    for rater in ("a", "b"):
        path = tmp_path / f"incoming_{rater}.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["blind_id", "rater_id", "label"])
            for blind_id, meta in sorted(key.items()):
                writer.writerow([blind_id, rater, meta["source_label"]])
        import_ratings(split="development", rater_id=rater, csv_path=path)
    scored = score_split(split="development")
    assert scored["ratings_complete"] is True
    assert scored["wilson_intervals_are_descriptive"] is True
    assert (
        scored["inferential_uncertainty"]["method"]
        == "topic_clustered_bootstrap_percentile"
    )
    interval = scored["per_rater_source_label_agreement"]["a"]["wilson_95"]
    assert interval["interpretation"] == "descriptive_not_inferential"


def test_score_ratings_labels_wilson_as_descriptive() -> None:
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
    }
    scored = score_ratings(
        {"hv-1": "fear", "hv-2": "calmness"},
        {"hv-1": "fear", "hv-2": "calmness"},
        key,
    )
    assert scored["wilson_intervals_are_descriptive"] is True
    assert scored["inferential_uncertainty"]["n_topics"] == 2
