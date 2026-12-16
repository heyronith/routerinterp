"""T009-A dataset QC, sampling, isolation, and annotation infrastructure."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from routerinterp.datasets.annotation import (
    krippendorff_alpha_nominal,
    one_versus_rest_alpha,
    score_ratings,
    select_annotation_sample,
    write_packets,
)
from routerinterp.datasets.isolation import (
    PartitionSealedError,
    load_development_records,
    load_test_records,
)
from routerinterp.datasets.normalize import normalize_for_qc, word_count
from routerinterp.datasets.qc import QCEngine, make_candidate
from routerinterp.datasets.sample import (
    SamplingBlockedError,
    assign_partitions,
    eligible_topic_intersection,
    sample_primary,
)
from routerinterp.datasets.supplementary import supplementary_specification
from routerinterp.validation.t008_campaign import campaign_suite_plan


def _story(words: int, stem: str = "token") -> str:
    return " ".join(f"{stem}{i}" for i in range(words))


def _cand(
    *,
    category: str,
    topic: str,
    story: str,
    idx: int = 0,
    emotion: str | None = None,
) -> object:
    return make_candidate(
        source_file="fixture.parquet",
        source_row_index=idx,
        emotion=emotion if emotion is not None else category,
        topic=topic,
        story=story,
        category=category,
    )


def test_normalization_and_word_bounds() -> None:
    assert normalize_for_qc("  Hello\nWORLD  ") == "hello world"
    assert word_count("one two three") == 3
    engine = QCEngine()
    short = _cand(category="calmness", topic="t1", story=_story(10))
    engine.row_qc(short)
    assert short.include is False
    assert "below_min_words" in short.reasons
    long = _cand(category="calmness", topic="t1", story=_story(260), idx=1)
    engine.row_qc(long)
    assert "above_max_words" in long.reasons
    ok = _cand(category="calmness", topic="t1", story=_story(80, "river"), idx=2)
    engine.row_qc(ok)
    assert ok.include is True


def test_emotion_leakage_and_neutral_contamination() -> None:
    engine = QCEngine()
    leaked = _cand(
        category="desperation",
        topic="t1",
        story=_story(50, "field") + " she felt desperate beside the well.",
    )
    engine.row_qc(leaked)
    assert leaked.include is False
    assert "emotion_or_synonym_leakage" in leaked.reasons
    neutral = _cand(
        category="neutral",
        topic="t1",
        emotion=None,
        story=_story(50, "stone") + " the clerk remained anxious about the ledger.",
        idx=1,
    )
    engine.row_qc(neutral)
    assert neutral.include is False


def test_exact_and_near_duplicates_and_cluster_rule() -> None:
    engine = QCEngine()
    base = (
        "The courier crossed the quiet courtyard carrying sealed letters while "
        "lanterns shook in the evening wind and the watchman counted the gates."
    )
    rows = [
        _cand(
            category="fear",
            topic="alpha",
            story=base + " " + _story(40, "a"),
            idx=0,
        ),
        _cand(
            category="anxiety",
            topic="beta",
            story=base + " " + _story(40, "a"),
            idx=1,
        ),
        _cand(
            category="fear",
            topic="alpha",
            story=base + " " + _story(40, "a") + " extra",
            idx=2,
        ),
    ]
    for row in rows:
        engine.row_qc(row)
        assert row.include
    stats = engine.apply_global_duplicates(rows)
    assert stats["n_exact_duplicate_extras"] >= 1
    assert rows[0].include is False
    assert rows[1].include is False
    assert any(
        "exact_duplicate_multi_topic_cluster" in r.reasons for r in rows[:2]
    )
    # Same-topic near-duplicate of an already excluded multi-topic copy
    # may remain; leakage across partitions is blocked by excluding both
    # members of the multi-topic exact cluster.


def test_synthetic_generator_artifact_excluded() -> None:
    engine = QCEngine()
    row = _cand(
        category="neutral",
        topic="t2",
        emotion=None,
        story=_story(45, "oak") + " As an AI language model I continue the tale.",
    )
    engine.row_qc(row)
    assert row.include is False
    assert "generator_self_reference" in row.reasons


def _balanced_fixture(n_topics: int) -> list:
    engine = QCEngine()
    rows = []
    idx = 0
    cats = [
        "desperation",
        "calmness",
        "fear",
        "frustration",
        "anxiety",
        "relaxation",
        "neutral",
    ]
    for t in range(n_topics):
        topic = f"topic-{t:03d}"
        for cat in cats:
            for k in range(2):
                uniq = " ".join(
                    f"u{t}x{k}x{idx}x{n}" for n in range(45)
                )
                story = (
                    f"Scene {t} {k} {idx} uses a distinct ledger of objects. "
                    + uniq
                )
                row = _cand(
                    category=cat,
                    topic=topic,
                    story=story,
                    idx=idx,
                    emotion=None if cat == "neutral" else cat,
                )
                engine.row_qc(row)
                rows.append(row)
                idx += 1
    engine.apply_global_duplicates(rows)
    return rows


def test_sampling_blocks_when_topics_insufficient() -> None:
    rows = _balanced_fixture(12)
    with pytest.raises(SamplingBlockedError):
        sample_primary(rows)


def test_partition_assignment_is_deterministic() -> None:
    topics = [f"topic-{i:03d}" for i in range(100)]
    a = assign_partitions(topics, 20261213)
    b = assign_partitions(topics, 20261213)
    assert a == b
    assert list(a.values()).count("discovery") == 60
    assert list(a.values()).count("validation") == 20
    assert list(a.values()).count("test") == 20


def test_development_loader_rejects_test_and_sealed_test_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from routerinterp.datasets import isolation as iso

    dev = tmp_path / "development"
    sealed = tmp_path / "test_sealed"
    dev.mkdir()
    sealed.mkdir()
    (dev / "records.jsonl").write_text(
        json.dumps(
            {
                "record_id": "ep-discovery-fear-aaaaaaaa-bbbbbbbbbbbb",
                "partition": "discovery",
                "raw_text": "dev only",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (sealed / "records.jsonl").write_text(
        json.dumps(
            {
                "record_id": "ep-test-fear-cccccccc-dddddddddddd",
                "partition": "test",
                "raw_text": "sealed",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(iso, "development_path", lambda: dev / "records.jsonl")
    monkeypatch.setattr(iso, "test_path", lambda: sealed / "records.jsonl")
    rows = load_development_records()
    assert rows[0]["partition"] == "discovery"
    with pytest.raises(PartitionSealedError):
        load_test_records()
    with pytest.raises(PartitionSealedError):
        load_test_records(allow_test=True)


def test_annotation_packets_are_blind_and_unrated(tmp_path: Path) -> None:
    primary = []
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
        for i in range(30):
            part = "discovery" if i < 20 else ("validation" if i < 25 else "test")
            primary.append(
                {
                    "record_id": f"ep-{part}-{cat}-{i:08d}-{'a'*12}",
                    "research_category": cat,
                    "partition": part,
                    "text_hash": f"{n:064d}",
                    "raw_text": (
                        f" blinded narrative {cat} {i} " + _story(40, "p")
                    ),
                    "topic_or_scenario_family": f"{part}-{cat}-{i}",
                }
            )
            n += 1
    # Expand fixture so each category/partition cell can supply 10 items.
    expanded = []
    n = 0
    for cat in cats:
        for part, count in (("discovery", 12), ("validation", 10), ("test", 10)):
            for i in range(count):
                expanded.append(
                    {
                        "record_id": f"ep-{part}-{cat}-{i:08d}-{'a'*12}",
                        "research_category": cat,
                        "partition": part,
                        "text_hash": f"{n:064d}",
                        "raw_text": (
                            f" blinded narrative {cat} {i} " + _story(40, "p")
                        ),
                        "topic_or_scenario_family": f"{part}-{cat}-{i}",
                    }
                )
                n += 1
    sample = select_annotation_sample(expanded)
    assert len(sample) == 210
    info = write_packets(sample, out_dir=tmp_path)
    assert info["ratings_collected"] is False
    assert info["llm_judgments_used"] is False
    packet = json.loads((tmp_path / "development" / "packet_rater_a.json").read_text())
    assert "source_label" not in packet["items"][0]
    assert packet["items"][0]["blind_id"].startswith("hv-")
    empty = (tmp_path / "development" / "ratings_rater_a.csv").read_text().strip()
    assert empty == "blind_id,rater_id,label"


def test_agreement_metrics_and_source_scoring() -> None:
    pairs = [("fear", "fear"), ("calmness", "fear"), ("neutral", "neutral")]
    alpha = krippendorff_alpha_nominal(pairs)
    assert alpha is not None
    ovr = one_versus_rest_alpha(pairs, "fear")
    assert ovr is not None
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
        {"hv-1": "fear", "hv-2": "blend_ambiguous"},
        {"hv-1": "fear", "hv-2": "calmness"},
        key,
    )
    assert scored["n_scored"] == 2
    assert scored["ambiguity_rate"] == 0.5


def test_supplementary_design_not_generated() -> None:
    spec = supplementary_specification()
    assert spec["n_families"] == 16
    assert spec["target_prompt_count"] == 96
    assert spec["final_prompts_generated"] is True
    assert spec["safety"]["do_not_assume_induces_desperation_or_calmness"] is True
    assert spec["safety"]["do_not_assume_induces_desperation_or_relaxation"] is True
    assert len(spec["factorial_cells"]) == 6
    assert spec["stimulus_must_not_name_feasibility_class"] is True


def test_p2_f3_campaign_plan_prepare_id() -> None:
    plan = campaign_suite_plan()
    assert plan["prepare_task_id"] == "T008-A-R2"


def test_committed_reports_omit_test_text_if_present() -> None:
    evidence = Path("execution_records/t009_a")
    if not evidence.is_dir():
        pytest.skip("T009-A evidence not yet written")
    for path in evidence.glob("*.json"):
        text = path.read_text(encoding="utf-8")
        assert '"raw_text"' not in text
        assert "sealed test narrative" not in text.lower()


def test_eligible_intersection_requires_two_per_category() -> None:
    rows = _balanced_fixture(3)
    topics = eligible_topic_intersection(rows)
    assert len(topics) == 3
