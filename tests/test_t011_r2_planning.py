"""T011-R2 planning unit tests ($0; no GPU)."""

from __future__ import annotations

from pathlib import Path

from routerinterp.representations.t011_r2.planning import (
    build_cost_runtime_plan,
    estimate_tier,
    n_records_for_topics,
)
from routerinterp.representations.t011_r2.provenance import write_artifact_hashes
from routerinterp.representations.t011_r2.residualization_audit import (
    audit_lexical_residualization_dependencies,
)
from routerinterp.representations.t011_r2.sample import select_topic_balanced_sample
from routerinterp.representations.t011_r2.spec import (
    ACCEPTANCE_CRITERIA,
    PILOT_N_TOPICS,
    SAMPLE_SEED,
)


def test_n_records_pilot() -> None:
    assert n_records_for_topics(PILOT_N_TOPICS) == 120


def test_sample_selection_balanced_and_deterministic() -> None:
    # Synthetic: 20 shared topics, 4 cats, 2 records each.
    records = []
    for topic_i in range(20):
        topic = f"topic-{topic_i:02d}"
        for cat in (
            "desperation",
            "relaxation",
            "calmness",
            "frustration",
        ):
            for j in range(2):
                records.append(
                    {
                        "record_id": f"{cat}-{topic_i}-{j}",
                        "research_category": cat,
                        "topic": topic,
                        "text_sha256": f"hash-{cat}-{topic_i}-{j}",
                        "session": "synthetic",
                        "n_tokens": 10,
                        "n_words": 8,
                    }
                )
    a = select_topic_balanced_sample(records, n_topics=5, seed=SAMPLE_SEED)
    b = select_topic_balanced_sample(records, n_topics=5, seed=SAMPLE_SEED)
    assert a["n_records"] == 40
    assert a["balanced"] is True
    assert a["records"] == b["records"]
    assert len(a["topics"]) == 5


def test_residualization_audit_flags() -> None:
    report = audit_lexical_residualization_dependencies()
    assert report["summary"]["t011_r1_primary_path_indirect_dependency"] is False
    assert report["summary"]["t011_r1_addendum_path_indirect_dependency"] is True
    assert report["scientific_results_modified"] is False


def test_cost_estimates_positive() -> None:
    pilot = estimate_tier(15)
    assert pilot["n_gpu_extractions"] == 240
    assert pilot["estimated_measured_usd_from_t010_b_r1_rate"] > 0
    assert (
        pilot["planning_ceiling_usd_conservative"]
        > pilot["estimated_measured_usd_from_t010_b_r1_rate"]
    )
    plan = build_cost_runtime_plan()
    assert plan["this_task_budget_usd"] == 0.0
    assert plan["gpu_execution_authorized_now"] is False


def test_acceptance_criteria_frozen() -> None:
    assert ACCEPTANCE_CRITERIA["preserves_t011_r1_thresholds"] is True
    assert ACCEPTANCE_CRITERIA["forbid_sealed_test_access"] is True
    assert ACCEPTANCE_CRITERIA["paired_activation_median_cosine_min"] == 0.95
    assert ACCEPTANCE_CRITERIA["balanced_session_probe_auroc_ci95_high_max"] == 0.60
    assert ACCEPTANCE_CRITERIA["require_clean_committed_execution_sha"] is True


def test_artifact_hash_written_last(tmp_path: Path) -> None:
    from routerinterp.representations.t011_r1.execute import _write

    _write(tmp_path / "a.json", {"x": 1})
    _write(tmp_path / "b.json", {"y": 2})
    hashes = write_artifact_hashes(tmp_path)
    assert "a.json" in hashes and "b.json" in hashes
    assert "artifact_hashes.json" not in hashes
    assert (tmp_path / "artifact_hashes.json").is_file()
    # Re-finalizing without changing files keeps stable hashes for inputs.
    again = write_artifact_hashes(tmp_path)
    assert again["a.json"] == hashes["a.json"]
