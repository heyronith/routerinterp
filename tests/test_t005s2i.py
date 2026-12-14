"""T005-S2-I — Full behavioral fidelity execution preflight / activation."""

from __future__ import annotations

from pathlib import Path

from routerinterp.execution.approvals import is_activatable, load_approvals
from routerinterp.fidelity.arc_scoring_ambiguity import (
    arc_easy_scoring_ambiguity_resolution,
)
from routerinterp.fidelity.behavioral_acceptance import (
    evaluate_arc_easy_behavioral,
    evaluate_hellaswag_behavioral,
)
from routerinterp.fidelity.dataset_hash_verify import verify_datasets_against_archive
from routerinterp.fidelity.prepare_s2i import (
    BASELINE_SHA,
    build_s2i_preflight_report,
    write_s2i_preflight_artifacts,
)
from routerinterp.models.full_sweep_estimate import (
    ARC_RUN_ID,
    CHECKPOINT_COMMIT_OVERHEAD_SECONDS_ARC,
    CHECKPOINT_COMMIT_OVERHEAD_SECONDS_HS,
    HS_RUN_ID,
    l40s_arc_easy_full_spec,
    l40s_hellaswag_full_spec,
)


def test_baseline() -> None:
    assert BASELINE_SHA == "39811be1c1694c96e9cab7258a478bad938292dc"


def test_authorizations_active() -> None:
    rows = [
        r
        for r in load_approvals()
        if r.task_id == "T005-S2-H" and r.run_id in {HS_RUN_ID, ARC_RUN_ID}
    ]
    assert len(rows) == 2
    assert all(r.status == "active" for r in rows)
    assert all(is_activatable(r) is True for r in rows)


def test_checkpoint_overhead_in_runtime() -> None:
    assert CHECKPOINT_COMMIT_OVERHEAD_SECONDS_HS == 180.0
    assert CHECKPOINT_COMMIT_OVERHEAD_SECONDS_ARC == 90.0
    assert l40s_hellaswag_full_spec().max_runtime_seconds == 7980.0
    assert l40s_arc_easy_full_spec().max_runtime_seconds == 4290.0


def test_dataset_hashes_match_archive() -> None:
    v = verify_datasets_against_archive()
    assert v["ok"] is True


def test_arc_ambiguity_documented() -> None:
    amb = arc_easy_scoring_ambiguity_resolution()
    assert amb["ok"] is True
    assert amb["silent_reinterpretation"] is False
    ids = {c["id"] for c in amb["ambiguities"]}
    assert "choice_key_alphabet" in ids
    assert "variable_choice_count" in ids
    assert "delta_definition" in ids


def test_behavioral_ranges() -> None:
    hs = evaluate_hellaswag_behavioral(55.10)
    assert hs["ok"] is True
    assert hs["acceptance_range_pp"] == [54.10, 56.10]
    assert evaluate_hellaswag_behavioral(54.09)["ok"] is False
    arc = evaluate_arc_easy_behavioral(-9.6)
    assert arc["ok"] is True
    assert arc["acceptance_range_pp"] == [-11.1, -8.1]
    assert evaluate_arc_easy_behavioral(-7.0)["ok"] is False


def test_s2i_pipeline_local() -> None:
    from modal_jobs.full_sweep_s2i import construct_s2i_pipeline_locally

    p = construct_s2i_pipeline_locally()
    assert p["status"] == "active"
    assert p["detached_unattended"] is True
    assert p["requires_remote_git_sha_validation"] is True
    assert p["preserve_raw_on_behavioral_fail"] is True
    assert p["no_automatic_retries"] is True


def test_preflight_artifacts(tmp_path: Path) -> None:
    written = write_s2i_preflight_artifacts(out_dir=tmp_path)
    assert written["ok"] is True
    assert (tmp_path / "PREFLIGHT_SUMMARY.json").is_file()
    assert (tmp_path / "arc_scoring_ambiguity.json").is_file()
    report = build_s2i_preflight_report()
    assert report["ok"] is True
    assert report["authorizations_active"] is True
    assert report["dataset_hash_verification"]["ok"] is True
