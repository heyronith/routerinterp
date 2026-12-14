"""T005-S2-H-R1 — Full benchmark execution integration ($0)."""

from __future__ import annotations

from pathlib import Path

import pytest

from routerinterp.execution.approvals import is_activatable, load_approvals
from routerinterp.execution.budget import PreflightError
from routerinterp.fidelity.datasets import ARC_EASY_N_FULL, HELLASWAG_N_FULL
from routerinterp.fidelity.item_checkpoint import (
    ItemCheckpointStore,
    hellaswag_checkpoint_manifest,
    interrupted_execution_recovery_demo,
)
from routerinterp.fidelity.prepare_s2h_r1 import (
    BASELINE_SHA,
    build_s2h_r1_report,
    write_s2h_r1_artifacts,
)
from routerinterp.fidelity.thresholds import fidelity_acceptance_thresholds
from routerinterp.models.full_sweep_estimate import ARC_RUN_ID, HS_RUN_ID


def test_baseline_is_s2h_prepare_commit() -> None:
    assert BASELINE_SHA == "f8d4a30c8f0f27f9cd649217bed3a1b60360ebb3"


def test_authorizations_remain_proposed() -> None:
    rows = [
        r
        for r in load_approvals()
        if r.task_id == "T005-S2-H" and r.run_id in {HS_RUN_ID, ARC_RUN_ID}
    ]
    assert len(rows) == 2
    assert all(r.status == "proposed" for r in rows)
    assert all(is_activatable(r) is False for r in rows)


def test_item_checkpoint_uses_manifest_index_key(tmp_path: Path) -> None:
    """Regression: store must key on manifest.item_id_field, not hardcoded item_id."""
    items = [
        {"index": i, "item_id": "180"}  # duplicate hub ind — only index is unique
        for i in range(5)
    ]
    store = ItemCheckpointStore(
        tmp_path / "ckpt",
        manifest=hellaswag_checkpoint_manifest(
            dataset_sha256="abc",
            n_expected=5,
            model_revision="rev",
            model_checkpoint_id="ckpt",
            git_commit_sha="b" * 40,
            run_id=HS_RUN_ID,
        ),
    )
    assert store.index_key == "index"
    store.append_result({"index": 0, "item_id": "180", "acc": 100.0})
    store.append_result({"index": 1, "item_id": "180", "acc": 0.0})
    pending = store.pending_items(items)
    assert [p["index"] for p in pending] == [2, 3, 4]
    # Hardcoded item_id would collide; index key must not.
    completed = store.load_completed()
    assert set(completed) == {"0", "1"}


def test_checkpoint_append_not_quadratic(tmp_path: Path) -> None:
    store = ItemCheckpointStore(
        tmp_path / "ckpt",
        manifest=hellaswag_checkpoint_manifest(
            dataset_sha256="abc",
            n_expected=100,
            model_revision="rev",
            model_checkpoint_id="ckpt",
        ),
    )
    for i in range(50):
        store.append_result({"index": i, "item_id": str(i), "acc": 100.0})
    a = store.load_completed()
    b = store.load_completed()
    assert a is b
    assert len(a) == 50


def test_interrupted_execution_recovery(tmp_path: Path) -> None:
    demo = interrupted_execution_recovery_demo(tmp_path)
    assert demo["ok"] is True
    assert demo["interrupted_completed"] == 7
    assert demo["resumed_pending"] == 13
    assert demo["index_key"] == "index"
    assert demo["cache_identity_stable"] is True
    assert demo["hub_inds_not_unique"] is True


def test_thresholds_unrelaxed() -> None:
    thr = fidelity_acceptance_thresholds()
    b = thr["behavioral"]
    assert float(b["B1_hellaswag_val_0shot_acc"]["published_target_pp"]) == 55.10
    assert float(b["B2_arc_easy_frozen_expert"]["published_delta_pp"]) == -9.6
    assert float(b["B1_hellaswag_val_0shot_acc"]["absolute_tolerance_pp"]) == 1.0
    assert float(b["B2_arc_easy_frozen_expert"]["absolute_tolerance_pp"]) == 1.5


def test_guarded_pipelines_and_execute_blocked() -> None:
    from modal_jobs.full_sweep_runtime import (
        construct_arc_easy_full_pipeline_locally,
        construct_hellaswag_full_pipeline_locally,
        require_active_full_sweep_auth,
    )

    hs = construct_hellaswag_full_pipeline_locally()
    arc = construct_arc_easy_full_pipeline_locally()
    assert hs["status"] == "proposed"
    assert arc["status"] == "proposed"
    assert hs["s2g_lifecycle_mirrored"] is True
    assert arc["s2g_lifecycle_mirrored"] is True
    assert hs["requires_detached_monitor_heartbeats"] is True
    assert arc["requires_verified_termination"] is True
    assert hs["requires_item_level_checkpointing"] is True
    assert arc["requires_paired_arc_alignment"] is True
    with pytest.raises(PreflightError, match="not active"):
        require_active_full_sweep_auth(task_id="T005-S2-H", run_id=HS_RUN_ID)


def test_prepare_artifacts(tmp_path: Path) -> None:
    written = write_s2h_r1_artifacts(out_dir=tmp_path)
    assert written["ok"] is True
    assert (tmp_path / "SUMMARY.json").is_file()
    assert (tmp_path / "hellaswag_pipeline.json").is_file()
    assert (tmp_path / "arc_easy_pipeline.json").is_file()
    assert (tmp_path / "item_checkpointing.json").is_file()
    report = build_s2h_r1_report(work_tmp=tmp_path / "work2")
    assert report["ok"] is True
    assert report["baseline"] == BASELINE_SHA
    assert report["authorization_status"]["both_proposed"] is True
    assert report["integration"]["paid_launch"] is False
    assert report["integration"]["execute_blocked_while_proposed"] is True
    assert report["full_sweep_data_staging"]["hellaswag_n"] == HELLASWAG_N_FULL
    assert report["full_sweep_data_staging"]["arc_easy_n"] == ARC_EASY_N_FULL
    assert report["ci"]["t005s2g_artifact_hashes_preserved"]["ok"] is True
    assert report["ci"]["t005s2h_artifact_hashes_preserved"]["ok"] is True
