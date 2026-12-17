"""T011-R1 Modal migration unit tests. Full nested CV is not run here."""

from __future__ import annotations

import inspect
import shutil
from pathlib import Path

import numpy as np
import pytest

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.t011.spec import CHANCE_AUROC, REPORTING_ALPHA
from routerinterp.representations.t011_r1 import (
    analysis,
    boundary,
    checkpoints,
    execute,
    execute_modal,
    nested,
    planning,
    resume,
)
from routerinterp.representations.t011_r1.equivalence import (
    local_modal_kernel_equivalence,
)
from routerinterp.representations.t011_r1.nested import permutation_pvalues
from routerinterp.representations.t011_r1.spec import (
    N_PERMUTATIONS,
    PAID_MODAL_EXECUTION_AUTHORIZED,
    SELECTED_MODAL_CORES,
)


def test_thresholds_and_permutation_count_unchanged() -> None:
    assert N_PERMUTATIONS == 200
    assert REPORTING_ALPHA == 0.05
    assert CHANCE_AUROC == 0.5
    assert PAID_MODAL_EXECUTION_AUTHORIZED is True
    assert SELECTED_MODAL_CORES == 128


def test_paid_modal_launch_requires_execute_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("T011_R1_MODAL_PAID_EXECUTE", raising=False)
    with pytest.raises(PreflightError, match="T011_R1_MODAL_PAID_EXECUTE"):
        execute_modal.launch_detached_modal_cpu(already_spent_usd=0.0)
    source = inspect.getsource(execute_modal.launch_detached_modal_cpu)
    assert "require_paid_modal_authorization" in source
    assert "refuse_projected_exceedance" in source
    assert "detach=True" in source
    assert "stage_and_upload_volume_seed" in source


def test_volume_seed_stages_all_sixteen_checkpoints(tmp_path: Path) -> None:
    from routerinterp.representations.t011_r1 import volume_store
    from routerinterp.representations.t011_r1.spec import (
        PRESERVED_DESPERATION_ITERATION_SHA256,
        PRESERVED_RELAXATION_ITERATION_SHA256,
    )

    desperation = tmp_path / "desperation"
    relaxation = tmp_path / "relaxation"
    desperation.mkdir()
    relaxation.mkdir()
    live_d = Path(
        "execution_records/t011_r1/checkpoints/desperation_versus_other_affect"
    )
    live_r = Path(
        "execution_records/t011_r1/checkpoints/relaxation_versus_other_affect"
    )
    if not (live_d / "iteration_0.json").is_file():
        pytest.skip("live recovered checkpoints unavailable")
    if not (live_r / "iteration_0.json").is_file():
        pytest.skip("live relaxation checkpoints unavailable")
    for iteration in PRESERVED_DESPERATION_ITERATION_SHA256:
        src = live_d / f"iteration_{iteration}.json"
        if not src.is_file():
            pytest.skip(f"missing desperation iteration_{iteration}.json")
        shutil.copy2(src, desperation / src.name)
    for iteration in PRESERVED_RELAXATION_ITERATION_SHA256:
        src = live_r / f"iteration_{iteration}.json"
        if not src.is_file():
            pytest.skip(f"missing relaxation iteration_{iteration}.json")
        shutil.copy2(src, relaxation / src.name)
    repo = tmp_path / "repo"
    (repo / "execution_records" / "t011_r1").mkdir(parents=True)
    manifest = volume_store.stage_local_seed(
        repo,
        desperation_dir=desperation,
        relaxation_dir=relaxation,
    )
    assert len(manifest["iteration_checkpoints"]) == 16
    hashes = {row["sha256"] for row in manifest["iteration_checkpoints"]}
    assert hashes == set(PRESERVED_DESPERATION_ITERATION_SHA256.values()) | set(
        PRESERVED_RELAXATION_ITERATION_SHA256.values()
    )


def test_launch_passes_cumulative_ceiling_not_headroom() -> None:
    source = inspect.getsource(execute_modal.launch_detached_modal_cpu)
    assert "MODAL_PLANNING_CEILING_USD" in source
    assert "run_remaining_analysis.spawn" in source
    assert "remaining_ceiling," not in source
    assert "phase_aware" in source or "double_count_historical" in source
    assert execute_modal.REMAINING_AFTER_RECOVERY == 8


def test_local_modal_kernel_equivalence() -> None:
    report = local_modal_kernel_equivalence(seed=11)
    assert report["ok"] is True
    assert report["payload_roundtrip"]["ok"] is True
    assert report["local_repeat"]["ok"] is True


def test_permutation_checkpoints_resume(tmp_path: Path) -> None:
    rng_topics = [f"t{i // 2}" for i in range(24)]
    labels = np.array([i % 2 for i in range(24)], dtype=int)
    features = np.column_stack(
        [np.arange(24, dtype=float), labels.astype(float)]
    )
    first = permutation_pvalues(
        features,
        labels,
        rng_topics,
        observed_probe=0.5,
        observed_direction=0.5,
        seed=3,
        n_permutations=2,
        n_workers=1,
        progress_prefix="test",
        checkpoint_root=tmp_path,
        contrast_name="synthetic",
        iteration=0,
    )
    perm_dir = checkpoints.permutation_dir(tmp_path, "synthetic", 0)
    assert (perm_dir / "perm_000.json").is_file()
    assert (perm_dir / "perm_001.json").is_file()
    second = permutation_pvalues(
        features,
        labels,
        rng_topics,
        observed_probe=0.5,
        observed_direction=0.5,
        seed=3,
        n_permutations=2,
        n_workers=1,
        progress_prefix="test-resume",
        checkpoint_root=tmp_path,
        contrast_name="synthetic",
        iteration=0,
    )
    assert first["probe"]["p_value"] == second["probe"]["p_value"]
    loaded = checkpoints.load_completed_permutations(tmp_path, "synthetic", 0)
    assert set(loaded) == {0, 1}


def test_resume_provenance_rejects_source_edits() -> None:
    unexpected = resume.unexpected_dirty_paths(
        ["src/routerinterp/representations/t011_r1/nested.py"]
    )
    assert unexpected == ["src/routerinterp/representations/t011_r1/nested.py"]
    allowed = resume.unexpected_dirty_paths(
        ["execution_records/t011_r1/modal_migration_readiness.json"]
    )
    assert allowed == []


def test_resource_plan_selects_fastest_config() -> None:
    plan = planning.evaluate_modal_cpu_configs(
        seconds_per_permutation=10.0,
        serial_seconds_per_iteration=20.0,
        remaining_iteration_blocks=2,
    )
    cores = [row["aggregate_cpu_cores"] for row in plan["configs"]]
    assert cores == [32, 64, 128]
    walls = [row["projected_wall_seconds"] for row in plan["configs"]]
    assert walls[0] > walls[1] > walls[2]
    assert plan["selected_aggregate_cpu_cores"] == 128
    assert plan["paid_execution_authorized"] is True
    assert plan["selected"]["expected_usd"] < 30.0


def test_boundary_and_execute_guards() -> None:
    source = inspect.getsource(boundary.wait_for_checkpoint_boundary)
    assert "confirm_stop" in source
    assert "SIGTERM" in source
    execute_source = inspect.getsource(execute.execute)
    assert "require_resume_provenance" in execute_source
    assert "allow_dirty=False" in execute_source
    assert "refuse_test_path_open" in execute_source
    analysis_source = inspect.getsource(analysis.run_priority_contrast)
    assert "STOP_AT_CHECKPOINT" not in analysis_source
    assert "stop_flag_path" in analysis_source
    nested_source = inspect.getsource(nested.permutation_pvalues)
    assert "batch_runner" in nested_source
    assert "permutation_checkpoint_path" in nested_source
