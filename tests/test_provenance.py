"""Run manifest serialization and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from routerinterp.execution.provenance import (
    NOT_APPLICABLE,
    PENDING,
    ManifestError,
    RunManifest,
    configuration_hash,
    dump_manifest,
    load_manifest,
    pre_execution_manifest,
    validate_manifest,
)


def _valid(**overrides: object) -> RunManifest:
    base = RunManifest(
        run_id="run-1",
        task_id="T003",
        git_commit_sha=PENDING,
        working_tree_status=PENDING,
        model_id=PENDING,
        model_revision=PENDING,
        dataset_id=PENDING,
        dataset_hash=PENDING,
        configuration={"cpu_only": True},
        configuration_hash=configuration_hash({"cpu_only": True}),
        random_seeds={"numpy": 0},
        python_version="3.12",
        dependency_versions={"modal": "1.7.0"},
        hardware=PENDING,
        precision=PENDING,
        resource_settings={"gpu": None},
        started_at=PENDING,
        completed_at=NOT_APPLICABLE,
        execution_status="not_started",
        estimated_cost_usd=0.0123,
        measured_cost_usd=NOT_APPLICABLE,
    )
    for key, value in overrides.items():
        setattr(base, key, value)
    return base


def test_manifest_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    dump_manifest(_valid(), path)
    loaded = load_manifest(path)
    assert loaded.run_id == "run-1"
    assert loaded.model_id == PENDING
    assert loaded.measured_cost_usd == NOT_APPLICABLE


def test_missing_run_id_rejected() -> None:
    with pytest.raises(ManifestError):
        validate_manifest(_valid(run_id=""))


def test_empty_required_placeholder_rejected_for_ids() -> None:
    with pytest.raises(ManifestError):
        validate_manifest(_valid(task_id=PENDING))


def test_pre_execution_manifest_does_not_fabricate_model_fields() -> None:
    manifest = pre_execution_manifest(
        run_id="dry",
        task_id="T003",
        configuration={"limits": {"max_containers": 1}},
        resource_settings={"gpu": None},
        estimated_cost_usd=0.001,
    )
    assert manifest.model_id == PENDING
    assert manifest.dataset_hash == PENDING
    assert manifest.execution_status == "not_started"
    assert manifest.configuration_hash == configuration_hash(manifest.configuration)
