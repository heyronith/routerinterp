"""Run manifest serialization and validation."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from routerinterp.execution.provenance import (
    NOT_APPLICABLE,
    PENDING,
    STAGE_ANALYSIS,
    STAGE_COMPLETED,
    STAGE_PRE,
    ManifestError,
    RunManifest,
    configuration_hash,
    dump_manifest,
    load_manifest,
    pre_execution_manifest,
    validate_manifest,
)

GIT = "a" * 40
DIGEST = hashlib.sha256(b"artifact").hexdigest()
LOG_DIGEST = hashlib.sha256(b"log").hexdigest()
DATASET = hashlib.sha256(b"dataset").hexdigest()


def _valid(**overrides: object) -> RunManifest:
    cfg = {"cpu_only": True}
    base = RunManifest(
        run_id="run-1",
        task_id="T003",
        git_commit_sha=PENDING,
        working_tree_status=PENDING,
        model_id=PENDING,
        model_revision=PENDING,
        dataset_id=PENDING,
        dataset_hash=PENDING,
        configuration=cfg,
        configuration_hash=configuration_hash(cfg),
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
        execution_log_path=PENDING,
        execution_log_hash=PENDING,
        manifest_stage=STAGE_PRE,
    )
    for key, value in overrides.items():
        setattr(base, key, value)
    return base


def _completed(**overrides: object) -> RunManifest:
    manifest = _valid(
        git_commit_sha=GIT,
        working_tree_status="clean",
        started_at="2026-12-13T19:00:00+00:00",
        completed_at="2026-12-13T19:05:00+00:00",
        execution_status="succeeded",
        manifest_stage=STAGE_COMPLETED,
        artifact_paths=["results/out.bin"],
        artifact_hashes={"results/out.bin": DIGEST},
        execution_log_path="results/run.log",
        execution_log_hash=LOG_DIGEST,
        estimated_cost_usd=0.01,
        measured_cost_usd=PENDING,
        model_id="pending-model",
        model_revision="rev",
        dataset_id="ds",
        dataset_hash=DATASET,
    )
    for key, value in overrides.items():
        setattr(manifest, key, value)
    return manifest


def test_manifest_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    dump_manifest(_valid(), path)
    loaded = load_manifest(path)
    assert loaded.run_id == "run-1"
    assert loaded.model_id == PENDING
    assert loaded.measured_cost_usd == NOT_APPLICABLE
    assert loaded.manifest_stage == STAGE_PRE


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
    assert manifest.manifest_stage == STAGE_PRE
    assert manifest.configuration_hash == configuration_hash(manifest.configuration)


def test_incorrect_configuration_hash_rejected() -> None:
    with pytest.raises(ManifestError, match="Incorrect configuration hash"):
        validate_manifest(_valid(configuration_hash="b" * 64))


def test_invalid_timestamps_and_costs_rejected() -> None:
    with pytest.raises(ManifestError, match="precedes"):
        validate_manifest(
            _completed(
                started_at="2026-12-13T19:10:00+00:00",
                completed_at="2026-12-13T19:00:00+00:00",
            )
        )
    with pytest.raises(ManifestError, match="Invalid estimated_cost"):
        validate_manifest(_completed(estimated_cost_usd=float("nan")))
    with pytest.raises(ManifestError, match="Invalid measured_cost"):
        validate_manifest(_completed(measured_cost_usd=-1))
    with pytest.raises(ManifestError, match="git_commit_sha"):
        validate_manifest(_completed(git_commit_sha="not-a-sha"))


def test_incomplete_analysis_ready_rejected() -> None:
    with pytest.raises(ManifestError, match="pending"):
        validate_manifest(
            _completed(
                manifest_stage=STAGE_ANALYSIS,
                measured_cost_usd=PENDING,
            )
        )
    with pytest.raises(ManifestError, match="Incomplete analysis-ready"):
        validate_manifest(
            _completed(
                manifest_stage=STAGE_ANALYSIS,
                measured_cost_usd=0.02,
                model_id=PENDING,
            )
        )


def test_completed_allows_pending_billing_but_not_analysis() -> None:
    validate_manifest(_completed(measured_cost_usd=PENDING))
    cfg = {"cpu_only": True, "intervention": {"condition": "A", "strength": 1.0}}
    ready = _completed(
        manifest_stage=STAGE_ANALYSIS,
        measured_cost_usd=0.02,
        model_id="lee-looped-moe",
        model_revision="b" * 40,
        hardware="cpu",
        precision="fp32",
        working_tree_status="clean",
        configuration=cfg,
        configuration_hash=configuration_hash(cfg),
        resource_settings={"gpu": None, "cpu_cores": 1.0, "max_runtime_seconds": 300},
        python_version="3.12.0",
        dependency_versions={"routerinterp": "0.1.0", "modal": "1.7.0"},
        random_seeds={"numpy": 0, "torch": 1},
    )
    validate_manifest(ready)


def test_artifact_paths_must_match_hashes() -> None:
    with pytest.raises(ManifestError, match="artifact_paths"):
        validate_manifest(
            _completed(artifact_hashes={"results/other.bin": DIGEST})
        )
