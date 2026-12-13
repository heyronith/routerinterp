"""T003-R3 regression tests for analysis-ready provenance corrections."""

from __future__ import annotations

import hashlib

import pytest

from routerinterp.execution.provenance import (
    NOT_APPLICABLE,
    STAGE_ANALYSIS,
    ManifestError,
    configuration_hash,
    validate_manifest,
)
from tests.test_provenance import DIGEST, _completed

MODEL_REV = "c" * 40
CONTENT_HASH = "d" * 64


def _analysis_ready(**overrides: object):
    cfg = {"intervention": {"condition": "B", "strength": 0.5}}
    values = {
        "manifest_stage": STAGE_ANALYSIS,
        "measured_cost_usd": 0.02,
        "model_id": "lee-looped-moe",
        "model_revision": MODEL_REV,
        "hardware": "cpu",
        "precision": "fp32",
        "working_tree_status": "clean",
        "configuration": cfg,
        "configuration_hash": configuration_hash(cfg),
        "resource_settings": {"cpu_cores": 1.0, "gpu": None},
        "python_version": "3.12.0",
        "dependency_versions": {"routerinterp": "0.1.0", "modal": "1.7.0"},
        "random_seeds": {"numpy": 0, "torch": 1},
        "artifact_paths": ["results/out.bin"],
        "artifact_hashes": {"results/out.bin": DIGEST},
    }
    values.update(overrides)
    if "configuration" in overrides and "configuration_hash" not in overrides:
        values["configuration_hash"] = configuration_hash(values["configuration"])
    return _completed(**values)


def test_analysis_ready_requires_nonempty_artifacts() -> None:
    with pytest.raises(ManifestError, match="at least one result artifact"):
        validate_manifest(
            _analysis_ready(artifact_paths=[], artifact_hashes={})
        )


def test_analysis_ready_rejects_arbitrary_revision_strings() -> None:
    with pytest.raises(ManifestError, match="commit SHA or cryptographic"):
        validate_manifest(_analysis_ready(model_revision="abc1234def"))
    with pytest.raises(ManifestError, match="commit SHA or cryptographic"):
        validate_manifest(_analysis_ready(model_revision="v1.2.3"))
    with pytest.raises(ManifestError, match="commit SHA or cryptographic"):
        validate_manifest(_analysis_ready(model_revision="main"))


def test_analysis_ready_accepts_commit_sha_or_content_hash() -> None:
    validate_manifest(_analysis_ready(model_revision=MODEL_REV))
    validate_manifest(_analysis_ready(model_revision=CONTENT_HASH))


def test_analysis_ready_rejects_empty_none_and_placeholder_metadata() -> None:
    with pytest.raises(ManifestError, match="model_id"):
        validate_manifest(_analysis_ready(model_id=None))
    with pytest.raises(ManifestError, match="hardware"):
        validate_manifest(_analysis_ready(hardware=""))
    with pytest.raises(ManifestError, match="precision"):
        validate_manifest(_analysis_ready(precision="pending"))
    with pytest.raises(ManifestError, match="dependency version"):
        validate_manifest(
            _analysis_ready(dependency_versions={"routerinterp": ""})
        )
    with pytest.raises(ManifestError, match="dependency version"):
        validate_manifest(
            _analysis_ready(dependency_versions={"routerinterp": None})
        )
    with pytest.raises(ManifestError, match="random_seeds"):
        validate_manifest(_analysis_ready(random_seeds={"numpy": None}))
    with pytest.raises(ManifestError, match="intervention"):
        validate_manifest(
            _analysis_ready(configuration={"intervention": None})
        )
    with pytest.raises(ManifestError, match="intervention"):
        validate_manifest(
            _analysis_ready(configuration={"intervention": "pending"})
        )
    with pytest.raises(ManifestError, match="intervention"):
        validate_manifest(_analysis_ready(configuration={"intervention": {}}))


def test_analysis_ready_accepts_complete_manifest() -> None:
    validate_manifest(_analysis_ready())
    digest = hashlib.sha256(b"second").hexdigest()
    validate_manifest(
        _analysis_ready(
            artifact_paths=["results/a.bin", "results/b.bin"],
            artifact_hashes={
                "results/a.bin": DIGEST,
                "results/b.bin": digest,
            },
            deterministic_execution_justification=NOT_APPLICABLE,
        )
    )
