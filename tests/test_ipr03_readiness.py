"""Local checks for consolidated IPR-03 readiness preparation."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_r2.fn2_ops import natural_contrast_matching
from routerinterp.representations.ipr03_r2.gpu_worker import verify_chunk_checkpoint
from routerinterp.representations.ipr03_r4.engineering_model import student_t_critical
from routerinterp.representations.ipr03_r5.canonical_directions import (
    CANONICAL_DIRECTORY,
    FROZEN_EXPERT_DIRECTION_SHA256,
    array_sha256,
    load_canonical_direction,
    load_canonical_json,
    load_frozen_expert_direction,
    verify_canonical_directions,
)

SOURCE = Path(
    "execution_records/ipr_03_r5_9/lifecycle/IPR-03-R5_6-production/"
    "IPR-03-R5_9-production-1/retrieved/IPR-03-R5_6-production/scientific"
)


def test_canonical_direction_set_matches_sealed_r59_exports():
    result = verify_canonical_directions()
    assert result["ok"] is True
    assert result["n_direction_files"] == 214
    assert result["n_direction_arrays"] == 106
    source = repo_root() / SOURCE / "directions"
    canonical = repo_root() / CANONICAL_DIRECTORY / "directions"
    seal = json.loads(
        (repo_root() / SOURCE / "artifact_seal.json").read_text(encoding="utf-8")
    )
    names = sorted(path.name for path in canonical.iterdir() if path.is_file())
    assert len(names) == 214
    for name in names:
        digest = hashlib.sha256((canonical / name).read_bytes()).hexdigest()
        assert digest == seal["sha256"][f"directions/{name}"]
        # Historical .npy exports are excluded from Git and may be absent
        # from a clean checkout. Compare them when the local copy exists.
        if (source / name).is_file():
            assert (canonical / name).read_bytes() == (source / name).read_bytes()


def test_canonical_arrays_are_available_to_git():
    import subprocess

    path = (
        "execution_records/ipr_03_canonical_directions/directions/"
        "desperation_orthogonal_to_relaxation.npy"
    )
    checked = subprocess.run(
        ["git", "check-ignore", path],
        cwd=repo_root(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert checked.returncode == 1


def test_canonical_loader_returns_frozen_arrays_and_lexical_ensembles():
    vector = load_canonical_direction("desperation_orthogonal_to_relaxation")
    assert vector.shape == (1536,)
    assert array_sha256(vector) == (
        "951a3106ef14905bd3eef9b1e5d1b44966a2f7c1d07511ff8e83954e3bdb938e"
    )
    for name in ("lexical_desperation", "lexical_relaxation"):
        ensemble = load_canonical_json(name)
        assert len(ensemble["directions"]) >= 32


def test_modified_canonical_copy_is_rejected(tmp_path):
    source = repo_root() / CANONICAL_DIRECTORY
    target = tmp_path / CANONICAL_DIRECTORY
    shutil.copytree(source, target)
    path = target / "directions" / "directions_index.json"
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(PreflightError, match="failed verification"):
        verify_canonical_directions(tmp_path)


def test_frozen_expert_direction_matches_recorded_hash():
    direction = load_frozen_expert_direction()
    assert array_sha256(direction) == FROZEN_EXPERT_DIRECTION_SHA256


def test_gpu_engineering_loads_frozen_direction():
    source = (
        repo_root() / "src/routerinterp/representations/ipr03_r2/gpu_worker.py"
    ).read_text(encoding="utf-8")
    assert "load_frozen_expert_direction()" in source
    assert "frozen_direction if fixture_model is None else None" in source


def test_student_t_critical_value_for_eight_prompts():
    assert student_t_critical(8) == pytest.approx(2.3646242515927844)


def test_checkpoint_hash_mismatch_is_rejected(tmp_path):
    path = tmp_path / "chunk.json"
    path.write_text("{}\n", encoding="utf-8")
    with pytest.raises(PreflightError, match="hash is missing"):
        verify_chunk_checkpoint(path)
    path.with_suffix(".sha256").write_text(
        hashlib.sha256(path.read_bytes()).hexdigest() + "\n", encoding="utf-8"
    )
    verify_chunk_checkpoint(path)
    path.write_text('{"changed": true}\n', encoding="utf-8")
    with pytest.raises(PreflightError, match="hash mismatch"):
        verify_chunk_checkpoint(path)


def test_matching_attrition_counts_records_in_unsupported_cells():
    records = [
        {
            "record_id": "a",
            "research_category": "desperation",
            "topic": "one",
            "token_ids": [1],
        },
        {
            "record_id": "b",
            "research_category": "anxiety",
            "topic": "one",
            "token_ids": [1],
        },
        {
            "record_id": "c",
            "research_category": "desperation",
            "topic": "two",
            "token_ids": [2],
        },
    ]
    result = natural_contrast_matching(
        records,
        positive_category="desperation",
        negative_category="anxiety",
        tokenizer_ids_by_record={
            record["record_id"]: record["token_ids"] for record in records
        },
    )
    attrition = result["matching_attrition"]
    assert result["n_matched_pairs"] == 1
    assert attrition["positive_in_cells_without_negative"] == 1
    assert attrition["positive_unmatched_including_unsupported_cells"] == 1


def test_bf16_control_simulation_uses_intervention_dtype():
    torch = pytest.importorskip("torch")
    from routerinterp.representations.ipr03_r2.bf16_realization import (
        realized_bf16_perturbation,
    )

    original = torch.linspace(-1.0, 1.0, 32, dtype=torch.bfloat16)
    requested = torch.linspace(0.001, 0.02, 32, dtype=torch.float32)
    measured = realized_bf16_perturbation(original, requested)
    expected = (original + requested.to(dtype=torch.bfloat16)).to(
        dtype=torch.bfloat16
    ).float() - original.float()
    assert np.array_equal(
        np.asarray(measured["realized_vector"]),
        expected.numpy().astype(np.float64),
    )


def test_completed_statistical_units_remain_sealed():
    scientific = repo_root() / SOURCE
    seal = json.loads((scientific / "artifact_seal.json").read_text(encoding="utf-8"))
    units = sorted((scientific / "units").glob("*/result.json"))
    statistical = [
        path for path in units if not path.parent.name.startswith("supplement")
    ]
    assert len(statistical) == 105
    for path in units:
        relative = str(path.relative_to(scientific))
        assert hashlib.sha256(path.read_bytes()).hexdigest() == seal["sha256"][relative]


def test_paid_authorization_remains_disabled():
    from routerinterp.representations.ipr03_r5.aggregation_only_authorization import (
        AGGREGATION_AUTHORIZED,
        AGGREGATION_PAID_EXECUTION_AUTHORIZED,
    )
    from routerinterp.representations.ipr03_r5.reextraction import (
        ROUTING_REEXTRACTION_AUTHORIZED,
    )

    assert AGGREGATION_AUTHORIZED is False
    assert AGGREGATION_PAID_EXECUTION_AUTHORIZED is False
    assert ROUTING_REEXTRACTION_AUTHORIZED is False
