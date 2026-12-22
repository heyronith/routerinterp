"""IPR-03-R5.9 aggregation-only recovery and direction reproducibility."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r1.engineering_gates import (
    expert_targeted_direction,
)
from routerinterp.representations.ipr03_r5 import (
    aggregation_only,
    aggregation_only_authorization,
)
from routerinterp.representations.ipr03_r5.audit_verification import compare_selection
from routerinterp.representations.ipr03_r5.expert_selection import (
    frozen_selection_record,
    select_engineering_expert,
)
from routerinterp.representations.ipr03_r5.parallel_campaign import (
    CAMPAIGN_ID,
    R54_UNIT_ID,
)

ROOT = Path(__file__).resolve().parents[1]
TRACE_DIR = Path("/tmp/ipr03_r5_volume/T012-B-routing-extraction-pilot")
FROZEN = ROOT / "execution_records/ipr_03_r5_1/engineering_expert_selection.json"
FROZEN_FILE_SHA256 = "1ec48d7d197bde2180c333421f8c1dee60c61e821d7e475e5f52f7428a6f6e7b"
FROZEN_DIRECTION_SHA256 = (
    "6e53422bbcc62028cfe055b14865ec7f9c290853b6c210a9a0e9a988d204ef4b"
)
R58_DIRECTION_SHA256 = (
    "3ac953b14988aecd313cca9327e7bb7419c769e239019534491d552db5ab3776"
)
R58_SELECTION_SHA256 = (
    "c9936d7ec1613817fa932d1c632c163f303b3fe5a4921d8086e490767c892a56"
)
R58_SOURCE = (
    ROOT
    / "execution_records/ipr_03_r5_8/lifecycle/IPR-03-R5_6-production"
    / "IPR-03-R5_8-production-1/retrieved/IPR-03-R5_6-production"
)
COMPLETE_R58_SOURCE = Path(
    "/tmp/routerinterp-r58-evidence/execution_records/ipr_03_r5_8/lifecycle/"
    "IPR-03-R5_6-production/IPR-03-R5_8-production-1/retrieved/"
    "IPR-03-R5_6-production"
)
SHA = "9fc814071a53d183c5c65ca193b266c007243611"


def _sha(array: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(np.asarray(array, dtype=np.float64)).tobytes()
    ).hexdigest()


def _source_with_arrays() -> Path | None:
    for candidate in (R58_SOURCE, COMPLETE_R58_SOURCE):
        if (candidate / "scientific/directions").is_dir() and any(
            (candidate / "scientific/directions").glob("*.npy")
        ):
            return candidate
    return None


def _authorize(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(aggregation_only_authorization, "AGGREGATION_AUTHORIZED", True)
    monkeypatch.setattr(
        aggregation_only_authorization,
        "AGGREGATION_PAID_EXECUTION_AUTHORIZED",
        True,
    )
    monkeypatch.setattr(
        aggregation_only_authorization, "OWNER_LAUNCH_AUTHORIZATION_RECORDED", True
    )
    monkeypatch.setenv("IPR03_R4_PAID_EXECUTE", "1")
    monkeypatch.setenv(aggregation_only_authorization.CAMPAIGN_EXECUTE_ENV, "1")
    monkeypatch.setenv(
        aggregation_only_authorization.CAMPAIGN_INVOCATION_ENV,
        aggregation_only.INVOCATION_ID,
    )


def test_frozen_direction_and_its_file_are_unchanged():
    assert hashlib.sha256(FROZEN.read_bytes()).hexdigest() == FROZEN_FILE_SHA256
    frozen = json.loads(FROZEN.read_text())
    assert frozen["direction_sha256"] == FROZEN_DIRECTION_SHA256
    assert _sha(np.asarray(frozen["direction"])) == FROZEN_DIRECTION_SHA256
    assert frozen["selected_expert_id"] == 4


def test_r58_mismatch_is_one_ulp_of_the_normalization():
    evidence = json.loads(
        (
            ROOT / "execution_records/ipr_03_r5_9/prelaunch/direction_diagnosis.json"
        ).read_text()
    )
    comparison = evidence["direction_comparison"]
    assert comparison["r58_direction_sha256"] == R58_DIRECTION_SHA256
    assert comparison["r58_selection_sha256"] == R58_SELECTION_SHA256
    assert comparison["reconstructed_direction_matches_r58_hash"] is True
    assert comparison["reconstructed_selection_matches_r58_hash"] is True
    assert comparison["normalization_difference_ulp"] == 1
    assert comparison["unnormalized_direction_identical_across_environments"] is True
    assert comparison["different_coordinates"] == 1344
    assert comparison["coordinates"] == 1536
    assert evidence["root_cause_classification"] == "numerical"


@pytest.mark.skipif(
    not TRACE_DIR.is_dir(), reason="downloaded routing traces unavailable"
)
def test_legitimate_reproduction_matches_frozen_direction_exactly():
    selection = frozen_selection_record(select_engineering_expert(trace_dir=TRACE_DIR))
    frozen = json.loads(FROZEN.read_text())
    comparison = compare_selection(selection, frozen, source="r59-test")
    assert comparison["all_match"] is True
    assert selection["direction"] == frozen["direction"]
    assert selection["direction_sha256"] == FROZEN_DIRECTION_SHA256


@pytest.mark.skipif(
    not TRACE_DIR.is_dir(), reason="downloaded routing traces unavailable"
)
def test_direction_is_independent_of_blas_norm(monkeypatch):
    selection = select_engineering_expert(trace_dir=TRACE_DIR)
    activations = np.asarray(selection["activations"], dtype=np.float64)
    labels = np.asarray(selection["routed_to_expert"], dtype=bool)
    original = np.linalg.norm

    def one_ulp_low(value, *args, **kwargs):
        return np.nextafter(original(value, *args, **kwargs), -np.inf)

    monkeypatch.setattr(np.linalg, "norm", one_ulp_low)
    direction = expert_targeted_direction(activations, labels)
    assert _sha(direction) == FROZEN_DIRECTION_SHA256
    repeated = frozen_selection_record(select_engineering_expert(trace_dir=TRACE_DIR))
    assert repeated["direction_sha256"] == FROZEN_DIRECTION_SHA256


def test_normalization_uses_correctly_rounded_sum_of_squares():
    rng = np.random.default_rng(59)
    activations = rng.normal(size=(40, 64))
    labels = np.arange(40) % 2 == 0
    raw = activations[labels].mean(axis=0) - activations[~labels].mean(axis=0)
    expected_norm = math.sqrt(math.fsum(float(value) * float(value) for value in raw))
    direction = expert_targeted_direction(activations, labels)
    assert np.array_equal(direction, raw / expected_norm)


@pytest.mark.skipif(
    not TRACE_DIR.is_dir(), reason="downloaded routing traces unavailable"
)
def test_changed_routing_trace_is_rejected(tmp_path):
    from routerinterp.representations.ipr03_r5.routing_preflight import (
        routing_integrity_preflight,
    )

    copied = tmp_path / "traces"
    shutil.copytree(TRACE_DIR, copied)
    target = next(copied.glob("*.routing.json"))
    target.write_bytes(target.read_bytes() + b" ")
    with pytest.raises(PreflightError, match="routing integrity preflight failed"):
        routing_integrity_preflight(copied, root=ROOT, output_dir=tmp_path / "out")


@pytest.mark.skipif(
    not TRACE_DIR.is_dir(), reason="downloaded routing traces unavailable"
)
def test_changed_frozen_direction_is_rejected(tmp_path):
    from routerinterp.representations.ipr03_r5.routing_preflight import (
        routing_integrity_preflight,
    )

    root = tmp_path / "root"
    for rel in (
        "execution_records/ipr_03_r5_1/engineering_expert_selection.json",
        "execution_records/ipr_03_r5/routing_trace_local_audit.json",
    ):
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, target)
    frozen_path = (
        root / "execution_records/ipr_03_r5_1/engineering_expert_selection.json"
    )
    frozen = json.loads(frozen_path.read_text())
    frozen["direction"][0] = float(np.nextafter(frozen["direction"][0], np.inf))
    frozen_path.write_text(json.dumps(frozen, indent=2) + "\n")
    with pytest.raises(PreflightError, match="pinned file hash"):
        routing_integrity_preflight(TRACE_DIR, root=root)


@pytest.mark.skipif(
    not TRACE_DIR.is_dir(), reason="downloaded routing traces unavailable"
)
def test_direction_comparison_rejects_one_coordinate_change():
    selection = frozen_selection_record(select_engineering_expert(trace_dir=TRACE_DIR))
    frozen = json.loads(FROZEN.read_text())
    changed = dict(selection)
    changed["direction"] = list(selection["direction"])
    changed["direction"][17] = float(np.nextafter(changed["direction"][17], np.inf))
    comparison = compare_selection(changed, frozen, source="corruption")
    assert comparison["all_match"] is False
    assert "direction" in comparison["mismatched_fields"]


def test_preserved_manifest_covers_all_results_and_partial_outputs():
    manifest = aggregation_only.load_manifest(ROOT)
    assert manifest["n_files"] == 984
    assert manifest["n_preserved_unit_directories"] == 106
    assert manifest["n_preserved_statistical_units"] == 105
    assert manifest["supplement_id"] in manifest["preserved_unit_directories"]
    assert manifest["partial_direction_files"] == 214
    assert manifest["n_git_ignored_files"] == 106
    assert manifest["source_evidence_commit"] == aggregation_only.BASELINE_SHA
    archived = json.loads((ROOT / manifest["archive_manifest"]).read_text())
    hashes = {item["path"]: item["sha256"] for item in archived["files"]}
    for item in manifest["files"]:
        assert hashes[item["source_path"]] == item["sha256"]


def test_all_tracked_durable_units_verify():
    manifest = aggregation_only.load_manifest(ROOT)
    units = aggregation_only.verify_durable_units(R58_SOURCE, manifest)
    assert len(units) == 106
    assert sum(row["unit_id"] != aggregation_only.SUPPLEMENT_ID for row in units) == 105
    assert {row["binding_sha256"] for row in units} == {
        "c1b8d49925077d322a493011fd3ec882942ceae8946135c956278722ecf580f0"
    }
    assert aggregation_only.cost_estimate()[
        "proposed_maximum_additional_expenditure_usd"
    ] == pytest.approx(0.949536)


def test_corrupted_durable_unit_is_rejected(tmp_path):
    manifest = aggregation_only.load_manifest(ROOT)
    copied = tmp_path / "source"
    shutil.copytree(R58_SOURCE / "scientific/units", copied / "scientific/units")
    target = (
        copied / "scientific/units" / "anxiety_versus_other_affect__iter_0/result.json"
    )
    target.write_bytes(target.read_bytes() + b" ")
    with pytest.raises(PreflightError):
        aggregation_only.verify_durable_units(copied, manifest)


def test_missing_partial_direction_array_is_rejected():
    source = _source_with_arrays()
    if source is None:
        manifest = aggregation_only.load_manifest(ROOT)
        with pytest.raises(PreflightError, match="missing scientific/directions"):
            aggregation_only.verify_source_files(R58_SOURCE, manifest)
        return
    manifest = aggregation_only.load_manifest(ROOT)
    assert aggregation_only.verify_source_files(source, manifest)["n_files"] == 984


def test_owner_authorization_is_recorded_for_r59():
    auth = aggregation_only_authorization
    assert auth.OWNER_LAUNCH_AUTHORIZATION_RECORDED is True
    assert auth.AGGREGATION_AUTHORIZED is False
    assert auth.AGGREGATION_PAID_EXECUTION_AUTHORIZED is False
    closed = json.loads(
        (
            ROOT / "execution_records/ipr_03_r5_9/authorization_after_execution.json"
        ).read_text()
    )
    assert closed["AGGREGATION_AUTHORIZED"] is False
    assert closed["AGGREGATION_PAID_EXECUTION_AUTHORIZED"] is False
    assert closed["further_invocation_requires_new_authorization"] is True
    record = json.loads(
        (
            ROOT / "execution_records/ipr_03_r5_9/prelaunch/owner_authorization.json"
        ).read_text()
    )
    assert record["authorized_by"] == "owner"
    assert record["authorized_additional_expenditure_usd"] == 0.949536
    assert record["principal_scientist_prelaunch_review"] == "passed"
    assert (
        record["reviewed_implementation_commit"]
        == "8830a390a1892c7291138f9d3641d622590bb603"
    )
    assert record["invocation_id"] == aggregation_only.INVOCATION_ID


def test_execution_environment_records_architecture_numpy_and_blas(tmp_path):
    record = aggregation_only.record_execution_environment(tmp_path, SHA)
    saved = json.loads(
        (tmp_path / "lifecycle" / "execution_environment.json").read_text()
    )
    assert saved == record
    assert saved["cpu_architecture"]
    assert saved["numpy_version"] == np.__version__
    assert saved["blas"]["name"]
    assert saved["execution_git_sha"] == SHA
    assert not (tmp_path / "scientific").exists()


def test_aggregation_only_refuses_without_owner_authorization(tmp_path, monkeypatch):
    monkeypatch.setattr(aggregation_only_authorization, "AGGREGATION_AUTHORIZED", False)
    monkeypatch.setattr(
        aggregation_only_authorization,
        "AGGREGATION_PAID_EXECUTION_AUTHORIZED",
        False,
    )
    monkeypatch.setattr(
        aggregation_only_authorization, "OWNER_LAUNCH_AUTHORIZATION_RECORDED", False
    )
    output = tmp_path / "output"
    with pytest.raises(PreflightError, match="owner authorization"):
        aggregation_only.run_aggregation_only(
            output,
            source_dir=R58_SOURCE,
            execution_git_sha=SHA,
        )
    assert not output.exists()


def test_aggregation_only_refuses_statistical_unit_requests(monkeypatch):
    _authorize(monkeypatch)
    with pytest.raises(PreflightError, match="refuses statistical units"):
        aggregation_only_authorization.require_aggregation_authorized(
            {
                "campaign_id": CAMPAIGN_ID,
                "invocation_id": aggregation_only.INVOCATION_ID,
                "kind": "unit",
            }
        )


def test_modal_entry_point_defines_only_aggregation():
    source = (ROOT / "modal_jobs/ipr03_r5_9_aggregation.py").read_text()
    tree = ast.parse(source)
    functions = [
        node.name
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and any(
            isinstance(dec, ast.Call)
            and isinstance(dec.func, ast.Attribute)
            and dec.func.attr == "function"
            for dec in node.decorator_list
        )
    ]
    assert functions == ["aggregation_only"]
    assert "campaign_worker" not in source
    assert ".spawn(" in source
    assert source.count(".spawn(") == 1
    assert "compute_unit" not in source
    assert "max_containers=1" in source
    assert "nonpreemptible=AGGREGATION_NONPREEMPTIBLE" in source
    assert aggregation_only.REMOTE_OUTPUT.startswith("ipr03_r5_9/")
    assert aggregation_only.SOURCE_REMOTE_OUTPUT.startswith("ipr03_r5_8/")


def test_launch_refuses_without_owner_authorization(monkeypatch):
    import modal_jobs.ipr03_r5_9_aggregation as job

    monkeypatch.setattr(
        aggregation_only_authorization, "OWNER_LAUNCH_AUTHORIZATION_RECORDED", False
    )
    before = (
        sorted(path.name for path in job.LIFECYCLE_DIR.iterdir())
        if job.LIFECYCLE_DIR.exists()
        else None
    )
    with pytest.raises(PreflightError, match="owner authorization"):
        job.launch()
    after = (
        sorted(path.name for path in job.LIFECYCLE_DIR.iterdir())
        if job.LIFECYCLE_DIR.exists()
        else None
    )
    assert after == before


def test_preflight_failure_writes_no_scientific_output(tmp_path, monkeypatch):
    _authorize(monkeypatch)
    from routerinterp.representations.ipr03_r5 import parallel_aggregation

    monkeypatch.setattr(
        aggregation_only,
        "preserve_source",
        lambda *args, **kwargs: {"verified_directories": 106},
    )

    def fail(*args, **kwargs):
        raise PreflightError("routing integrity preflight failed: corrupted")

    monkeypatch.setattr(
        parallel_aggregation, "run_routing_preflight_before_outputs", fail
    )
    output = tmp_path / "output"
    with pytest.raises(PreflightError, match="corrupted"):
        aggregation_only.run_aggregation_only(
            output, source_dir=R58_SOURCE, execution_git_sha=SHA
        )
    state = json.loads((output / "lifecycle/aggregation_state.json").read_text())
    assert state["status"] == "stopped_preflight_failure"
    assert state["new_scientific_outputs_written"] is False
    assert state["statistical_workers_launched"] == 0
    assert not (output / "scientific").exists()


@pytest.mark.skipif(
    not TRACE_DIR.is_dir() or _source_with_arrays() is None,
    reason="routing traces or complete R5.8 output unavailable",
)
def test_aggregation_only_completes_and_seals_existing_results(tmp_path, monkeypatch):
    _authorize(monkeypatch)
    source = _source_with_arrays()
    volume = tmp_path / "volume"
    (volume / "t012").mkdir(parents=True)
    (volume / "t012/T012-B-routing-extraction-pilot").symlink_to(TRACE_DIR)
    output = tmp_path / "output"
    result = aggregation_only.run_aggregation_only(
        output,
        source_dir=source,
        execution_git_sha=SHA,
        volume_root=volume,
    )
    assert result["ok"] is True
    assert result["n_units"] == 105
    assert result["n_genuine_residualized_logistic_probes"] == 105
    assert result["artifact_seal_verified"] is True
    state = json.loads((output / "lifecycle/aggregation_state.json").read_text())
    assert state["status"] == "completed"
    assert state["statistical_workers_launched"] == 0
    manifest = aggregation_only.load_manifest(ROOT)
    archive = output / "lifecycle" / aggregation_only.ARCHIVE_DIRECTORY
    aggregation_only.verify_source_files(archive, manifest)
    aggregation_only.verify_source_files(source, manifest)
    assert len(aggregation_only.verify_durable_units(output, manifest)) == 106
    preflight = json.loads(
        (output / "scientific/routing_integrity_preflight.json").read_text()
    )
    assert preflight["ok"] is True
    assert (
        preflight["selection_comparison"]["direction_sha256"] == FROZEN_DIRECTION_SHA256
    )
    assert (output / "scientific/units" / R54_UNIT_ID / "result.json").is_file()
