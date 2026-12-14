"""T005-S0-R3 — Dependency compatibility correction (local only; no spend)."""

from __future__ import annotations

from pathlib import Path

import pytest

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.execution.s0_deps import (
    PINNED_NUMPY,
    PINNED_PYTHON,
    PINNED_TORCH,
    pinned_image_requirements,
    verify_s0_dependency_resolution,
)
from routerinterp.execution.s0_lifecycle import (
    OPERATION_RUN_IDS,
    assert_checkpoint_acquired,
    assert_live_workspace,
    assert_no_conflicting_credential_overrides,
)
from routerinterp.execution.s0_records import (
    DOWNLOAD_RUN_ID,
    REQUIRED_WORKSPACE_ID,
    assert_outside_working_tree,
    campaign_record_dirs,
    final_records_dir,
    runtime_records_dir,
    write_checkpoint_success_record,
)
from routerinterp.execution.t005s0_ops import cmd_readiness
from routerinterp.models.pins import load_huginn_pins


def test_numpy_and_torch_pins() -> None:
    assert PINNED_NUMPY == "2.4.5"
    assert PINNED_TORCH == "2.6.0+cu124"
    assert PINNED_PYTHON == "3.11"
    reqs = pinned_image_requirements()
    assert f"numpy=={PINNED_NUMPY}" in reqs
    assert f"torch=={PINNED_TORCH}" in reqs

    import modal_jobs.pytorch_runtime as pipeline

    assert pipeline.PINNED_NUMPY == "2.4.5"
    assert pipeline.PINNED_TORCH == "2.6.0+cu124"
    assert any(p.startswith("numpy==2.4.5") for p in pipeline.pytorch_image_packages())
    manifest = pipeline.pinned_dependency_manifest()
    assert manifest["torch"] == "2.6.0+cu124"
    assert manifest["numpy"] == "2.4.5"


def test_conflicting_token_override_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-only")
    monkeypatch.delenv("MODAL_TOKEN_SECRET", raising=False)
    with pytest.raises(PreflightError, match="conflicting Modal credential"):
        assert_no_conflicting_credential_overrides()


def test_conflicting_profile_override_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MODAL_PROFILE", "other-workspace")
    with pytest.raises(PreflightError, match="MODAL_PROFILE"):
        assert_live_workspace(identity_fn=lambda: "ronithworks")


def test_checkpoint_record_must_match_pinned_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ROUTERINTERP_S0_RUNTIME_DIR", str(tmp_path / "rt"))
    monkeypatch.setenv("ROUTERINTERP_S0_FINAL_RECORDS_DIR", str(tmp_path / "final"))
    pins = load_huginn_pins()
    with pytest.raises(PreflightError, match="manifest_sha256"):
        write_checkpoint_success_record(
            {
                "status": "verified",
                "manifest_verified": True,
                "manifest_sha256": "0" * 64,
                "workspace_id": REQUIRED_WORKSPACE_ID,
                "run_id": DOWNLOAD_RUN_ID,
            }
        )
    with pytest.raises(PreflightError, match="workspace_id"):
        write_checkpoint_success_record(
            {
                "status": "verified",
                "manifest_verified": True,
                "manifest_sha256": pins.manifest_sha256,
                "workspace_id": "wrong-ws",
                "run_id": DOWNLOAD_RUN_ID,
            }
        )
    with pytest.raises(PreflightError, match="run_id"):
        write_checkpoint_success_record(
            {
                "status": "verified",
                "manifest_verified": True,
                "manifest_sha256": pins.manifest_sha256,
                "workspace_id": REQUIRED_WORKSPACE_ID,
                "run_id": "T005-S0-wrong",
            }
        )
    path = write_checkpoint_success_record(
        {
            "status": "verified",
            "manifest_verified": True,
            "manifest_sha256": pins.manifest_sha256,
            "workspace_id": REQUIRED_WORKSPACE_ID,
            "run_id": OPERATION_RUN_IDS["checkpoint_download"],
        }
    )
    assert path.is_file()
    record = assert_checkpoint_acquired()
    assert record["manifest_sha256"] == pins.manifest_sha256
    assert record["workspace_id"] == REQUIRED_WORKSPACE_ID
    assert record["run_id"] == DOWNLOAD_RUN_ID


def test_record_dirs_default_outside_working_tree(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ROUTERINTERP_S0_RUNTIME_DIR", raising=False)
    monkeypatch.delenv("ROUTERINTERP_S0_FINAL_RECORDS_DIR", raising=False)
    root = repo_root().resolve()
    runtime = runtime_records_dir()
    final = final_records_dir()
    for path in (runtime, final):
        with pytest.raises(ValueError):
            path.resolve().relative_to(root)
    dirs = campaign_record_dirs()
    assert dirs["outside_working_tree"] is True


def test_in_tree_record_dir_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    in_tree = repo_root() / "execution_records" / "migration"
    monkeypatch.setenv("ROUTERINTERP_S0_FINAL_RECORDS_DIR", str(in_tree))
    with pytest.raises(PreflightError, match="inside the working tree"):
        assert_outside_working_tree(in_tree)
    with pytest.raises(PreflightError, match="inside the working tree"):
        final_records_dir()


def test_genuine_dependency_resolution_complete_image() -> None:
    result = verify_s0_dependency_resolution(
        allow_network=True,
        index_opener=None,
        skip_pip_dry_run=False,
    )
    assert result["mocked"] is False
    assert result["python_target"] == "3.11"
    assert result["pinned"]["numpy"] == "2.4.5"
    assert result["pinned"]["torch"] == "2.6.0+cu124"
    assert f"torch=={PINNED_TORCH}" in result["requirements"]
    assert "pip_dry_run" in result
    assert result["pip_dry_run"].get("mocked") is False
    # Network-dependent; require success when indexes are reachable.
    assert result["ok"] is True, result
    assert result["pytorch_index"]["ok"] is True
    assert result["pip_dry_run"]["ok"] is True


def test_readiness_uses_genuine_resolution_not_mocks() -> None:
    report = cmd_readiness()
    assert report["dependency_resolution_mocked"] is False
    deps = report["dependency_resolution"]
    assert deps["mocked"] is False
    assert deps["pip_dry_run"].get("skipped") is not True
    assert deps["ok"] is True, deps
    assert report["record_dirs"]["outside_working_tree"] is True
    assert report["credential_overrides_ok"] is True
