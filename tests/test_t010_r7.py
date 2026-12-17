"""T010-R7 remote integration validation. No GPU and no Modal in pytest."""

from __future__ import annotations

import inspect
import os
from pathlib import Path

import pytest
from modal_jobs import t010_runtime

from routerinterp.datasets.isolation import denoising_path, development_path
from routerinterp.datasets.paths import repo_root as dataset_repo_root
from routerinterp.datasets.vad import extracted_root
from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.authorization import (
    budget_status,
    require_pretrained_extraction_authorization,
)
from routerinterp.representations.cpu_integration import run_cpu_integration_body
from routerinterp.representations.execute_t010_r7 import (
    cpu_resource_envelope,
    evaluate_gpu_smoke_gate,
    execute_cpu,
    local_filesystem_inventory,
)
from routerinterp.representations.job import (
    _load_local_smoke_rows,
    launch_modal_pretrained_extraction,
)
from routerinterp.representations.remote_fs import (
    ATTACHED_CONFIG_FILES,
    FORBIDDEN_REMOTE_PATHS,
    attach_extraction_runtime_files,
    extraction_runtime_filesystem_dependencies,
    inspect_runtime_filesystem,
)
from routerinterp.representations.spec import (
    BASELINE,
    CPU_EXECUTE_ENV,
    FULL_RUN_DISABLED,
    R6_SMOKE_RUN_ID,
    R7_CPU_RUN_ID,
    T010_R6_ARCHIVE_COMMIT,
    T010_R7_CPU_INTEGRATION_AUTHORIZED,
    T010_R7_GPU_PAID_EXECUTION_AUTHORIZED,
)


def test_r7_baseline_and_fail_closed_gpu_gate() -> None:
    assert T010_R6_ARCHIVE_COMMIT == "924f0fe7fe19e0ccd9018b3b18bbf54d5e5c5e5d"
    assert BASELINE == "a702058328c6b1e47325adbc477249584db101fa"
    assert T010_R7_CPU_INTEGRATION_AUTHORIZED is True
    assert T010_R7_GPU_PAID_EXECUTION_AUTHORIZED is False
    assert FULL_RUN_DISABLED is False
    status = budget_status()
    assert status["gpu_jobs_authorized"] is True
    assert status["r7_gpu_paid_execution_authorized"] is False
    require_pretrained_extraction_authorization(R6_SMOKE_RUN_ID)
    with pytest.raises(PreflightError, match="ROUTERINTERP_T010_EXECUTE"):
        launch_modal_pretrained_extraction(R6_SMOKE_RUN_ID)


def test_repo_root_resolves_required_configs() -> None:
    root = repo_root()
    assert root == dataset_repo_root()
    assert (root / "configs" / "dataset_qc.toml").is_file()
    assert (root / "configs" / "model.toml").is_file()
    assert (root / "pyproject.toml").is_file()
    assert root.name != "src"


def test_repo_root_fail_closed_without_configs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ROUTERINTERP_ROOT", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="ROUTERINTERP_ROOT"):
        repo_root()


def test_remote_layout_walk_does_not_use_parents_offset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "remote"
    (root / "configs").mkdir(parents=True)
    for name in ("dataset_qc.toml", "model.toml"):
        (root / "configs" / name).write_text("ok = true\n", encoding="utf-8")
    (root / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    package = root / "routerinterp" / "execution"
    package.mkdir(parents=True)
    fake = package / "budget_types.py"
    fake.write_text("# placeholder\n", encoding="utf-8")
    monkeypatch.setenv("ROUTERINTERP_ROOT", str(root))
    assert repo_root() == root
    parents_offset = fake.resolve().parents[3]
    assert parents_offset != root


def test_filesystem_inventory_excludes_sealed_test_and_defaults() -> None:
    deps = extraction_runtime_filesystem_dependencies()
    assert deps["sealed_test_data_forbidden"] is True
    assert deps["default_config_substitution_forbidden"] is True
    joined = " ".join(deps["image_attached"])
    assert "configs/dataset_qc.toml" in joined
    assert "configs/model.toml" in joined
    assert "data/" not in deps["image_attached"]
    assert "configs/authorizations.toml" not in ATTACHED_CONFIG_FILES
    for rel in FORBIDDEN_REMOTE_PATHS:
        assert rel not in ATTACHED_CONFIG_FILES
        assert "test_sealed" in rel or rel.endswith("authorizations.toml")
    inventory = local_filesystem_inventory()
    assert inventory["ok"] is True
    assert inventory["sealed_test_in_image"] is False
    layout = inspect_runtime_filesystem()
    assert layout["ok"] is True
    assert "configs/dataset_qc.toml" in layout["found"]


def test_image_attach_requires_files_and_omits_datasets() -> None:
    source = inspect.getsource(attach_extraction_runtime_files)
    assert "add_local_file" in source
    assert "data/" not in source
    image_source = inspect.getsource(t010_runtime._build_image)
    assert "attach_extraction_runtime_files" in image_source
    assert "PINNED_IMAGE_ID" in image_source
    cpu_source = inspect.getsource(t010_runtime.t010_cpu_integration_orchestrator)
    assert "assert_remote_image_layout" in cpu_source
    assert "gpu" not in t010_runtime.CPU_KWARGS
    assert t010_runtime.CPU_KWARGS["retries"] == 0
    envelope = cpu_resource_envelope()
    assert envelope["retries"] == 0
    assert envelope["gpu"] is None


def test_cpu_execute_requires_explicit_env() -> None:
    os.environ.pop(CPU_EXECUTE_ENV, None)
    with pytest.raises(PreflightError, match=CPU_EXECUTE_ENV):
        execute_cpu()


def test_gpu_gate_refuses_without_r7_grant() -> None:
    gate = evaluate_gpu_smoke_gate(cpu_ok=True)
    assert gate["gpu_launch_allowed"] is False
    assert gate["gpu_jobs_executed"] is False
    assert any("not authorized" in reason for reason in gate["reasons"])
    assert R7_CPU_RUN_ID == "T010-R7-cpu-integration"
    blocked = evaluate_gpu_smoke_gate(cpu_ok=False)
    assert blocked["gpu_launch_allowed"] is False


def test_local_cpu_integration_body_when_catalogs_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not development_path().is_file() or not denoising_path().is_file():
        pytest.skip("discovery catalogs are not present")
    lexicon = extracted_root() / "NRC-VAD-Lexicon-v2.1.txt"
    if not lexicon.is_file():
        pytest.skip("local NRC lexicon is not present")
    tokenizer_dir = Path("/tmp/itr01_tokenizer/tokenizer")
    if not (tokenizer_dir / "tokenizer.json").is_file():
        pytest.skip("pinned tokenizer is not present")
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    fixture = Path("tests/fixtures/huginn_500b_metadata/config.json")
    (artifact / "config.json").write_text(
        fixture.read_text(encoding="utf-8"), encoding="utf-8"
    )
    monkeypatch.setenv("ROUTERINTERP_VAD_LEXICON", str(lexicon))
    smoke = _load_local_smoke_rows()
    report = run_cpu_integration_body(
        git_commit_sha=BASELINE,
        attempt_id="localr7cpu01",
        artifact_dir=artifact,
        output_dir=tmp_path / "out",
        primary_rows=smoke["primary"],
        denoising_rows=smoke["denoising_neutral"],
        tokenizer_dir=tokenizer_dir,
    )
    assert report["ok"] is True
    assert report["gpu_jobs_executed"] is False
    assert report["sealed_test_accessed"] is False
    assert report["tokenization"]["n_records"] == 6
    assert report["qc"]["ok"] is True
    assert report["vad"]["vad_lexicon_status"] == "verified"
    assert report["fixture"]["reproduction"]["ok"] is True
    assert report["default_config_substituted"] is False
