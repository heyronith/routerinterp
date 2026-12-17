"""Remote filesystem contract for T010 extraction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from routerinterp.execution.budget_types import repo_root
from routerinterp.models.remote_config import REQUIRED_REMOTE_CONFIGS

REMOTE_ROOT = Path("/root")
ATTACHED_CONFIG_FILES = (
    "configs/dataset.toml",
    "configs/dataset_qc.toml",
    *REQUIRED_REMOTE_CONFIGS,
)
ATTACHED_ROOT_FILES = ("pyproject.toml",)
FORBIDDEN_REMOTE_PATHS = (
    "data/prepared/test_sealed/records.jsonl",
    "data/prepared/supplementary/test_sealed.jsonl",
    "data/prepared/supplementary/test_sealed_keys.json",
    "data/prepared/supplementary_engineering_fixture/test_sealed.jsonl",
    "configs/authorizations.toml",
)


def extraction_runtime_filesystem_dependencies() -> dict[str, Any]:
    """Enumerate files the extraction pipeline opens at runtime."""
    return {
        "image_attached": [
            "routerinterp package source",
            "modal_jobs/t010_runtime.py",
            *ATTACHED_ROOT_FILES,
            *ATTACHED_CONFIG_FILES,
        ],
        "volume_mounted": [
            "/models/moe_huginn/500b/artifact_manifest.json",
            "/models/moe_huginn/500b/config.json",
            "/models/moe_huginn/500b/model.safetensors.index.json",
            "/models/moe_huginn/500b/model-00001-of-00004.safetensors",
            "/models/moe_huginn/500b/model-00002-of-00004.safetensors",
            "/models/moe_huginn/500b/model-00003-of-00004.safetensors",
            "/models/moe_huginn/500b/model-00004-of-00004.safetensors",
            "/models/moe_huginn/500b/tokenizer/tokenizer.json",
            "/models/moe_huginn/500b/tokenizer/tokenizer_config.json",
            "/models/moe_huginn/500b/tokenizer/special_tokens_map.json",
            "/models/t010/nrc-vad/NRC-VAD-Lexicon-v2.1.txt",
        ],
        "payload_supplied": [
            "primary_rows",
            "denoising_rows",
            "git_commit_sha",
            "run_id",
            "attempt_id",
            "artifact_dir",
            "output_dir",
        ],
        "local_only_not_in_image": [
            "data/prepared/development/records.jsonl",
            "data/prepared/development/denoising_neutrals.jsonl",
            "configs/authorizations.toml",
            "results/budget_ledger.json",
        ],
        "forbidden_in_image": list(FORBIDDEN_REMOTE_PATHS),
        "resolution": {
            "env": "ROUTERINTERP_ROOT",
            "expected_remote_root": str(REMOTE_ROOT),
            "qc_config": "configs/dataset_qc.toml",
            "dataset_config": "configs/dataset.toml",
            "model_pins": "configs/model.toml",
        },
        "sealed_test_data_forbidden": True,
        "default_config_substitution_forbidden": True,
    }


def attach_extraction_runtime_files(image: Any, *, root: Path | None = None) -> Any:
    """Attach required configs and pyproject without datasets or secrets."""
    base = Path(root) if root is not None else repo_root()
    for rel in (*ATTACHED_ROOT_FILES, *ATTACHED_CONFIG_FILES):
        local = base / rel
        if not local.is_file():
            raise FileNotFoundError(f"required runtime file missing: {local}")
        image = image.add_local_file(
            str(local),
            remote_path=str(REMOTE_ROOT / rel),
            copy=True,
        )
    return image


def inspect_runtime_filesystem(*, root: Path | None = None) -> dict[str, Any]:
    """Verify the live layout used by extraction. Fail closed on missing files."""
    base = Path(root) if root is not None else repo_root()
    found: dict[str, str] = {}
    missing: list[str] = []
    for rel in (*ATTACHED_ROOT_FILES, *ATTACHED_CONFIG_FILES):
        path = base / rel
        if path.is_file():
            found[rel] = str(path)
        else:
            missing.append(rel)
    forbidden_present = [
        rel for rel in FORBIDDEN_REMOTE_PATHS if (base / rel).exists()
    ]
    sealed_test_present = any("test_sealed" in rel for rel in forbidden_present)
    return {
        "ok": not missing,
        "root": str(base),
        "found": found,
        "missing": missing,
        "forbidden_present": forbidden_present,
        "sealed_test_present": sealed_test_present,
        "authorizations_present": (base / "configs" / "authorizations.toml").is_file(),
        "dependencies": extraction_runtime_filesystem_dependencies(),
    }


def assert_remote_image_layout(root: Path) -> dict[str, Any]:
    """Fail closed if remote configs are missing or sealed data is present."""
    report = inspect_runtime_filesystem(root=root)
    if not report.get("ok"):
        raise FileNotFoundError(f"remote extraction filesystem incomplete: {report}")
    if report.get("sealed_test_present") or report.get("authorizations_present"):
        raise FileNotFoundError(
            "remote image must not contain sealed test data or authorizations: "
            f"{report}"
        )
    return report
