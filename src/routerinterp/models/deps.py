"""Load and validate the Huginn dependency specification (no installs)."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from routerinterp.execution.budget_types import repo_root
from routerinterp.models.pins import load_huginn_pins


def load_xllm_dependencies(path: Path | None = None) -> dict[str, Any]:
    config_path = path or repo_root() / "configs" / "xllm_dependencies.toml"
    with config_path.open("rb") as handle:
        return tomllib.load(handle)


def validate_dependency_pins(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    data = cfg or load_xllm_dependencies()
    pins = load_huginn_pins()
    xllm = data["xllm_loop"]
    if xllm["commit"] != pins.code_commit:
        raise ValueError(
            f"xllm_dependencies commit {xllm['commit']} != model pin {pins.code_commit}"
        )
    if xllm["native_loader"] != pins.loader:
        raise ValueError("native_loader mismatch between deps and model pins")
    if data["python"]["version"] != "3.12":
        raise ValueError("expected Python 3.12 for the pinned release environment")
    if data["pytorch"]["version"] != "2.11.0" or data["pytorch"]["cuda_tag"] != "cu128":
        raise ValueError("expected PyTorch 2.11.0+cu128")
    if data["flash_attention"]["version"] != "3.0.0":
        raise ValueError("expected FlashAttention 3.0.0")
    if data["meta"].get("image_built") is not False:
        raise ValueError("T005-A must keep image_built=false")
    if data["meta"].get("weights_downloaded") is not False:
        raise ValueError("T005-A must keep weights_downloaded=false")
    return data


def dependency_summary() -> dict[str, Any]:
    data = validate_dependency_pins()
    return {
        "python": data["python"]["version"],
        "pytorch": f"{data['pytorch']['version']}+{data['pytorch']['cuda_tag']}",
        "flash_attention": data["flash_attention"]["version"],
        "xllm_commit": data["xllm_loop"]["commit"],
        "native_loader": data["xllm_loop"]["native_loader"],
        "cuda_base": data["cuda"]["base_image_reference"],
        "image_built": data["meta"]["image_built"],
        "weights_downloaded": data["meta"]["weights_downloaded"],
        "availability_verified": data["pytorch"]["availability_verified"],
        "compatibility_risks": data.get("compatibility_risks", {}),
    }
