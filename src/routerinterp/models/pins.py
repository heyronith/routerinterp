"""Load immutable Huginn pins from the approved model configuration."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from routerinterp.execution.budget_types import repo_root


@dataclass(frozen=True)
class HuginnPins:
    hub_id: str
    hub_revision: str
    checkpoint_id: str
    manifest_sha256: str
    code_repo: str
    code_commit: str
    loader: str
    license: str
    weight_bytes_from_manifest: int
    arch: str
    num_layers: int
    huginn_prelude_layers: int
    huginn_recurrent_layers: int
    huginn_coda_layers: int
    loop_times: int
    model_dim: int
    num_experts: int
    num_activated_experts: int
    vocab_size: int
    preferred_gpu: str
    require_flash_attention_3: bool

    @property
    def xllm_commit(self) -> str:
        return self.code_commit

    @property
    def native_loader(self) -> str:
        return self.loader


def load_model_config(path: Path | None = None) -> dict[str, Any]:
    config_path = path or repo_root() / "configs" / "model.toml"
    with config_path.open("rb") as handle:
        return tomllib.load(handle)


def load_huginn_pins(path: Path | None = None) -> HuginnPins:
    cfg = load_model_config(path)
    primary = cfg["primary"]
    architecture = primary["architecture"]
    code = cfg["code"]
    hardware = cfg["hardware"]
    pins = HuginnPins(
        hub_id=str(primary["hub_id"]),
        hub_revision=str(primary["hub_revision"]),
        checkpoint_id=str(primary["checkpoint_id"]),
        manifest_sha256=str(primary["manifest_sha256"]),
        code_repo=str(code["repo"]),
        code_commit=str(code["commit"]),
        loader=str(primary["loader"]),
        license=str(primary["license"]),
        weight_bytes_from_manifest=int(primary["weight_bytes_from_manifest"]),
        arch=str(architecture["arch"]),
        num_layers=int(architecture["num_layers"]),
        huginn_prelude_layers=int(architecture["huginn_prelude_layers"]),
        huginn_recurrent_layers=int(architecture["huginn_recurrent_layers"]),
        huginn_coda_layers=int(architecture["huginn_coda_layers"]),
        loop_times=int(architecture["loop_times"]),
        model_dim=int(architecture["model_dim"]),
        num_experts=int(architecture["num_experts"]),
        num_activated_experts=int(architecture["num_activated_experts"]),
        vocab_size=int(architecture["vocab_size"]),
        preferred_gpu=str(hardware["preferred_gpu"]),
        # Stock xLLM upstream still documents FA3; proposed minimal runtime does not.
        require_flash_attention_3=bool(
            code.get(
                "stock_xllm_require_flash_attention_3",
                code["require_flash_attention_3"],
            )
        ),
    )
    validate_pins(pins)
    return pins


def validate_pins(pins: HuginnPins) -> None:
    if pins.hub_id != "IFM/LoopedLM-P1-moe-huginn-500b":
        raise ValueError(f"unexpected hub_id: {pins.hub_id}")
    if len(pins.hub_revision) != 40:
        raise ValueError("hub_revision must be a 40-character commit SHA")
    if len(pins.manifest_sha256) != 64 or any(
        ch not in "0123456789abcdef" for ch in pins.manifest_sha256
    ):
        raise ValueError("manifest_sha256 must be a lowercase 64-hex digest")
    if pins.checkpoint_id != "checkpoint_0119210":
        raise ValueError(f"unexpected checkpoint_id: {pins.checkpoint_id}")
    if pins.code_commit != "755c7b3a91081fe0f83500eabd53bd2490b8b745":
        raise ValueError(f"unexpected code_commit: {pins.code_commit}")
    if pins.loader != "xllm.paper_part1.native_inference.load_native_model":
        raise ValueError(f"unexpected loader: {pins.loader}")
    if pins.arch != "huginn" or pins.loop_times != 8:
        raise ValueError("architecture pins do not match Huginn-500B")
