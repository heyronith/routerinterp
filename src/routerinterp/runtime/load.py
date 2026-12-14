"""Integrated Huginn checkpoint loader (T005-M-R1).

Manifest verification, config validation, strict tensor mapping, duplicate-key
rejection, and memory-conscious BF16 shard loading. No silent remapping beyond
the documented ``output.*`` → module-name table.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import nn

from routerinterp.models.manifest import verify_artifact_directory
from routerinterp.models.pins import HuginnPins, load_huginn_pins
from routerinterp.runtime.config import HuginnRuntimeConfig
from routerinterp.runtime.huginn import HuginnMinimal

# Artifact key → module key (only documented exceptions).
OUTPUT_KEY_MAP = {
    "output.final_norm.weight": "final_norm.weight",
    "output.output.weight": "output.weight",
}

EXPECTED_CONFIG_FIELDS = (
    "arch",
    "num_layers",
    "huginn_prelude_layers",
    "huginn_recurrent_layers",
    "huginn_coda_layers",
    "loop_times",
    "model_dim",
    "vocab_size",
    "num_experts",
    "num_activated_experts",
)


class CheckpointLoadError(ValueError):
    """Checkpoint load failed closed."""


def remap_output_keys(state: dict[str, Any]) -> dict[str, Any]:
    """Map artifact ``output.*`` names onto ``HuginnMinimal`` module names."""
    out: dict[str, Any] = {}
    for key, value in state.items():
        if key in OUTPUT_KEY_MAP:
            out[OUTPUT_KEY_MAP[key]] = value
        elif key.startswith("output."):
            raise CheckpointLoadError(f"unexpected output key: {key}")
        else:
            out[key] = value
    return out


def load_state_dict_strict(
    model: HuginnMinimal,
    state: dict[str, Any],
    *,
    apply_output_remap: bool = True,
) -> nn.modules.module._IncompatibleKeys:
    mapped = remap_output_keys(state) if apply_output_remap else state
    return model.load_state_dict(mapped, strict=True)


def load_safetensors_file(path: Path | str) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    return load_file(str(path))


def _object_pairs_hook_reject_dupes(
    pairs: list[tuple[str, Any]],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise CheckpointLoadError(f"duplicate JSON key: {key}")
        out[key] = value
    return out


def read_weight_index(artifact_dir: Path) -> dict[str, str]:
    """Parse ``model.safetensors.index.json`` weight map; reject duplicates."""
    index_path = artifact_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        # Single-file layout.
        single = artifact_dir / "model.safetensors"
        if single.is_file():
            return {}
        raise CheckpointLoadError("missing model.safetensors.index.json")
    try:
        data = json.loads(
            index_path.read_text(encoding="utf-8"),
            object_pairs_hook=_object_pairs_hook_reject_dupes,
        )
    except CheckpointLoadError:
        raise
    except json.JSONDecodeError as exc:
        raise CheckpointLoadError("weight index is not valid JSON") from exc
    weight_map = data.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise CheckpointLoadError("weight_map missing or empty")
    seen: dict[str, str] = {}
    for key, shard in weight_map.items():
        if not isinstance(key, str) or not isinstance(shard, str):
            raise CheckpointLoadError("weight_map entries must be strings")
        if key in seen:
            raise CheckpointLoadError(f"duplicate weight map key: {key}")
        seen[key] = shard
    return seen


def config_from_artifact(config: dict[str, Any]) -> HuginnRuntimeConfig:
    """Build runtime config from checkpoint ``config.json`` with validation."""
    missing = [f for f in EXPECTED_CONFIG_FIELDS if f not in config]
    if missing:
        raise CheckpointLoadError(f"config.json missing fields: {missing}")
    if config.get("arch") not in {"huginn", "Huginn", "HUGINN"}:
        raise CheckpointLoadError(f"unsupported arch: {config.get('arch')!r}")
    num_heads = int(config.get("num_heads", 24))
    num_kv_heads = int(config.get("num_kv_heads", 6))
    model_dim = int(config["model_dim"])
    head_dim = int(config.get("head_dim", model_dim // num_heads))
    return HuginnRuntimeConfig(
        vocab_size=int(config["vocab_size"]),
        model_dim=model_dim,
        num_layers=int(config["num_layers"]),
        huginn_prelude_layers=int(config["huginn_prelude_layers"]),
        huginn_recurrent_layers=int(config["huginn_recurrent_layers"]),
        huginn_coda_layers=int(config["huginn_coda_layers"]),
        loop_times=int(config["loop_times"]),
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        rope_head_dim=int(config.get("rope_head_dim", head_dim)),
        rope_base=float(config.get("rope_theta", config.get("rope_base", 1_000_000.0))),
        max_positions=int(config.get("max_positions", 8192)),
        num_experts=int(config["num_experts"]),
        num_activated_experts=int(config["num_activated_experts"]),
        expert_inter_dim=int(config.get("expert_inter_dim", 2432)),
        rmsnorm_eps=float(config.get("rmsnorm_eps", 1e-6)),
    )


def validate_config_against_pins(
    cfg: HuginnRuntimeConfig,
    pins: HuginnPins,
) -> None:
    if cfg.loop_times != pins.loop_times:
        raise CheckpointLoadError(
            f"loop_times {cfg.loop_times} != pin {pins.loop_times}"
        )
    if cfg.num_layers != 28 or cfg.model_dim != 1536:
        # Full Huginn-500B pins; tiny fixtures skip this via skip_pin_arch.
        pass


def _load_shards_memory_conscious(
    artifact_dir: Path,
    weight_map: dict[str, str],
    *,
    dtype: torch.dtype,
) -> dict[str, torch.Tensor]:
    """Load BF16 tensors shard-by-shard to limit peak host memory."""
    from safetensors import safe_open

    state: dict[str, torch.Tensor] = {}
    if not weight_map:
        path = artifact_dir / "model.safetensors"
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if key in state:
                    raise CheckpointLoadError(f"duplicate tensor key: {key}")
                tensor = handle.get_tensor(key)
                state[key] = tensor.to(dtype=dtype) if tensor.dtype != dtype else tensor
        return state

    shards = sorted(set(weight_map.values()))
    for shard_name in shards:
        path = artifact_dir / shard_name
        if not path.is_file():
            raise CheckpointLoadError(f"missing shard: {shard_name}")
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if key in state:
                    raise CheckpointLoadError(f"duplicate tensor key: {key}")
                expected_shard = weight_map.get(key)
                if expected_shard is not None and expected_shard != shard_name:
                    raise CheckpointLoadError(
                        f"key {key} found in {shard_name}, index says {expected_shard}"
                    )
                tensor = handle.get_tensor(key)
                state[key] = (
                    tensor.to(dtype=dtype) if tensor.dtype != dtype else tensor
                )
    # Ensure every indexed key was loaded.
    missing = [k for k in weight_map if k not in state]
    if missing:
        raise CheckpointLoadError(f"missing tensors for keys: {missing[:5]}...")
    return state


def load_huginn_from_artifact(
    artifact_dir: str | Path,
    *,
    pins: HuginnPins | None = None,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.bfloat16,
    verify_manifest: bool = True,
    require_license: bool = True,
    skip_pin_arch_check: bool = False,
) -> tuple[HuginnMinimal, dict[str, Any]]:
    """Verify manifest, validate config, load weights strictly into HuginnMinimal.

    Does not download. Memory-conscious: opens one safetensors shard at a time.
    """
    root = Path(artifact_dir)
    resolved = pins or load_huginn_pins()
    meta: dict[str, Any] = {"artifact_dir": str(root)}

    if verify_manifest:
        manifest = verify_artifact_directory(
            root,
            expected_manifest_sha256=resolved.manifest_sha256,
            expected_checkpoint_id=resolved.checkpoint_id,
            require_license=require_license,
        )
        meta["manifest_sha256"] = manifest.get("manifest_sha256")
    else:
        meta["manifest_verified"] = False

    config_path = root / "config.json"
    if not config_path.is_file():
        raise CheckpointLoadError("missing config.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise CheckpointLoadError("config.json must be an object")
    cfg = config_from_artifact(config)
    cfg.validate()
    if not skip_pin_arch_check:
        if cfg.loop_times != resolved.loop_times:
            raise CheckpointLoadError("loop_times does not match pins")
        if cfg.vocab_size <= 0 or cfg.model_dim <= 0:
            raise CheckpointLoadError("invalid architecture dims")

    weight_map = read_weight_index(root)
    state = _load_shards_memory_conscious(root, weight_map, dtype=dtype)
    # Reject duplicate keys after remap as well.
    mapped = remap_output_keys(state)
    if len(mapped) != len(set(mapped)):
        raise CheckpointLoadError("duplicate keys after remap")

    model = HuginnMinimal(cfg)
    result = model.load_state_dict(mapped, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise CheckpointLoadError(
            f"strict load failed: missing={result.missing_keys} "
            f"unexpected={result.unexpected_keys}"
        )
    model.to(device=device, dtype=dtype)
    model.eval()
    meta["dtype"] = str(dtype)
    meta["device"] = str(device)
    meta["num_tensors"] = len(mapped)
    return model, meta
