"""Integrated Huginn checkpoint loader (T005-M-R1 / T005-M-R2).

Native nested ``config.json`` (``model`` + ``tokenizer``), manifest verification,
architecture-field validation, tensor-name/shape catalog checks, strict mapping,
duplicate-key rejection after remap, exact shard↔index membership, and
meta-device / BF16 construction (no unnecessary FP32 parameter allocation).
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
from routerinterp.runtime.native_metadata import (
    ARCHITECTURE_FIELDS,
    PINNED_MANIFEST_MODEL,
    PINNED_MODEL_ARCHITECTURE,
    PINNED_SHARD_NAMES,
    PINNED_TOKENIZER_META,
    expected_module_key_shapes,
    expected_tensor_shapes,
    unwrap_native_config,
)

# Artifact key → module key (only documented exceptions).
OUTPUT_KEY_MAP = {
    "output.final_norm.weight": "final_norm.weight",
    "output.output.weight": "output.weight",
}


class CheckpointLoadError(ValueError):
    """Checkpoint load failed closed."""


def remap_output_keys(state: dict[str, Any]) -> dict[str, Any]:
    """Map artifact ``output.*`` names onto ``HuginnMinimal`` module names.

    Rejects collisions where two artifact keys map to the same module key.
    """
    out: dict[str, Any] = {}
    sources: dict[str, str] = {}
    for key, value in state.items():
        if key in OUTPUT_KEY_MAP:
            new_key = OUTPUT_KEY_MAP[key]
        elif key.startswith("output."):
            raise CheckpointLoadError(f"unexpected output key: {key}")
        else:
            new_key = key
        if new_key in out:
            raise CheckpointLoadError(
                f"duplicate key after remap: {new_key!r} "
                f"(from {sources[new_key]!r} and {key!r})"
            )
        out[new_key] = value
        sources[new_key] = key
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


def read_weight_index(
    artifact_dir: Path,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Parse weight map + index metadata; reject duplicate JSON/map keys."""
    index_path = artifact_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        single = artifact_dir / "model.safetensors"
        if single.is_file():
            return {}, {}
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
    meta = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
    return seen, meta


def config_from_artifact(config: dict[str, Any]) -> HuginnRuntimeConfig:
    """Build runtime config from nested or flat checkpoint ``config.json``."""
    model, _tokenizer = unwrap_native_config(config)
    missing = [f for f in (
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
    ) if f not in model]
    if missing:
        raise CheckpointLoadError(f"config model block missing fields: {missing}")
    if model.get("arch") not in {"huginn", "Huginn", "HUGINN"}:
        raise CheckpointLoadError(f"unsupported arch: {model.get('arch')!r}")
    num_heads = int(model.get("num_heads", 24))
    num_kv_heads = int(model.get("num_kv_heads", 6))
    model_dim = int(model["model_dim"])
    head_dim = int(model.get("head_dim", model_dim // num_heads))
    return HuginnRuntimeConfig(
        vocab_size=int(model["vocab_size"]),
        model_dim=model_dim,
        num_layers=int(model["num_layers"]),
        huginn_prelude_layers=int(model["huginn_prelude_layers"]),
        huginn_recurrent_layers=int(model["huginn_recurrent_layers"]),
        huginn_coda_layers=int(model["huginn_coda_layers"]),
        loop_times=int(model["loop_times"]),
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        rope_head_dim=int(model.get("rope_head_dim", head_dim)),
        rope_base=float(model.get("rope_theta", model.get("rope_base", 1_000_000.0))),
        max_positions=int(model.get("max_positions", 8192)),
        num_experts=int(model["num_experts"]),
        num_activated_experts=int(model["num_activated_experts"]),
        expert_inter_dim=int(model.get("expert_inter_dim", 2432)),
        rmsnorm_eps=float(model.get("rmsnorm_eps", 1e-6)),
    )


def validate_architecture_against_pinned(
    model_block: dict[str, Any],
    *,
    strict_pinned: bool = True,
) -> dict[str, Any]:
    """Validate every architecture-defining field against the pinned checkpoint."""
    report: dict[str, Any] = {"checked": [], "mismatches": []}
    for field in ARCHITECTURE_FIELDS:
        if field not in model_block:
            report["mismatches"].append({"field": field, "error": "missing"})
            continue
        got = model_block[field]
        expected = PINNED_MODEL_ARCHITECTURE.get(field)
        report["checked"].append(field)
        if expected is None:
            continue
        if isinstance(expected, float):
            ok = abs(float(got) - float(expected)) < 1e-12
        else:
            ok = got == expected
        if not ok:
            report["mismatches"].append(
                {"field": field, "got": got, "expected": expected}
            )
    if strict_pinned and report["mismatches"]:
        raise CheckpointLoadError(
            f"architecture mismatch vs pinned checkpoint: {report['mismatches']}"
        )
    return report


def validate_tokenizer_block(tokenizer_block: dict[str, Any]) -> None:
    if not tokenizer_block:
        return
    for key, expected in PINNED_TOKENIZER_META.items():
        if key in tokenizer_block and tokenizer_block[key] != expected:
            raise CheckpointLoadError(
                f"tokenizer.{key}={tokenizer_block[key]!r} != pinned {expected!r}"
            )


def verify_tensor_catalog_against_index(
    weight_map: dict[str, str],
    cfg: HuginnRuntimeConfig,
    *,
    index_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify expected tensor names (and architecture-derived shapes) vs index."""
    expected = expected_tensor_shapes(cfg)
    expected_keys = set(expected)
    index_keys = set(weight_map)
    missing = sorted(expected_keys - index_keys)
    unexpected = sorted(index_keys - expected_keys)
    if missing or unexpected:
        raise CheckpointLoadError(
            f"tensor name mismatch vs architecture catalog: "
            f"missing={missing[:5]} unexpected={unexpected[:5]}"
        )
    shards = sorted(set(weight_map.values()))
    if len(weight_map) != PINNED_MANIFEST_MODEL["tensor_count"]:
        # Allow tiny fixtures with different counts when not full Huginn.
        if cfg.num_layers == 28 and cfg.model_dim == 1536:
            raise CheckpointLoadError(
                f"tensor_count {len(weight_map)} != "
                f"pinned {PINNED_MANIFEST_MODEL['tensor_count']}"
            )
    if cfg.num_layers == 28 and shards != list(PINNED_SHARD_NAMES):
        raise CheckpointLoadError(f"shard set mismatch: {shards}")
    shapes_note = (
        "Shapes are architecture-derived; per-tensor shapes are not present in "
        "model.safetensors.index.json metadata (only total_size). "
        "Actual dtype/shape equality is enforced at weight load."
    )
    total = None
    if index_metadata:
        total = index_metadata.get("total_size")
    return {
        "tensor_count": len(weight_map),
        "shards": shards,
        "expected_shapes": {k: list(v) for k, v in expected.items()},
        "index_total_size": total,
        "shapes_source": shapes_note,
    }


def _assert_shard_index_membership(
    shard_name: str,
    shard_keys: set[str],
    weight_map: dict[str, str],
) -> None:
    """Every shard key must be indexed to this shard; no extras or omissions."""
    indexed = {k for k, s in weight_map.items() if s == shard_name}
    extra = sorted(shard_keys - indexed)
    missing = sorted(indexed - shard_keys)
    if extra or missing:
        raise CheckpointLoadError(
            f"shard {shard_name} membership mismatch: "
            f"extra={extra[:5]} missing={missing[:5]}"
        )


def _load_shards_memory_conscious(
    artifact_dir: Path,
    weight_map: dict[str, str],
    *,
    dtype: torch.dtype,
    expected_shapes: dict[str, tuple[int, ...]] | None = None,
) -> dict[str, torch.Tensor]:
    """Load BF16 tensors shard-by-shard; enforce exact index membership."""
    from safetensors import safe_open

    state: dict[str, torch.Tensor] = {}
    if not weight_map:
        path = artifact_dir / "model.safetensors"
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            keys = set(handle.keys())
            for key in keys:
                if key in state:
                    raise CheckpointLoadError(f"duplicate tensor key: {key}")
                tensor = handle.get_tensor(key)
                if expected_shapes and key in expected_shapes:
                    if tuple(tensor.shape) != expected_shapes[key]:
                        raise CheckpointLoadError(
                            f"shape mismatch for {key}: "
                            f"{tuple(tensor.shape)} != {expected_shapes[key]}"
                        )
                state[key] = tensor.to(dtype=dtype) if tensor.dtype != dtype else tensor
        return state

    shards = sorted(set(weight_map.values()))
    for shard_name in shards:
        path = artifact_dir / shard_name
        if not path.is_file():
            raise CheckpointLoadError(f"missing shard: {shard_name}")
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            shard_keys = set(handle.keys())
            _assert_shard_index_membership(shard_name, shard_keys, weight_map)
            for key in shard_keys:
                if key in state:
                    raise CheckpointLoadError(f"duplicate tensor key: {key}")
                tensor = handle.get_tensor(key)
                if expected_shapes and key in expected_shapes:
                    if tuple(tensor.shape) != expected_shapes[key]:
                        raise CheckpointLoadError(
                            f"shape mismatch for {key}: "
                            f"{tuple(tensor.shape)} != {expected_shapes[key]}"
                        )
                state[key] = (
                    tensor.to(dtype=dtype) if tensor.dtype != dtype else tensor
                )
    missing = [k for k in weight_map if k not in state]
    if missing:
        raise CheckpointLoadError(f"missing tensors for keys: {missing[:5]}...")
    return state


def _construct_model_meta(cfg: HuginnRuntimeConfig) -> HuginnMinimal:
    """Instantiate on the meta device — no real parameter storage / no FP32 fill."""
    with torch.device("meta"):
        return HuginnMinimal(cfg)


def _place_state_dict(
    state: dict[str, torch.Tensor],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, torch.Tensor]:
    """Move checkpoint tensors to the requested device/dtype before assign."""
    out: dict[str, torch.Tensor] = {}
    for key, tensor in state.items():
        if tensor.device != device or tensor.dtype != dtype:
            out[key] = tensor.to(device=device, dtype=dtype)
        else:
            out[key] = tensor
    return out


def assert_loaded_placement(
    model: nn.Module,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    """Assert actual parameter/buffer device and dtype; return counts."""
    target_type = device.type
    n_params = 0
    n_param_tensors = 0
    for name, param in model.named_parameters():
        if param.device.type != target_type:
            raise CheckpointLoadError(
                f"parameter {name} on {param.device}, expected type {target_type}"
            )
        if param.dtype != dtype:
            raise CheckpointLoadError(
                f"parameter {name} dtype {param.dtype}, expected {dtype}"
            )
        n_params += int(param.numel())
        n_param_tensors += 1
    n_buffers = 0
    for name, buf in model.named_buffers():
        if buf.numel() == 0:
            continue
        if buf.device.type != target_type:
            raise CheckpointLoadError(
                f"buffer {name} on {buf.device}, expected type {target_type}"
            )
        n_buffers += int(buf.numel())
    if n_param_tensors == 0:
        raise CheckpointLoadError("model has no parameters after load")
    return {
        "parameter_count": n_params,
        "parameter_tensors": n_param_tensors,
        "buffer_numel": n_buffers,
        "actual_device_type": target_type,
        "actual_dtype": str(dtype),
    }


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
    """Verify + load Huginn weights. Does not download.

    Construction: meta-device module skeleton + ``load_state_dict(..., assign=True)``
    with tensors already on ``device``/``dtype``. Never materializes a full FP32
    parameter set. ``assign=True`` replaces meta params with the placed tensors,
    so checkpoint tensors must be moved to the target device *before* assign.
    """
    root = Path(artifact_dir)
    resolved = pins or load_huginn_pins()
    target_device = torch.device(device)
    meta: dict[str, Any] = {
        "artifact_dir": str(root),
        "requested_device": str(target_device),
        "requested_dtype": str(dtype),
    }

    if verify_manifest:
        manifest = verify_artifact_directory(
            root,
            expected_manifest_sha256=resolved.manifest_sha256,
            expected_checkpoint_id=resolved.checkpoint_id,
            require_license=require_license,
        )
        meta["manifest_sha256"] = manifest.get("manifest_sha256")
        m_model = manifest.get("model")
        if isinstance(m_model, dict) and not skip_pin_arch_check:
            for key, expected in PINNED_MANIFEST_MODEL.items():
                if m_model.get(key) != expected:
                    raise CheckpointLoadError(
                        f"manifest.model.{key}={m_model.get(key)!r} "
                        f"!= pinned {expected!r}"
                    )
    else:
        meta["manifest_verified"] = False

    config_path = root / "config.json"
    if not config_path.is_file():
        raise CheckpointLoadError("missing config.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise CheckpointLoadError("config.json must be an object")
    model_block, tokenizer_block = unwrap_native_config(config)
    cfg = config_from_artifact(config)
    cfg.validate()
    if not skip_pin_arch_check:
        meta["architecture_validation"] = validate_architecture_against_pinned(
            model_block, strict_pinned=True
        )
        validate_tokenizer_block(tokenizer_block)
        if cfg.loop_times != resolved.loop_times:
            raise CheckpointLoadError("loop_times does not match pins")
    else:
        meta["architecture_validation"] = validate_architecture_against_pinned(
            model_block, strict_pinned=False
        )

    weight_map, index_meta = read_weight_index(root)
    if weight_map:
        meta["tensor_catalog"] = verify_tensor_catalog_against_index(
            weight_map, cfg, index_metadata=index_meta
        )
    expected_shapes = expected_tensor_shapes(cfg) if weight_map else None
    # Load shards as dtype on CPU first (safetensors host path), then place.
    state = _load_shards_memory_conscious(
        root,
        weight_map,
        dtype=dtype,
        expected_shapes=expected_shapes,
    )
    mapped = remap_output_keys(state)
    module_shapes = expected_module_key_shapes(cfg)
    for key, tensor in mapped.items():
        if key in module_shapes and tuple(tensor.shape) != module_shapes[key]:
            raise CheckpointLoadError(
                f"remapped shape mismatch for {key}: "
                f"{tuple(tensor.shape)} != {module_shapes[key]}"
            )

    placed = _place_state_dict(mapped, device=target_device, dtype=dtype)
    model = _construct_model_meta(cfg)
    result = model.load_state_dict(placed, strict=True, assign=True)
    if result.missing_keys or result.unexpected_keys:
        raise CheckpointLoadError(
            f"strict load failed: missing={result.missing_keys} "
            f"unexpected={result.unexpected_keys}"
        )
    model.eval()
    placement = assert_loaded_placement(model, device=target_device, dtype=dtype)
    meta.update(placement)
    meta["num_tensors"] = len(placed)
    meta["construction"] = "meta_assign_placed_tensors"
    # Do not report requested settings alone as proof of placement.
    meta["placement_asserted"] = True
    return model, meta
