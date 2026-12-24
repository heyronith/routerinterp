"""Explicit FP32/TF32 settings and peak-memory measurement."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from routerinterp.execution.budget import PreflightError
from routerinterp.models.manifest import ARTIFACT_FORMAT
from routerinterp.representations.ipr03_calibration.spec import (
    BF16_POLICIES,
    FP32_COMPATIBLE_ATTENTION_BACKEND,
    FP32_MATMUL_PRECISION,
    L40S_MEMORY_GIB,
    NUMERICAL_POLICIES,
    PEAK_MEMORY_FRACTION_MAX,
    POLICY_ATTENTION_BACKENDS,
    TF32_CUDNN_ALLOWED,
    TF32_MATMUL_ALLOWED,
)
from routerinterp.representations.ipr03_remediation.precision import (
    cast_real_floating_tensors,
)
from routerinterp.runtime.attention import CausalAttention

_FLOATING_SAFETENSORS_DTYPES = frozenset({"F16", "BF16", "F32", "F64"})
_NATIVE_AUTHENTICATED_FLOATING_DTYPE = "BF16"
_FLASH_SUPPORTED_DTYPES = frozenset({"torch.float16", "torch.bfloat16"})


def _tf32_matmul() -> bool | None:
    backends = torch.backends.cuda
    if hasattr(backends, "matmul") and hasattr(backends.matmul, "allow_tf32"):
        return bool(backends.matmul.allow_tf32)
    return None


def _tf32_cudnn() -> bool | None:
    if hasattr(torch.backends, "cudnn") and hasattr(
        torch.backends.cudnn, "allow_tf32"
    ):
        return bool(torch.backends.cudnn.allow_tf32)
    return None


def capture_execution_settings() -> dict[str, Any]:
    precision = None
    if hasattr(torch, "get_float32_matmul_precision"):
        precision = str(torch.get_float32_matmul_precision())
    return {
        "tf32_matmul_allowed": _tf32_matmul(),
        "tf32_cudnn_allowed": _tf32_cudnn(),
        "float32_matmul_precision": precision,
        "cuda_available": bool(torch.cuda.is_available()),
    }


def apply_execution_settings() -> dict[str, Any]:
    """Disable TF32 and require IEEE FP32 matmul wherever the backend allows."""
    before = capture_execution_settings()
    if hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = bool(TF32_MATMUL_ALLOWED)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = bool(TF32_CUDNN_ALLOWED)
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision(FP32_MATMUL_PRECISION)
    after = capture_execution_settings()
    if after["tf32_matmul_allowed"] not in (None, False):
        raise RuntimeError("TF32 matmul remained enabled after calibration setup")
    if after["tf32_cudnn_allowed"] not in (None, False):
        raise RuntimeError("TF32 cuDNN remained enabled after calibration setup")
    return {
        "ok": True,
        "requested": {
            "tf32_matmul_allowed": TF32_MATMUL_ALLOWED,
            "tf32_cudnn_allowed": TF32_CUDNN_ALLOWED,
            "float32_matmul_precision": FP32_MATMUL_PRECISION,
        },
        "before": before,
        "after": after,
    }


def freeze_model_parameters(model: torch.nn.Module) -> dict[str, Any]:
    frozen = 0
    for param in model.parameters():
        param.requires_grad_(False)
        frozen += 1
        if param.requires_grad:
            raise RuntimeError("parameter remained trainable after freeze")
    return {
        "ok": True,
        "n_parameters_frozen": frozen,
        "any_parameter_requires_grad": any(
            param.requires_grad for param in model.parameters()
        ),
    }


def _checkpoint_tensors(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Parameters and persistent buffers only; skip runtime caches such as RoPE."""
    checkpoint_names = set(model.state_dict())
    tensors: dict[str, torch.Tensor] = {}
    for name, tensor in model.named_parameters():
        tensors[name] = tensor
    for name, tensor in model.named_buffers():
        if name in checkpoint_names:
            tensors[name] = tensor
    return tensors


def snapshot_authenticated_weights(model: torch.nn.Module) -> dict[str, Any]:
    """Keep the loaded checkpoint tensors before any policy cast."""
    snapshot: dict[str, torch.Tensor] = {}
    dtypes: dict[str, str] = {}
    for name, tensor in _checkpoint_tensors(model).items():
        snapshot[name] = tensor.detach().cpu().clone()
        dtypes[name] = str(tensor.dtype)
    model._ipr03_authenticated_snapshot = snapshot  # type: ignore[attr-defined]
    model._ipr03_authenticated_dtypes = dtypes  # type: ignore[attr-defined]
    unique = sorted(set(dtypes.values()))
    return {
        "ok": True,
        "n_tensors": len(snapshot),
        "authenticated_dtypes": unique,
        "source": "authenticated_checkpoint_load",
    }


def restore_authenticated_weights(model: torch.nn.Module) -> dict[str, Any]:
    snapshot = getattr(model, "_ipr03_authenticated_snapshot", None)
    if not snapshot:
        raise RuntimeError("authenticated checkpoint snapshot is missing")
    restored = 0
    current = _checkpoint_tensors(model)
    for name, tensor in snapshot.items():
        target = current.get(name)
        if target is None:
            raise RuntimeError(f"authenticated tensor missing from model: {name}")
        target.data = tensor.to(device=target.device, dtype=tensor.dtype)
        restored += 1
    return {
        "ok": True,
        "n_tensors_restored": restored,
        "restored_from_authenticated_snapshot": True,
    }


def _shard_paths(artifact_dir: Path) -> list[Path]:
    index_path = artifact_dir / "model.safetensors.index.json"
    if index_path.is_file():
        import json

        payload = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = payload.get("weight_map") or {}
        shards = sorted({artifact_dir / str(name) for name in weight_map.values()})
        if not shards:
            raise PreflightError("checkpoint index lists no native shards")
        return shards
    single = artifact_dir / "model.safetensors"
    if single.is_file():
        return [single]
    raise PreflightError(f"native checkpoint tensors missing under {artifact_dir}")


def verify_native_checkpoint_precision(artifact_dir: str | Path) -> dict[str, Any]:
    """Read native on-disk tensor dtypes before any BF16 conversion."""
    from safetensors import safe_open

    root = Path(artifact_dir)
    dtype_counts: dict[str, int] = {}
    floating_dtypes: set[str] = set()
    n_tensors = 0
    for shard in _shard_paths(root):
        if not shard.is_file():
            raise PreflightError(f"native checkpoint shard missing: {shard.name}")
        with safe_open(str(shard), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                native = str(handle.get_slice(key).get_dtype())
                dtype_counts[native] = dtype_counts.get(native, 0) + 1
                n_tensors += 1
                if native in _FLOATING_SAFETENSORS_DTYPES:
                    floating_dtypes.add(native)
    if n_tensors < 1:
        raise PreflightError("native checkpoint contains no tensors")
    if floating_dtypes != {_NATIVE_AUTHENTICATED_FLOATING_DTYPE}:
        raise PreflightError(
            "native checkpoint floating precision is "
            f"{sorted(floating_dtypes)}; expected "
            f"{_NATIVE_AUTHENTICATED_FLOATING_DTYPE} before any BF16 conversion"
        )
    return {
        "ok": True,
        "verified_before_bf16_conversion": True,
        "conversion_applied": False,
        "artifact_format": ARTIFACT_FORMAT,
        "n_tensors": n_tensors,
        "native_dtype_counts": dtype_counts,
        "native_floating_dtypes": sorted(floating_dtypes),
        "authenticated_native_floating_dtype": _NATIVE_AUTHENTICATED_FLOATING_DTYPE,
    }


def verify_loaded_native_precision(
    model: torch.nn.Module, native: dict[str, Any]
) -> dict[str, Any]:
    """Confirm loaded floating tensors still match verified native precision."""
    loaded = sorted(
        {
            str(tensor.dtype)
            for tensor in _checkpoint_tensors(model).values()
            if tensor.is_floating_point() and not tensor.is_complex()
        }
    )
    expected = {"torch.bfloat16"}
    if native.get("authenticated_native_floating_dtype") != "BF16":
        raise PreflightError("native checkpoint precision was not verified as BF16")
    if set(loaded) != expected:
        raise PreflightError(
            "loaded checkpoint precision "
            f"{loaded} does not match verified native BF16"
        )
    return {
        "ok": True,
        "loaded_floating_dtypes": loaded,
        "matched_verified_native_precision": True,
    }


def _attention_backends(model: torch.nn.Module) -> list[str]:
    found: set[str] = set()
    for module in model.modules():
        backend = getattr(module, "attention_backend", None)
        if backend:
            found.add(str(backend))
    cfg_backend = getattr(getattr(model, "cfg", None), "attention_backend", None)
    if cfg_backend:
        found.add(str(cfg_backend))
    return sorted(found)


def probe_flash_fp32_support() -> dict[str, Any]:
    """FLASH_ATTENTION supports fp16/bf16 only; FP32 is incompatible."""
    cuda = bool(torch.cuda.is_available())
    probe: dict[str, Any] = {
        "cuda_available": cuda,
        "flash_supported_dtypes": sorted(_FLASH_SUPPORTED_DTYPES),
        "fp32_supported": False,
        "probed": False,
    }
    if not cuda:
        probe["reason"] = "cuda_unavailable"
        return probe
    query = torch.zeros(1, 1, 8, 16, device="cuda", dtype=torch.float32)
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
            torch.nn.functional.scaled_dot_product_attention(
                query, query, query, is_causal=True
            )
        probe["fp32_supported"] = True
        probe["probed"] = True
    except Exception as exc:  # noqa: BLE001
        probe["fp32_supported"] = False
        probe["probed"] = True
        probe["error"] = f"{type(exc).__name__}: {exc}"
    return probe


def apply_policy_attention(model: torch.nn.Module, policy: str) -> dict[str, Any]:
    """Switch Path-C FLASH vs the FP32-compatible eager backend in place."""
    if policy not in POLICY_ATTENTION_BACKENDS:
        raise PreflightError(f"unknown numerical policy {policy}")
    requested = POLICY_ATTENTION_BACKENDS[policy]
    applied = requested
    cuda = bool(torch.cuda.is_available())
    if requested == "sdpa_flash" and not cuda:
        applied = FP32_COMPATIBLE_ATTENTION_BACKEND
    n_attn = 0
    for module in model.modules():
        if isinstance(module, CausalAttention):
            module.attention_backend = applied  # type: ignore[assignment]
            n_attn += 1
    cfg = getattr(model, "cfg", None)
    if cfg is not None and hasattr(cfg, "attention_backend"):
        from dataclasses import replace

        model.cfg = replace(cfg, attention_backend=applied)
    return {
        "ok": True,
        "policy": policy,
        "requested_backend": requested,
        "applied_backend": applied,
        "n_attention_modules": n_attn,
        "cuda_available": cuda,
        "flash_deferred_without_cuda": bool(
            requested == "sdpa_flash" and applied != requested
        ),
    }


def verify_attention_backend_compatibility(
    model: torch.nn.Module, *, policy: str
) -> dict[str, Any]:
    """Verify the active attention backend can execute the policy dtype."""
    if policy not in NUMERICAL_POLICIES:
        raise PreflightError(f"unknown numerical policy {policy}")
    backends = _attention_backends(model)
    policy_dtype = "torch.bfloat16" if policy in BF16_POLICIES else "torch.float32"
    flash = "sdpa_flash" in backends
    report: dict[str, Any] = {
        "ok": True,
        "policy": policy,
        "policy_dtype": policy_dtype,
        "attention_backends": backends,
        "flash_attention": flash,
    }
    if not flash:
        report["compatible"] = True
        report["reason"] = "non_flash_backend_supports_policy_dtype"
        return report
    if policy_dtype == "torch.bfloat16":
        report["compatible"] = True
        report["reason"] = "flash_attention_supports_bfloat16"
        return report
    probe = probe_flash_fp32_support()
    report["flash_fp32_probe"] = probe
    compatible = bool(probe.get("fp32_supported"))
    report["compatible"] = compatible
    if not compatible:
        raise PreflightError(
            "FP32 attention-backend incompatible: Path-C FLASH_ATTENTION "
            "does not support float32"
        )
    return report


def apply_policy_dtype(model: torch.nn.Module, policy: str) -> dict[str, Any]:
    """Restore authenticated checkpoint tensors, then apply the policy dtype."""
    if policy not in NUMERICAL_POLICIES:
        raise PreflightError(f"unknown numerical policy {policy}")
    if not getattr(model, "_ipr03_authenticated_snapshot", None):
        snapshot_authenticated_weights(model)
    restored = restore_authenticated_weights(model)
    if policy == "full_fp32":
        cast_real_floating_tensors(model, torch.float32)
        target = "torch.float32"
    else:
        cast_real_floating_tensors(model, torch.bfloat16)
        target = "torch.bfloat16"
    attention = apply_policy_attention(model, policy)
    return {
        "ok": True,
        "policy": policy,
        "target_dtype": target,
        "restored_from_authenticated_snapshot": restored[
            "restored_from_authenticated_snapshot"
        ],
        "upcast_from_runtime_bf16_weights": False,
        "fp32_source": (
            "authenticated_checkpoint_snapshot"
            if policy == "full_fp32"
            else "authenticated_checkpoint_snapshot_then_bf16"
        ),
        "attention": attention,
    }


def apply_policy_runtime(model: torch.nn.Module, policy: str) -> dict[str, Any]:
    """Apply policy dtype and the matching attention backend."""
    return apply_policy_dtype(model, policy)


def synchronize_device() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def measure_synchronized_runtime(started: float) -> float:
    synchronize_device()
    import time

    return float(time.perf_counter() - float(started))


def reset_peak_memory() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()


def measure_peak_memory() -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {
            "ok": True,
            "cuda_available": False,
            "peak_allocated_gib": None,
            "peak_reserved_gib": None,
            "limit_gib": L40S_MEMORY_GIB * PEAK_MEMORY_FRACTION_MAX,
            "within_limit": None,
            "note": "Peak GPU memory is measured only on CUDA execution.",
        }
    synchronize_device()
    allocated = float(torch.cuda.max_memory_allocated()) / float(1024**3)
    reserved = float(torch.cuda.max_memory_reserved()) / float(1024**3)
    limit = L40S_MEMORY_GIB * PEAK_MEMORY_FRACTION_MAX
    return {
        "ok": True,
        "cuda_available": True,
        "peak_allocated_gib": allocated,
        "peak_reserved_gib": reserved,
        "limit_gib": limit,
        "within_limit": bool(allocated <= limit),
    }
