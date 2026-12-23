"""Explicit FP32/TF32 settings and peak-memory measurement."""

from __future__ import annotations

from typing import Any

import torch

from routerinterp.representations.ipr03_calibration.spec import (
    FP32_MATMUL_PRECISION,
    L40S_MEMORY_GIB,
    PEAK_MEMORY_FRACTION_MAX,
    TF32_CUDNN_ALLOWED,
    TF32_MATMUL_ALLOWED,
)
from routerinterp.representations.ipr03_remediation.precision import (
    cast_real_floating_tensors,
)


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


def apply_policy_dtype(model: torch.nn.Module, policy: str) -> dict[str, Any]:
    """Restore authenticated checkpoint tensors, then apply the policy dtype."""
    if not getattr(model, "_ipr03_authenticated_snapshot", None):
        snapshot_authenticated_weights(model)
    restored = restore_authenticated_weights(model)
    if policy == "full_fp32":
        cast_real_floating_tensors(model, torch.float32)
        target = "torch.float32"
    else:
        cast_real_floating_tensors(model, torch.bfloat16)
        target = "torch.bfloat16"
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
    }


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
    torch.cuda.synchronize()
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
