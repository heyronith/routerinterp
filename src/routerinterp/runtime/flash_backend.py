"""PyTorch FLASH_ATTENTION backend enforcement (ITR-01-R1-A path C / path D).

Path C must use ``SDPBackend.FLASH_ATTENTION`` exclusively and fail closed when
that backend is unavailable. No FA3. Evidence of the actual backend must be
recorded for audit.
"""

from __future__ import annotations

from typing import Any

import torch


class FlashAttentionUnavailableError(RuntimeError):
    """Raised when FLASH_ATTENTION is required but not available (fail-closed)."""


def flash_attention_probe() -> dict[str, Any]:
    """Record host/capability evidence for the PyTorch FLASH_ATTENTION backend."""
    cuda = bool(torch.cuda.is_available())
    flash_sdp_enabled: bool | None = None
    is_flash_available: bool | None = None
    backends: dict[str, Any] = {}
    try:
        from torch.nn.attention import SDPBackend

        backends = {
            "FLASH_ATTENTION": int(SDPBackend.FLASH_ATTENTION),
            "MATH": int(SDPBackend.MATH),
            "EFFICIENT_ATTENTION": int(SDPBackend.EFFICIENT_ATTENTION),
        }
    except Exception as exc:  # pragma: no cover - extreme env skew
        backends = {"error": f"{type(exc).__name__}: {exc}"}

    if hasattr(torch.backends.cuda, "flash_sdp_enabled"):
        try:
            flash_sdp_enabled = bool(torch.backends.cuda.flash_sdp_enabled())
        except Exception as exc:  # pragma: no cover
            flash_sdp_enabled = None
            backends["flash_sdp_enabled_error"] = str(exc)

    if hasattr(torch.backends.cuda, "is_flash_attention_available"):
        try:
            is_flash_available = bool(
                torch.backends.cuda.is_flash_attention_available()
            )
        except Exception as exc:  # pragma: no cover
            is_flash_available = None
            backends["is_flash_attention_available_error"] = str(exc)

    # Availability for path C: CUDA + flash SDP usable.
    available = bool(
        cuda
        and (
            is_flash_available is True
            or (is_flash_available is None and flash_sdp_enabled is not False)
        )
    )
    if not cuda:
        available = False

    return {
        "torch_version": str(torch.__version__),
        "cuda_available": cuda,
        "cuda_device_count": int(torch.cuda.device_count()) if cuda else 0,
        "flash_sdp_enabled": flash_sdp_enabled,
        "is_flash_attention_available": is_flash_available,
        "sdp_backends": backends,
        "flash_attention_available": available,
        "fa3_forbidden": True,
        "enforcement": "SDPBackend.FLASH_ATTENTION_only_fail_closed",
    }


def flash_attention_available() -> bool:
    return bool(flash_attention_probe()["flash_attention_available"])


def require_flash_attention_backend(*, context: str = "path_C") -> dict[str, Any]:
    """Fail closed unless PyTorch FLASH_ATTENTION is available.

    Returns the probe dict for durable backend evidence.
    """
    evidence = flash_attention_probe()
    if not evidence["flash_attention_available"]:
        raise FlashAttentionUnavailableError(
            f"{context}: PyTorch FLASH_ATTENTION backend unavailable "
            f"(cuda_available={evidence['cuda_available']}, "
            f"is_flash_attention_available="
            f"{evidence['is_flash_attention_available']}, "
            f"flash_sdp_enabled={evidence['flash_sdp_enabled']}). "
            "Fail-closed; FA3 is forbidden."
        )
    return evidence


def sdpa_flash_context():
    """Context manager forcing SDPA to FLASH_ATTENTION only."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    return sdpa_kernel([SDPBackend.FLASH_ATTENTION])
