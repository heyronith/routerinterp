"""FlashAttention-3 backend verification for the pinned xLLM stack.

Upstream selection (xllm.modules.fused_ops.attention.flash at the pinned commit):

- ``ENABLE_FLASH_ATTENTION_3=true`` selects FA3 (unless FA4 is also enabled).
- FA3 requires ``import flash_attn_3._C`` and ``torch.ops.flash_attn_3``.
- Production acceptance also requires inspecting the live xLLM
  ``FLASH_ATTN_3`` selection flag.

Importability of a Python package alone is **not** acceptance.
"""

from __future__ import annotations

import os
from typing import Any


class FA3BackendError(RuntimeError):
    """Approved FA3 backend is not active."""


def verify_fa3_backend(
    *,
    torch_module: Any | None = None,
    require_env: bool = True,
    require_xllm_flag: bool = True,
    xllm_flash_module: Any | None = None,
) -> dict[str, Any]:
    """Return measured FA3 activation evidence or raise ``FA3BackendError``.

    Parameters
    ----------
    require_xllm_flag:
        When True (production default), the xLLM ``FLASH_ATTN_3`` flag must be
        successfully inspected and True. An unavailable flag fails closed.
    xllm_flash_module:
        Explicit test-only injection of the xLLM flash module. Production
        callers leave this None so the real module is imported.
    """
    evidence: dict[str, Any] = {
        "env_enable_flash_attention_3": os.environ.get("ENABLE_FLASH_ATTENTION_3"),
        "env_enable_flash_attention_4": os.environ.get("ENABLE_FLASH_ATTENTION_4"),
        "flash_attn_3_c_extension": False,
        "torch_ops_flash_attn_3": False,
        "torch_ops_has_fwd": False,
        "xllm_flash_attn_3_flag": None,
        "accepted": False,
    }
    env_ok = str(os.environ.get("ENABLE_FLASH_ATTENTION_3", "")).lower() == "true"
    fa4 = str(os.environ.get("ENABLE_FLASH_ATTENTION_4", "")).lower() == "true"
    if require_env and not env_ok:
        raise FA3BackendError(
            "ENABLE_FLASH_ATTENTION_3 must be true for approved FA3 inference"
        )
    if fa4:
        raise FA3BackendError(
            "ENABLE_FLASH_ATTENTION_4 is set; FA4 would disable FA3 in xLLM"
        )

    try:
        import flash_attn_3._C  # type: ignore[import-not-found]  # noqa: F401

        evidence["flash_attn_3_c_extension"] = True
    except Exception as exc:
        raise FA3BackendError(
            "flash_attn_3._C CUDA extension is not importable; "
            "package import alone is insufficient"
        ) from exc

    torch = torch_module
    if torch is None:
        import torch as torch_mod

        torch = torch_mod
    ops = getattr(getattr(torch, "ops", None), "flash_attn_3", None)
    evidence["torch_ops_flash_attn_3"] = ops is not None
    if ops is None:
        raise FA3BackendError("torch.ops.flash_attn_3 is unavailable")
    has_fwd = hasattr(ops, "fwd")
    evidence["torch_ops_has_fwd"] = bool(has_fwd)
    if not has_fwd:
        raise FA3BackendError("torch.ops.flash_attn_3.fwd is unavailable")

    xflash = xllm_flash_module
    if xflash is None:
        try:
            from xllm.modules.fused_ops.attention import flash as xflash  # type: ignore
        except Exception as exc:
            evidence["xllm_flash_attn_3_flag"] = None
            if require_xllm_flag:
                raise FA3BackendError(
                    "xLLM FA3 selection flag unavailable; "
                    "cannot confirm FLASH_ATTN_3 activation"
                ) from exc
            evidence["accepted"] = True
            return evidence

    try:
        flag = bool(getattr(xflash, "FLASH_ATTN_3", False))
    except Exception as exc:
        evidence["xllm_flash_attn_3_flag"] = None
        if require_xllm_flag:
            raise FA3BackendError(
                "xLLM FA3 selection flag inspection failed"
            ) from exc
        evidence["accepted"] = True
        return evidence

    evidence["xllm_flash_attn_3_flag"] = flag
    if require_xllm_flag and not flag:
        raise FA3BackendError(
            "xLLM flash module did not activate FLASH_ATTN_3=True"
        )
    if not require_xllm_flag and not flag:
        # Test interface may observe a False flag without failing.
        evidence["accepted"] = True
        return evidence

    evidence["accepted"] = True
    return evidence
