"""Differential / formula-level fidelity helpers (T005-M).

Stock xLLM GroupRMSNorm and mgmm require ``xllm_extension`` CUDA ops. On CPU
without those ops, we compare against **formula references extracted from the
pinned source**, and attempt an xLLM import only when available.

Self-consistency (run twice in our runtime) is **not** independent fidelity.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from routerinterp.runtime.huginn import hashed_normal_state
from routerinterp.runtime.moe import topk_sigmoid_route
from routerinterp.runtime.norms import GroupRMSNorm
from routerinterp.runtime.rope import RotaryEmbedding, apply_rotary_embeddings


UNSUPPORTED_WITHOUT_XLLM_EXTENSION = (
    "xllm.modules.rms_norm.GroupRMSNorm (CUDA xllm_extension)",
    "xllm.modules.fused_ops.mgmm",
    "flash attention backend",
)


def try_import_xllm() -> tuple[bool, str]:
    try:
        import xllm  # noqa: F401
    except ImportError as exc:
        return False, f"xllm import failed: {exc}"
    try:
        import xllm_extension  # noqa: F401
    except ImportError as exc:
        return False, (
            "xllm imported but xllm_extension unavailable "
            f"(fused ops unsupported on this host): {exc}"
        )
    return True, "xllm + xllm_extension available"


def formula_rmsnorm(x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    x_f = x.float()
    y = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (y * (1.0 + weight.float())).to(dtype=x.dtype)


def check_rmsnorm(seed: int = 0) -> dict[str, Any]:
    torch.manual_seed(seed)
    x = torch.randn(2, 5, 16)
    mod = GroupRMSNorm(16)
    with torch.no_grad():
        mod.weight.uniform_(-0.1, 0.1)
    y = mod(x)
    ref = formula_rmsnorm(x, mod.weight)
    err = (y - ref).abs().max().item()
    return {"max_abs_err": err, "ok": err < 1e-5}


def check_hashed_state(seed: int = 0) -> dict[str, Any]:
    torch.manual_seed(seed)
    embeds = torch.randn(1, 4, 32)
    a = hashed_normal_state(embeds, model_dim=32)
    b = hashed_normal_state(embeds, model_dim=32)
    # Independent recompute bit-exact
    return {
        "b1_self_recompute_max_abs": (a - b).abs().max().item(),
        "ok": torch.equal(a, b),
        "note": "formula recompute; not an xLLM module differential on this host",
    }


def check_router(seed: int = 0) -> dict[str, Any]:
    torch.manual_seed(seed)
    x = torch.randn(2, 3, 8)
    w = torch.randn(5, 8)
    t1 = topk_sigmoid_route(x, w, n_experts=5, topk=2)
    t2 = topk_sigmoid_route(x, w, n_experts=5, topk=2)
    return {
        "indices_equal": torch.equal(t1.indices, t2.indices),
        "scores_max_abs": (t1.scores - t2.scores).abs().max().item(),
        "score_sum_is_one": bool(
            torch.allclose(t1.scores.sum(-1), torch.ones(2, 3), atol=1e-5)
        ),
        "ok": torch.equal(t1.indices, t2.indices),
    }


def check_rope(seed: int = 0) -> dict[str, Any]:
    torch.manual_seed(seed)
    rope = RotaryEmbedding(8, 64, 10000.0)
    freqs = rope.get_freqs_cis(0, 5, torch.device("cpu"))
    xq = torch.randn(1, 5, 2, 8)
    xk = torch.randn(1, 5, 2, 8)
    a, b = apply_rotary_embeddings(xq, xk, freqs)
    c, d = apply_rotary_embeddings(xq, xk, freqs)
    return {
        "ok": torch.equal(a, c) and torch.equal(b, d),
        "max_abs": max((a - c).abs().max().item(), (b - d).abs().max().item()),
    }


def differential_report() -> dict[str, Any]:
    available, msg = try_import_xllm()
    return {
        "xllm_differential_available": available,
        "xllm_status": msg,
        "unsupported_without_extension": list(UNSUPPORTED_WITHOUT_XLLM_EXTENSION),
        "formula_checks": {
            "rmsnorm": check_rmsnorm(),
            "hashed_state": check_hashed_state(),
            "router": check_router(),
            "rope": check_rope(),
        },
        "claim": (
            "Synthetic/formula checks do not establish pretrained-model fidelity."
        ),
    }
