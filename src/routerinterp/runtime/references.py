"""Independently implemented source-derived reference operations (T005-M-R1).

These formulas are re-derived from pinned xLLM semantics
(``755c7b3a91081fe0f83500eabd53bd2490b8b745`` / ``docs/MINIMAL_PYTORCH_RUNTIME.md``)
and must **not** call ``routerinterp.runtime.{norms,moe,rope,huginn,injection}``
implementations. Differential tests compare runtime modules against *this* file.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor


def ref_rmsnorm_affine(
    x: Tensor,
    gamma: Tensor,
    *,
    eps: float = 1e-6,
) -> Tensor:
    """y = (x / sqrt(mean(x²)+eps)) * (1+γ) — GroupRMSNorm num_groups=1."""
    x_f = x.to(dtype=torch.float32)
    inv = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = x_f * inv * (1.0 + gamma.to(dtype=torch.float32))
    return y.to(dtype=x.dtype)


def ref_topk_sigmoid_route(
    x: Tensor,
    weight: Tensor,
    *,
    topk: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return (renormalized_scores, indices, fp32_logits)."""
    logits = torch.nn.functional.linear(x, weight).to(torch.float32)
    probs = torch.sigmoid(logits)
    indices = torch.topk(probs, topk, dim=-1).indices
    gathered = torch.gather(probs, dim=-1, index=indices)
    if topk > 1:
        gathered = gathered / gathered.sum(dim=-1, keepdim=True)
    return gathered.to(dtype=x.dtype), indices, logits


def ref_swiglu_expert(
    x: Tensor,
    w1: Tensor,
    w2: Tensor,
    w3: Tensor,
) -> Tensor:
    """Single-expert SwiGLU: silu(x@W1ᵀ) * (x@W3ᵀ) @ W2ᵀ."""
    h1 = torch.nn.functional.silu(torch.nn.functional.linear(x, w1))
    h3 = torch.nn.functional.linear(x, w3)
    return torch.nn.functional.linear(h1 * h3, w2)


def ref_diagonal_injection(
    state: Tensor,
    input_embeds: Tensor,
    adapter_weight: Tensor,
    a_log: Tensor,
    dt_bias: Tensor,
) -> Tensor:
    """h ← exp(−dt·a)·h + dt·(W e)."""
    update = torch.nn.functional.linear(input_embeds, adapter_weight)
    dt = torch.nn.functional.softplus(dt_bias).to(dtype=state.dtype)
    decay_rate = torch.exp(a_log).to(dtype=state.dtype)
    decay = torch.exp(-dt * decay_rate)
    return state * decay + dt * update


def ref_hashed_normal_state(
    batch_size: int,
    seq_len: int,
    model_dim: int,
    *,
    dtype: torch.dtype,
    device: torch.device | str = "cpu",
    cache_len: int = 0,
) -> Tensor:
    """Closed-form `_hashed_normal_state` (eval); batch_term = b * 0.037719.

    Independent vectorized construction (does not call runtime.huginn).
    """
    device_t = torch.device(device)
    scale = math.sqrt(2.0 / model_dim)
    batch = torch.arange(
        batch_size, device=device_t, dtype=torch.float32
    ).view(-1, 1, 1)
    dim = torch.arange(model_dim, device=device_t, dtype=torch.float32).view(1, 1, -1)
    pos = torch.arange(
        cache_len, cache_len + seq_len, device=device_t, dtype=torch.float32
    ).view(1, -1, 1)
    arg = 0.013579 * dim + 0.021713 * pos + batch * 0.037719 + 0.123457
    u = torch.sin(arg) * 43758.5453123
    u = u - torch.floor(u)
    u = torch.clamp(u, 1e-6, 1.0 - 1e-6)
    z = torch.erfinv(2.0 * u - 1.0) * scale
    return z.to(dtype=dtype)


def ref_rope_freqs(
    embed_dim: int,
    positions: int,
    base: float,
    device: torch.device,
) -> Tensor:
    """Complex polar RoPE table: freqs[j] = base^(-2j/d)."""
    freqs = torch.tensor(
        [base ** (j / embed_dim) for j in range(0, embed_dim, 2)],
        dtype=torch.float32,
        device=device,
    )
    freqs = 1.0 / freqs
    t = torch.arange(positions, dtype=torch.float32, device=device)
    angles = torch.outer(t, freqs)
    return torch.polar(torch.ones_like(angles), angles)


def ref_apply_rope(xq: Tensor, xk: Tensor, freqs_cis: Tensor) -> tuple[Tensor, Tensor]:
    """xq/xk: B×L×H×D; freqs_cis: L×(D/2) complex64."""
    xq_c = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_c = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    freqs = freqs_cis.unsqueeze(1)
    xq_out = torch.view_as_real(xq_c * freqs).flatten(3)
    xk_out = torch.view_as_real(xk_c * freqs).flatten(3)
    return xq_out.type_as(xq), xk_out.type_as(xk)
