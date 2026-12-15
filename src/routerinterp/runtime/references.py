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
    """Kernel-semantics GroupRMSNorm (num_groups=1).

    Independently derived from pinned xLLM CUDA path
    (``xllm/modules/rms_norm.py`` + ``group_rms_norm_kernel.cu``):
    gain is ``float(bf16(γ) + 1)`` when γ is bf16 — i.e. ``(γ + 1)`` in the
    parameter dtype, then upcast — not ``1 + float(γ)``.
    """
    x_f = x.to(dtype=torch.float32)
    inv = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    # Match CUDA: weight = self.weight + 1.0 (param dtype), then float(weight).
    gain = (gamma + 1.0).to(dtype=torch.float32)
    y = x_f * inv * gain
    return y.to(dtype=x.dtype)


def ref_rmsnorm_affine_legacy_fp32_gain(
    x: Tensor,
    gamma: Tensor,
    *,
    eps: float = 1e-6,
) -> Tensor:
    """Pre-ITR-01-R1 reference: ``1 + γ`` entirely in fp32 (comparison only)."""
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
    identical_batch_init: bool = False,
) -> Tensor:
    """Closed-form `_hashed_normal_state` (eval); batch_term = b * 0.037719.

    Independent vectorized construction (does not call runtime.huginn).
    When ``identical_batch_init`` is True, every row uses batch_term 0
    (required for B=1 vs B=2 benign-floor comparisons).
    """
    device_t = torch.device(device)
    scale = math.sqrt(2.0 / model_dim)
    if identical_batch_init:
        batch_term = torch.zeros(batch_size, 1, 1, device=device_t, dtype=torch.float32)
    else:
        batch_term = (
            torch.arange(batch_size, device=device_t, dtype=torch.float32).view(
                -1, 1, 1
            )
            * 0.037719
        )
    dim = torch.arange(model_dim, device=device_t, dtype=torch.float32).view(1, 1, -1)
    pos = torch.arange(
        cache_len, cache_len + seq_len, device=device_t, dtype=torch.float32
    ).view(1, -1, 1)
    arg = 0.013579 * dim + 0.021713 * pos + batch_term + 0.123457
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


def ref_repeat_kv(x: Tensor, n_rep: int) -> Tensor:
    """Expand KV heads for GQA (B L H_kv D → B L H_q D)."""
    if n_rep == 1:
        return x
    batch, seq_len, n_kv, head_dim = x.shape
    return (
        x[:, :, :, None, :]
        .expand(batch, seq_len, n_kv, n_rep, head_dim)
        .reshape(batch, seq_len, n_kv * n_rep, head_dim)
    )


def _attn_qkv_rope(
    x: Tensor,
    *,
    norm_gamma: Tensor,
    wq: Tensor,
    wk: Tensor,
    wv: Tensor,
    freqs_cis: Tensor,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rmsnorm_eps: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor, float]:
    residual = x
    x = ref_rmsnorm_affine(x, norm_gamma, eps=rmsnorm_eps)
    bsz, slen, _ = x.shape
    xq = torch.nn.functional.linear(x, wq).view(bsz, slen, num_heads, head_dim)
    xk = torch.nn.functional.linear(x, wk).view(bsz, slen, num_kv_heads, head_dim)
    xv = torch.nn.functional.linear(x, wv).view(bsz, slen, num_kv_heads, head_dim)
    xq, xk = ref_apply_rope(xq, xk, freqs_cis)
    n_rep = num_heads // num_kv_heads
    xk = ref_repeat_kv(xk, n_rep)
    xv = ref_repeat_kv(xv, n_rep)
    scale = 1.0 / math.sqrt(head_dim)
    return residual, xq, xk, xv, scale


def ref_causal_attention(
    x: Tensor,
    *,
    norm_gamma: Tensor,
    wq: Tensor,
    wk: Tensor,
    wv: Tensor,
    wo: Tensor,
    freqs_cis: Tensor,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rmsnorm_eps: float = 1e-6,
) -> Tensor:
    """Eager GQA causal attention with pre-norm residual (source-faithful)."""
    residual, xq, xk, xv, scale = _attn_qkv_rope(
        x,
        norm_gamma=norm_gamma,
        wq=wq,
        wk=wk,
        wv=wv,
        freqs_cis=freqs_cis,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        rmsnorm_eps=rmsnorm_eps,
    )
    bsz, slen, _, _ = xq.shape
    xq_t = xq.transpose(1, 2)
    xk_t = xk.transpose(1, 2)
    xv_t = xv.transpose(1, 2)
    scores = torch.matmul(xq_t, xk_t.transpose(-2, -1)) * scale
    mask = torch.triu(
        torch.full(
            (slen, slen),
            float("-inf"),
            device=x.device,
            dtype=scores.dtype,
        ),
        diagonal=1,
    )
    scores = scores + mask
    probs = torch.nn.functional.softmax(scores, dim=-1, dtype=torch.float32).to(
        dtype=xq.dtype
    )
    out = torch.matmul(probs, xv_t)
    out = out.transpose(1, 2).contiguous().view(bsz, slen, -1)
    return torch.nn.functional.linear(out, wo) + residual


def ref_causal_attention_sdpa_flash(
    x: Tensor,
    *,
    norm_gamma: Tensor,
    wq: Tensor,
    wk: Tensor,
    wv: Tensor,
    wo: Tensor,
    freqs_cis: Tensor,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rmsnorm_eps: float = 1e-6,
) -> Tensor:
    """Path-D attention: SDPA FLASH_ATTENTION via references.py (not CausalAttention).

    Independent call site from path C's ``runtime.attention.CausalAttention``.
    Fail-closed if FLASH_ATTENTION is unavailable. No FA3.
    """
    from routerinterp.runtime.flash_backend import (
        require_flash_attention_backend,
        sdpa_flash_context,
    )

    require_flash_attention_backend(context="path_D_ref_causal_attention_sdpa_flash")
    residual, xq, xk, xv, scale = _attn_qkv_rope(
        x,
        norm_gamma=norm_gamma,
        wq=wq,
        wk=wk,
        wv=wv,
        freqs_cis=freqs_cis,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        rmsnorm_eps=rmsnorm_eps,
    )
    bsz, slen, _, _ = xq.shape
    xq_t = xq.transpose(1, 2)
    xk_t = xk.transpose(1, 2)
    xv_t = xv.transpose(1, 2)
    with sdpa_flash_context():
        out = torch.nn.functional.scaled_dot_product_attention(
            xq_t,
            xk_t,
            xv_t,
            attn_mask=None,
            dropout_p=0.0,
            is_causal=True,
            scale=scale,
        )
    out = out.transpose(1, 2).contiguous().view(bsz, slen, -1)
    return torch.nn.functional.linear(out, wo) + residual


def ref_moe_block(
    x: Tensor,
    *,
    norm_gamma: Tensor,
    router_weight: Tensor,
    expert_w1: Tensor,
    expert_w2: Tensor,
    expert_w3: Tensor,
    num_experts: int,
    topk: int,
    expert_inter_dim: int,
    model_dim: int,
    rmsnorm_eps: float = 1e-6,
    fixed_indices: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Pre-norm MoE: route + sequential SwiGLU experts + score-weighted residual.

    Returns ``(out, scores, indices, router_logits)``.
    """
    residual = x
    x = ref_rmsnorm_affine(x, norm_gamma, eps=rmsnorm_eps)
    bsz, slen, dim = x.shape
    scores, indices, logits = ref_topk_sigmoid_route(x, router_weight, topk=topk)
    if fixed_indices is not None:
        indices = fixed_indices.to(device=x.device, dtype=torch.long)
        # Recompute + renormalize scores for frozen identities (Appendix C).
        probs = torch.sigmoid(logits)
        gathered = torch.gather(probs, dim=-1, index=indices)
        if topk > 1:
            gathered = gathered / gathered.sum(dim=-1, keepdim=True)
        scores = gathered.to(dtype=x.dtype)
    flat = x.reshape(bsz * slen, dim)
    indices_flat = indices.reshape(-1)
    sorted_indices = torch.argsort(indices_flat, stable=True)
    permute_indices = sorted_indices // topk
    tokens_per_expert = torch.bincount(indices_flat, minlength=num_experts)
    group_sizes = tokens_per_expert.tolist()
    permuted = flat.index_select(0, permute_indices)
    w1 = expert_w1.view(num_experts, expert_inter_dim, model_dim)
    w2 = expert_w2.view(num_experts, model_dim, expert_inter_dim)
    w3 = expert_w3.view(num_experts, expert_inter_dim, model_dim)
    outs: list[Tensor] = []
    offset = 0
    for expert_id, size in enumerate(group_sizes):
        if size == 0:
            continue
        chunk = permuted[offset : offset + size]
        offset += size
        outs.append(
            ref_swiglu_expert(chunk, w1[expert_id], w2[expert_id], w3[expert_id])
        )
    y = torch.cat(outs, dim=0) if outs else permuted
    inverse = torch.argsort(sorted_indices, stable=True)
    y = y.index_select(0, inverse)
    y = (y.view(bsz, slen, topk, dim) * scores.unsqueeze(-1)).sum(dim=2)
    return y + residual, scores, indices, logits


def ref_transformer_moe_block(
    x: Tensor,
    *,
    attn_norm_gamma: Tensor,
    wq: Tensor,
    wk: Tensor,
    wv: Tensor,
    wo: Tensor,
    moe_norm_gamma: Tensor,
    router_weight: Tensor,
    expert_w1: Tensor,
    expert_w2: Tensor,
    expert_w3: Tensor,
    freqs_cis: Tensor,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    num_experts: int,
    topk: int,
    expert_inter_dim: int,
    model_dim: int,
    rmsnorm_eps: float = 1e-6,
    fixed_indices: Tensor | None = None,
    attention_backend: str = "eager",
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Attention then MoE; returns ``(hidden, scores, indices, router_logits)``.

    ``attention_backend="sdpa_flash"`` uses the path-D independent FLASH call
    site (``ref_causal_attention_sdpa_flash``), not path C's CausalAttention.
    """
    attn_fn = (
        ref_causal_attention_sdpa_flash
        if attention_backend == "sdpa_flash"
        else ref_causal_attention
    )
    y = attn_fn(
        x,
        norm_gamma=attn_norm_gamma,
        wq=wq,
        wk=wk,
        wv=wv,
        wo=wo,
        freqs_cis=freqs_cis,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        rmsnorm_eps=rmsnorm_eps,
    )
    return ref_moe_block(
        y,
        norm_gamma=moe_norm_gamma,
        router_weight=router_weight,
        expert_w1=expert_w1,
        expert_w2=expert_w2,
        expert_w3=expert_w3,
        num_experts=num_experts,
        topk=topk,
        expert_inter_dim=expert_inter_dim,
        model_dim=model_dim,
        rmsnorm_eps=rmsnorm_eps,
        fixed_indices=fixed_indices,
    )
