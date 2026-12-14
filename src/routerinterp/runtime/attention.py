"""GQA causal softmax attention (eager) — xLLM backend=None path."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from routerinterp.runtime.norms import GroupRMSNorm
from routerinterp.runtime.rope import apply_rotary_embeddings


def repeat_kv(x: Tensor, n_rep: int) -> Tensor:
    if n_rep == 1:
        return x
    # B L H D -> B L (H*n) D
    batch, seq_len, n_kv, head_dim = x.shape
    return (
        x[:, :, :, None, :]
        .expand(batch, seq_len, n_kv, n_rep, head_dim)
        .reshape(batch, seq_len, n_kv * n_rep, head_dim)
    )


class CausalAttention(nn.Module):
    def __init__(
        self,
        *,
        model_dim: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rope_head_dim: int,
        rmsnorm_eps: float,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.rope_head_dim = rope_head_dim
        self.scale = 1.0 / math.sqrt(head_dim)
        self.norm = GroupRMSNorm(model_dim, eps=rmsnorm_eps)
        self.wq = nn.Linear(model_dim, num_heads * head_dim, bias=False)
        self.wk = nn.Linear(model_dim, num_kv_heads * head_dim, bias=False)
        self.wv = nn.Linear(model_dim, num_kv_heads * head_dim, bias=False)
        self.wo = nn.Linear(num_heads * head_dim, model_dim, bias=False)

    def forward(self, x: Tensor, freqs_cis: Tensor) -> Tensor:
        residual = x
        x = self.norm(x)
        bsz, slen, _ = x.shape
        xq = self.wq(x).view(bsz, slen, self.num_heads, self.head_dim)
        xk = self.wk(x).view(bsz, slen, self.num_kv_heads, self.head_dim)
        xv = self.wv(x).view(bsz, slen, self.num_kv_heads, self.head_dim)
        if self.rope_head_dim == self.head_dim:
            xq, xk = apply_rotary_embeddings(xq, xk, freqs_cis)
        else:
            raise NotImplementedError(
                "partial rope_head_dim != head_dim not used for Huginn-500B"
            )
        n_rep = self.num_heads // self.num_kv_heads
        xk = repeat_kv(xk, n_rep)
        xv = repeat_kv(xv, n_rep)
        # B H L D
        xq_t = xq.transpose(1, 2)
        xk_t = xk.transpose(1, 2)
        xv_t = xv.transpose(1, 2)
        scores = torch.matmul(xq_t, xk_t.transpose(-2, -1)) * self.scale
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
        probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(dtype=xq.dtype)
        out = torch.matmul(probs, xv_t)  # B H L D
        out = out.transpose(1, 2).contiguous().view(bsz, slen, -1)
        h = self.wo(out)
        return h + residual
