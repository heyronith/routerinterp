"""Rotary embeddings — port of xLLM RotaryEmbedding semantics."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class RotaryEmbedding(nn.Module):
    def __init__(self, embed_dim: int, max_positions: int, base: float) -> None:
        super().__init__()
        if embed_dim % 2 != 0:
            raise ValueError("embed_dim must be even")
        self.embed_dim = embed_dim
        self.max_positions = max_positions
        self.base = base
        self.register_buffer("freqs_cis", torch.empty(0), persistent=False)

    def _precompute(self, max_positions: int, device: torch.device) -> Tensor:
        freqs = torch.tensor(
            [self.base ** (j / self.embed_dim) for j in range(0, self.embed_dim, 2)],
            dtype=torch.float32,
            device=device,
        )
        freqs = 1.0 / freqs
        t = torch.arange(max_positions, dtype=torch.float32, device=device)
        angles = torch.outer(t, freqs)
        return torch.polar(torch.ones_like(angles), angles)

    def get_freqs_cis(self, start: int, end: int, device: torch.device) -> Tensor:
        if self.freqs_cis.numel() == 0 or end > self.freqs_cis.shape[0]:
            n = max(end, self.max_positions)
            self.freqs_cis = self._precompute(n, device)
            self.max_positions = n
        return self.freqs_cis[start:end]


def apply_rotary_embeddings(
    xq: Tensor,
    xk: Tensor,
    freqs_cis: Tensor,
) -> tuple[Tensor, Tensor]:
    """xq/xk: B×L×H×D; freqs_cis: L×(D/2) complex64."""
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    freqs = freqs_cis.unsqueeze(1)  # L×1×D/2
    xq_out = torch.view_as_real(xq_ * freqs).flatten(3)
    xk_out = torch.view_as_real(xk_ * freqs).flatten(3)
    return xq_out.type_as(xq), xk_out.type_as(xk)
