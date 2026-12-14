"""Diagonal input injection — xLLM InputInjection semantics."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class DiagonalInputInjection(nn.Module):
    """h ← exp(−dt·a)·h + dt·(W e)."""

    def __init__(self, model_dim: int) -> None:
        super().__init__()
        self.input_adapter = nn.Linear(model_dim, model_dim, bias=False)
        self.A_log = nn.Parameter(torch.empty(model_dim))
        self.dt_bias = nn.Parameter(torch.empty(model_dim))
        with torch.no_grad():
            self.input_adapter.weight.copy_(torch.eye(model_dim))
            self.A_log.fill_(math.log(1.0))
            # softplus inverse of 1.0
            self.dt_bias.fill_(1.0 + math.log(-math.expm1(-1.0)))

    def forward(self, state: Tensor, input_embeds: Tensor) -> Tensor:
        if input_embeds.dtype != self.input_adapter.weight.dtype:
            raise TypeError("input injection dtype mismatch")
        update = self.input_adapter(input_embeds)
        if update.dtype != state.dtype:
            raise TypeError("injection output/state dtype mismatch")
        dt = F.softplus(self.dt_bias).to(dtype=state.dtype)
        decay_rate = torch.exp(self.A_log).to(dtype=state.dtype)
        decay = torch.exp(-dt * decay_rate)
        return state * decay + dt * update
