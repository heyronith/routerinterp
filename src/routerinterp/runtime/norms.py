"""Pure-PyTorch Group RMSNorm matching xLLM affine (γ + 1)."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class GroupRMSNorm(nn.Module):
    """y = x / sqrt(mean(x²)+eps) * (1+γ); num_groups=1 for Huginn."""

    def __init__(
        self,
        num_features: int,
        *,
        num_groups: int = 1,
        eps: float = 1e-6,
        elementwise_affine: bool = True,
    ) -> None:
        super().__init__()
        if num_features % num_groups != 0:
            raise ValueError("num_features must be divisible by num_groups")
        self.num_features = num_features
        self.num_groups = num_groups
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        if elementwise_affine:
            self.weight = nn.Parameter(torch.zeros(num_features))
        else:
            self.register_parameter("weight", None)

    def forward(self, x: Tensor) -> Tensor:
        # x: … × D
        orig_dtype = x.dtype
        x_f = x.float()
        if self.num_groups == 1:
            var = x_f.pow(2).mean(dim=-1, keepdim=True)
            y = x_f * torch.rsqrt(var + self.eps)
        else:
            bshape = x_f.shape[:-1]
            x_g = x_f.view(*bshape, self.num_groups, -1)
            var = x_g.pow(2).mean(dim=-1, keepdim=True)
            y = (x_g * torch.rsqrt(var + self.eps)).view_as(x_f)
        if self.elementwise_affine:
            scale = (1.0 + self.weight.float()).to(dtype=y.dtype)
            y = y * scale
        return y.to(dtype=orig_dtype)
