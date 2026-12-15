"""Pure-PyTorch Group RMSNorm matching xLLM CUDA affine gain semantics.

ITR-01-F1: stock xLLM evaluates ``weight + 1.0`` in the parameter dtype (bf16
under native inference) before the CUDA kernel multiplies ``x * rstd *
float(γ_bf16)``. The legacy path added ``1.0`` after promoting γ to fp32.
"""

from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor, nn

AffineGainMode = Literal["kernel_param_dtype", "legacy_fp32_gain"]


def rmsnorm_affine_gain(
    weight: Tensor,
    *,
    mode: AffineGainMode = "kernel_param_dtype",
) -> Tensor:
    """Return fp32 gain tensor matching the selected semantics."""
    if mode == "legacy_fp32_gain":
        # Pre-ITR-01-R1: 1 + γ computed entirely in fp32.
        return 1.0 + weight.float()
    if mode == "kernel_param_dtype":
        # xLLM: (weight + 1.0) in parameter dtype, then upcast for the kernel.
        return (weight + 1.0).float()
    raise ValueError(f"unknown affine gain mode: {mode!r}")


class GroupRMSNorm(nn.Module):
    """y = x / sqrt(mean(x²)+eps) * (1+γ); num_groups=1 for Huginn.

    Default gain mode is ``kernel_param_dtype`` (ITR-01-F1 corrected).
    """

    def __init__(
        self,
        num_features: int,
        *,
        num_groups: int = 1,
        eps: float = 1e-6,
        elementwise_affine: bool = True,
        affine_gain_mode: AffineGainMode = "kernel_param_dtype",
    ) -> None:
        super().__init__()
        if num_features % num_groups != 0:
            raise ValueError("num_features must be divisible by num_groups")
        self.num_features = num_features
        self.num_groups = num_groups
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        self.affine_gain_mode: AffineGainMode = affine_gain_mode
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
            assert self.weight is not None
            scale = rmsnorm_affine_gain(self.weight, mode=self.affine_gain_mode).to(
                dtype=y.dtype
            )
            y = y * scale
        return y.to(dtype=orig_dtype)


class GroupRMSNormLegacyFp32Gain(GroupRMSNorm):
    """Explicit pre-ITR-01-R1 comparison path (fp32 ``1+γ``).

    Identified as path A / old-runtime RMSNorm for differential studies.
    Do not use for new scientific data after ITR-01-R1.
    """

    def __init__(
        self,
        num_features: int,
        *,
        num_groups: int = 1,
        eps: float = 1e-6,
        elementwise_affine: bool = True,
    ) -> None:
        super().__init__(
            num_features,
            num_groups=num_groups,
            eps=eps,
            elementwise_affine=elementwise_affine,
            affine_gain_mode="legacy_fp32_gain",
        )
