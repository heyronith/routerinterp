"""Tiny random-weight Huginn fixtures for local tests (not pretrained fidelity)."""

from __future__ import annotations

import torch

from routerinterp.runtime.config import HuginnRuntimeConfig, tiny_fixture_config
from routerinterp.runtime.huginn import HuginnMinimal


def build_tiny_huginn(
    *,
    seed: int = 0,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
    cfg: HuginnRuntimeConfig | None = None,
) -> HuginnMinimal:
    cfg = cfg or tiny_fixture_config()
    cfg.validate()
    torch.manual_seed(seed)
    model = HuginnMinimal(cfg)
    model.to(device=device, dtype=dtype)
    model.eval()
    return model


def expected_logical_layers(cfg: HuginnRuntimeConfig) -> int:
    return (
        cfg.huginn_prelude_layers
        + cfg.huginn_recurrent_layers * cfg.loop_times
        + cfg.huginn_coda_layers
    )
