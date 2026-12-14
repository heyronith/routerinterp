"""Checkpoint loading helpers — strict key map (no silent remapping)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from routerinterp.runtime.huginn import HuginnMinimal


# Expected key prefixes for Huginn-500B TP=1 artifacts (verified from Hub index).
EXPECTED_KEY_PREFIXES = (
    "embed.weight",
    "layers.",
    "input_injection.",
    "output.final_norm.weight",
    "output.output.weight",
)


def remap_output_keys(state: dict[str, Any]) -> dict[str, Any]:
    """Map artifact ``output.*`` names onto ``HuginnMinimal`` module names.

    Artifact: ``output.final_norm.weight``, ``output.output.weight``
    Module:   ``final_norm.weight``, ``output.weight``
    """
    out: dict[str, Any] = {}
    for key, value in state.items():
        if key == "output.final_norm.weight":
            out["final_norm.weight"] = value
        elif key == "output.output.weight":
            out["output.weight"] = value
        elif key.startswith("output."):
            raise KeyError(f"unexpected output key: {key}")
        else:
            out[key] = value
    return out


def load_state_dict_strict(
    model: HuginnMinimal,
    state: dict[str, Any],
    *,
    apply_output_remap: bool = True,
) -> nn.modules.module._IncompatibleKeys:
    mapped = remap_output_keys(state) if apply_output_remap else state
    return model.load_state_dict(mapped, strict=True)


def load_safetensors_file(path: Path | str) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    return load_file(str(path))
