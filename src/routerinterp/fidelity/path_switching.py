"""In-place computational path switching without redundant weight copies.

ITR-01-R2: a single pretrained allocation serves paths A–C by mutating
RMSNorm gain mode and attention backend. Path D reuses the same storage via
``weight_pack_from_module_state(..., share_storage=True)``.

Three bf16 copies of Huginn-500B (~17.5 GiB each) exceed L40S 48 GiB; a single
allocation is therefore mandatory for production.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import torch

from routerinterp.fidelity.differential_study import PATHS, path_runtime_config
from routerinterp.fidelity.independent_forward import (
    IndependentWeightPack,
    weight_pack_from_module_state,
    weights_share_storage,
)
from routerinterp.runtime.attention import CausalAttention
from routerinterp.runtime.huginn import HuginnMinimal
from routerinterp.runtime.norms import GroupRMSNorm

HUGINN_500B_PARAM_COUNT = 8_783_251_968
BF16_BYTES_PER_PARAM = 2
SINGLE_ALLOC_GIB = (HUGINN_500B_PARAM_COUNT * BF16_BYTES_PER_PARAM) / (1024**3)
L40S_MEMORY_GIB = 48.0


def apply_computational_path(model: HuginnMinimal, path_id: str) -> dict[str, Any]:
    """Configure path A/B/C in place (no parameter clone)."""
    if path_id not in {"A", "B", "C"}:
        raise ValueError(f"in-place path switching supports A/B/C only; got {path_id}")
    path = next(p for p in PATHS if p.path_id == path_id)
    cfg = path_runtime_config(path)
    n_norm = 0
    n_attn = 0
    for module in model.modules():
        if isinstance(module, GroupRMSNorm):
            module.affine_gain_mode = cfg.rmsnorm_affine_gain_mode
            n_norm += 1
        if isinstance(module, CausalAttention):
            module.attention_backend = cfg.attention_backend
            n_attn += 1
    # Refresh frozen cfg metadata so cfg and live modules stay consistent
    # after in-place Path-C switching (T008-A).
    prior_label = getattr(model.cfg, "path_label", None)
    model.cfg = replace(
        model.cfg,
        path_label=path_id,  # type: ignore[arg-type]
        rmsnorm_affine_gain_mode=cfg.rmsnorm_affine_gain_mode,
        attention_backend=cfg.attention_backend,
    )
    return {
        "path_id": path_id,
        "rmsnorm_affine_gain_mode": cfg.rmsnorm_affine_gain_mode,
        "attention_backend": cfg.attention_backend,
        "n_rmsnorm_modules": n_norm,
        "n_attention_modules": n_attn,
        "weights_copied": False,
        "cfg_metadata_refreshed": True,
        "prior_path_label": prior_label,
        "cfg_path_label": model.cfg.path_label,
        "cfg_attention_backend": model.cfg.attention_backend,
        "cfg_rmsnorm_affine_gain_mode": model.cfg.rmsnorm_affine_gain_mode,
    }


def shared_weight_pack(model: HuginnMinimal) -> IndependentWeightPack:
    """Path-D pack viewing the same parameter storage (no clone)."""
    return weight_pack_from_module_state(
        model.state_dict(), model.cfg, share_storage=True
    )


def verify_path_d_shares_storage(
    model: HuginnMinimal, pack: IndependentWeightPack
) -> bool:
    embed = model.state_dict().get("embed.weight")
    if embed is None or not hasattr(pack, "embed"):
        return False
    return weights_share_storage(embed, pack.embed)


def peak_memory_feasibility_report(
    *,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Document why redundant GPU copies are infeasible on L40S."""
    triple = SINGLE_ALLOC_GIB * 3.0
    allocated = None
    reserved = None
    if device is not None and device.type == "cuda" and torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated(device) / (1024**3)
        reserved = torch.cuda.memory_reserved(device) / (1024**3)
    return {
        "param_count": HUGINN_500B_PARAM_COUNT,
        "single_allocation_bf16_gib": SINGLE_ALLOC_GIB,
        "three_copies_bf16_gib": triple,
        "l40s_memory_gib": L40S_MEMORY_GIB,
        "three_copies_exceed_l40s": triple > L40S_MEMORY_GIB,
        "strategy": "single_allocation_in_place_path_switching",
        "path_d_share_storage": True,
        "observed_cuda_allocated_gib": allocated,
        "observed_cuda_reserved_gib": reserved,
        "single_allocation_required": True,
        "ok": True,
    }
