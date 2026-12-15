"""Locked numerical policy for scientific Huginn execution (ITR-01-R3).

Path C under this policy is the authorized scientific runtime. Historical
comparisons and acceptance criteria remain archived unchanged; this module does
not rewrite prior rulings.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import Tensor

from routerinterp.fidelity.path_switching import apply_computational_path
from routerinterp.models.calib_estimate import PINNED_EXISTING_IMAGE_ID
from routerinterp.runtime.config import HuginnRuntimeConfig
from routerinterp.runtime.flash_backend import require_flash_attention_backend
from routerinterp.runtime.huginn import HuginnMinimal
from routerinterp.runtime.norms import GroupRMSNorm

POLICY_ID = "ITR-01-R3-path-C-locked"
PINNED_TORCH_CUDA = "2.6.0+cu124"
PINNED_GPU = "L40S"
PINNED_IMAGE_ID = PINNED_EXISTING_IMAGE_ID
SCIENTIFIC_BATCH_SIZE = 1
SCIENTIFIC_ROW_INDEX = 0


@dataclass(frozen=True)
class LockedNumericalPolicy:
    """Immutable scientific numerical contract."""

    policy_id: str = POLICY_ID
    path_id: str = "C"
    rmsnorm_affine_gain_mode: str = "kernel_param_dtype"
    attention_backend: str = "sdpa_flash"
    attention_enforcement: str = "SDPBackend.FLASH_ATTENTION_only_fail_closed"
    dtype_name: str = "bfloat16"
    pretrained_weights_bf16: bool = True
    assert_rmsnorm_param_dtype_bf16: bool = True
    torch_cuda_pin: str = PINNED_TORCH_CUDA
    gpu: str = PINNED_GPU
    pinned_image_id: str = PINNED_IMAGE_ID
    scientific_batch_size: int = SCIENTIFIC_BATCH_SIZE
    scientific_row_index: int = SCIENTIFIC_ROW_INDEX
    identical_sequence_geometry_required: bool = True
    identical_recurrent_initialization_required: bool = True
    intervention_batching_allowed: bool = False
    # Blanket flag remains False until T008 expands equivalence. T006 exact
    # agreement covers only the validated configurations below.
    prefix_cache_optimization_allowed: bool = False
    stock_xllm_kernel_equivalence_established: bool = False
    universal_detectable_effect_floor_pp: None = None  # no universal 6% MDE


LOCKED_POLICY = LockedNumericalPolicy()

# T006 Path-C exact H1/H2 revalidation scope (restrict adoption until T008).
PREFIX_CACHE_VALIDATED_CONFIGS: tuple[dict[str, Any], ...] = (
    {
        "kind": "h1_three_layer",
        "completed_recurrences": 4,
        "sequence_lengths": (32, 128, 256),
    },
    {
        "kind": "h2_full_tail",
        "completed_recurrences": 4,
        "sequence_lengths": (32, 128, 256),
    },
)


def locked_policy_dict() -> dict[str, Any]:
    body = asdict(LOCKED_POLICY)
    body["prefix_cache_validated_configs"] = [
        {
            **cfg,
            "sequence_lengths": list(cfg["sequence_lengths"]),
        }
        for cfg in PREFIX_CACHE_VALIDATED_CONFIGS
    ]
    body["prefix_cache_adoption_note"] = (
        "Prefix cache may be used only for validated (kind, completed_recurrences, "
        "seq_len) tuples from T006 until expanded equivalence testing in T008. "
        "The blanket prefix_cache_optimization_allowed flag remains False."
    )
    return body


def bounded_fidelity_claim() -> dict[str, Any]:
    """Explicit claim boundary for runtime documentation / causal protocol."""
    return {
        "claim": (
            "The implementation uses pretrained Huginn weights, "
            "source-verified computational semantics and an FA2-class BF16 "
            "runtime under a fixed numerical policy. Exact equivalence to "
            "stock xLLM CUDA kernels has not been established."
        ),
        "stock_xllm_kernel_equivalence_established": False,
        "batch_geometry_sensitivity": {
            "distinct_from_within_policy_numerical_variability": True,
            "note": (
                "Batch-geometry sensitivity (F6) is a separate Major finding; "
                "do not conflate it with benign numerical variability under "
                "the locked B=1 / row-0 policy."
            ),
        },
        "universal_minimum_detectable_effect_pp": None,
        "forbid_universal_6pct_mde": True,
        "policy_id": POLICY_ID,
    }


def assert_rmsnorm_parameters_bf16(model: HuginnMinimal) -> dict[str, Any]:
    """Require every GroupRMSNorm affine weight to be bfloat16."""
    checked = 0
    for name, module in model.named_modules():
        if not isinstance(module, GroupRMSNorm):
            continue
        if module.weight is None:
            continue
        if module.weight.dtype != torch.bfloat16:
            raise RuntimeError(
                f"RMSNorm parameter {name}.weight dtype "
                f"{module.weight.dtype} != torch.bfloat16"
            )
        checked += 1
    if checked < 1:
        raise RuntimeError("no GroupRMSNorm affine parameters found to assert")
    return {
        "ok": True,
        "n_rmsnorm_affine_params": checked,
        "dtype": "torch.bfloat16",
    }


def apply_locked_path_c(model: HuginnMinimal) -> dict[str, Any]:
    """Configure path C and enforce FLASH + BF16 RMSNorm assertions."""
    switched = apply_computational_path(model, "C")
    flash = require_flash_attention_backend(context="locked_path_C")
    rms = assert_rmsnorm_parameters_bf16(model)
    return {
        "path_switch": switched,
        "flash_backend": flash,
        "rmsnorm_dtype_assertions": rms,
        "policy_id": POLICY_ID,
        "ok": True,
    }


def path_c_runtime_config() -> HuginnRuntimeConfig:
    return HuginnRuntimeConfig(
        rmsnorm_affine_gain_mode="kernel_param_dtype",
        attention_backend="sdpa_flash",
        path_label="C",
    )


class NumericalPolicyMismatchError(ValueError):
    """Raised when a contrast violates the locked numerical / geometry contract."""


def assert_prefix_cache_config_allowed(
    *,
    kind: str,
    completed_recurrences: int,
    seq_len: int,
    context: str = "prefix_cache",
) -> dict[str, Any]:
    """Allow cache only for T006-validated configurations."""
    for cfg in PREFIX_CACHE_VALIDATED_CONFIGS:
        if (
            kind == cfg["kind"]
            and int(completed_recurrences) == int(cfg["completed_recurrences"])
            and int(seq_len) in cfg["sequence_lengths"]
        ):
            return {
                "ok": True,
                "kind": kind,
                "completed_recurrences": completed_recurrences,
                "seq_len": seq_len,
                "validated": True,
                "policy_id": POLICY_ID,
            }
    raise NumericalPolicyMismatchError(
        f"{context}: prefix-cache config kind={kind!r} "
        f"completed_recurrences={completed_recurrences} seq_len={seq_len} "
        f"is outside T006-validated set; await T008 expanded equivalence"
    )


def _batch_size(tokens: Tensor) -> int:
    if tokens.ndim < 1:
        raise NumericalPolicyMismatchError(f"tokens rank {tokens.ndim} invalid")
    return int(tokens.shape[0])


def assert_scientific_batch_geometry(
    tokens: Tensor,
    *,
    expected_batch: int = SCIENTIFIC_BATCH_SIZE,
    expected_row: int = SCIENTIFIC_ROW_INDEX,
    context: str = "scientific",
) -> dict[str, Any]:
    """Reject non-B=1 scientific forwards and non-row-0 extraction."""
    b = _batch_size(tokens)
    if b != expected_batch:
        raise NumericalPolicyMismatchError(
            f"{context}: batch shape {b} != locked scientific batch "
            f"{expected_batch} (policy {POLICY_ID})"
        )
    if expected_row != 0 and expected_batch == 1:
        raise NumericalPolicyMismatchError(
            f"{context}: row position {expected_row} invalid for B=1"
        )
    if expected_row < 0 or expected_row >= b:
        raise NumericalPolicyMismatchError(
            f"{context}: row position {expected_row} out of range for batch {b}"
        )
    return {
        "ok": True,
        "batch_size": b,
        "row_index": expected_row,
        "policy_id": POLICY_ID,
    }


def assert_matched_contrast_geometry(
    *,
    tokens_a: Tensor,
    tokens_b: Tensor,
    policy_a: dict[str, Any] | LockedNumericalPolicy | None = None,
    policy_b: dict[str, Any] | LockedNumericalPolicy | None = None,
    row_a: int = SCIENTIFIC_ROW_INDEX,
    row_b: int = SCIENTIFIC_ROW_INDEX,
    context: str = "contrast",
) -> dict[str, Any]:
    """Reject contrasts with mismatched batch shapes, rows, or numerical policies."""
    ba = _batch_size(tokens_a)
    bb = _batch_size(tokens_b)
    if ba != bb:
        raise NumericalPolicyMismatchError(
            f"{context}: mismatched batch shapes {ba} vs {bb}"
        )
    if row_a != row_b:
        raise NumericalPolicyMismatchError(
            f"{context}: mismatched row positions {row_a} vs {row_b}"
        )
    if row_a < 0 or row_a >= ba or row_b < 0 or row_b >= bb:
        raise NumericalPolicyMismatchError(
            f"{context}: row out of range (row_a={row_a}, row_b={row_b}, B={ba})"
        )

    def _norm(p: dict[str, Any] | LockedNumericalPolicy | None) -> dict[str, Any]:
        if p is None:
            return locked_policy_dict()
        if isinstance(p, LockedNumericalPolicy):
            return asdict(p)
        return dict(p)

    pa = _norm(policy_a)
    pb = _norm(policy_b)
    keys = (
        "path_id",
        "rmsnorm_affine_gain_mode",
        "attention_backend",
        "dtype_name",
        "torch_cuda_pin",
        "gpu",
        "scientific_batch_size",
        "scientific_row_index",
    )
    for key in keys:
        if pa.get(key) != pb.get(key):
            raise NumericalPolicyMismatchError(
                f"{context}: numerical policy mismatch on {key}: "
                f"{pa.get(key)!r} vs {pb.get(key)!r}"
            )
    return {
        "ok": True,
        "batch_size": ba,
        "row_index": row_a,
        "policy_keys_checked": list(keys),
        "policy_id": POLICY_ID,
    }


def assert_optimizations_disabled(
    *,
    intervention_batching: bool = False,
    prefix_cache: bool = False,
    context: str = "locked_runtime",
) -> dict[str, Any]:
    """Enforce optimization gates under the locked numerical policy.

    Intervention batching remains forbidden. Blanket prefix-cache remains
    disabled; use ``assert_prefix_cache_config_allowed`` for T006-validated
    configurations only until T008.
    """
    if intervention_batching:
        raise NumericalPolicyMismatchError(
            f"{context}: intervention batching is forbidden until validated "
            f"against locked policy {POLICY_ID}"
        )
    if prefix_cache and not LOCKED_POLICY.prefix_cache_optimization_allowed:
        raise NumericalPolicyMismatchError(
            f"{context}: blanket prefix-cache optimization is disabled; "
            f"restrict to T006-validated configs via "
            f"assert_prefix_cache_config_allowed (policy {POLICY_ID})"
        )
    return {
        "ok": True,
        "intervention_batching_allowed": False,
        "prefix_cache_optimization_allowed": (
            LOCKED_POLICY.prefix_cache_optimization_allowed
        ),
        "prefix_cache_validated_configs": [
            {
                **cfg,
                "sequence_lengths": list(cfg["sequence_lengths"]),
            }
            for cfg in PREFIX_CACHE_VALIDATED_CONFIGS
        ],
        "policy_id": POLICY_ID,
    }
