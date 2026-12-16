"""Matched geometry / policy / window enforcement for causal packs (T007-R2)."""

from __future__ import annotations

from typing import Any, Literal

import torch
from torch import Tensor

from routerinterp.architecture.mapping import (
    END_OF_CORE_PHYSICAL_LAYER,
    PRIMARY_ROUTING_MEASUREMENT_LAYERS,
)
from routerinterp.fidelity.numerical_policy import (
    LOCKED_POLICY,
    PINNED_TORCH_CUDA,
    POLICY_ID,
    NumericalPolicyMismatchError,
    assert_matched_contrast_geometry,
    assert_optimizations_disabled,
    assert_scientific_batch_geometry,
    locked_policy_dict,
)
from routerinterp.runtime.attention import CausalAttention
from routerinterp.runtime.huginn import HuginnMinimal, hashed_normal_state
from routerinterp.runtime.norms import GroupRMSNorm

RuntimeMode = Literal["cpu_fixture", "pretrained_path_c"]


def is_cpu_fixture_model(model: HuginnMinimal) -> bool:
    """Tiny random-weight fixtures are explicitly not Path-C pretrained runs."""
    cfg = model.cfg
    return not (
        cfg.num_layers == 28
        and cfg.model_dim == 1536
        and cfg.huginn_prelude_layers == 8
        and cfg.huginn_recurrent_layers == 12
        and cfg.huginn_coda_layers == 8
    )


def inspect_actual_module_settings(model: HuginnMinimal) -> dict[str, Any]:
    """Read attention / RMSNorm settings from live modules (not just cfg)."""
    attn_backends: list[str] = []
    rms_modes: list[str] = []
    for module in model.modules():
        if isinstance(module, CausalAttention):
            attn_backends.append(str(module.attention_backend))
        if isinstance(module, GroupRMSNorm) and module.weight is not None:
            rms_modes.append(str(module.affine_gain_mode))
    unique_attn = sorted(set(attn_backends))
    unique_rms = sorted(set(rms_modes))
    return {
        "n_attention_modules": len(attn_backends),
        "n_rmsnorm_affine_modules": len(rms_modes),
        "attention_backends": unique_attn,
        "rmsnorm_affine_gain_modes": unique_rms,
        "cfg_attention_backend": model.cfg.attention_backend,
        "cfg_rmsnorm_affine_gain_mode": model.cfg.rmsnorm_affine_gain_mode,
        "cfg_path_label": getattr(model.cfg, "path_label", None),
    }


def assert_cfg_matches_actual_modules(model: HuginnMinimal) -> dict[str, Any]:
    """Reject discrepancies between model.cfg metadata and live modules."""
    inspected = inspect_actual_module_settings(model)
    if inspected["n_attention_modules"] < 1:
        raise NumericalPolicyMismatchError("no CausalAttention modules found")
    if inspected["n_rmsnorm_affine_modules"] < 1:
        raise NumericalPolicyMismatchError("no GroupRMSNorm affine modules found")
    cfg_attn = str(model.cfg.attention_backend)
    cfg_rms = str(model.cfg.rmsnorm_affine_gain_mode)
    if inspected["attention_backends"] != [cfg_attn]:
        raise NumericalPolicyMismatchError(
            f"attention backend discrepancy: cfg={cfg_attn!r} "
            f"modules={inspected['attention_backends']!r}"
        )
    if inspected["rmsnorm_affine_gain_modes"] != [cfg_rms]:
        raise NumericalPolicyMismatchError(
            f"rmsnorm affine_gain_mode discrepancy: cfg={cfg_rms!r} "
            f"modules={inspected['rmsnorm_affine_gain_modes']!r}"
        )
    return {"ok": True, **inspected}


def inspect_parameter_dtypes(model: HuginnMinimal) -> dict[str, Any]:
    """Summarize floating-parameter dtypes on the live module."""
    counts: dict[str, int] = {}
    rmsnorm_non_bf16: list[str] = []
    for name, module in model.named_modules():
        if isinstance(module, GroupRMSNorm) and module.weight is not None:
            dt = str(module.weight.dtype).replace("torch.", "")
            if module.weight.dtype != torch.bfloat16:
                rmsnorm_non_bf16.append(f"{name}.weight:{dt}")
        for pname, param in module.named_parameters(recurse=False):
            if not param.is_floating_point():
                continue
            key = str(param.dtype).replace("torch.", "")
            counts[key] = counts.get(key, 0) + 1
    return {
        "floating_dtype_counts": counts,
        "rmsnorm_non_bf16": rmsnorm_non_bf16,
        "all_rmsnorm_affine_bf16": len(rmsnorm_non_bf16) == 0,
    }


def assert_pretrained_bf16_placement(model: HuginnMinimal) -> dict[str, Any]:
    """Require BF16 placement for pretrained Path-C parameters."""
    dtype_info = inspect_parameter_dtypes(model)
    if not dtype_info["all_rmsnorm_affine_bf16"]:
        raise NumericalPolicyMismatchError(
            "pretrained Path-C requires BF16 GroupRMSNorm affine weights; "
            f"found {dtype_info['rmsnorm_non_bf16'][:5]}"
        )
    counts = dtype_info["floating_dtype_counts"]
    if "bfloat16" not in counts:
        raise NumericalPolicyMismatchError(
            "pretrained Path-C requires bfloat16 floating parameters"
        )
    non_bf16 = {k: v for k, v in counts.items() if k != "bfloat16"}
    if non_bf16:
        raise NumericalPolicyMismatchError(
            f"pretrained Path-C forbids non-BF16 floating params: {non_bf16}"
        )
    return {"ok": True, **dtype_info}


def assert_runtime_version_pin(
    *,
    require_cuda_build: bool = False,
    require_exact_match: bool | None = None,
) -> dict[str, Any]:
    """Require the locked torch version pin for pretrained causal work.

    Production Path-C (``require_cuda_build=True``) demands the exact pinned
    string ``2.6.0+cu124`` (T008-A-R1). CPU fixtures may match the version
    prefix only when exact match is not required.
    """
    ver = str(torch.__version__)
    pinned = PINNED_TORCH_CUDA
    pinned_prefix = pinned.split("+")[0]
    exact = (
        bool(require_cuda_build)
        if require_exact_match is None
        else bool(require_exact_match)
    )
    if require_cuda_build and "+cu" not in ver:
        raise NumericalPolicyMismatchError(
            f"pretrained Path-C expects CUDA torch build {pinned!r}, got {ver!r}"
        )
    if exact:
        if ver != pinned:
            raise NumericalPolicyMismatchError(
                f"torch version {ver!r} does not exactly match pinned {pinned!r}"
            )
    elif not (ver == pinned or ver.startswith(pinned_prefix)):
        raise NumericalPolicyMismatchError(
            f"torch version {ver!r} does not match locked pin {pinned!r}"
        )
    return {
        "ok": True,
        "torch_version": ver,
        "pinned_torch_cuda": pinned,
        "matched_prefix": pinned_prefix,
        "require_cuda_build": require_cuda_build,
        "require_exact_match": exact,
        "exact_match": ver == pinned,
    }


def assert_checkpoint_provenance(
    provenance: dict[str, Any] | None,
    *,
    expected_manifest_sha256: str | None = None,
    expected_checkpoint_id: str | None = None,
    expected_hub_revision: str | None = None,
) -> dict[str, Any]:
    """Require checkpoint provenance for pretrained causal executions."""
    if provenance is None:
        raise NumericalPolicyMismatchError(
            "pretrained causal execution requires checkpoint provenance "
            "(manifest_sha256 / checkpoint_id); attach via load_meta"
        )
    manifest = provenance.get("manifest_sha256")
    ckpt = provenance.get("checkpoint_id")
    if not isinstance(manifest, str) or len(manifest) != 64:
        raise NumericalPolicyMismatchError(
            "provenance.manifest_sha256 must be a 64-char hex digest"
        )
    if not isinstance(ckpt, str) or not ckpt:
        raise NumericalPolicyMismatchError(
            "provenance.checkpoint_id must be a non-empty string"
        )
    if expected_manifest_sha256 is not None and manifest != expected_manifest_sha256:
        raise NumericalPolicyMismatchError(
            f"manifest_sha256 {manifest!r} != expected {expected_manifest_sha256!r}"
        )
    if expected_checkpoint_id is not None and ckpt != expected_checkpoint_id:
        raise NumericalPolicyMismatchError(
            f"checkpoint_id {ckpt!r} != expected {expected_checkpoint_id!r}"
        )
    hub_rev = provenance.get("hub_revision")
    if expected_hub_revision is not None:
        if hub_rev is not None and hub_rev != expected_hub_revision:
            raise NumericalPolicyMismatchError(
                f"hub_revision {hub_rev!r} != expected {expected_hub_revision!r}"
            )
    return {
        "ok": True,
        "manifest_sha256": manifest,
        "checkpoint_id": ckpt,
        "hub_revision": hub_rev,
        "keys_present": sorted(provenance.keys()),
        "pins_enforced": bool(
            expected_manifest_sha256 or expected_checkpoint_id or expected_hub_revision
        ),
    }


def resolve_load_provenance(
    model: HuginnMinimal,
    load_meta: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Prefer explicit load_meta; else model.load_meta / _load_provenance."""
    if load_meta is not None:
        return load_meta
    for attr in ("load_meta", "_load_provenance", "checkpoint_provenance"):
        value = getattr(model, attr, None)
        if isinstance(value, dict):
            return value
    return None


def assert_causal_runtime_policy(
    model: HuginnMinimal,
    *,
    allow_cpu_fixture: bool = True,
    load_meta: dict[str, Any] | None = None,
    require_cuda_torch_build: bool = False,
) -> dict[str, Any]:
    """Enforce locked Path-C using live modules + provenance (not cfg alone).

    Pretrained Path-C executions must pass ``allow_cpu_fixture=False`` so
    fixture models cannot silently substitute for production validation (T008-A).
    """
    cfg_consistency = assert_cfg_matches_actual_modules(model)
    if is_cpu_fixture_model(model):
        if not allow_cpu_fixture:
            raise NumericalPolicyMismatchError(
                "cpu fixture model rejected (allow_cpu_fixture=False); "
                "pretrained execution disables fixture allowances"
            )
        return {
            "ok": True,
            "runtime_mode": "cpu_fixture",
            "path_c_enforced": False,
            "path_label": getattr(model.cfg, "path_label", None),
            "attention_backend": model.cfg.attention_backend,
            "module_inspection": cfg_consistency,
            "policy_id": POLICY_ID,
            "note": (
                "CPU fixtures remain explicitly separate from pretrained "
                "Path-C causal executions."
            ),
        }

    inspected = inspect_actual_module_settings(model)
    # Actual modules must implement locked Path-C (cfg already matched above).
    if inspected["attention_backends"] != [LOCKED_POLICY.attention_backend]:
        raise NumericalPolicyMismatchError(
            "pretrained modules attention_backend must be "
            f"{LOCKED_POLICY.attention_backend!r}, got "
            f"{inspected['attention_backends']!r}"
        )
    if inspected["rmsnorm_affine_gain_modes"] != [
        LOCKED_POLICY.rmsnorm_affine_gain_mode
    ]:
        raise NumericalPolicyMismatchError(
            "pretrained modules rmsnorm_affine_gain_mode must be "
            f"{LOCKED_POLICY.rmsnorm_affine_gain_mode!r}, got "
            f"{inspected['rmsnorm_affine_gain_modes']!r}"
        )
    if model.cfg.path_label != "C":
        raise NumericalPolicyMismatchError(
            f"pretrained causal execution requires path_label='C', "
            f"got {model.cfg.path_label!r}"
        )

    bf16 = assert_pretrained_bf16_placement(model)
    # Production Path-C requires the exact CUDA pin (T008-A-R1).
    version = assert_runtime_version_pin(
        require_cuda_build=require_cuda_torch_build,
        require_exact_match=require_cuda_torch_build,
    )
    from routerinterp.models.pins import load_huginn_pins

    pins = load_huginn_pins()
    provenance = assert_checkpoint_provenance(
        resolve_load_provenance(model, load_meta),
        expected_manifest_sha256=pins.manifest_sha256,
        expected_checkpoint_id=pins.checkpoint_id,
        expected_hub_revision=pins.hub_revision,
    )
    assert_optimizations_disabled(
        intervention_batching=False,
        prefix_cache=False,
        context="pretrained_causal_runtime",
    )
    return {
        "ok": True,
        "runtime_mode": "pretrained_path_c",
        "path_c_enforced": True,
        "path_label": model.cfg.path_label,
        "module_inspection": cfg_consistency,
        "bf16_placement": bf16,
        "runtime_version": version,
        "checkpoint_provenance": provenance,
        "policy_id": POLICY_ID,
        "locked_policy": locked_policy_dict(),
        "cpu_fixture_allowance_disabled": True,
    }


def assert_pretrained_execution_gates(
    model: HuginnMinimal,
    *,
    load_meta: dict[str, Any] | None = None,
    require_cuda_torch_build: bool = True,
) -> dict[str, Any]:
    """Fail-closed pretrained gates: no fixtures, exact torch pin, Path-C live."""
    return assert_causal_runtime_policy(
        model,
        allow_cpu_fixture=False,
        load_meta=load_meta,
        require_cuda_torch_build=require_cuda_torch_build,
    )


def assert_intervention_window(
    model: HuginnMinimal,
    *,
    intervention_iteration: int,
    min_remaining_iterations: int = 2,
) -> dict[str, Any]:
    """Require ≥2 subsequent recurrent iterations after the intervention site."""
    loop_times = int(model.cfg.loop_times)
    remaining = loop_times - int(intervention_iteration) - 1
    if intervention_iteration < 0 or intervention_iteration >= loop_times:
        raise ValueError(
            f"intervention_iteration={intervention_iteration} out of range "
            f"for loop_times={loop_times}"
        )
    if remaining < min_remaining_iterations:
        raise ValueError(
            f"need ≥{min_remaining_iterations} iterations after intervention; "
            f"iteration={intervention_iteration} leaves {remaining}"
        )
    end_layer = model.cfg.loop_end_layer - 1
    pretrained_site_ok = (
        is_cpu_fixture_model(model) or end_layer == END_OF_CORE_PHYSICAL_LAYER
    )
    if not pretrained_site_ok:
        raise ValueError(
            f"end-of-core layer {end_layer} != {END_OF_CORE_PHYSICAL_LAYER} "
            "for Huginn-500B schedule"
        )
    if is_cpu_fixture_model(model):
        primary = list(
            range(
                model.cfg.loop_start_layer,
                min(model.cfg.loop_start_layer + 3, model.cfg.loop_end_layer),
            )
        )
    else:
        primary = list(PRIMARY_ROUTING_MEASUREMENT_LAYERS)
    return {
        "ok": True,
        "intervention_iteration": intervention_iteration,
        "remaining_iterations": remaining,
        "end_of_core_physical_layer": end_layer,
        "pretrained_end_of_core_layer": END_OF_CORE_PHYSICAL_LAYER,
        "primary_measurement_layers": primary,
        "policy_id": POLICY_ID,
        "runtime_mode": (
            "cpu_fixture" if is_cpu_fixture_model(model) else "pretrained_path_c"
        ),
    }


def assert_matched_causal_inputs(
    tokens_by_condition: dict[str, Tensor],
    *,
    identical_batch_init: bool = True,
) -> dict[str, Any]:
    """Require B=1 / row 0 and identical token tensors across A–D."""
    if not tokens_by_condition:
        raise ValueError("tokens_by_condition empty")
    if not identical_batch_init:
        raise NumericalPolicyMismatchError(
            "identical_batch_init must be True for causal packs"
        )
    keys = sorted(tokens_by_condition)
    ref = tokens_by_condition[keys[0]]
    assert_scientific_batch_geometry(ref, context="causal_pack")
    for k in keys[1:]:
        other = tokens_by_condition[k]
        assert_matched_contrast_geometry(
            tokens_a=ref, tokens_b=other, context=f"causal_{keys[0]}_vs_{k}"
        )
        if ref.shape != other.shape:
            raise NumericalPolicyMismatchError(
                f"tensor-shape inequality between {keys[0]!r} and {k!r}: "
                f"{tuple(ref.shape)} vs {tuple(other.shape)}"
            )
        if not bool((ref == other).all().item()):
            raise ValueError(
                f"input encoding mismatch between conditions {keys[0]!r} and {k!r}"
            )
    assert_optimizations_disabled(
        intervention_batching=False,
        prefix_cache=False,
        context="causal_pack_defaults",
    )
    return {
        "ok": True,
        "conditions": keys,
        "seq_len": int(ref.shape[1]),
        "batch_size": int(ref.shape[0]),
        "row_index": 0,
        "identical_input_encoding": True,
        "identical_batch_init_required": True,
        "complete_tensor_shape_equality": True,
        "locked_policy": locked_policy_dict(),
    }


def assert_complete_tensor_geometry(
    *,
    input_embeds: Tensor,
    recurrent_init: Tensor,
    model: HuginnMinimal,
) -> dict[str, Any]:
    """Require complete B×L×D geometry for embeds and recurrent init."""
    if input_embeds.ndim != 3 or recurrent_init.ndim != 3:
        raise ValueError("input_embeds and recurrent_init must be B×L×D")
    if input_embeds.shape != recurrent_init.shape:
        raise ValueError(
            f"geometry mismatch embeds {tuple(input_embeds.shape)} vs "
            f"init {tuple(recurrent_init.shape)}"
        )
    if input_embeds.shape[0] != 1:
        raise NumericalPolicyMismatchError(
            f"causal embeds batch {input_embeds.shape[0]} != 1"
        )
    if input_embeds.shape[-1] != model.cfg.model_dim:
        raise ValueError("hidden dim != model_dim")
    ref_init = hashed_normal_state(
        input_embeds,
        model_dim=model.cfg.model_dim,
        identical_batch_init=True,
    )
    if not bool((ref_init == recurrent_init).all().item()):
        raise NumericalPolicyMismatchError(
            "recurrent_init does not match hashed identical_batch_init reference"
        )
    return {
        "ok": True,
        "shape": list(input_embeds.shape),
        "model_dim": model.cfg.model_dim,
        "ref_init_shape": list(ref_init.shape),
        "exact_init_match_to_reference": True,
    }


def assert_abcd_shared_encoding(
    records: dict[str, Any],
) -> dict[str, Any]:
    """Exact equality of input embeds and recurrent init across A–D records."""
    keys = ["A", "B", "C", "D"]
    for k in keys:
        if k not in records:
            raise ValueError(f"missing condition record {k}")
    ref = records["A"]
    for k in keys[1:]:
        other = records[k]
        if ref.input_embeds.shape != other.input_embeds.shape:
            raise NumericalPolicyMismatchError(
                f"input_embeds shape mismatch A vs {k}"
            )
        if ref.recurrent_init.shape != other.recurrent_init.shape:
            raise NumericalPolicyMismatchError(
                f"recurrent_init shape mismatch A vs {k}"
            )
        if not bool((ref.input_embeds == other.input_embeds).all().item()):
            raise NumericalPolicyMismatchError(
                f"input_embeds not exactly equal across A and {k}"
            )
        if not bool((ref.recurrent_init == other.recurrent_init).all().item()):
            raise NumericalPolicyMismatchError(
                f"recurrent_init not exactly equal across A and {k}"
            )
    return {
        "ok": True,
        "identical_input_encoding": True,
        "exact_recurrent_init_equality": True,
        "batch_size": int(ref.input_embeds.shape[0]),
        "row_index": 0,
        "shape": list(ref.input_embeds.shape),
    }
