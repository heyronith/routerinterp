"""Independent source-derived Huginn forward (T005-S2-F / R1).

Runs a complete functional forward from checkpoint / module weights (shared
storage by default) using only ``runtime.references`` formulas. Does **not**
call primary runtime kernels (``moe``, ``norms``, ``rope``, ``injection``,
``attention``, ``layers``, ``huginn``) or ``HuginnMinimal.forward``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from routerinterp.fidelity.thresholds import fidelity_acceptance_thresholds
from routerinterp.runtime import references as ref
from routerinterp.runtime.config import HuginnRuntimeConfig

_FORBIDDEN_RUNTIME_MODULES = (
    "routerinterp.runtime.moe",
    "routerinterp.runtime.norms",
    "routerinterp.runtime.rope",
    "routerinterp.runtime.injection",
    "routerinterp.runtime.huginn",
    "routerinterp.runtime.layers",
    "routerinterp.runtime.attention",
)


@dataclass(frozen=True)
class IndependentLayerWeights:
    attn_norm: Tensor
    wq: Tensor
    wk: Tensor
    wv: Tensor
    wo: Tensor
    moe_norm: Tensor
    router: Tensor
    expert_w1: Tensor
    expert_w2: Tensor
    expert_w3: Tensor


@dataclass(frozen=True)
class IndependentWeightPack:
    """Plain tensors sufficient for a full independent forward.

    By default tensors are **read-only views** into the caller's state dict
    (``detach()`` without ``clone()``). Independent computation does not
    require independent weight copies. Set ``shared_storage=False`` only when
    a defensive clone is explicitly required.
    """

    cfg: HuginnRuntimeConfig
    embed: Tensor
    layers: tuple[IndependentLayerWeights, ...]
    injection_adapter: Tensor
    injection_a_log: Tensor
    injection_dt_bias: Tensor
    final_norm: Tensor
    output: Tensor
    source: str = "state_dict"
    shared_storage: bool = True


def assert_independent_import_graph() -> dict[str, Any]:
    """Audit that this module's source does not import primary kernels."""
    import inspect

    src = inspect.getsource(inspect.getmodule(assert_independent_import_graph))  # type: ignore[arg-type]
    hits = [name for name in _FORBIDDEN_RUNTIME_MODULES if name in src]
    # Allow listing forbidden names; reject import statements.
    import_hits = [
        name
        for name in _FORBIDDEN_RUNTIME_MODULES
        if f"import {name}" in src or f"from {name}" in src
    ]
    return {
        "forbidden_listed": list(_FORBIDDEN_RUNTIME_MODULES),
        "string_mentions": hits,
        "import_hits": import_hits,
        "ok": len(import_hits) == 0,
        "allowed": ["routerinterp.runtime.references", "torch", "config dataclass"],
    }


def _view(tensor: Tensor, *, clone: bool) -> Tensor:
    """Read-only view (default) or optional defensive clone."""
    t = tensor.detach()
    return t.clone() if clone else t


def weight_pack_from_state_dict(
    state: dict[str, Tensor],
    cfg: HuginnRuntimeConfig,
    *,
    source: str = "state_dict",
    share_storage: bool = True,
) -> IndependentWeightPack:
    """Build a weight pack without constructing modules.

    Default ``share_storage=True`` avoids redundant checkpoint tensor clones.
    """
    clone = not share_storage
    layers: list[IndependentLayerWeights] = []
    for lid in range(cfg.num_layers):
        p = f"layers.{lid}"
        layers.append(
            IndependentLayerWeights(
                attn_norm=_view(state[f"{p}.attention.norm.weight"], clone=clone),
                wq=_view(state[f"{p}.attention.wq.weight"], clone=clone),
                wk=_view(state[f"{p}.attention.wk.weight"], clone=clone),
                wv=_view(state[f"{p}.attention.wv.weight"], clone=clone),
                wo=_view(state[f"{p}.attention.wo.weight"], clone=clone),
                moe_norm=_view(state[f"{p}.moe.norm.weight"], clone=clone),
                router=_view(state[f"{p}.moe.router.weight"], clone=clone),
                expert_w1=_view(state[f"{p}.moe.experts.weight1"], clone=clone),
                expert_w2=_view(state[f"{p}.moe.experts.weight2"], clone=clone),
                expert_w3=_view(state[f"{p}.moe.experts.weight3"], clone=clone),
            )
        )
    return IndependentWeightPack(
        cfg=cfg,
        embed=_view(state["embed.weight"], clone=clone),
        layers=tuple(layers),
        injection_adapter=_view(
            state["input_injection.input_adapter.weight"], clone=clone
        ),
        injection_a_log=_view(state["input_injection.A_log"], clone=clone),
        injection_dt_bias=_view(state["input_injection.dt_bias"], clone=clone),
        final_norm=_view(state["final_norm.weight"], clone=clone),
        output=_view(state["output.weight"], clone=clone),
        source=source if share_storage else f"{source}_cloned",
        shared_storage=share_storage,
    )


def weight_pack_from_module_state(
    state: dict[str, Tensor],
    cfg: HuginnRuntimeConfig,
    *,
    share_storage: bool = True,
) -> IndependentWeightPack:
    """Build a pack from a provided ``state_dict`` (shared by default)."""
    return weight_pack_from_state_dict(
        state,
        cfg,
        source="module_state_dict",
        share_storage=share_storage,
    )


def weights_share_storage(a: Tensor, b: Tensor) -> bool:
    """True when ``a`` and ``b`` reference the same underlying storage."""
    return a.data_ptr() == b.data_ptr()


def _run_layer(
    hidden: Tensor,
    layer: IndependentLayerWeights,
    *,
    freqs_cis: Tensor,
    cfg: HuginnRuntimeConfig,
    fixed_indices: Tensor | None = None,
    attention_backend: str = "eager",
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    return ref.ref_transformer_moe_block(
        hidden,
        attn_norm_gamma=layer.attn_norm,
        wq=layer.wq,
        wk=layer.wk,
        wv=layer.wv,
        wo=layer.wo,
        moe_norm_gamma=layer.moe_norm,
        router_weight=layer.router,
        expert_w1=layer.expert_w1,
        expert_w2=layer.expert_w2,
        expert_w3=layer.expert_w3,
        freqs_cis=freqs_cis,
        num_heads=cfg.num_heads,
        num_kv_heads=cfg.num_kv_heads,
        head_dim=cfg.head_dim,
        num_experts=cfg.num_experts,
        topk=cfg.num_activated_experts,
        expert_inter_dim=cfg.expert_inter_dim,
        model_dim=cfg.model_dim,
        rmsnorm_eps=cfg.rmsnorm_eps,
        fixed_indices=fixed_indices,
        attention_backend=attention_backend,
    )


@torch.inference_mode()
def independent_forward(
    tokens: Tensor,
    pack: IndependentWeightPack,
    *,
    return_intermediates: bool = True,
    freeze_expert_identities_after_first_iteration: bool = False,
    attention_backend: str = "eager",
    identical_batch_init: bool = False,
) -> dict[str, Any]:
    """Full source-derived forward: embed → prelude → recur → coda → logits.

    Path D uses ``attention_backend="sdpa_flash"``
    (``ref_causal_attention_sdpa_flash``), a separate call site from path C's
    ``CausalAttention``.
    """
    if tokens.ndim != 2:
        raise ValueError("tokens must be B×L")
    cfg = pack.cfg
    seq_len = tokens.shape[1]
    hidden = torch.nn.functional.embedding(tokens, pack.embed)
    freqs_cis = ref.ref_rope_freqs(
        cfg.rope_head_dim, seq_len, cfg.rope_base, hidden.device
    )
    routing: dict[tuple[str, int, int], dict[str, Tensor]] = {}
    post_attn: dict[tuple[str, int, int], Tensor] = {}
    boundaries: list[dict[str, Any]] = []
    frozen_store: dict[int, Tensor] = {}

    def _apply_layers(
        layer_ids: range,
        h: Tensor,
        *,
        stage: str,
        iteration: int,
        fixed: dict[int, Tensor] | None = None,
        capture: dict[int, Tensor] | None = None,
    ) -> Tensor:
        for lid in layer_ids:
            layer = pack.layers[int(lid)]
            fixed_idx = fixed.get(int(lid)) if fixed is not None else None
            out, scores, indices, logits = _run_layer(
                h,
                layer,
                freqs_cis=freqs_cis,
                cfg=cfg,
                fixed_indices=fixed_idx,
                attention_backend=attention_backend,
            )
            key = (stage, iteration, int(lid))
            routing[key] = {
                "scores": scores,
                "indices": indices,
                "router_logits": logits,
            }
            post_attn[key] = out
            if capture is not None:
                capture[int(lid)] = indices.detach().clone()
            h = out
        return h

    hidden = _apply_layers(
        range(cfg.loop_start_layer), hidden, stage="prelude", iteration=0
    )
    input_embeds = hidden
    state = ref.ref_hashed_normal_state(
        input_embeds.shape[0],
        input_embeds.shape[1],
        cfg.model_dim,
        dtype=input_embeds.dtype,
        device=input_embeds.device,
        identical_batch_init=identical_batch_init,
    )

    for it in range(cfg.loop_times):
        before = state
        state = ref.ref_diagonal_injection(
            state,
            input_embeds,
            pack.injection_adapter,
            pack.injection_a_log,
            pack.injection_dt_bias,
        )
        boundaries.append(
            {
                "iteration": it,
                "before_injection": before,
                "after_injection": state,
            }
        )
        capture = (
            frozen_store
            if freeze_expert_identities_after_first_iteration and it == 0
            else None
        )
        fixed = (
            frozen_store
            if freeze_expert_identities_after_first_iteration and it > 0
            else None
        )
        state = _apply_layers(
            range(cfg.loop_start_layer, cfg.loop_end_layer),
            state,
            stage="recurrent",
            iteration=it,
            fixed=fixed,
            capture=capture,
        )

    hidden = _apply_layers(
        range(cfg.loop_end_layer, cfg.num_layers),
        state,
        stage="coda",
        iteration=0,
    )
    logits = torch.nn.functional.linear(
        ref.ref_rmsnorm_affine(hidden, pack.final_norm, eps=cfg.rmsnorm_eps),
        pack.output,
    ).float()
    layer_calls = (
        cfg.huginn_prelude_layers
        + cfg.huginn_recurrent_layers * cfg.loop_times
        + cfg.huginn_coda_layers
    )
    if len(routing) != layer_calls:
        raise RuntimeError(
            f"expected {layer_calls} routing traces, got {len(routing)}"
        )
    out: dict[str, Any] = {
        "logits": logits,
        "hidden": hidden,
        "input_embeds": input_embeds,
        "routing": routing,
        "layer_calls": layer_calls,
        "freqs_cis": freqs_cis,
        "state_after_recurrences": state,
        "independent_of_primary_forward": True,
        "reference_module": "routerinterp.runtime.references",
        "source": pack.source,
        "attention_backend": attention_backend,
        "identical_batch_init": identical_batch_init,
        "uses_path_c_causal_attention": False,
    }
    if return_intermediates:
        out["injection_boundaries"] = boundaries
        out["post_block"] = post_attn
        out["frozen_expert_identities"] = (
            {k: v.detach().cpu() for k, v in frozen_store.items()}
            if freeze_expert_identities_after_first_iteration
            else None
        )
    return out


def _max_abs(a: Tensor, b: Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


def apply_locked_numerical_thresholds(
    *,
    idx_ok_all: bool,
    score_errs: list[float],
    inj_errs: list[float],
    logit_err: float,
    hidden_err: float,
    embed_err: float,
    layer_calls_primary: int,
    layer_calls_independent: int,
    full_pretrained_schedule: bool,
) -> dict[str, Any]:
    """Apply previously locked numerical acceptance thresholds (T005-S2-B)."""
    thresholds = fidelity_acceptance_thresholds()["numerical"]
    site_checks: dict[str, Any] = {
        "F3_router_indices_exact": {
            "pass_if": True,
            "observed": idx_ok_all,
            "ok": idx_ok_all is thresholds["F3_router_indices_exact"]["pass_if"],
        },
        "F3_router_scores_fp32_max_abs": {
            "pass_if_le": thresholds["F3_router_scores_fp32_max_abs"]["pass_if_le"],
            "observed": max(score_errs) if score_errs else 0.0,
            "ok": (max(score_errs) if score_errs else 0.0)
            <= float(thresholds["F3_router_scores_fp32_max_abs"]["pass_if_le"]),
        },
        "F5_diagonal_injection_max_abs": {
            "pass_if_le": thresholds["F5_diagonal_injection_max_abs"]["pass_if_le"],
            "observed": max(inj_errs) if inj_errs else 0.0,
            "ok": (max(inj_errs) if inj_errs else 0.0)
            <= float(thresholds["F5_diagonal_injection_max_abs"]["pass_if_le"]),
        },
        "logits_max_abs": {
            "pass_if_le": 1e-5,
            "observed": logit_err,
            "ok": logit_err <= 1e-5,
        },
        "hidden_max_abs": {
            "pass_if_le": 1e-5,
            "observed": hidden_err,
            "ok": hidden_err <= 1e-5,
        },
        "input_embeds_max_abs": {
            "pass_if_le": 1e-5,
            "observed": embed_err,
            "ok": embed_err <= 1e-5,
        },
    }
    if full_pretrained_schedule:
        site_checks["F7_schedule_length"] = {
            "pass_if_eq": thresholds["F7_schedule_length"]["pass_if_eq"],
            "observed_primary": layer_calls_primary,
            "observed_independent": layer_calls_independent,
            "ok": (
                layer_calls_primary
                == layer_calls_independent
                == int(thresholds["F7_schedule_length"]["pass_if_eq"])
            ),
        }
    else:
        site_checks["F7_schedule_length"] = {
            "pass_if_eq": "fixture_local_schedule",
            "observed_primary": layer_calls_primary,
            "observed_independent": layer_calls_independent,
            "ok": layer_calls_primary == layer_calls_independent,
            "note": "Full-model F7 (==112) applies to pretrained Huginn-500B only",
        }
    return site_checks
