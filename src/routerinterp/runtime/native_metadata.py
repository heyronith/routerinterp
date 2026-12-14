"""Pinned Huginn-500B native artifact metadata helpers (no weight I/O).

Uses the Hub layout at revision ``f1321d5…``: nested ``config.json``
(``model`` + ``tokenizer``), ``model.safetensors.index.json``, and
``artifact_manifest.json``.
"""

from __future__ import annotations

from typing import Any

from routerinterp.runtime.config import HuginnRuntimeConfig

# Architecture fields that must match the pinned checkpoint ``model`` block.
ARCHITECTURE_FIELDS = (
    "arch",
    "num_layers",
    "huginn_prelude_layers",
    "huginn_recurrent_layers",
    "huginn_coda_layers",
    "loop_times",
    "model_dim",
    "vocab_size",
    "num_experts",
    "num_activated_experts",
    "num_heads",
    "num_kv_heads",
    "head_dim",
    "rope_head_dim",
    "rope_base",
    "expert_inter_dim",
    "rmsnorm_eps",
    "huginn_input_injection",
    "huginn_state_init",
    "moe_router_score_func",
    "num_shared_experts",
    "swiglu",
    "norm_affine",
    "layernorm_num_groups",
)

# Pinned values from Hub config.json model block (revision f1321d5…).
PINNED_MODEL_ARCHITECTURE: dict[str, Any] = {
    "arch": "huginn",
    "num_layers": 28,
    "huginn_prelude_layers": 8,
    "huginn_recurrent_layers": 12,
    "huginn_coda_layers": 8,
    "loop_times": 8,
    "model_dim": 1536,
    "vocab_size": 250624,
    "num_experts": 25,
    "num_activated_experts": 2,
    "num_heads": 24,
    "num_kv_heads": 6,
    "head_dim": 64,
    "rope_head_dim": 64,
    "rope_base": 1_000_000.0,
    "expert_inter_dim": 2432,
    "rmsnorm_eps": 1e-6,
    "huginn_input_injection": "diagonal",
    "huginn_state_init": "normal",
    "moe_router_score_func": "sigmoid",
    "num_shared_experts": 0,
    "swiglu": True,
    "norm_affine": True,
    "layernorm_num_groups": 1,
}

PINNED_TOKENIZER_META: dict[str, Any] = {
    "type": "huggingface",
    "path": "tokenizer",
    "num_reserved_special_tokens": 0,
}

PINNED_MANIFEST_MODEL: dict[str, Any] = {
    "dtype": "bfloat16",
    "endpoint": "500b",
    "index": "model.safetensors.index.json",
    "name": "moe_huginn",
    "shards": 4,
    "tensor_count": 286,
}

PINNED_SHARD_NAMES = (
    "model-00001-of-00004.safetensors",
    "model-00002-of-00004.safetensors",
    "model-00003-of-00004.safetensors",
    "model-00004-of-00004.safetensors",
)

# Upstream special tokens (tokenizer_config / special_tokens_map).
PINNED_BOS_TOKEN = "<|begin_of_text|>"
PINNED_EOS_TOKEN = "<|endoftext|>"
PINNED_BOS_TOKEN_ID = 0
PINNED_EOS_TOKEN_ID = 1


def expected_tensor_shapes(cfg: HuginnRuntimeConfig) -> dict[str, tuple[int, ...]]:
    """Architecture-derived tensor shapes for the TP=1 unfused Huginn tree."""
    d = cfg.model_dim
    v = cfg.vocab_size
    h = cfg.num_heads
    kv = cfg.num_kv_heads
    hd = cfg.head_dim
    e = cfg.num_experts
    inter = cfg.expert_inter_dim
    shapes: dict[str, tuple[int, ...]] = {
        "embed.weight": (v, d),
        "input_injection.A_log": (d,),
        "input_injection.dt_bias": (d,),
        "input_injection.input_adapter.weight": (d, d),
        "output.final_norm.weight": (d,),
        "output.output.weight": (v, d),
    }
    for i in range(cfg.num_layers):
        prefix = f"layers.{i}"
        shapes[f"{prefix}.attention.norm.weight"] = (d,)
        shapes[f"{prefix}.attention.wq.weight"] = (h * hd, d)
        shapes[f"{prefix}.attention.wk.weight"] = (kv * hd, d)
        shapes[f"{prefix}.attention.wv.weight"] = (kv * hd, d)
        shapes[f"{prefix}.attention.wo.weight"] = (d, h * hd)
        shapes[f"{prefix}.moe.norm.weight"] = (d,)
        shapes[f"{prefix}.moe.router.weight"] = (e, d)
        shapes[f"{prefix}.moe.experts.weight1"] = (e * inter, d)
        shapes[f"{prefix}.moe.experts.weight2"] = (e * d, inter)
        shapes[f"{prefix}.moe.experts.weight3"] = (e * inter, d)
    return shapes


def expected_module_key_shapes(cfg: HuginnRuntimeConfig) -> dict[str, tuple[int, ...]]:
    """Shapes after documented ``output.*`` → module-name remap."""
    raw = expected_tensor_shapes(cfg)
    out: dict[str, tuple[int, ...]] = {}
    for key, shape in raw.items():
        if key == "output.final_norm.weight":
            out["final_norm.weight"] = shape
        elif key == "output.output.weight":
            out["output.weight"] = shape
        else:
            out[key] = shape
    return out


def unwrap_native_config(
    config: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return ``(model_block, tokenizer_block)`` from nested or flat config."""
    if "model" in config and isinstance(config["model"], dict):
        model = config["model"]
        tok = config.get("tokenizer")
        if tok is None:
            tok = {}
        if not isinstance(tok, dict):
            raise ValueError("config.tokenizer must be an object")
        return model, tok
    # Flat legacy / synthetic fixture layout.
    return config, {}
