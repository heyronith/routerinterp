"""T005-M / T005-M-R1: Huginn runtime validation ($0 local).

Synthetic / formula tests do **not** establish pretrained-model fidelity.
Runtime tests require torch + safetensors (installed in CI); they must not skip.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from routerinterp.runtime.differential import (
    UNSUPPORTED_WITHOUT_XLLM_EXTENSION,
    differential_report,
    try_import_xllm,
)
from routerinterp.runtime.fixtures import build_tiny_huginn, expected_logical_layers
from routerinterp.runtime.huginn import hashed_normal_state
from routerinterp.runtime.load import (
    CheckpointLoadError,
    config_from_artifact,
    load_huginn_from_artifact,
    load_state_dict_strict,
    remap_output_keys,
)
from routerinterp.runtime.moe import topk_sigmoid_route
from routerinterp.runtime.norms import GroupRMSNorm
from routerinterp.runtime.references import (
    ref_hashed_normal_state,
    ref_rmsnorm_affine,
    ref_topk_sigmoid_route,
)
from routerinterp.runtime.tokenizer import CheckpointTokenizer, TokenizerError


@pytest.fixture
def tiny_model() -> torch.nn.Module:
    return build_tiny_huginn(seed=7)


def test_torch_and_safetensors_available() -> None:
    assert torch.__version__
    import safetensors

    assert safetensors.__version__


def test_logical_layer_schedule_matches_config(tiny_model: torch.nn.Module) -> None:
    cfg = tiny_model.cfg
    assert tiny_model.logical_layer_count() == expected_logical_layers(cfg)
    assert tiny_model.logical_layer_count() == 10


def test_routing_indexed_by_iteration_and_layer_no_overwrite(
    tiny_model: torch.nn.Module,
) -> None:
    tokens = torch.randint(0, tiny_model.cfg.vocab_size, (1, 5))
    out = tiny_model(tokens, return_intermediates=True)
    routing = out["routing"]
    assert len(routing) == out["layer_calls"]
    # Recurrent layers appear once per iteration.
    recur_layers = range(
        tiny_model.cfg.loop_start_layer, tiny_model.cfg.loop_end_layer
    )
    for it in range(tiny_model.cfg.loop_times):
        for layer_id in recur_layers:
            key = ("recurrent", it, layer_id)
            assert key in routing
    # Prelude / coda keys present.
    for layer_id in range(tiny_model.cfg.loop_start_layer):
        assert ("prelude", 0, layer_id) in routing
    for layer_id in range(tiny_model.cfg.loop_end_layer, tiny_model.cfg.num_layers):
        assert ("coda", 0, layer_id) in routing
    # Boundaries before/after injection for each recurrence.
    assert len(out["injection_boundaries"]) == tiny_model.cfg.loop_times
    for bound in out["injection_boundaries"]:
        assert bound.before_injection.shape == bound.after_injection.shape
        assert not torch.equal(bound.before_injection, bound.after_injection)


def test_full_forward_logits_and_routing_shapes(tiny_model: torch.nn.Module) -> None:
    tokens = torch.randint(0, tiny_model.cfg.vocab_size, (1, 5))
    logits = tiny_model(tokens)
    assert logits.shape == (1, 5, tiny_model.cfg.vocab_size)
    out = tiny_model(tokens, return_intermediates=True)
    for trace in out["routing"].values():
        assert trace.indices.shape[-1] == 2
        assert torch.allclose(
            trace.scores.sum(-1), torch.ones_like(trace.scores.sum(-1)), atol=1e-5
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_independent_reference_ops_fp32_bf16(dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    try:
        x = torch.randn(2, 3, 16, dtype=dtype)
        gamma = (torch.randn(16) * 0.05).to(dtype=torch.float32)
        y = GroupRMSNorm(16)
        with torch.no_grad():
            y.weight.copy_(gamma)
        got = y(x)
        expected = ref_rmsnorm_affine(x, y.weight)
        tol = 1e-5 if dtype == torch.float32 else 5e-3
        assert (got.float() - expected.float()).abs().max().item() < tol

        embeds = torch.randn(1, 2, 16, dtype=dtype)
        hs = hashed_normal_state(embeds, model_dim=16)
        href = ref_hashed_normal_state(1, 2, 16, dtype=dtype, device=embeds.device)
        assert (hs.float() - href.float()).abs().max().item() < tol

        w = torch.randn(4, 8)
        h = torch.randn(1, 2, 8)
        if dtype == torch.bfloat16:
            h = h.to(dtype)
            # Router compare uses FP32 activations for stable top-k.
            h = h.float()
        trace = topk_sigmoid_route(h, w, n_experts=4, topk=2)
        scores, indices, _ = ref_topk_sigmoid_route(h, w, topk=2)
        assert torch.equal(trace.indices, indices)
        assert (trace.scores - scores).abs().max().item() < 1e-5
    except RuntimeError as exc:
        if dtype == torch.bfloat16 and "bfloat16" in str(exc).lower():
            pytest.fail(f"BF16 should be supported on CPU for these ops: {exc}")
        raise


def test_differential_report_uses_independent_references() -> None:
    report = differential_report()
    assert "independent_reference_checks" in report
    for name, check in report["independent_reference_checks"].items():
        assert check["ok"], name
    assert set(UNSUPPORTED_WITHOUT_XLLM_EXTENSION) <= set(
        report["unsupported_without_extension"]
    )
    assert report["fidelity_limitations"]
    available, msg = try_import_xllm()
    assert isinstance(available, bool)
    assert msg
    assert "xllm_attempt" in report


def test_h2_cached_continuation_matches_full_forward(
    tiny_model: torch.nn.Module,
) -> None:
    tokens = torch.randint(0, tiny_model.cfg.vocab_size, (1, 6))
    with torch.no_grad():
        full = tiny_model(tokens)
        for completed in range(0, tiny_model.cfg.loop_times + 1):
            cache = tiny_model.build_prefix_cache(
                tokens, kind="h2_full_tail", completed_recurrences=completed
            )
            assert cache.seq_len == tokens.shape[1]
            cont = tiny_model.continue_from_cache(cache)
            assert cont.shape == full.shape
            assert torch.allclose(cont, full, atol=1e-5, rtol=1e-5)


def test_h1_cache_after_completed_recurrences_state_and_routing(
    tiny_model: torch.nn.Module,
) -> None:
    tokens = torch.randint(0, tiny_model.cfg.vocab_size, (1, 5))
    n_meas = tiny_model.cfg.huginn_recurrent_layers
    for completed in range(0, tiny_model.cfg.loop_times):
        with torch.no_grad():
            ref = tiny_model.h1_three_layer_reference(
                tokens,
                h1_measurement_layers=n_meas,
                completed_recurrences=completed,
                return_routing=True,
                compute_logits=True,
            )
            cache = tiny_model.build_prefix_cache(
                tokens, kind="h1_three_layer", completed_recurrences=completed
            )
            cont = tiny_model.continue_from_cache(
                cache,
                h1_measurement_layers=n_meas,
                return_routing=True,
                compute_logits=True,
            )
        assert isinstance(ref, dict) and isinstance(cont, dict)
        assert torch.allclose(cont["hidden"], ref["hidden"], atol=1e-5, rtol=1e-5)
        assert torch.allclose(cont["logits"], ref["logits"], atol=1e-5, rtol=1e-5)
        # Measurement-window routing keys at this iteration.
        for layer_id in range(
            tiny_model.cfg.loop_start_layer,
            tiny_model.cfg.loop_start_layer + n_meas,
        ):
            key = ("recurrent", completed, layer_id)
            assert key in cont["routing"] and key in ref["routing"]
            assert torch.equal(
                cont["routing"][key].indices, ref["routing"][key].indices
            )
            assert torch.allclose(
                cont["routing"][key].scores,
                ref["routing"][key].scores,
                atol=1e-5,
            )


def test_h1_routing_without_output_head(tiny_model: torch.nn.Module) -> None:
    tokens = torch.randint(0, tiny_model.cfg.vocab_size, (1, 4))
    cache = tiny_model.build_prefix_cache(
        tokens, kind="h1_three_layer", completed_recurrences=0
    )
    # Monkeypatch output to ensure it is not called.
    called = {"n": 0}
    original = tiny_model.output.forward

    def _boom(*_a, **_k):  # noqa: ANN001
        called["n"] += 1
        return original(*_a, **_k)

    tiny_model.output.forward = _boom  # type: ignore[method-assign]
    out = tiny_model.continue_from_cache(
        cache,
        h1_measurement_layers=tiny_model.cfg.huginn_recurrent_layers,
        return_routing=True,
        compute_logits=False,
    )
    assert isinstance(out, dict)
    assert "routing" in out and "logits" not in out
    assert called["n"] == 0


def test_every_batch_row_matches_independent_reference(
    tiny_model: torch.nn.Module,
) -> None:
    """Each batched row matches an independent forward at the same batch index.

    `_hashed_normal_state` uses ``batch_term = row_index * 0.037719``, so row i
    of a B>1 batch is **not** equal to a lone B=1 forward of the same tokens.
    The independent reference for row i is a separate forward of a batch of
    size i+1 whose last row holds those tokens (no cross-row attention).
    """
    rows = [
        torch.randint(0, tiny_model.cfg.vocab_size, (1, 4)) for _ in range(3)
    ]
    batch = torch.cat(rows, dim=0)
    with torch.no_grad():
        batched = tiny_model(batch)
        for i, row in enumerate(rows):
            if i == 0:
                ref = tiny_model(row)
            else:
                pad = [
                    torch.zeros_like(row) for _ in range(i)
                ]
                ind_batch = torch.cat(pad + [row], dim=0)
                ref = tiny_model(ind_batch)[i : i + 1]
            assert torch.allclose(
                batched[i : i + 1], ref, atol=1e-5, rtol=1e-5
            ), f"row {i} mismatch"


def test_strict_checkpoint_key_remap() -> None:
    model = build_tiny_huginn(seed=0)
    state = model.state_dict()
    artifact = {
        k: v
        for k, v in state.items()
        if k not in {"final_norm.weight", "output.weight"}
    }
    artifact["output.final_norm.weight"] = state["final_norm.weight"]
    artifact["output.output.weight"] = state["output.weight"]
    mapped = remap_output_keys(artifact)
    assert "final_norm.weight" in mapped
    assert "output.weight" in mapped
    fresh = build_tiny_huginn(seed=1)
    result = load_state_dict_strict(fresh, artifact)
    assert not result.missing_keys
    assert not result.unexpected_keys


def test_tokenizer_interface_with_fixture(tmp_path: Path) -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    tok_dir = tmp_path / "tokenizer"
    tok_dir.mkdir()
    tokenizer = Tokenizer(WordLevel(unk_token="<|endoftext|>"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.add_special_tokens(["<|begin_of_text|>", "<|endoftext|>"])
    tokenizer.add_tokens(["hello", "world"])
    tokenizer.save(str(tok_dir / "tokenizer.json"))
    (tok_dir / "special_tokens_map.json").write_text(
        json.dumps(
            {
                "bos_token": "<|begin_of_text|>",
                "eos_token": "<|endoftext|>",
            }
        ),
        encoding="utf-8",
    )
    (tok_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "model_max_length": 128,
                "bos_token": "<|begin_of_text|>",
                "eos_token": "<|endoftext|>",
                "added_tokens_decoder": {
                    "0": {"content": "<|begin_of_text|>", "special": True},
                    "1": {"content": "<|endoftext|>", "special": True},
                },
            }
        ),
        encoding="utf-8",
    )
    loaded = CheckpointTokenizer(tok_dir)
    ids = loaded.encode("hello world")
    assert isinstance(ids, list) and ids
    text = loaded.decode(ids)
    assert "hello" in text
    with pytest.raises(TokenizerError):
        CheckpointTokenizer(tmp_path / "missing")


def test_loader_rejects_duplicate_weight_map_keys(tmp_path: Path) -> None:
    from routerinterp.runtime.load import read_weight_index

    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 1},
                "weight_map": {
                    "embed.weight": "model-00001.safetensors",
                    "layers.0.attention.wq.weight": "model-00001.safetensors",
                },
            }
        ),
        encoding="utf-8",
    )
    wm, _meta = read_weight_index(tmp_path)
    assert "embed.weight" in wm

    dup = tmp_path / "dup"
    dup.mkdir()
    # Raw JSON with duplicate keys inside weight_map.
    (dup / "model.safetensors.index.json").write_text(
        '{"weight_map":{"embed.weight":"a.safetensors","embed.weight":"b.safetensors"}}',
        encoding="utf-8",
    )
    with pytest.raises(CheckpointLoadError, match="duplicate"):
        read_weight_index(dup)

    with pytest.raises(CheckpointLoadError):
        read_weight_index(tmp_path / "empty")


def test_tiny_safetensors_roundtrip(tmp_path: Path) -> None:
    model = build_tiny_huginn(seed=2)
    path = tmp_path / "model.safetensors"
    state = {k: v.contiguous() for k, v in list(model.state_dict().items())[:3]}
    save_file(state, str(path))
    from safetensors.torch import load_file

    loaded = load_file(str(path))
    assert set(loaded) == set(state)


def test_integrated_loader_tiny_artifact(tmp_path: Path) -> None:
    model = build_tiny_huginn(seed=3)
    cfg = model.cfg
    # Remap to artifact key names for output head.
    state = dict(model.state_dict())
    artifact_state = {
        k: v.contiguous()
        for k, v in state.items()
        if k not in {"final_norm.weight", "output.weight"}
    }
    artifact_state["output.final_norm.weight"] = state["final_norm.weight"].contiguous()
    artifact_state["output.output.weight"] = state["output.weight"].contiguous()
    save_file(artifact_state, str(tmp_path / "model.safetensors"))
    # Native nested config format (model + tokenizer).
    config = {
        "model": {
            "arch": "huginn",
            "num_layers": cfg.num_layers,
            "huginn_prelude_layers": cfg.huginn_prelude_layers,
            "huginn_recurrent_layers": cfg.huginn_recurrent_layers,
            "huginn_coda_layers": cfg.huginn_coda_layers,
            "loop_times": cfg.loop_times,
            "model_dim": cfg.model_dim,
            "vocab_size": cfg.vocab_size,
            "num_experts": cfg.num_experts,
            "num_activated_experts": cfg.num_activated_experts,
            "num_heads": cfg.num_heads,
            "num_kv_heads": cfg.num_kv_heads,
            "head_dim": cfg.head_dim,
            "expert_inter_dim": cfg.expert_inter_dim,
            "rope_base": cfg.rope_base,
            "max_positions": cfg.max_positions,
            "rmsnorm_eps": cfg.rmsnorm_eps,
            "rope_head_dim": cfg.rope_head_dim,
        },
        "tokenizer": {"type": "huggingface", "path": "tokenizer"},
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    parsed = config_from_artifact(config)
    assert parsed.model_dim == cfg.model_dim
    loaded, meta = load_huginn_from_artifact(
        tmp_path,
        verify_manifest=False,
        skip_pin_arch_check=True,
        dtype=torch.float32,
    )
    tokens = torch.randint(0, cfg.vocab_size, (1, 3))
    with torch.no_grad():
        assert torch.allclose(loaded(tokens), model(tokens), atol=1e-5)
    assert meta["num_tensors"] > 0
    assert meta["construction"] == "meta_assign_placed_tensors"
    assert meta["placement_asserted"] is True
    assert meta["parameter_count"] > 0


def test_full_size_config_schedule_property() -> None:
    from routerinterp.models.schedule import build_huginn_execution_schedule
    from routerinterp.runtime.config import HuginnRuntimeConfig

    cfg = HuginnRuntimeConfig()
    sched = build_huginn_execution_schedule(
        num_layers=cfg.num_layers,
        prelude_layers=cfg.huginn_prelude_layers,
        recurrent_layers=cfg.huginn_recurrent_layers,
        coda_layers=cfg.huginn_coda_layers,
        loop_times=cfg.loop_times,
    )
    assert len(sched) == 112
