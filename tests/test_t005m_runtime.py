"""T005-M Part C: tiny-fixture Huginn runtime validation ($0 local).

Synthetic / formula tests do **not** establish pretrained-model fidelity.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from routerinterp.runtime.differential import (
    UNSUPPORTED_WITHOUT_XLLM_EXTENSION,
    differential_report,
    try_import_xllm,
)
from routerinterp.runtime.fixtures import build_tiny_huginn, expected_logical_layers
from routerinterp.runtime.huginn import hashed_normal_state
from routerinterp.runtime.injection import DiagonalInputInjection
from routerinterp.runtime.load import load_state_dict_strict, remap_output_keys
from routerinterp.runtime.moe import topk_sigmoid_route
from routerinterp.runtime.norms import GroupRMSNorm


@pytest.fixture
def tiny_model() -> torch.nn.Module:
    return build_tiny_huginn(seed=7)


def test_logical_layer_schedule_matches_config(tiny_model: torch.nn.Module) -> None:
    cfg = tiny_model.cfg
    # Tiny: 2 + 3×2 + 2 = 10 logical applications
    assert tiny_model.logical_layer_count() == expected_logical_layers(cfg)
    assert tiny_model.logical_layer_count() == 10


def test_full_forward_returns_logits_and_intermediates(
    tiny_model: torch.nn.Module,
) -> None:
    tokens = torch.randint(0, tiny_model.cfg.vocab_size, (1, 5))
    logits = tiny_model(tokens)
    assert logits.shape == (1, 5, tiny_model.cfg.vocab_size)
    out = tiny_model(tokens, return_intermediates=True)
    assert out["layer_calls"] == tiny_model.logical_layer_count()
    assert out["logits"].shape == logits.shape
    assert out["routing"]  # at least some MoE traces
    for layer_id, trace in out["routing"].items():
        assert trace.indices.shape[-1] == 2
        assert torch.allclose(
            trace.scores.sum(-1), torch.ones_like(trace.scores.sum(-1)), atol=1e-5
        )


def test_deterministic_forward_and_hashed_state_b1(
    tiny_model: torch.nn.Module,
) -> None:
    tokens = torch.randint(0, tiny_model.cfg.vocab_size, (1, 4))
    with torch.no_grad():
        a = tiny_model(tokens)
        b = tiny_model(tokens)
    assert torch.equal(a, b)
    embeds = torch.randn(1, 3, tiny_model.cfg.model_dim)
    s1 = hashed_normal_state(embeds, model_dim=tiny_model.cfg.model_dim)
    s2 = hashed_normal_state(embeds, model_dim=tiny_model.cfg.model_dim)
    assert torch.equal(s1, s2)
    # B=1 ⇒ batch term 0; B=2 row 0 matches B=1
    embeds2 = embeds.expand(2, -1, -1).contiguous()
    s_b2 = hashed_normal_state(embeds2, model_dim=tiny_model.cfg.model_dim)
    assert torch.allclose(s_b2[0], s1, atol=0, rtol=0)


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
            assert torch.allclose(cont, full, atol=1e-5, rtol=1e-5), (
                f"H2 mismatch at completed_recurrences={completed}"
            )


def test_h1_three_layer_cache_matches_independent_reference(
    tiny_model: torch.nn.Module,
) -> None:
    # tiny recurrent span is 3 layers → measurement window uses all 3
    tokens = torch.randint(0, tiny_model.cfg.vocab_size, (1, 5))
    with torch.no_grad():
        ref = tiny_model.h1_three_layer_reference(tokens, h1_measurement_layers=3)
        cache = tiny_model.build_prefix_cache(
            tokens, kind="h1_three_layer", completed_recurrences=0
        )
        assert cache.seq_len == tokens.shape[1]
        cont = tiny_model.continue_from_cache(cache, h1_measurement_layers=3)
    assert torch.allclose(cont, ref, atol=1e-5, rtol=1e-5)
    # H1 is not a full forward
    with torch.no_grad():
        full = tiny_model(tokens)
    assert cont.shape[1] == full.shape[1]  # sequence length preserved
    assert not torch.allclose(cont, full, atol=1e-3)


def test_batch_size_one_vs_batched_row0(tiny_model: torch.nn.Module) -> None:
    t0 = torch.randint(0, tiny_model.cfg.vocab_size, (1, 4))
    t1 = torch.randint(0, tiny_model.cfg.vocab_size, (1, 4))
    batch = torch.cat([t0, t1], dim=0)
    with torch.no_grad():
        y0 = tiny_model(t0)
        y_batch = tiny_model(batch)
    assert torch.allclose(y_batch[0:1], y0, atol=1e-5, rtol=1e-5)


def test_formula_differential_and_unsupported_ops() -> None:
    report = differential_report()
    assert report["claim"].startswith("Synthetic")
    for name, check in report["formula_checks"].items():
        assert check["ok"], name
    assert set(UNSUPPORTED_WITHOUT_XLLM_EXTENSION) <= set(
        report["unsupported_without_extension"]
    )
    available, msg = try_import_xllm()
    # Document result; do not require xLLM on this host.
    assert isinstance(available, bool)
    assert msg


def test_rmsnorm_injection_router_closed_forms() -> None:
    torch.manual_seed(1)
    x = torch.randn(2, 4, 16)
    norm = GroupRMSNorm(16)
    with torch.no_grad():
        norm.weight.uniform_(-0.05, 0.05)
    y = norm(x)
    xf = x.float()
    ref = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)
    ref = ref * (1.0 + norm.weight.float())
    assert (y.float() - ref).abs().max().item() < 1e-5

    inj = DiagonalInputInjection(16)
    state = torch.randn(1, 3, 16)
    embeds = torch.randn(1, 3, 16)
    out = inj(state, embeds)
    dt = torch.nn.functional.softplus(inj.dt_bias)
    decay = torch.exp(-dt * torch.exp(inj.A_log))
    expected = state * decay + dt * inj.input_adapter(embeds)
    assert torch.allclose(out, expected, atol=1e-5)

    w = torch.randn(5, 8)
    h = torch.randn(1, 2, 8)
    trace = topk_sigmoid_route(h, w, n_experts=5, topk=2)
    assert trace.indices.shape == (1, 2, 2)
    assert torch.allclose(trace.scores.sum(-1), torch.ones(1, 2), atol=1e-5)


def test_strict_checkpoint_key_remap() -> None:
    model = build_tiny_huginn(seed=0)
    state = model.state_dict()
    # Simulate artifact naming for output head / final norm.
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


def test_full_size_config_schedule_property() -> None:
    from routerinterp.runtime.config import HuginnRuntimeConfig
    from routerinterp.runtime.huginn import HuginnMinimal

    cfg = HuginnRuntimeConfig()
    # Do not instantiate full model (huge); only validate schedule helper path.
    from routerinterp.models.schedule import build_huginn_execution_schedule

    sched = build_huginn_execution_schedule(
        num_layers=cfg.num_layers,
        prelude_layers=cfg.huginn_prelude_layers,
        recurrent_layers=cfg.huginn_recurrent_layers,
        coda_layers=cfg.huginn_coda_layers,
        loop_times=cfg.loop_times,
    )
    assert len(sched) == 112
    # Tiny model still uses HuginnMinimal API
    assert HuginnMinimal is not None
