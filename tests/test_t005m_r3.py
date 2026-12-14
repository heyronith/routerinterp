"""T005-M-R3: loader placement, fixture hashes, tokenizer, batching, plans."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from routerinterp.execution.pytorch_smoke_plan import build_minimal_pytorch_modal_plan
from routerinterp.execution.workspace_verify import (
    redact_secrets,
    verify_workspace_readonly,
)
from routerinterp.runtime.fixture_integrity import verify_fixture_metadata_hashes
from routerinterp.runtime.fixtures import build_tiny_huginn
from routerinterp.runtime.load import (
    _place_state_dict,
    assert_loaded_placement,
    load_huginn_from_artifact,
)
from routerinterp.runtime.native_metadata import (
    PINNED_BOS_TOKEN,
    PINNED_BOS_TOKEN_ID,
    PINNED_EOS_TOKEN,
    PINNED_EOS_TOKEN_ID,
    PINNED_MODEL_ARCHITECTURE,
)
from routerinterp.runtime.tokenizer import (
    TokenizerError,
    load_special_token_metadata,
)

FIXTURE = Path("tests/fixtures/huginn_500b_metadata")


def _write_tiny_artifact(tmp_path: Path, seed: int = 4) -> tuple[Path, torch.nn.Module]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    model = build_tiny_huginn(seed=seed)
    cfg = model.cfg
    state = dict(model.state_dict())
    artifact_state = {
        k: v.contiguous()
        for k, v in state.items()
        if k not in {"final_norm.weight", "output.weight"}
    }
    artifact_state["output.final_norm.weight"] = state["final_norm.weight"].contiguous()
    artifact_state["output.output.weight"] = state["output.weight"].contiguous()
    save_file(artifact_state, str(tmp_path / "model.safetensors"))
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
    return tmp_path, model


def test_place_state_dict_moves_to_requested_device() -> None:
    state = {"w": torch.zeros(2, 2, dtype=torch.float32)}
    placed = _place_state_dict(
        state, device=torch.device("cpu"), dtype=torch.bfloat16
    )
    assert placed["w"].dtype == torch.bfloat16
    assert placed["w"].device.type == "cpu"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_loader_cuda_placement_after_assign(tmp_path: Path) -> None:
    root, _src = _write_tiny_artifact(tmp_path / "art")
    loaded, meta = load_huginn_from_artifact(
        root,
        verify_manifest=False,
        skip_pin_arch_check=True,
        device="cuda",
        dtype=torch.bfloat16,
    )
    assert meta["placement_asserted"] is True
    assert meta["actual_device_type"] == "cuda"
    assert meta["actual_dtype"] == str(torch.bfloat16)
    for _, p in loaded.named_parameters():
        assert p.device.type == "cuda"
        assert p.dtype == torch.bfloat16


def test_loader_cpu_placement_asserted_and_no_fp32_params(tmp_path: Path) -> None:
    root, src = _write_tiny_artifact(tmp_path / "art", seed=5)
    loaded, meta = load_huginn_from_artifact(
        root,
        verify_manifest=False,
        skip_pin_arch_check=True,
        device="cpu",
        dtype=torch.bfloat16,
    )
    assert meta["construction"] == "meta_assign_placed_tensors"
    assert meta["placement_asserted"] is True
    assert meta["actual_device_type"] == "cpu"
    assert meta["actual_dtype"] == "torch.bfloat16"
    assert meta["parameter_count"] > 0
    # Actual counts — not merely requested settings.
    placement = assert_loaded_placement(
        loaded, device=torch.device("cpu"), dtype=torch.bfloat16
    )
    assert placement["parameter_count"] == meta["parameter_count"]
    for _, p in loaded.named_parameters():
        assert p.dtype == torch.bfloat16
        assert p.device.type == "cpu"
    # Smoke forward still works.
    tokens = torch.randint(0, src.cfg.vocab_size, (1, 3))
    with torch.no_grad():
        logits = loaded(tokens)
    assert logits.shape[-1] == src.cfg.vocab_size


def test_fixture_metadata_hashes_match_manifest() -> None:
    report = verify_fixture_metadata_hashes(FIXTURE)
    assert report["mismatch_count"] == 0
    assert "config.json" in report["verified"]
    assert "model.safetensors.index.json" in report["verified"]
    assert "tokenizer/tokenizer_config.json" in report["verified"]
    # Weight shards / tokenizer.json intentionally absent from fixture.
    assert any(p.startswith("model-") for p in report["skipped_absent"])
    assert "tokenizer/tokenizer.json" in report["skipped_absent"]


def test_tokenizer_specials_no_silent_defaults() -> None:
    meta = load_special_token_metadata(FIXTURE / "tokenizer")
    assert meta["bos_token"] == PINNED_BOS_TOKEN
    assert meta["eos_token"] == PINNED_EOS_TOKEN
    assert meta["bos_token_id"] == PINNED_BOS_TOKEN_ID
    assert meta["eos_token_id"] == PINNED_EOS_TOKEN_ID
    assert meta["matches_pinned_bos"] and meta["matches_pinned_eos"]
    assert meta["pinned_vocab_size"] == PINNED_MODEL_ARCHITECTURE["vocab_size"]
    # Missing decoder entry must raise (no silent default).
    with pytest.raises(TokenizerError, match="no resolvable id"):
        from routerinterp.runtime.tokenizer import _require_special_id

        _require_special_id(
            "<|nope|>",
            config={"added_tokens_decoder": {}},
            tokenizer=None,
        )


def test_explicit_bos_eos_encode_behavior(tmp_path: Path) -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    from routerinterp.runtime.tokenizer import CheckpointTokenizer

    tok_dir = tmp_path / "tokenizer"
    tok_dir.mkdir()
    # Mirror upstream specials at ids 0/1.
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
    loaded.assert_pinned_specials()
    ids = loaded.encode(
        "hello world",
        add_special_tokens=False,
        add_bos=True,
        add_eos=True,
    )
    assert ids[0] == PINNED_BOS_TOKEN_ID
    assert ids[-1] == PINNED_EOS_TOKEN_ID


def test_cached_batching_routing_after_completed_recurrences() -> None:
    model = build_tiny_huginn(seed=6)
    tokens = torch.randint(0, model.cfg.vocab_size, (1, 5))
    n_meas = model.cfg.huginn_recurrent_layers
    completed = 1 if model.cfg.loop_times > 1 else 0
    with torch.no_grad():
        cache_b1 = model.build_prefix_cache(
            tokens, kind="h1_three_layer", completed_recurrences=completed
        )
        ref = model.continue_from_cache(
            cache_b1,
            h1_measurement_layers=n_meas,
            return_routing=True,
            compute_logits=False,
        )
        batched = model.replicate_prefix_cache(cache_b1, batch_size=3)
        out = model.continue_from_cache(
            batched,
            h1_measurement_layers=n_meas,
            return_routing=True,
            compute_logits=False,
        )
    assert isinstance(ref, dict) and isinstance(out, dict)
    for key, ref_trace in ref["routing"].items():
        bat_trace = out["routing"][key]
        for i in range(3):
            assert torch.equal(
                bat_trace.indices[i : i + 1], ref_trace.indices
            ), f"indices mismatch row={i} key={key}"
            assert torch.allclose(
                bat_trace.scores[i : i + 1],
                ref_trace.scores,
                atol=1e-5,
                rtol=1e-5,
            ), f"scores mismatch row={i} key={key}"


def test_workspace_redaction_and_smoke_plan_not_launched() -> None:
    dirty = "token_id: ak-ABC123secret token_secret=as-SECRETvalue"
    clean = redact_secrets(dirty)
    assert "ak-ABC123secret" not in clean
    assert "***REDACTED***" in clean
    plan = build_minimal_pytorch_modal_plan()
    assert plan["launched"] is False
    assert plan["status"] == "plan_only_not_launched"
    assert plan["gpu"] == "L40S"
    assert plan["authorization_required"] is True
    assert plan["stages"][1]["timeout_seconds"] == 900.0
    assert "estimated_maximum_usd" in plan
    # Default verify remains non-executing in unit tests.
    report = verify_workspace_readonly(execute=False)
    assert report.executed is False
    assert report.launched_jobs is False
