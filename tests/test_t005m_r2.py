"""T005-M-R2: native artifact compatibility using real Hub metadata ($0)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from routerinterp.execution.workspace_verify import (
    prepare_workspace_verification_plan,
    verify_workspace_readonly,
)
from routerinterp.runtime.config import HuginnRuntimeConfig
from routerinterp.runtime.differential import differential_report
from routerinterp.runtime.fixtures import build_tiny_huginn
from routerinterp.runtime.load import (
    CheckpointLoadError,
    config_from_artifact,
    read_weight_index,
    remap_output_keys,
    validate_architecture_against_pinned,
    verify_tensor_catalog_against_index,
)
from routerinterp.runtime.native_metadata import (
    PINNED_BOS_TOKEN,
    PINNED_BOS_TOKEN_ID,
    PINNED_EOS_TOKEN,
    PINNED_EOS_TOKEN_ID,
    PINNED_MANIFEST_MODEL,
    PINNED_MODEL_ARCHITECTURE,
    PINNED_SHARD_NAMES,
    expected_tensor_shapes,
    unwrap_native_config,
)
from routerinterp.runtime.tokenizer import load_special_token_metadata

FIXTURE = Path("tests/fixtures/huginn_500b_metadata")


def test_fixture_provenance_no_weight_shards() -> None:
    assert FIXTURE.is_dir()
    prov = json.loads((FIXTURE / "PROVENANCE.json").read_text(encoding="utf-8"))
    assert prov["retrieved"] == "metadata_only_no_weight_shards"
    assert not list(FIXTURE.glob("model-*.safetensors"))
    assert not (FIXTURE / "tokenizer" / "tokenizer.json").exists()


def test_native_nested_config_parses_and_matches_pins() -> None:
    config = json.loads((FIXTURE / "config.json").read_text(encoding="utf-8"))
    model, tok = unwrap_native_config(config)
    assert "arch" not in config  # nested, not flat top-level
    assert model["arch"] == "huginn"
    cfg = config_from_artifact(config)
    assert cfg.model_dim == 1536
    assert cfg.loop_times == 8
    assert cfg.num_layers == 28
    report = validate_architecture_against_pinned(model, strict_pinned=True)
    assert not report["mismatches"]
    assert set(PINNED_MODEL_ARCHITECTURE) <= set(report["checked"])
    assert tok["type"] == "huggingface"
    assert tok["path"] == "tokenizer"


def test_tensor_index_names_shapes_and_shards() -> None:
    weight_map, index_meta = read_weight_index(FIXTURE)
    cfg = HuginnRuntimeConfig()  # full Huginn defaults match pins
    catalog = verify_tensor_catalog_against_index(
        weight_map, cfg, index_metadata=index_meta
    )
    assert catalog["tensor_count"] == PINNED_MANIFEST_MODEL["tensor_count"]
    assert catalog["shards"] == list(PINNED_SHARD_NAMES)
    assert index_meta.get("total_size") == 17566503936
    shapes = expected_tensor_shapes(cfg)
    assert set(shapes) == set(weight_map)
    assert shapes["embed.weight"] == (250624, 1536)
    assert shapes["layers.0.moe.experts.weight1"] == (25 * 2432, 1536)
    assert shapes["output.output.weight"] == (250624, 1536)


def test_manifest_metadata_model_block() -> None:
    manifest = json.loads(
        (FIXTURE / "artifact_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["manifest_sha256"] == (
        "9737e9164c83537845fc809a1f5217655f7587e3e0c29b632c77ff02dc33b421"
    )
    assert manifest["source"]["checkpoint_id"] == "checkpoint_0119210"
    assert manifest["model"] == PINNED_MANIFEST_MODEL


def test_remap_detects_duplicate_after_collision() -> None:
    state = {
        "output.final_norm.weight": torch.zeros(4),
        "final_norm.weight": torch.ones(4),  # collides after remap target
    }
    with pytest.raises(CheckpointLoadError, match="duplicate key after remap"):
        remap_output_keys(state)


def test_tokenizer_bos_eos_from_native_metadata() -> None:
    meta = load_special_token_metadata(FIXTURE / "tokenizer")
    assert meta["bos_token"] == PINNED_BOS_TOKEN
    assert meta["eos_token"] == PINNED_EOS_TOKEN
    assert meta["bos_token_id"] == PINNED_BOS_TOKEN_ID
    assert meta["eos_token_id"] == PINNED_EOS_TOKEN_ID
    assert meta["matches_pinned_bos"] is True
    assert meta["matches_pinned_eos"] is True


def test_h1_rejects_beyond_final_recurrence() -> None:
    model = build_tiny_huginn(seed=0)
    tokens = torch.randint(0, model.cfg.vocab_size, (1, 4))
    with pytest.raises(ValueError, match="beyond final recurrence"):
        model.build_prefix_cache(
            tokens,
            kind="h1_three_layer",
            completed_recurrences=model.cfg.loop_times,
        )
    with pytest.raises(ValueError, match="beyond final recurrence"):
        model.h1_three_layer_reference(
            tokens, completed_recurrences=model.cfg.loop_times
        )


def test_cached_intervention_batching_identical_states() -> None:
    model = build_tiny_huginn(seed=1)
    tokens = torch.randint(0, model.cfg.vocab_size, (1, 5))
    n_meas = model.cfg.huginn_recurrent_layers
    with torch.no_grad():
        cache_b1 = model.build_prefix_cache(
            tokens, kind="h1_three_layer", completed_recurrences=0
        )
        ref = model.continue_from_cache(
            cache_b1,
            h1_measurement_layers=n_meas,
            return_routing=True,
            compute_logits=True,
        )
        batched_cache = model.replicate_prefix_cache(cache_b1, batch_size=3)
        assert batched_cache.hidden.shape[0] == 3
        # Identical initial states across rows.
        assert torch.equal(batched_cache.hidden[0], batched_cache.hidden[1])
        assert torch.equal(batched_cache.hidden[0], batched_cache.hidden[2])
        out = model.continue_from_cache(
            batched_cache,
            h1_measurement_layers=n_meas,
            return_routing=True,
            compute_logits=True,
        )
    assert isinstance(ref, dict) and isinstance(out, dict)
    for i in range(3):
        assert torch.allclose(
            out["hidden"][i : i + 1], ref["hidden"], atol=1e-5, rtol=1e-5
        )
        assert torch.allclose(
            out["logits"][i : i + 1], ref["logits"], atol=1e-5, rtol=1e-5
        )


def test_differential_distinguishes_formula_vs_upstream() -> None:
    report = differential_report()
    assert "formula_level" in report["comparison_kinds"]
    assert "upstream_xllm_differential" in report["comparison_kinds"]
    assert "formula_level_checks" in report
    assert report["upstream_xllm_differential"]["available"] in {True, False}
    assert "Formula-level checks" in report["claim"]


def test_workspace_readonly_verification_prep() -> None:
    plan = prepare_workspace_verification_plan()
    assert plan["launches_jobs"] is False
    assert plan["billable"] is False
    names = {c["name"] for c in plan["commands"]}
    assert "profile_current" in names
    assert "billing_summary" in names
    report = verify_workspace_readonly(execute=False)
    assert report.launched_jobs is False
    assert report.executed is False
    assert report.as_dict()["checks"]["plan"]["launches_jobs"] is False
