"""T010-R5 checkpoint provenance correction. No GPU and no paid execution."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from routerinterp.execution.budget import PreflightError
from routerinterp.fidelity.numerical_policy import (
    LOCKED_POLICY,
    POLICY_ID,
    NumericalPolicyMismatchError,
)
from routerinterp.instrumentation.conditions import run_causal_condition
from routerinterp.instrumentation.geometry import assert_checkpoint_provenance
from routerinterp.models.pins import load_huginn_pins
from routerinterp.representations import execute_t010_smoke, job
from routerinterp.representations.authorization import budget_status
from routerinterp.representations.capture import capture_end_of_core
from routerinterp.representations.errors import ExtractionError
from routerinterp.representations.extract import (
    extract_discovery_partitions,
    extract_one,
)
from routerinterp.representations.job import launch_modal_pretrained_extraction
from routerinterp.representations.runtime import (
    bind_verified_checkpoint_provenance,
    verify_pretrained_checkpoint,
)
from routerinterp.representations.spec import (
    BASELINE,
    EXECUTE_ENV,
    FULL_RUN_DISABLED,
    R4_SMOKE_RUN_ID,
    T010_R4_ARCHIVE_COMMIT,
    T010_R4_PAID_EXECUTION_AUTHORIZED,
    T010_R5_PAID_EXECUTION_AUTHORIZED,
)
from routerinterp.runtime.fixtures import build_tiny_huginn
from routerinterp.runtime.load import load_huginn_from_artifact


def _write_tiny_artifact(tmp_path: Path, seed: int = 4) -> Path:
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
    return tmp_path


def test_r5_baseline_and_no_additional_paid_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert T010_R4_ARCHIVE_COMMIT == "9593fcbf9546f38886407e1ff42e440951aef125"
    assert BASELINE == "9593fcbf9546f38886407e1ff42e440951aef125"
    assert T010_R4_PAID_EXECUTION_AUTHORIZED is True
    assert T010_R5_PAID_EXECUTION_AUTHORIZED is False
    assert FULL_RUN_DISABLED is True
    assert POLICY_ID == "ITR-01-R3-path-C-locked"
    assert LOCKED_POLICY.dtype_name == "bfloat16"
    status = budget_status()
    assert status["gpu_jobs_authorized"] is False
    assert status["additional_paid_execution_authorized"] is False
    assert status["r5_paid_execution_authorized"] is False
    monkeypatch.setenv(EXECUTE_ENV, "1")
    with pytest.raises(PreflightError, match="T010-R5 paid execution"):
        launch_modal_pretrained_extraction(R4_SMOKE_RUN_ID)
    assert "T010-R5 paid execution is not authorized" in inspect.getsource(
        execute_t010_smoke.preflight
    )


def test_loader_metadata_omits_checkpoint_identity(tmp_path: Path) -> None:
    root = _write_tiny_artifact(tmp_path / "art")
    _loaded, meta = load_huginn_from_artifact(
        root,
        verify_manifest=False,
        skip_pin_arch_check=True,
        device="cpu",
        dtype=torch.bfloat16,
    )
    assert meta["placement_asserted"] is True
    assert "manifest_sha256" not in meta
    assert "checkpoint_id" not in meta
    assert "hub_revision" not in meta
    with pytest.raises(ExtractionError, match="manifest_sha256"):
        bind_verified_checkpoint_provenance(meta)


def test_bind_requires_verified_pinned_manifest_then_writes_identity() -> None:
    pins = load_huginn_pins()
    loader_shaped = {
        "artifact_dir": "/models/moe_huginn/500b",
        "requested_device": "cuda",
        "requested_dtype": "torch.bfloat16",
        "manifest_sha256": pins.manifest_sha256,
        "placement_asserted": True,
        "construction": "meta_assign_placed_tensors",
    }
    with pytest.raises(NumericalPolicyMismatchError, match="checkpoint_id"):
        assert_checkpoint_provenance(
            loader_shaped,
            expected_manifest_sha256=pins.manifest_sha256,
            expected_checkpoint_id=pins.checkpoint_id,
            expected_hub_revision=pins.hub_revision,
        )
    bound = bind_verified_checkpoint_provenance(loader_shaped)
    assert bound["checkpoint_id"] == pins.checkpoint_id
    assert bound["hub_revision"] == pins.hub_revision
    assert bound["manifest_sha256"] == pins.manifest_sha256
    provenance = assert_checkpoint_provenance(
        bound,
        expected_manifest_sha256=pins.manifest_sha256,
        expected_checkpoint_id=pins.checkpoint_id,
        expected_hub_revision=pins.hub_revision,
    )
    assert provenance["ok"] is True
    assert provenance["checkpoint_id"] == pins.checkpoint_id
    assert provenance["hub_revision"] == pins.hub_revision


def test_bind_and_provenance_reject_missing_or_incorrect_identity() -> None:
    pins = load_huginn_pins()
    with pytest.raises(ExtractionError, match="manifest_sha256"):
        bind_verified_checkpoint_provenance({"checkpoint_id": pins.checkpoint_id})
    with pytest.raises(ExtractionError, match="manifest_sha256"):
        bind_verified_checkpoint_provenance({"manifest_sha256": "0" * 64})
    with pytest.raises(ExtractionError, match="checkpoint_id"):
        bind_verified_checkpoint_provenance(
            {
                "manifest_sha256": pins.manifest_sha256,
                "checkpoint_id": "checkpoint_0000000",
            }
        )
    with pytest.raises(ExtractionError, match="hub_revision"):
        bind_verified_checkpoint_provenance(
            {
                "manifest_sha256": pins.manifest_sha256,
                "hub_revision": "0" * 40,
            }
        )
    with pytest.raises(NumericalPolicyMismatchError, match="checkpoint_id"):
        assert_checkpoint_provenance(
            {
                "manifest_sha256": pins.manifest_sha256,
                "hub_revision": pins.hub_revision,
            },
            expected_manifest_sha256=pins.manifest_sha256,
            expected_checkpoint_id=pins.checkpoint_id,
            expected_hub_revision=pins.hub_revision,
        )
    with pytest.raises(NumericalPolicyMismatchError, match="checkpoint_id"):
        assert_checkpoint_provenance(
            {
                "manifest_sha256": pins.manifest_sha256,
                "checkpoint_id": "checkpoint_0000000",
                "hub_revision": pins.hub_revision,
            },
            expected_manifest_sha256=pins.manifest_sha256,
            expected_checkpoint_id=pins.checkpoint_id,
            expected_hub_revision=pins.hub_revision,
        )
    with pytest.raises(NumericalPolicyMismatchError, match="hub_revision"):
        assert_checkpoint_provenance(
            {
                "manifest_sha256": pins.manifest_sha256,
                "checkpoint_id": pins.checkpoint_id,
                "hub_revision": "0" * 40,
            },
            expected_manifest_sha256=pins.manifest_sha256,
            expected_checkpoint_id=pins.checkpoint_id,
            expected_hub_revision=pins.hub_revision,
        )


def test_verified_metadata_is_passed_through_extraction_and_reproduction() -> None:
    body = inspect.getsource(job.run_pretrained_extraction_body)
    extract_source = inspect.getsource(extract_discovery_partitions)
    one_source = inspect.getsource(extract_one)
    capture_source = inspect.getsource(capture_end_of_core)
    reproduction = inspect.getsource(job._repeat_one_narrative)
    causal = inspect.getsource(run_causal_condition)
    bind_at = body.index("bind_verified_checkpoint_provenance")
    verify_at = body.index("verify_pretrained_checkpoint")
    extract_at = body.index("extract_discovery_partitions")
    reproduce_at = body.index("_repeat_one_narrative")
    assert bind_at < verify_at < extract_at < reproduce_at
    assert "load_meta=load_meta" in body
    assert body.count("load_meta=load_meta") >= 2
    assert "load_meta=load_meta" in extract_source
    assert "load_meta=load_meta" in one_source
    assert "verify_pretrained_checkpoint(model, load_meta)" in capture_source
    assert "load_meta=load_meta" in capture_source
    assert "load_meta=load_meta" in reproduction
    assert "load_meta=load_meta" in causal
    fixture = build_tiny_huginn(seed=0)
    with pytest.raises(ExtractionError, match="CPU fixture"):
        verify_pretrained_checkpoint(
            fixture,
            bind_verified_checkpoint_provenance(
                {"manifest_sha256": load_huginn_pins().manifest_sha256}
            ),
        )


def test_numerical_policy_file_untouched_by_r5() -> None:
    source = Path("src/routerinterp/fidelity/numerical_policy.py").read_text(
        encoding="utf-8"
    )
    assert 'POLICY_ID = "ITR-01-R3-path-C-locked"' in source
    assert "bind_verified_checkpoint_provenance" not in source


def test_historical_r4_evidence_preserved() -> None:
    assert Path("execution_records/t010_r4/summary.json").is_file()
    assert Path("execution_records/t010_r4/report.md").is_file()
    summary = json.loads(
        Path("execution_records/t010_r4/summary.json").read_text(encoding="utf-8")
    )
    assert summary["error"] == "provenance.checkpoint_id must be a non-empty string"
    assert summary["scientific_acceptance_met"] is False
