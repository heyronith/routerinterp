"""T008-A instrumentation validation preparation tests ($0; no paid launch)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from routerinterp.fidelity.numerical_policy import NumericalPolicyMismatchError
from routerinterp.fidelity.path_switching import apply_computational_path
from routerinterp.instrumentation.geometry import (
    assert_pretrained_execution_gates,
    is_cpu_fixture_model,
)
from routerinterp.instrumentation.hooks import assert_complete_measurement_records
from routerinterp.instrumentation.positive_control import (
    ENGINEERING_POSITIVE_CONTROL_ID,
    run_engineering_positive_control,
)
from routerinterp.runtime.attention import CausalAttention
from routerinterp.runtime.config import tiny_fixture_config
from routerinterp.runtime.fixtures import build_tiny_huginn
from routerinterp.runtime.norms import GroupRMSNorm
from routerinterp.validation.t008_campaign import (
    campaign_suite_plan,
    run_cpu_fixture_campaign_smoke,
)
from routerinterp.validation.t008_estimate import campaign_cost_plan
from routerinterp.validation.t008_preflight import (
    EXPECTED_CHECKPOINT_ID,
    EXPECTED_HUB_REVISION,
    EXPECTED_MANIFEST_SHA256,
    build_cpu_preflight_report,
)
from routerinterp.validation.t008_prepare import write_prepare_artifacts
from routerinterp.validation.t008_preregistration import statistical_preregistration


def _tiny(*, loop_times: int = 4):
    cfg = tiny_fixture_config(loop_times=loop_times)
    model = build_tiny_huginn(seed=0, cfg=cfg)
    tokens = torch.randint(0, model.cfg.vocab_size, (1, 8))
    return model, tokens


def test_path_c_cfg_metadata_refreshed_after_inplace_switch() -> None:
    model, _ = _tiny()
    # Start from a non-C label if possible.
    prior = apply_computational_path(model, "A")
    assert prior["cfg_path_label"] == "A"
    assert model.cfg.path_label == "A"
    switched = apply_computational_path(model, "C")
    assert switched["cfg_metadata_refreshed"] is True
    assert model.cfg.path_label == "C"
    assert model.cfg.attention_backend == switched["attention_backend"]
    assert model.cfg.rmsnorm_affine_gain_mode == switched["rmsnorm_affine_gain_mode"]
    for module in model.modules():
        if isinstance(module, CausalAttention):
            assert module.attention_backend == model.cfg.attention_backend
        if isinstance(module, GroupRMSNorm):
            assert module.affine_gain_mode == model.cfg.rmsnorm_affine_gain_mode


def test_zero_bias_control_cannot_be_bypassed() -> None:
    model, tokens = _tiny()
    with pytest.raises(ValueError, match="mandatory"):
        run_engineering_positive_control(
            model, tokens, intervention_iteration=0, run_zero_bias_control=False
        )


def test_complete_measurement_records_required() -> None:
    model, tokens = _tiny()
    from routerinterp.instrumentation.conditions import run_causal_condition

    rec = run_causal_condition(
        model, tokens, condition="A", intervention_iteration=0
    )
    report = assert_complete_measurement_records(rec)
    assert report["ok"]
    assert report["all_finite"]
    # Break finiteness.
    rec.logits = torch.tensor([[float("nan")]])
    with pytest.raises(ValueError, match="non-finite"):
        assert_complete_measurement_records(rec)


def test_pretrained_gates_reject_cpu_fixture() -> None:
    model, _ = _tiny()
    assert is_cpu_fixture_model(model)
    with pytest.raises(NumericalPolicyMismatchError, match="fixture"):
        assert_pretrained_execution_gates(model, require_cuda_torch_build=False)


def test_campaign_cost_within_ceiling() -> None:
    plan = campaign_cost_plan()
    assert plan["ok"]
    assert plan["combined_estimate_usd"] <= plan["campaign_ceiling_usd"] + 1e-9
    assert plan["paid_launch_in_t008_a"] is False
    assert plan["intervention_batching_enabled"] is False


def test_statistical_preregistration_locks_pooled_criterion() -> None:
    prereg = statistical_preregistration()
    assert prereg["ok"]
    assert prereg["retired_per_site_2x_criterion_reinstated"] is False
    assert prereg["universal_6pct_detection_floor_imposed"] is False
    pooled = prereg["pooled_routing_disagreement_analysis"]
    assert pooled["unit_of_analysis"] == "prompt"
    assert pooled["acceptance"]["no_per_site_2x_multiplier"] is True
    zero = prereg["zero_denominator_handling"]
    assert "exactly 0.0" in zero["when_floor_rate_is_zero"]
    window = prereg["engineering_intervention_window"]
    assert window["control_id"] == ENGINEERING_POSITIVE_CONTROL_ID
    assert window["target_expert_id"] == 0
    assert window["logit_bias"] == 5.0


def test_preflight_exact_checkpoint_pins() -> None:
    report = build_cpu_preflight_report()
    assert report["ok"], report
    pins = report["checkpoint_pins"]["pinned"]
    assert pins["hub_revision"] == EXPECTED_HUB_REVISION
    assert pins["checkpoint_id"] == EXPECTED_CHECKPOINT_ID
    assert pins["manifest_sha256"] == EXPECTED_MANIFEST_SHA256
    assert report["cpu_fixture_allowance_in_pretrained"] is False
    assert report["paid_launch_authorized"] is False
    assert report["production_gates"]["zero_bias_bypass_forbidden"] is True


def test_cpu_fixture_campaign_smoke() -> None:
    model, tokens = _tiny(loop_times=4)
    smoke = run_cpu_fixture_campaign_smoke(model, tokens)
    assert smoke["ok"], smoke
    assert smoke["results"]["positive_control"]["target_expert_id"] == 0
    assert smoke["results"]["positive_control"]["logit_bias"] == 5.0
    assert smoke["results"]["abcd"]["complete_finite_records"] is True


def test_write_prepare_artifacts(tmp_path: Path) -> None:
    summary = write_prepare_artifacts(tmp_path)
    assert summary["ok"]
    assert summary["paid_launch_authorized"] is False
    assert (tmp_path / "SUMMARY.json").is_file()
    assert (tmp_path / "statistical_preregistration.json").is_file()
    assert (tmp_path / "execution_plan.json").is_file()
    assert (tmp_path / "campaign_cost_plan.json").is_file()
    assert (tmp_path / "engineering_intervention_window.json").is_file()
    prereg = json.loads(
        (tmp_path / "statistical_preregistration.json").read_text(encoding="utf-8")
    )
    assert prereg["gpu_execution_authorized_in_t008_a"] is False
    plan = campaign_suite_plan()
    assert "hooked_vs_unhooked_equality" in plan["tests"]
    assert plan["positive_control"]["logit_bias"] == 5.0


def test_modal_prepare_refuses_unauth_and_writes_report(tmp_path: Path) -> None:
    from modal_jobs.t008_runtime import (
        execute_cpu_preflight,
        execute_gpu_t008,
        write_prepare_report,
    )

    from routerinterp.execution.budget import PreflightError

    with pytest.raises(PreflightError, match="authorization missing"):
        execute_cpu_preflight(None)
    with pytest.raises(PreflightError, match="authorization missing"):
        execute_gpu_t008(None)
    report = write_prepare_report(tmp_path)
    assert report["ok"]
    assert report["paid_launch_authorized"] is False
    assert (tmp_path / "modal_detached_prepare.json").is_file()


def test_torch_exact_pin_gate_can_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch as real_torch

    from routerinterp.validation.t008_preflight import verify_torch_report

    monkeypatch.setattr(real_torch, "__version__", "2.15.0", raising=False)
    rep = verify_torch_report(require_exact_cuda_pin=True)
    assert rep["ok"] is False
    assert rep["exact_pin_match"] is False
