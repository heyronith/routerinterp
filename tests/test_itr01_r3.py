"""ITR-01-R3 numerical policy lock, contrast guards, and prepare gates."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from routerinterp.fidelity.behavioral_r3_estimate import (
    BEHAVIORAL_CEILING_USD,
    behavioral_cost_plan,
)
from routerinterp.fidelity.numerical_policy import (
    LOCKED_POLICY,
    NumericalPolicyMismatchError,
    assert_matched_contrast_geometry,
    assert_optimizations_disabled,
    assert_scientific_batch_geometry,
    bounded_fidelity_claim,
    locked_policy_dict,
)
from routerinterp.fidelity.prepare_itr01_r3 import build_prepare_report

ROOT = Path(__file__).resolve().parents[1]


def test_locked_policy_path_c_contract() -> None:
    p = locked_policy_dict()
    assert p["path_id"] == "C"
    assert p["rmsnorm_affine_gain_mode"] == "kernel_param_dtype"
    assert p["attention_backend"] == "sdpa_flash"
    assert p["dtype_name"] == "bfloat16"
    assert p["torch_cuda_pin"] == "2.6.0+cu124"
    assert p["gpu"] == "L40S"
    assert p["scientific_batch_size"] == 1
    assert p["scientific_row_index"] == 0
    assert p["intervention_batching_allowed"] is False
    # Blanket cache flag stays False; T006 validated configs are listed separately.
    assert p["prefix_cache_optimization_allowed"] is False
    assert "prefix_cache_validated_configs" in p
    assert p["stock_xllm_kernel_equivalence_established"] is False
    assert p["universal_detectable_effect_floor_pp"] is None


def test_bounded_fidelity_claim_forbids_6pct_mde() -> None:
    claim = bounded_fidelity_claim()
    assert "Exact equivalence to stock xLLM CUDA kernels has not been established" in (
        claim["claim"]
    )
    assert claim["forbid_universal_6pct_mde"] is True
    assert claim["universal_minimum_detectable_effect_pp"] is None
    assert claim["stock_xllm_kernel_equivalence_established"] is False


def test_reject_mismatched_batch_shapes() -> None:
    a = torch.zeros(1, 8)
    b = torch.zeros(2, 8)
    with pytest.raises(NumericalPolicyMismatchError, match="batch shapes"):
        assert_matched_contrast_geometry(tokens_a=a, tokens_b=b)


def test_reject_mismatched_row_positions() -> None:
    a = torch.zeros(2, 8)
    b = torch.zeros(2, 8)
    with pytest.raises(NumericalPolicyMismatchError, match="row positions"):
        assert_matched_contrast_geometry(tokens_a=a, tokens_b=b, row_a=0, row_b=1)


def test_reject_mismatched_numerical_policies() -> None:
    a = torch.zeros(1, 8)
    b = torch.zeros(1, 8)
    other = locked_policy_dict()
    other["path_id"] = "B"
    with pytest.raises(NumericalPolicyMismatchError, match="numerical policy"):
        assert_matched_contrast_geometry(
            tokens_a=a, tokens_b=b, policy_a=LOCKED_POLICY, policy_b=other
        )


def test_reject_non_scientific_batch() -> None:
    tokens = torch.zeros(4, 16)
    with pytest.raises(NumericalPolicyMismatchError, match="batch shape"):
        assert_scientific_batch_geometry(tokens)


def test_reject_optimizations_until_validated() -> None:
    from routerinterp.fidelity.numerical_policy import (
        assert_prefix_cache_config_allowed,
    )

    with pytest.raises(NumericalPolicyMismatchError, match="intervention batching"):
        assert_optimizations_disabled(intervention_batching=True)
    with pytest.raises(NumericalPolicyMismatchError, match="prefix-cache"):
        assert_optimizations_disabled(prefix_cache=True)
    ok = assert_prefix_cache_config_allowed(
        kind="h1_three_layer", completed_recurrences=4, seq_len=128
    )
    assert ok["validated"] is True
    with pytest.raises(NumericalPolicyMismatchError, match="outside T006-validated"):
        assert_prefix_cache_config_allowed(
            kind="h1_three_layer", completed_recurrences=4, seq_len=64
        )


def test_behavioral_cost_within_campaign_headroom() -> None:
    plan = behavioral_cost_plan()
    assert plan["ceiling_usd"] == BEHAVIORAL_CEILING_USD
    assert plan["campaign_ceiling_usd"] == 3.0
    assert plan["within_ceiling"] is True
    assert plan["breakdown_usd"]["total"] <= BEHAVIORAL_CEILING_USD + 1e-9
    assert plan["no_stock_xllm_install"] is True
    assert plan["no_differential_rerun"] is True
    assert plan["no_automatic_retries"] is True


def test_two_x_retirement_not_retroactive() -> None:
    path = (
        ROOT
        / "execution_records/itr01_r3"
        / "two_x_criterion_prospective_retirement.json"
    )
    assert path.is_file()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["retroactive_rewrite_forbidden"] is True
    assert data["failed_comparisons_remain_failed"] is True
    assert data["examples_preserved"]["B_vs_D_R2A"]["ok_scientific"] is False


def test_f6_escalated_to_major() -> None:
    path = ROOT / "execution_records/itr01_r3/outstanding_findings.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    f6 = next(f for f in data["findings"] if f["id"] == "ITR-01-F6")
    assert f6["severity"] == "Major"
    assert f6["prior_severity"] == "Minor"


def test_stock_fa2_wording_is_probe() -> None:
    path = ROOT / "execution_records/itr01_r3/outstanding_findings.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    stock = next(f for f in data["findings"] if f["id"] == "stock_fa2_event")
    assert "failed FA2 dependency installation probe" in stock["disposition"]
    assert "completed stock xLLM build" in stock["disposition"]


def test_research_lead_disposition_exists() -> None:
    path = ROOT / "reviews/ITR-01-RESPONSE-R3.md"
    text = path.read_text(encoding="utf-8")
    assert "prospective" in text.lower()
    assert "Exact equivalence to stock xLLM" in text
    assert "ITR-01-F6" in text


def test_prepare_report_offline(tmp_path: Path) -> None:
    # Write into an isolated root so historical execution_records stay untouched.
    report = build_prepare_report(root=tmp_path)
    assert report["policy_id"] == LOCKED_POLICY.policy_id
    assert report["no_T006"] is True
    assert report["behavioral_preflight_ok"] is True
    assert report["ok"] is True
    assert (tmp_path / "execution_records/itr01_r3/SUMMARY.json").is_file()
