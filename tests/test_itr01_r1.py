"""ITR-01-R1 — source fidelity remediation and validation preparation."""

from __future__ import annotations

from pathlib import Path

import torch

from routerinterp.fidelity.behavioral_carryover import (
    AGREEMENT_MIN,
    build_behavioral_carryover_prepare_report,
)
from routerinterp.fidelity.differential_study import (
    PATHS,
    gate_mass_tvd,
    preregistered_floor_criterion,
    unordered_top2_disagreement,
)
from routerinterp.fidelity.prepare_itr01_r1 import (
    BASELINE_SHA,
    rmsnorm_f1_validation,
)
from routerinterp.runtime.config import HuginnRuntimeConfig
from routerinterp.runtime.norms import GroupRMSNorm, GroupRMSNormLegacyFp32Gain
from routerinterp.runtime.references import (
    ref_rmsnorm_affine,
    ref_rmsnorm_affine_legacy_fp32_gain,
)


def test_baseline() -> None:
    assert BASELINE_SHA == "f561e4b7d0b764ec767b8b55b11ac627c33390cb"


def test_rmsnorm_kernel_semantics_bf16_fixture() -> None:
    report = rmsnorm_f1_validation(seed=1, dim=64)
    assert report["fixture_passes_under_correction"] is True
    assert report["fixture_fails_under_legacy"] is True
    assert report["ok"] is True


def test_legacy_path_explicitly_identified() -> None:
    gamma = torch.tensor([0.1, -0.05], dtype=torch.bfloat16)
    x = torch.randn(1, 2, 2, dtype=torch.bfloat16)
    legacy = GroupRMSNormLegacyFp32Gain(2)
    legacy.weight = torch.nn.Parameter(gamma.clone())
    assert legacy.affine_gain_mode == "legacy_fp32_gain"
    assert legacy.weight.dtype == torch.bfloat16
    y = legacy(x)
    expected = ref_rmsnorm_affine_legacy_fp32_gain(x, gamma)
    assert (y.float() - expected.float()).abs().max().item() == 0.0
    # Differs from kernel semantics.
    kernel = ref_rmsnorm_affine(x, gamma)
    assert (y.float() - kernel.float()).abs().max().item() > 0.0


def test_corrected_matches_kernel_reference() -> None:
    torch.manual_seed(0)
    gamma = (torch.randn(8) * 0.1).to(torch.bfloat16)
    x = torch.randn(2, 3, 8, dtype=torch.bfloat16)
    mod = GroupRMSNorm(8)
    mod.weight = torch.nn.Parameter(gamma.clone())
    assert mod.affine_gain_mode == "kernel_param_dtype"
    assert mod.weight.dtype == torch.bfloat16
    y = mod(x)
    expected = ref_rmsnorm_affine(x, gamma)
    assert (y.float() - expected.float()).abs().max().item() == 0.0


def test_four_paths_and_path_c_not_independent() -> None:
    assert {p.path_id for p in PATHS} == {"A", "B", "C", "D"}
    path_c = next(p for p in PATHS if p.path_id == "C")
    path_d = next(p for p in PATHS if p.path_id == "D")
    assert path_c.is_independent_comparator is False
    assert path_d.is_independent_comparator is True
    cfg_a = HuginnRuntimeConfig(
        rmsnorm_affine_gain_mode="legacy_fp32_gain",
        attention_backend="eager",
        path_label="A",
    )
    cfg_c = HuginnRuntimeConfig(
        rmsnorm_affine_gain_mode="kernel_param_dtype",
        attention_backend="sdpa_flash",
        path_label="C",
    )
    assert cfg_a.attention_backend == "eager"
    assert cfg_c.attention_backend == "sdpa_flash"


def test_floor_criterion_preregistered_zero_handling() -> None:
    floor = preregistered_floor_criterion()
    assert floor["post_hoc_threshold_adjustment_forbidden"] is True
    assert floor["locked_before_execution"] is True
    zero = floor["benign_floor_definition"]["zero_floor_handling"]
    assert "exactly 0" in floor["acceptance"]["when_floor_zero"] or "0" in str(
        zero["if_floor_equals_zero"]
    )


def test_metric_helpers() -> None:
    assert unordered_top2_disagreement([1, 2], [2, 1]) is False
    assert unordered_top2_disagreement([1, 2], [1, 3]) is True
    assert abs(gate_mass_tvd([0.5, 0.5], [0.5, 0.5]) - 0.0) < 1e-12
    assert abs(gate_mass_tvd([1.0, 0.0], [0.0, 1.0]) - 1.0) < 1e-12


def test_behavioral_carryover_acceptance() -> None:
    report = build_behavioral_carryover_prepare_report()
    assert report["acceptance"]["item_level_prediction_agreement_min"] == AGREEMENT_MIN
    assert report["acceptance"]["original_b1_b2_status"] == (
        "historical_behavioral_sanity_checks_only"
    )
    assert report["ok"] is True


def test_itr01_report_archived(tmp_path: Path) -> None:
    report = Path("reviews/ITR-01.md")
    text = report.read_text(encoding="utf-8")
    assert "ITR-01: independent technical review" in text
    assert "## B. Research-lead disposition (ITR-01-R1)" in text
    assert "FAIL — REMEDIATION REQUIRED" in text
    # Section A must remain (verbatim archive).
    assert "Exact reviewed commit" in text
