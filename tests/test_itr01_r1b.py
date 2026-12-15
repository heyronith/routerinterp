"""ITR-01-R1-B — final execution integration tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from modal_jobs.differential_runtime import (
    construct_differential_pipeline_locally,
    execute_l40s_differential_study,
    l40s_differential_study_job,
)

from routerinterp.execution.budget import PreflightError
from routerinterp.fidelity.differential_cpu_orchestration import (
    run_cpu_orchestration_demo,
)
from routerinterp.fidelity.differential_harness import (
    apply_floor_acceptance_to_comparison,
    benign_floor_from_batch_pair,
    compare_path_outputs,
    compare_per_layer_activations,
)
from routerinterp.fidelity.differential_job import (
    build_cpu_fixture_models,
    forward_path,
)
from routerinterp.fidelity.floor_acceptance import site_floor_acceptance
from routerinterp.fidelity.prepare_itr01_r1b import BASELINE_SHA
from routerinterp.fidelity.stock_xllm_modal_feasibility import (
    investigate_stock_xllm_fa2_on_modal,
    path_c_d_shared_numerical_dependencies,
)
from routerinterp.fidelity.tokenizer_prompts import (
    ensure_pinned_tokenizer,
    select_tokenizer_length_prompts,
)
from routerinterp.runtime.fixtures import expected_logical_layers


def test_baseline_sha() -> None:
    assert BASELINE_SHA == "7b65409c2e8aeb7d287cf48a3b671f4959538956"


def test_modal_placeholder_replaced() -> None:
    prep = construct_differential_pipeline_locally()
    assert prep["placeholder_replaced"] is True
    assert prep["function_qualname"] == l40s_differential_study_job.__qualname__
    assert "differential_job" in str(prep["remote_body"])
    assert prep["authorization_status"] in {"proposed", "active"}
    assert prep["retries"] == 0
    with pytest.raises(PreflightError):
        execute_l40s_differential_study(authorization=None)


def test_modal_stock_fa2_investigation_not_local_cpu_dispositive() -> None:
    report = investigate_stock_xllm_fa2_on_modal()
    assert report["ok"] is True
    assert report["verdict"]["local_cpu_infeasibility_is_not_dispositive"] is True
    assert report["verdict"]["fa3_compilation_forbidden"] is True
    assert report["verdict"]["paid_build_executed"] is False
    assert report["modal_target"]["gpu"] == "L40S"


def test_path_c_d_shared_kernel_documentation() -> None:
    shared = path_c_d_shared_numerical_dependencies()
    assert shared["ok"] is True
    assert shared["call_site_independence"]["same_python_call_site"] is False
    assert shared["shared_when_both_use_sdpa_flash"]["kernel_independence"] is False
    assert "Do not claim independence" in shared["shared_when_both_use_sdpa_flash"][
        "claim_forbidden"
    ]


def test_matched_token_denominators_and_floor_gates() -> None:
    mismatch = site_floor_acceptance(
        disagreement_rate=0.0,
        benign_floor_rate=0.0,
        n_tokens=10,
        floor_n_tokens=9,
    )
    assert mismatch["passed"] is False
    assert mismatch["reason"] == "token_denominator_mismatch"
    matched = site_floor_acceptance(
        disagreement_rate=0.0,
        benign_floor_rate=0.0,
        n_tokens=10,
        floor_n_tokens=10,
    )
    assert matched["passed"] is True


def test_per_layer_activations_and_floor_pipeline() -> None:
    models = build_cpu_fixture_models()
    expected = expected_logical_layers(models["B"].cfg)
    tokens = torch.randint(0, models["B"].cfg.vocab_size, (1, 4))
    out_b = forward_path(
        models["B"], tokens, path_id="B", identical_batch_init=True
    )
    out_d = forward_path(
        models["B"],
        tokens,
        path_id="D",
        identical_batch_init=True,
        force_path_d_eager=True,
    )
    assert "post_block" in out_b and "post_block" in out_d
    per_layer = compare_per_layer_activations(
        out_b["post_block"], out_d["post_block"], expected_sites=expected
    )
    assert per_layer["ok"] is True
    assert per_layer["n_sites"] == expected

    cmp = compare_path_outputs(
        out_b, out_d, n_experts=models["B"].cfg.num_experts, expected_sites=expected
    )
    assert cmp["per_layer_activations"] is not None
    assert cmp["ok"] is True

    out_b1 = forward_path(
        models["B"], tokens, path_id="B", identical_batch_init=True
    )
    out_b2 = forward_path(
        models["B"],
        tokens.repeat(2, 1),
        path_id="B",
        identical_batch_init=True,
    )
    floor = benign_floor_from_batch_pair(
        out_b1,
        out_b2,
        n_experts=models["B"].cfg.num_experts,
        expected_sites=expected,
    )
    assert floor["identical_batch_init_enforced"] is True
    assert floor["all_finite"] is True
    assert floor["routing_key_coverage_complete"] is True
    acc = apply_floor_acceptance_to_comparison(cmp, floor)
    assert acc["matched_token_denominators_enforced"] is True


def test_identical_batch_init_required_for_floor() -> None:
    models = build_cpu_fixture_models()
    expected = expected_logical_layers(models["B"].cfg)
    tokens = torch.randint(0, models["B"].cfg.vocab_size, (1, 3))
    out_b1 = forward_path(
        models["B"], tokens, path_id="B", identical_batch_init=False
    )
    out_b2 = forward_path(
        models["B"],
        tokens.repeat(2, 1),
        path_id="B",
        identical_batch_init=True,
    )
    with pytest.raises(RuntimeError, match="identical_batch_init"):
        benign_floor_from_batch_pair(
            out_b1,
            out_b2,
            n_experts=models["B"].cfg.num_experts,
            expected_sites=expected,
        )


def test_cpu_orchestration_recovery(tmp_path: Path) -> None:
    report = run_cpu_orchestration_demo(tmp_path)
    assert report["ok"] is True
    assert report["recovered"] is True
    assert report["partial_preserved_on_failure"] is True
    assert report["simulated_failure"] is not None


@pytest.mark.network
def test_tokenizer_ensure_and_bins() -> None:
    tok = ensure_pinned_tokenizer()
    assert tok.vocab_size > 1000
    prompts = select_tokenizer_length_prompts(tokenizer=tok, n_target=64)
    assert prompts["ok"] is True
    assert prompts["includes_256"] is True
    assert prompts["all_bins_covered"] is True
