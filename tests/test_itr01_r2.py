"""ITR-01-R2 — final corrections and differential execution readiness."""

from __future__ import annotations

import pytest
import torch
from modal_jobs.differential_runtime import (
    construct_differential_pipeline_locally,
    execute_l40s_differential_study,
    execute_stock_fa2_install,
)

from routerinterp.execution.budget import PreflightError
from routerinterp.fidelity.differential_job import (
    PINNED_SELECTION_SHA256,
    build_cpu_fixture_models,
    forward_path,
    load_pinned_differential_prompts,
    run_prompt_cell,
)
from routerinterp.fidelity.floor_acceptance import aggregate_site_floor_results
from routerinterp.fidelity.path_switching import apply_computational_path as switch_path
from routerinterp.fidelity.path_switching import (
    peak_memory_feasibility_report as mem_report,
)
from routerinterp.fidelity.path_switching import (
    shared_weight_pack,
    verify_path_d_shares_storage,
)
from routerinterp.fidelity.stock_fa2_install_job import run_stock_fa2_install_attempt
from routerinterp.runtime.fixtures import expected_logical_layers
from routerinterp.runtime.flash_backend import FlashAttentionUnavailableError


def test_single_allocation_memory_feasibility() -> None:
    report = mem_report()
    assert report["three_copies_exceed_l40s"] is True
    assert report["single_allocation_required"] is True
    assert report["ok"] is True


def test_in_place_path_switching_no_weight_copy() -> None:
    models = build_cpu_fixture_models()
    model = models["B"]
    # Same object under A/B/C keys.
    assert models["A"] is models["B"] is models["C"]
    info = switch_path(model, "A")
    assert info["weights_copied"] is False
    pack = shared_weight_pack(model)
    assert verify_path_d_shares_storage(model, pack) is True


def test_pinned_prompts_not_regenerated() -> None:
    prompts, meta = load_pinned_differential_prompts()
    assert len(prompts) == 64
    assert meta["selection_sha256"] == PINNED_SELECTION_SHA256
    assert meta["regenerated_remotely"] is False
    assert meta["python_hash_forbidden"] is True
    with pytest.raises(ValueError, match="mismatch"):
        load_pinned_differential_prompts(expected_selection_sha256="0" * 64)


def test_scientific_gates_independent_of_coverage() -> None:
    # Two evaluated sites, both pass, but expected 112 → coverage fails.
    sites = {
        "prelude|0|0": {
            "status": "evaluated",
            "passed": True,
            "disagreement_rate": 0.0,
            "benign_floor_rate": 0.0,
        },
        "prelude|0|1": {
            "status": "evaluated",
            "passed": True,
            "disagreement_rate": 0.0,
            "benign_floor_rate": 0.0,
        },
    }
    agg = aggregate_site_floor_results(sites, expected_n_sites=112)
    assert agg["ok_scientific"] is True
    assert agg["ok_coverage"] is False
    assert agg["ok"] is False


def test_production_path_d_fail_closed_without_flash() -> None:
    models = build_cpu_fixture_models()
    tokens = torch.randint(0, models["B"].cfg.vocab_size, (1, 3))
    with pytest.raises(FlashAttentionUnavailableError):
        forward_path(
            models["B"],
            tokens,
            path_id="D",
            force_path_d_eager=False,
            production=True,
        )


def test_cpu_prompt_cell_shared_weights() -> None:
    models = build_cpu_fixture_models()
    expected = expected_logical_layers(models["B"].cfg)
    tokens = torch.randint(0, models["B"].cfg.vocab_size, (1, 4))
    cell = run_prompt_cell(
        model=models["B"],
        tokens=tokens,
        expected_sites=expected,
        force_path_d_eager=True,
        production=False,
    )
    assert cell["weights_copied"] is False
    assert "A" in cell["paths_present"]
    assert "D" in cell["paths_present"]


def test_modal_prepare_and_refuse_without_auth() -> None:
    prep = construct_differential_pipeline_locally()
    assert prep["placeholder_replaced"] is True
    assert prep["single_allocation"] is True
    assert prep["flash_fail_closed"] is True
    assert prep["checkpoint_on_models_volume"] is True
    assert prep["pinned_prompts"]["selection_sha256"] == PINNED_SELECTION_SHA256
    assert prep["retries"] == 0
    assert prep["authorization_status"] in {"proposed", "active"}
    with pytest.raises(PreflightError):
        execute_l40s_differential_study(authorization=None)
    with pytest.raises(PreflightError):
        execute_stock_fa2_install(authorization=None)


def test_stock_fa2_attempt_preserves_failure_locally() -> None:
    report = run_stock_fa2_install_attempt(allow_pip=False)
    assert report["fa3_forbidden"] is True
    assert report["automatic_f2_clearance"] is False
    assert report["stock_kernel_equivalence_claimed"] is False
    assert report["ok"] is True  # attempt archived
