"""T006 architecture mapping, reinjection, Path-C cache, governance."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from routerinterp.architecture.mapping import (
    END_OF_CORE_PHYSICAL_LAYER,
    PRIMARY_ROUTING_MEASUREMENT_LAYERS,
    build_execution_map,
    empirical_router_execution_trace,
    routers_potentially_influenced_by_prior_state,
)
from routerinterp.architecture.prefix_cache_path_c import (
    revalidate_h1_h2_path_c,
    validate_prefix_cache_exact,
)
from routerinterp.architecture.reinjection import (
    characterize_reinjection_multi_length,
    injection_operator_tensors,
    perturbation_retention_diagnostic,
    verify_injection_equation,
)
from routerinterp.architecture.t006_estimate import campaign_cost_plan
from routerinterp.architecture.t006_preflight import build_cpu_preflight_report
from routerinterp.fidelity.hellaswag import HellaSwagExample, hellaswag_identity
from routerinterp.runtime.config import tiny_fixture_config
from routerinterp.runtime.fixtures import build_tiny_huginn


def test_execution_map_112_and_sites() -> None:
    m = build_execution_map()
    assert m["sandwich_verified"]["ok"]
    assert m["logical_layer_applications"] == 112
    assert m["logical_layer_applications_expected_112"]
    assert m["end_of_core_intervention_site"]["physical_layer"] == 19
    assert m["end_of_core_intervention_site"]["verified"]
    assert m["primary_routing_measurement_window"]["physical_layers"] == [8, 9, 10]
    assert END_OF_CORE_PHYSICAL_LAYER == 19
    assert PRIMARY_ROUTING_MEASUREMENT_LAYERS == (8, 9, 10)
    reach = m["reachability_vs_causal_influence"]
    assert reach["demonstrated_causal_influence_measured"] is False


def test_reachable_routers_exclude_prelude_coda() -> None:
    r = routers_potentially_influenced_by_prior_state()
    layers = {row["physical_layer"] for row in r["routers_reachable_from_prior_state"]}
    assert layers == set(range(8, 20))
    assert r["demonstrated_causal_influence_measured"] is False
    # 7 iterations × 12 layers
    assert r["n_reachable_router_applications"] == 7 * 12


def test_tiny_router_trace_and_reinjection() -> None:
    cfg = tiny_fixture_config(loop_times=2)
    model = build_tiny_huginn(seed=0, cfg=cfg)
    tokens = torch.randint(0, model.cfg.vocab_size, (1, 6))
    trace = empirical_router_execution_trace(model, tokens)
    assert trace["n_routing_traces"] == model.logical_layer_count()
    assert trace["ok"]

    ops = injection_operator_tensors(model.input_injection)
    assert ops["D"].shape[-1] == model.cfg.model_dim
    shapes = [(1, 6, model.cfg.model_dim)]
    pert = perturbation_retention_diagnostic(ops["D"], n_trials=2, shapes=shapes)
    assert pert["n_trials_total"] == 2
    boundary = pert["interpretation_boundary"].lower()
    assert "nonlinear" in boundary or "not" in boundary

    out = model(tokens, return_intermediates=True)
    assert isinstance(out, dict)
    b0 = out["injection_boundaries"][0]
    eq = verify_injection_equation(
        model.input_injection, b0.before_injection, out["input_embeds"], bf16_atol=1e-4
    )
    assert eq["ok"]

    char = characterize_reinjection_multi_length(model, {6: tokens}, bf16_atol=1e-4)
    assert char["ok"]
    assert char["linear_diagnostic_is_not_nonlinear_trajectory_prediction"] is True


def test_tiny_prefix_cache_exact() -> None:
    cfg = tiny_fixture_config(loop_times=4)
    model = build_tiny_huginn(seed=1, cfg=cfg)
    tokens = torch.randint(0, model.cfg.vocab_size, (1, 5))
    h1 = validate_prefix_cache_exact(
        model, tokens, kind="h1_three_layer", completed_recurrences=2
    )
    h2 = validate_prefix_cache_exact(
        model, tokens, kind="h2_full_tail", completed_recurrences=2
    )
    assert h1["exact_agreement"]
    assert h2["exact_agreement"]
    bundle = revalidate_h1_h2_path_c(
        model, {5: tokens}, completed_recurrences=2, measure_throughput=False
    )
    assert bundle["all_exact_agreement"]
    assert bundle["prefix_cache_adoption"]


def test_campaign_cost_within_3() -> None:
    plan = campaign_cost_plan()
    assert plan["ok"]
    assert plan["combined_estimate_usd"] <= 3.0 + 1e-9


def test_hellaswag_f10_identity() -> None:
    ex = HellaSwagExample(
        activity_label="a",
        ctx_a="x",
        ctx_b="y",
        endings=("1", "2", "3", "4"),
        label=0,
        index=42,
        item_id=7,
        ind=7,
        source_id="src-1",
    )
    ident = hellaswag_identity(ex)
    assert ident["binding"] == ("index", "ind", "source_id")
    assert ident["identity_key"] == (42, 7, "src-1")


def test_outstanding_findings_archived() -> None:
    path = Path("execution_records/t006/outstanding_findings.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["itr01_verdict"] == "PASS WITH NON-BLOCKING RECOMMENDATIONS"
    assert data["stock_kernel_equivalence_blocking"] is False


def test_local_preflight_schedule_ok() -> None:
    # May fail tokenizer/network offline; schedule portion is local.
    sched = build_execution_map()
    assert sched["sandwich_verified"]["ok"]
    report = build_cpu_preflight_report(require_cuda_torch_pin=False)
    assert "schedule_cpu_check" in report
    assert report["schedule_cpu_check"]["logical_layer_applications"] == 112


@pytest.mark.network
def test_ensure_pinned_tokenizer_network() -> None:
    from routerinterp.fidelity.tokenizer_prompts import ensure_pinned_tokenizer

    tok = ensure_pinned_tokenizer()
    assert tok.vocab_size > 0
