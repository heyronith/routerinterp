"""T008-A-R2 final launch readiness corrections ($0; no paid launch)."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import torch

from routerinterp.instrumentation.positive_control import (
    ENGINEERING_POSITIVE_CONTROL_ID,
)
from routerinterp.runtime.config import tiny_fixture_config
from routerinterp.runtime.fixtures import build_tiny_huginn
from routerinterp.validation.t008_campaign import (
    assert_campaign_matches_preregistration,
    routing_stability_b1,
    run_prompt_validation_cell,
)
from routerinterp.validation.t008_estimate import (
    campaign_cost_plan,
    workload_forward_counts,
    workload_runtime_seconds,
)
from routerinterp.validation.t008_pooled import (
    compare_to_numerical_floor,
    pool_observed_repeat_floor,
)
from routerinterp.validation.t008_prepare import write_prepare_artifacts
from routerinterp.validation.t008_preregistration import (
    N_PROMPTS,
    N_REPEATS_ROUTING_STABILITY,
    statistical_preregistration,
    suite_sample_sizes,
)
from routerinterp.validation.t008_prompts import (
    COMMITTED_PROMPT_CATALOG_SHA256,
    build_prompt_catalog,
    verify_catalog_against_committed,
)


def _tiny(*, loop_times: int = 4):
    cfg = tiny_fixture_config(loop_times=loop_times)
    model = build_tiny_huginn(seed=0, cfg=cfg)
    tokens = torch.randint(0, model.cfg.vocab_size, (1, 8))
    return model, tokens


def test_five_preregistered_stability_repeats() -> None:
    assert N_REPEATS_ROUTING_STABILITY == 5
    src = inspect.getsource(run_prompt_validation_cell)
    assert "n_repeats=3" not in src
    assert "N_REPEATS_ROUTING_STABILITY" in src or "_N_REPEATS" in src
    model, tokens = _tiny()
    cell = run_prompt_validation_cell(
        model,
        {
            "prompt_id": "fixture-p0",
            "seq_bin": 8,
            "text_sha256": "a" * 64,
            "token_ids_sha256": "b" * 64,
        },
        tokens,
        allow_cpu_fixture=True,
        load_meta=None,
        stop_on_gate_failure=True,
    )
    stab = cell["routing_stability_b1"]
    assert stab["n_repeats"] == 5
    assert stab["ok"]
    assert stab["observed_floor"]["n_repeats"] == 5
    assert stab["observed_floor"]["synthetic_zero_floor"] is False


def test_observed_floor_uses_repeat_counts_and_denominators() -> None:
    model, tokens = _tiny()
    stab = routing_stability_b1(model, tokens, n_repeats=5)
    floor = stab["observed_floor"]
    assert floor["ok"]
    assert floor["source"] == "observed_repeated_forward_disagreement"
    assert floor["n_pairwise_vs_baseline"] == 4
    assert int(floor["pooled_denominator"]) > 0
    assert floor["pooled_disagreements"] == 0
    assert floor["pooled_rate"] == 0.0
    # Identity remains an exact-zero gate even when the observed floor is zero.
    ident = compare_to_numerical_floor(
        treatment_pooled_rate=0.0,
        floor_pooled_rate=floor["pooled_rate"],
        treatment_denominator=floor["pooled_denominator"],
        floor_denominator=floor["pooled_denominator"],
        identity_contrast=True,
    )
    assert ident["passed"]
    nonzero_ident = compare_to_numerical_floor(
        treatment_pooled_rate=0.01,
        floor_pooled_rate=0.05,
        treatment_denominator=100,
        floor_denominator=100,
        identity_contrast=True,
    )
    assert nonzero_ident["passed"] is False
    matched = compare_to_numerical_floor(
        treatment_pooled_rate=0.0,
        floor_pooled_rate=floor["pooled_rate"],
        treatment_denominator=10,
        floor_denominator=floor["pooled_denominator"],
        identity_contrast=False,
    )
    assert matched["passed"]
    assert matched["per_site_2x_multiplier_applied"] is False


def test_repeat_floor_pooling_counts_disagreements() -> None:
    model, tokens = _tiny()
    outs = [model(tokens, return_intermediates=True) for _ in range(5)]
    routings = [o["routing"] for o in outs]
    floor = pool_observed_repeat_floor(routings)
    assert floor["ok"]
    assert floor["n_repeats"] == 5
    summed_dis = sum(int(r["pooled_disagreements"]) for r in floor["per_repeat"])
    summed_den = sum(int(r["pooled_denominator"]) for r in floor["per_repeat"])
    assert floor["pooled_disagreements"] == summed_dis
    assert floor["pooled_denominator"] == summed_den


def test_catalog_sha256_verified_before_scoring() -> None:
    catalog = build_prompt_catalog()
    ok = verify_catalog_against_committed(catalog)
    assert ok["ok"], ok
    assert catalog["catalog_sha256"] == COMMITTED_PROMPT_CATALOG_SHA256
    bad = dict(catalog)
    bad["catalog_sha256"] = "0" * 64
    fail = verify_catalog_against_committed(bad)
    assert fail["ok"] is False
    from routerinterp.validation.t008_job import run_t008_validation_campaign

    src = inspect.getsource(run_t008_validation_campaign)
    assert "verify_catalog_against_committed" in src
    remote_src = Path("modal_jobs/t008_runtime.py").read_text(encoding="utf-8")
    assert "verify_catalog_against_committed" in remote_src
    assert "refusing to score" in src or "does not match committed SHA-256" in src


def test_termination_verification_on_poll_exception(tmp_path: Path, monkeypatch):
    from modal_jobs import t008_runtime as rt

    monkeypatch.setattr(rt, "_evidence_dir", lambda root=None: tmp_path)
    monkeypatch.setenv("ROUTERINTERP_S0_RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.setenv("ROUTERINTERP_S0_FINAL_RECORDS_DIR", str(tmp_path / "final"))
    stopped: dict[str, object] = {}

    def _poll(_cid: str, timeout_seconds: float | None = None):
        del timeout_seconds
        raise RuntimeError("terminal execution exception")

    def _stop(app_id: str):
        stopped["app_id"] = app_id
        return {
            "ok": True,
            "verified": True,
            "state": "STOPPED",
            "app_id": app_id,
        }

    payload = rt.finalize_detached_run(
        app_id="ap-TESTT008TERMINATION01",
        function_call_id="fc-TEST",
        poll_fn=_poll,
        stop_fn=_stop,
    )
    assert stopped["app_id"] == "ap-TESTT008TERMINATION01"
    assert payload["ok"] is False
    assert payload["poll_error_type"] == "RuntimeError"
    assert payload["termination_verified_on_exception"] is True
    assert payload["termination_verification"]["ok"] is True
    assert (tmp_path / "finalize_result.json").is_file()


def test_independent_watchdog_wired() -> None:
    src = Path("modal_jobs/t008_runtime.py").read_text(encoding="utf-8")
    assert "start_independent_detached_watchdog" in src
    assert "AggregateWatchdog" in src
    assert "start_numerical_monitor" in src
    from routerinterp.execution.campaign_monitor import default_operation_limits

    limits = default_operation_limits()
    assert limits["t008_instrumentation_validation"] > 0
    launch_src = inspect.getsource(
        __import__("modal_jobs.t008_runtime", fromlist=["launch_detached_t008"])
        .launch_detached_t008
    )
    assert "start_independent_detached_watchdog" in launch_src


def test_suite_sample_sizes_documented() -> None:
    sizes = suite_sample_sizes()
    prereg = statistical_preregistration()
    assert prereg["suite_sample_sizes"] == sizes
    assert sizes["per_prompt_identity_prompts"] == N_PROMPTS == 32
    assert sizes["routing_stability_repeats_per_prompt"] == 5
    assert sizes["positive_control"]["n_prompts"] == 1
    assert sizes["prefix_cache_validation"]["n_prompts"] == 4
    assert sizes["prefix_cache_validation"]["n_comparisons"] == 24
    catalog = build_prompt_catalog()
    match = assert_campaign_matches_preregistration(catalog, prereg)
    assert match["ok"], match
    pos = prereg["positive_control_acceptance"]
    assert pos["target_expert_id"] == 0
    assert pos["logit_bias"] == 5.0
    assert pos["control_id"] == ENGINEERING_POSITIVE_CONTROL_ID


def test_workload_recalculated_for_five_repeats() -> None:
    counts = workload_forward_counts()
    assert counts["routing_stability_repeats"] == 5
    assert counts["stability_forwards"] == 32 * 5
    assert counts["positive_control_forwards"] == 12
    assert counts["prefix_cache_forwards"] == 48
    runtime = workload_runtime_seconds()
    assert runtime["billable_seconds"] > runtime["startup_seconds"]
    plan = campaign_cost_plan()
    assert plan["ok"]
    assert plan["paid_launch_in_t008_a_r2"] is False
    assert plan["campaign_ceiling_usd"] == 8.0


def test_write_prepare_artifacts_r2(tmp_path: Path) -> None:
    summary = write_prepare_artifacts(tmp_path)
    assert summary["ok"]
    assert summary["task_id"] == "T008-A-R2"
    assert summary["paid_launch_authorized"] is False
    assert summary["routing_stability_repeats"] == 5
    assert (tmp_path / "suite_sample_sizes.json").is_file()
    assert (tmp_path / "catalog_sha256_verification.json").is_file()
    check = json.loads(
        (tmp_path / "catalog_sha256_verification.json").read_text(encoding="utf-8")
    )
    assert check["ok"]
    assert Path("execution_records/t008_a/SUMMARY.json").is_file()
    assert Path("execution_records/t008_a_r1/SUMMARY.json").is_file()
