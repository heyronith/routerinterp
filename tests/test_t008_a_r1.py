"""T008-A-R1 execution readiness corrections ($0; no paid launch)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from routerinterp.instrumentation.positive_control import (
    ENGINEERING_POSITIVE_CONTROL_ID,
)
from routerinterp.runtime.config import tiny_fixture_config
from routerinterp.runtime.fixtures import build_tiny_huginn
from routerinterp.validation.t008_campaign import (
    assert_campaign_matches_preregistration,
    hooked_vs_unhooked_equality,
    run_cpu_fixture_campaign_smoke,
    verify_prompt_coverage,
)
from routerinterp.validation.t008_estimate import (
    campaign_cost_plan,
    workload_forward_counts,
    workload_runtime_seconds,
)
from routerinterp.validation.t008_pooled import (
    compare_to_numerical_floor,
    pool_routing_disagreement_within_prompt,
    pooled_disagreement_from_index_tensors,
)
from routerinterp.validation.t008_preregistration import (
    N_PROMPTS,
    SEQ_BINS,
    statistical_preregistration,
)
from routerinterp.validation.t008_prompts import (
    PROMPTS_PER_BIN,
    archive_prompt_catalog,
    build_prompt_catalog,
)


def _tiny(*, loop_times: int = 4):
    cfg = tiny_fixture_config(loop_times=loop_times)
    model = build_tiny_huginn(seed=0, cfg=cfg)
    tokens = torch.randint(0, model.cfg.vocab_size, (1, 8))
    return model, tokens


def test_prompt_catalog_eight_per_bin() -> None:
    catalog = build_prompt_catalog()
    assert catalog["n_prompts"] == N_PROMPTS == 32
    assert catalog["prompts_per_bin"] == PROMPTS_PER_BIN == 8
    assert list(catalog["seq_bins"]) == list(SEQ_BINS)
    for b in SEQ_BINS:
        n = sum(1 for p in catalog["prompts"] if int(p["seq_bin"]) == int(b))
        assert n == 8
    # Distinct identities and token hashes.
    assert len({p["prompt_id"] for p in catalog["prompts"]}) == 32
    assert len({p["text_sha256"] for p in catalog["prompts"]}) == 32
    assert len({p["token_ids_sha256"] for p in catalog["prompts"]}) == 32
    for p in catalog["prompts"]:
        assert len(p["token_ids"]) == int(p["seq_bin"])
        assert p["n_tokens"] == int(p["seq_bin"])


def test_archive_prompt_identities(tmp_path: Path) -> None:
    catalog = build_prompt_catalog()
    archived = archive_prompt_catalog(tmp_path, catalog=catalog)
    assert archived["ok"]
    slim = json.loads((tmp_path / "prompt_catalog.json").read_text(encoding="utf-8"))
    assert slim["n_prompts"] == 32
    assert "token_ids_sha256" in slim["prompts"][0]
    assert "text_sha256" in slim["prompts"][0]
    full = json.loads(
        (tmp_path / "prompt_catalog_with_token_ids.json").read_text(encoding="utf-8")
    )
    assert "token_ids" in full["prompts"][0]


def test_campaign_matches_preregistration() -> None:
    catalog = build_prompt_catalog()
    prereg = statistical_preregistration()
    match = assert_campaign_matches_preregistration(catalog, prereg)
    assert match["ok"], match
    assert prereg["prompt_selection"]["prompts_per_bin"] == 8
    assert prereg["retired_per_site_2x_criterion_reinstated"] is False
    assert prereg["universal_6pct_detection_floor_imposed"] is False
    pos = prereg["positive_control_acceptance"]
    assert pos["control_id"] == ENGINEERING_POSITIVE_CONTROL_ID
    assert pos["target_expert_id"] == 0
    assert pos["logit_bias"] == 5.0


def test_pooled_disagreement_and_zero_denominator() -> None:
    a = torch.tensor([[[0, 1], [2, 3]]])  # B=1 L=2 K=2
    b = torch.tensor([[[0, 1], [2, 3]]])
    pool = pooled_disagreement_from_index_tensors(a, b)
    assert pool["ok"]
    assert pool["pooled_rate"] == 0.0
    cmp0 = compare_to_numerical_floor(
        treatment_pooled_rate=0.0,
        floor_pooled_rate=0.0,
        treatment_denominator=2,
        floor_denominator=2,
        identity_contrast=True,
    )
    assert cmp0["passed"]
    assert cmp0["per_site_2x_multiplier_applied"] is False
    # Nonzero treatment vs zero floor fails.
    fail = compare_to_numerical_floor(
        treatment_pooled_rate=0.1,
        floor_pooled_rate=0.0,
        treatment_denominator=10,
        floor_denominator=10,
    )
    assert fail["passed"] is False
    # Zero denominator inconclusive.
    inc = compare_to_numerical_floor(
        treatment_pooled_rate=0.0,
        floor_pooled_rate=0.0,
        treatment_denominator=0,
        floor_denominator=0,
    )
    assert inc["status"] == "inconclusive"
    assert inc["passed"] is False
    # No 2×: treatment 0.05 vs floor 0.04 fails; vs 0.05 passes.
    assert (
        compare_to_numerical_floor(
            treatment_pooled_rate=0.05,
            floor_pooled_rate=0.04,
            treatment_denominator=100,
            floor_denominator=100,
        )["passed"]
        is False
    )
    assert (
        compare_to_numerical_floor(
            treatment_pooled_rate=0.05,
            floor_pooled_rate=0.05,
            treatment_denominator=100,
            floor_denominator=100,
        )["passed"]
        is True
    )


def test_pool_routing_maps_on_fixture() -> None:
    model, tokens = _tiny()
    out1 = model(tokens, return_intermediates=True)
    out2 = model(tokens, return_intermediates=True)
    assert isinstance(out1, dict) and isinstance(out2, dict)
    pool = pool_routing_disagreement_within_prompt(out1["routing"], out2["routing"])
    assert pool["ok"]
    assert pool["pooled_rate"] == 0.0


def test_hooked_causal_vs_original_includes_required_fields() -> None:
    model, tokens = _tiny()
    rep = hooked_vs_unhooked_equality(model, tokens)
    assert rep["ok"], rep
    for field in (
        "logits",
        "hidden_states",
        "routing_indices",
        "normalized_weights",
    ):
        assert field in rep["compared_fields"]
    assert rep["routing_indices_exact"] is True
    assert rep["routing_normalized_weights_exact"] is True
    assert rep["hidden_states_exact"] is True
    assert rep["logits_causal_vs_original_exact"] is True


def test_load_meta_propagated_through_causal_pack() -> None:
    from routerinterp.instrumentation.conditions import run_causal_pack
    from routerinterp.instrumentation.positive_control import (
        engineering_representation_delta,
    )

    model, tokens = _tiny()
    meta = {
        "manifest_sha256": "a" * 64,
        "checkpoint_id": "fixture",
        "hub_revision": "fixture",
    }
    # Fixture path: allow_cpu_fixture=True so pins are not enforced.
    delta = engineering_representation_delta(model, scale=0.05, seed=1)
    pack = run_causal_pack(
        model,
        tokens,
        representation_delta=delta,
        allow_cpu_fixture=True,
        load_meta=meta,
    )
    for lab in ("A", "B", "C", "D"):
        extras = pack["conditions"][lab].extras
        assert extras["load_meta_propagated"] is True
        assert extras["load_meta"]["checkpoint_id"] == "fixture"


def test_coverage_verification() -> None:
    catalog = build_prompt_catalog()
    ids = [p["prompt_id"] for p in catalog["prompts"]]
    ok = verify_prompt_coverage(catalog, ids)
    assert ok["ok"]
    bad = verify_prompt_coverage(catalog, ids[:-1])
    assert bad["ok"] is False
    assert len(bad["missing"]) == 1


def test_workload_recalculated_for_32_prompts() -> None:
    counts = workload_forward_counts()
    assert counts["n_prompts"] == 32
    assert counts["instrumented_total"] > counts["base_total"]
    runtime = workload_runtime_seconds()
    assert runtime["billable_seconds"] > runtime["startup_seconds"]
    plan = campaign_cost_plan()
    assert plan["ok"]
    assert plan["workload_n_prompts"] == 32
    assert plan["campaign_ceiling_usd"] == 8.0
    assert plan["paid_launch_in_t008_a_r1"] is False


def test_historical_t008_a_preserved() -> None:
    hist = Path("execution_records/t008_a/SUMMARY.json")
    assert hist.is_file()
    data = json.loads(hist.read_text(encoding="utf-8"))
    assert data["task_id"] == "T008-A"
    assert data["positive_control_id"] == ENGINEERING_POSITIVE_CONTROL_ID


def test_historical_t008_a_r1_preserved() -> None:
    hist = Path("execution_records/t008_a_r1/SUMMARY.json")
    assert hist.is_file()
    data = json.loads(hist.read_text(encoding="utf-8"))
    assert data["task_id"] == "T008-A-R1"
    assert data["n_prompts"] == 32
    assert data["prompt_catalog_sha256"].startswith("054f062c")
    assert data["positive_control_id"] == ENGINEERING_POSITIVE_CONTROL_ID


def test_write_prepare_artifacts_r1(tmp_path: Path) -> None:
    # Live prepare now writes T008-A-R2; historical R1 evidence stays archived.
    del tmp_path
    hist = json.loads(
        Path("execution_records/t008_a_r1/SUMMARY.json").read_text(encoding="utf-8")
    )
    assert hist["ok"]
    assert hist["task_id"] == "T008-A-R1"
    assert hist["n_prompts"] == 32
    assert hist["prompts_per_bin"] == 8
    assert hist["paid_launch_authorized"] is False
    assert Path("execution_records/t008_a_r1/prompt_catalog.json").is_file()
    match = json.loads(
        Path("execution_records/t008_a_r1/campaign_matches_preregistration.json")
        .read_text(encoding="utf-8")
    )
    assert match["ok"]


def test_modal_detached_entrypoint_and_refuse_unauth(tmp_path: Path) -> None:
    from modal_jobs.t008_runtime import (
        execute_gpu_t008,
        launch_detached_t008,
        write_prepare_report,
    )

    from routerinterp.execution.budget import PreflightError

    with pytest.raises(PreflightError, match="authorization missing"):
        launch_detached_t008(None)
    with pytest.raises(PreflightError, match="authorization missing"):
        execute_gpu_t008(None)
    report = write_prepare_report(tmp_path)
    assert report["paid_launch_authorized"] is False
    assert report.get("ok") is True


def test_cpu_fixture_smoke_still_green() -> None:
    model, tokens = _tiny()
    smoke = run_cpu_fixture_campaign_smoke(model, tokens)
    assert smoke["ok"], smoke
