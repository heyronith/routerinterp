"""T005-S2-F-R1 — Numerical fidelity execution integration (local; $0)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from routerinterp.execution.approvals import is_activatable, load_approvals
from routerinterp.fidelity.eval_plans import full_benchmark_evaluation_plans
from routerinterp.fidelity.independent_forward import (
    weight_pack_from_state_dict,
    weights_share_storage,
)
from routerinterp.fidelity.monitored_launch import (
    local_monitor_heartbeat_smoke,
    monitored_launch_protocol,
    verify_termination_evidence,
)
from routerinterp.fidelity.numerical_compare import (
    detect_reference_perturbation,
    multi_input_comparison,
    run_f1_f8_threshold_suite,
)
from routerinterp.fidelity.numerical_job import (
    PRETRAINED_EXPECTED_KEYS,
    accept_numerical_remote_result,
    pretrained_numerical_protocol,
    run_local_synthetic_numerical_job,
)
from routerinterp.fidelity.prepare_s2f_r1 import (
    BASELINE_SHA,
    build_s2f_r1_report,
    verify_t005s2f_artifact_hashes,
    write_s2f_r1_artifacts,
)
from routerinterp.fidelity.upstream_scoring import (
    PINNED_UPSTREAM_SHA256,
    verify_upstream_scoring,
)
from routerinterp.models.numerical_estimate import (
    NUMERICAL_CEILING_USD,
    NUMERICAL_RUN_ID,
    NUMERICAL_TASK_ID,
)
from routerinterp.runtime.fixtures import build_tiny_huginn


def test_baseline_matches_s2f_prepare() -> None:
    assert BASELINE_SHA == "bd89e14468b8c62fa8f9be559ced2cbaffe03907"


def test_shared_weight_storage_default() -> None:
    model = build_tiny_huginn(seed=0)
    state = model.state_dict()
    pack = weight_pack_from_state_dict(state, model.cfg, share_storage=True)
    assert pack.shared_storage is True
    assert weights_share_storage(pack.embed, state["embed.weight"])
    assert weights_share_storage(
        pack.layers[0].router, state["layers.0.moe.router.weight"]
    )
    cloned = weight_pack_from_state_dict(state, model.cfg, share_storage=False)
    assert cloned.shared_storage is False
    assert not weights_share_storage(cloned.embed, state["embed.weight"])


def test_multi_input_natural_and_frozen() -> None:
    report = multi_input_comparison(seed=0)
    assert report["ok"] is True
    assert report["n_comparisons"] == 6
    modes = {r["mode"] for r in report["reports"]}
    assert modes == {"natural", "frozen"}
    assert all(r["shared_storage_verified"] for r in report["reports"])


def test_f1_f8_unrelaxed() -> None:
    suite = run_f1_f8_threshold_suite(seed=0)
    assert suite["ok"] is True
    assert suite["thresholds_unrelaxed"] is True
    for key in (
        "F1_rmsnorm_fp32_max_abs",
        "F2_rope_fp32_bit_exact_before_cast",
        "F3_router_indices_exact",
        "F3_router_scores_fp32_max_abs",
        "F4_swiglu_synthetic_max_abs",
        "F5_diagonal_injection_max_abs",
        "F6_hashed_state_b1_max_abs",
        "F7_schedule_length",
        "F8_self_consistency_short_prompt",
    ):
        assert suite["checks"][key]["ok"] is True


def test_perturbation_detection() -> None:
    result = detect_reference_perturbation(seed=0)
    assert result["ok"] is True
    assert result["clean_comparison_ok"] is True
    assert result["perturbation_detected"] is True


def test_upstream_fetch_and_digest() -> None:
    v = verify_upstream_scoring(fetch_remote=True)
    assert v["ok"] is True
    assert v["all_fetched"] is True
    assert v["all_digests_match"] is True
    assert set(PINNED_UPSTREAM_SHA256) == {
        "hellaswag.py",
        "arc.py",
        "base.py",
        "eval_protocol.py",
    }
    for name, pinned in PINNED_UPSTREAM_SHA256.items():
        got = v["fetches"][name]
        assert got["fetched"] is True
        assert got["digest_match"] is True
        assert got["sha256"] == pinned
        assert len(got["sha256"]) == 64


def test_eval_plans_separate_startup_and_marginal() -> None:
    plans = full_benchmark_evaluation_plans()
    assert plans["ok"] is True
    assert plans["method"]["startup_separated_from_marginal"] is True
    assert plans["authorized_for_sweeps"] is False
    hs = plans["hellaswag"]["stages"][-1]
    assert hs["projected_marginal_usd"] > 0
    assert hs["projected_startup_usd"] > 0
    assert (
        abs(
            hs["projected_ledger_usd"]
            - (hs["projected_marginal_usd"] + hs["projected_startup_usd"])
        )
        < 1e-9
    )
    costs = hs["costs"]
    assert "fixed_startup" in costs
    assert "marginal_inference" in costs


def test_pretrained_protocol_112_keys() -> None:
    proto = pretrained_numerical_protocol()
    assert proto["ok"] is True
    assert proto["expected_routing_keys"] == PRETRAINED_EXPECTED_KEYS == 112


def test_local_synthetic_numerical_job() -> None:
    out = run_local_synthetic_numerical_job()
    assert out["status"] == "ok"
    assert out["acceptance"]["all_passed"] is True
    assert out["acceptance"]["shared_storage"] is True
    accept_numerical_remote_result(out)


def test_accept_rejects_failed_f1f8() -> None:
    with pytest.raises(RuntimeError, match="F1"):
        accept_numerical_remote_result(
            {
                "status": "ok",
                "acceptance": {"all_passed": True, "finite_outputs": True},
                "f1_f8": {"ok": False, "thresholds_unrelaxed": True},
                "routing_key_count": 10,
                "expected_routing_key_count": 10,
                "raw_comparison": {"reports": []},
                "negative_tests": {"ok": True},
            }
        )


def test_monitor_requires_heartbeats_and_termination(tmp_path: Path) -> None:
    proto = monitored_launch_protocol()
    assert proto["require_heartbeats"] is True
    assert proto["require_verified_termination"] is True
    smoke = local_monitor_heartbeat_smoke(tmp_path)
    assert smoke["ok"] is True
    assert smoke["heartbeats"]["ok"] is True
    ok = verify_termination_evidence(
        {
            "state": "STOPPED",
            "verified": True,
            "app_id": "ap-TESTTERM000000000001",
            "evidence_app_id": "ap-TESTTERM000000000001",
        }
    )
    assert ok["ok"] is True
    bad = verify_termination_evidence(
        {"state": "RUNNING", "verified": False, "app_id": "ap-TESTTERM000000000001"}
    )
    assert bad["ok"] is False


def test_guarded_entrypoint_active_after_s2g() -> None:
    from modal_jobs.numerical_runtime import (
        construct_numerical_pipeline_locally,
        require_active_numerical_auth,
    )

    pipeline = construct_numerical_pipeline_locally()
    assert pipeline["guarded_lifecycle"] is True
    assert pipeline["status"] == "active"
    assert pipeline["requires_detached_monitor_heartbeats"] is True
    require_active_numerical_auth()


def test_authorization_activated_for_s2g() -> None:
    matches = [
        r
        for r in load_approvals()
        if r.task_id == NUMERICAL_TASK_ID and r.run_id == NUMERICAL_RUN_ID
    ]
    assert len(matches) == 1
    assert matches[0].status == "active"
    assert matches[0].max_budget_usd == NUMERICAL_CEILING_USD == 2.0
    assert is_activatable(matches[0]) is True


def test_historical_s2f_evidence_preserved() -> None:
    check = verify_t005s2f_artifact_hashes()
    assert check["ok"] is True
    assert check["preserved_historical_evidence"] is True


def test_prepare_artifacts(tmp_path: Path) -> None:
    written = write_s2f_r1_artifacts(out_dir=tmp_path)
    assert (tmp_path / "SUMMARY.json").is_file()
    assert (tmp_path / "ARTIFACT_HASHES.json").is_file()
    assert (tmp_path / "shared_weight_storage.json").is_file()
    assert (tmp_path / "perturbation_detection.json").is_file()
    assert written["artifact_count"] >= 2
    report = build_s2f_r1_report(monitor_tmp=tmp_path / "hb")
    assert report["baseline"] == BASELINE_SHA
    assert report["authorization_activatable"] is True


def test_independent_pack_roundtrip_with_shared_storage() -> None:
    from routerinterp.fidelity.independent_forward import independent_forward

    model = build_tiny_huginn(seed=5)
    pack = weight_pack_from_state_dict(
        model.state_dict(), model.cfg, share_storage=True
    )
    tokens = torch.randint(0, model.cfg.vocab_size, (1, 2))
    out = independent_forward(tokens, pack)
    primary = model.forward(tokens)
    assert torch.allclose(out["logits"], primary.float(), atol=1e-5)
