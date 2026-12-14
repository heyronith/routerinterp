"""T005-S2-G — Pretrained numerical fidelity execution preflight + activation."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from routerinterp.execution.approvals import is_activatable, load_approvals
from routerinterp.execution.budget import PreflightError
from routerinterp.fidelity.numerical_compare import (
    capture_primary_post_blocks,
    compare_expert_swiglu_to_reference,
    compare_to_primary,
    detect_f4_perturbation,
    detect_post_block_perturbation,
    expected_routing_key_count,
    logical_routing_keys,
    run_f1_f8_threshold_suite,
)
from routerinterp.fidelity.numerical_job import (
    PRETRAINED_EXPECTED_KEYS,
    accept_numerical_remote_result,
    run_local_synthetic_numerical_job,
)
from routerinterp.fidelity.thresholds import fidelity_acceptance_thresholds
from routerinterp.models.numerical_estimate import (
    NUMERICAL_CEILING_USD,
    NUMERICAL_RUN_ID,
    NUMERICAL_TASK_ID,
    numerical_cost_plan,
    proposed_numerical_authorization_row,
)
from routerinterp.runtime.fixtures import build_tiny_huginn


def test_authorization_activated_within_two_dollars() -> None:
    row = proposed_numerical_authorization_row()
    assert row["status"] == "active"
    assert row["max_budget_usd"] == NUMERICAL_CEILING_USD == 2.0
    plan = numerical_cost_plan()
    assert plan["within_ceiling"] is True
    assert plan["status"] == "active"
    assert plan["authorized"] is True
    matches = [
        r
        for r in load_approvals()
        if r.task_id == NUMERICAL_TASK_ID and r.run_id == NUMERICAL_RUN_ID
    ]
    assert len(matches) == 1
    assert matches[0].status == "active"
    assert is_activatable(matches[0]) is True
    from modal_jobs.numerical_runtime import require_active_numerical_auth

    require_active_numerical_auth()


def test_post_block_hooks_capture_all_logical_keys() -> None:
    model = build_tiny_huginn(seed=0)
    tokens = torch.randint(0, model.cfg.vocab_size, (1, 3))
    expected = logical_routing_keys(model.cfg)
    with capture_primary_post_blocks(model) as captured:
        out = model.forward(tokens, return_intermediates=True)
    assert isinstance(out, dict)
    assert len(captured) == expected_routing_key_count(model.cfg)
    assert set(captured.keys()) == set(expected)
    assert set(captured.keys()) == set(out["routing"].keys())
    rep = compare_to_primary(tokens, model, share_storage=True)
    assert rep["ok"] is True
    assert rep["post_block_capture_method"] == "temporary_forward_hooks"
    assert rep["threshold_checks"]["post_block_activation_keys"]["ok"] is True
    assert rep["finite_checks_ok"] is True


def test_f4_compares_primary_expert_swiglu_to_reference() -> None:
    f4 = compare_expert_swiglu_to_reference(seed=1)
    assert f4["ok"] is True
    assert f4["comparison"] == "primary_ExpertSwiGLU_vs_ref_swiglu_expert"
    suite = run_f1_f8_threshold_suite(seed=1)
    assert suite["ok"] is True
    assert suite["thresholds_unrelaxed"] is True
    assert suite["checks"]["F4_swiglu_synthetic_max_abs"]["ok"] is True
    assert (
        suite["checks"]["F4_swiglu_synthetic_max_abs"]["comparison"]
        == "primary_ExpertSwiGLU_vs_ref_swiglu_expert"
    )


def test_negative_f4_and_post_block_detection() -> None:
    f4_neg = detect_f4_perturbation(seed=0)
    assert f4_neg["ok"] is True
    assert f4_neg["perturbation_detected"] is True
    post_neg = detect_post_block_perturbation(seed=0)
    assert post_neg["ok"] is True
    assert post_neg["perturbation_detected"] is True


def test_thresholds_unchanged() -> None:
    locked = fidelity_acceptance_thresholds()
    thr = locked["numerical"]
    assert locked["locked_before_execution"] is True
    assert float(thr["F1_rmsnorm_fp32_max_abs"]["pass_if_le"]) == 1e-5
    assert float(thr["F4_swiglu_synthetic_max_abs"]["pass_if_le"]) == 1e-5
    assert int(thr["F7_schedule_length"]["pass_if_eq"]) == 112


def test_local_job_preserves_raw_comparison() -> None:
    out = run_local_synthetic_numerical_job()
    assert out["raw_comparison"] is not None
    assert out["preserve_raw_on_failure"] is True
    assert out["acceptance"]["post_block_hooks"] is True
    assert out["negative_tests"]["ok"] is True
    accept_numerical_remote_result(out)


def test_accept_preserves_requirement_for_raw() -> None:
    with pytest.raises(RuntimeError, match="raw comparison"):
        accept_numerical_remote_result(
            {
                "status": "ok",
                "acceptance": {"all_passed": True, "finite_outputs": True},
                "f1_f8": {"ok": True, "thresholds_unrelaxed": True},
                "routing_key_count": 10,
                "expected_routing_key_count": 10,
                "negative_tests": {"ok": True},
            }
        )


def test_pretrained_protocol_requires_112() -> None:
    from routerinterp.fidelity.numerical_job import pretrained_numerical_protocol

    proto = pretrained_numerical_protocol()
    assert proto["ok"] is True
    assert proto["expected_routing_keys"] == PRETRAINED_EXPECTED_KEYS
    assert proto["require_post_block_forward_hooks"] is True
    assert proto["require_l40s_bf16"] is True


def test_pipeline_enforces_monitor_gates() -> None:
    from modal_jobs.numerical_runtime import construct_numerical_pipeline_locally

    pipeline = construct_numerical_pipeline_locally()
    assert pipeline["requires_detached_monitor_heartbeats"] is True
    assert pipeline["requires_verified_termination"] is True
    assert pipeline["s2g_monitor_gates_enforced"] is True
    assert pipeline["preserve_raw_on_failure"] is True
    assert pipeline["status"] == "active"


def test_execute_still_blocks_when_auth_forced_proposed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    auth_path = tmp_path / "auth.toml"
    auth_path.write_text(
        "\n".join(
            [
                'workspace_binding = "ronithworks"',
                "approvals = [",
                '  { task_id = "T005-S2-F", '
                'run_id = "T005-S2-F-l40s-numerical-fidelity", '
                'approved_by = "user+research-lead", max_budget_usd = 2.0, '
                "max_runtime_seconds = 900.0, max_cpu_cores = 8.0, "
                'max_memory_gib = 48.0, gpu = "L40S", max_containers = 1, '
                "min_containers = 0, retries = 0, "
                "scaledown_window_seconds = 10.0, "
                "startup_timeout_seconds = 300.0, "
                "startup_overhead_seconds = 300.0, storage_gib_months = 0.0, "
                "network_egress_gib = 0.5, "
                'expires_at = "2026-12-31T23:59:59+00:00", '
                'workspace_id = "ronithworks", status = "proposed" },',
                "]",
                "",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("ROUTERINTERP_APPROVALS", str(auth_path))
    from modal_jobs.numerical_runtime import require_active_numerical_auth

    with pytest.raises(PreflightError, match="not active"):
        require_active_numerical_auth()
