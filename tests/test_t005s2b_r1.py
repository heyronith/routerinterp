"""T005-S2-B-R1 — Calibration execution readiness (local; $0)."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import torch

from routerinterp.execution.approvals import is_activatable, load_approvals
from routerinterp.execution.campaign_monitor import (
    cancel_on_deadline,
    run_monitor_loop,
)
from routerinterp.fidelity.calibration import (
    build_calibration_record,
    calibration_readiness_report,
    measure_routing_equivalence,
    run_local_calibration_smoke,
)
from routerinterp.fidelity.functional_reference import (
    bundle_from_module_state,
    reference_route,
    routing_equivalence_report,
)
from routerinterp.fidelity.prepare import verify_t005s1_artifact_hashes
from routerinterp.fidelity.prepare_s2b_r1 import (
    build_s2b_r1_report,
    verify_t005s2b_artifact_hashes,
    write_s2b_r1_artifacts,
)
from routerinterp.fidelity.throughput import (
    MODES,
    measure_throughput_cell,
    measure_throughput_matrix,
)
from routerinterp.models.calib_estimate import (
    CALIBRATION_CEILING_USD,
    CALIBRATION_RUN_ID,
    CALIBRATION_TASK_ID,
    calibration_cost_plan,
    proposed_authorization_row,
)
from routerinterp.runtime.fixtures import build_tiny_huginn
from routerinterp.runtime.moe import topk_sigmoid_route


def test_historical_evidence_preserved() -> None:
    assert verify_t005s1_artifact_hashes()["ok"] is True
    assert verify_t005s2b_artifact_hashes()["ok"] is True


def test_throughput_accepts_external_model() -> None:
    model = build_tiny_huginn(seed=0)
    cell = measure_throughput_cell(
        seq_len=32,
        mode="full_forward",
        model=model,
        repeats=1,
        warmup=0,
    )
    assert cell["external_model"] is True
    assert cell["used_tiny_fixture"] is False
    assert len(cell["wall_seconds_samples"]) == 1


def test_prefix_h1_h2_measured_separately() -> None:
    # R2: H1/H2 prefix construction are first-class modes (not a single
    # legacy "prefix_construction" cell).
    assert "h1_prefix_construction" in MODES
    assert "h2_prefix_construction" in MODES
    model = build_tiny_huginn(seed=1)
    matrix = measure_throughput_matrix(
        sequence_lengths=(32,),
        model=model,
        repeats=1,
        warmup=0,
    )
    modes = {c["mode"] for c in matrix["cells"]}
    assert modes == set(MODES)
    ratios = matrix["measured_continuation_cost_ratios"]["32"]
    assert "h1" in ratios and "h2" in ratios
    for cell in matrix["cells"]:
        if cell["mode"] in {"h1_continuation", "h2_continuation"}:
            assert cell.get("prefix_excluded_from_continuation") is True
            assert "continuation_cost_factor_vs_full" in cell


def test_functional_reference_independent_of_primary_forward() -> None:
    model = build_tiny_huginn(seed=2)
    bundle = bundle_from_module_state(model)
    assert len(bundle.routers) >= 1
    router = bundle.routers[0]
    hidden = torch.randn(1, 4, model.cfg.model_dim)
    ref_out = reference_route(hidden, router)
    primary = topk_sigmoid_route(
        hidden,
        router.weight,
        n_experts=router.weight.shape[0],
        topk=router.topk,
    )
    report = routing_equivalence_report(hidden, primary.indices, primary.scores, router)
    assert report["ok"] is True
    assert torch.equal(ref_out["indices"], primary.indices)


def test_routing_equivalence_on_fixture() -> None:
    model = build_tiny_huginn(seed=3)
    eq = measure_routing_equivalence(model)
    assert eq["ok"] is True
    assert eq["n_layers_checked"] >= 1


def test_calibration_record_contains_raw_samples() -> None:
    local = run_local_calibration_smoke()
    assert local["ok"] is True
    record = local["calibration_record"]
    assert record["raw_timing_samples"]
    assert record["peak_memory"]
    assert record["measured_continuation_cost_ratios"]
    assert record["routing_equivalence"]["ok"] is True
    rebuilt = build_calibration_record(
        local["throughput"],
        local["routing_equivalence"],
        model_source="test",
    )
    assert rebuilt["prefix_h1_h2_separated"] is True


def test_proposed_authorization_max_two_dollars() -> None:
    row = proposed_authorization_row()
    assert row["status"] == "proposed"
    assert row["max_budget_usd"] == CALIBRATION_CEILING_USD == 2.0
    assert row["run_id"] == CALIBRATION_RUN_ID
    assert row["task_id"] == CALIBRATION_TASK_ID
    assert row["gpu"] == "L40S"
    plan = calibration_cost_plan()
    assert plan["within_ceiling"] is True
    assert plan["breakdown_usd"]["total"] <= 2.0 + 1e-9
    # Loaded approvals must include the proposed row and keep it non-activatable.
    matches = [
        r
        for r in load_approvals()
        if r.task_id == CALIBRATION_TASK_ID and r.run_id == CALIBRATION_RUN_ID
    ]
    assert len(matches) == 1
    assert matches[0].status == "proposed"
    assert is_activatable(matches[0]) is False


def test_monitor_deadline_calls_modal_cancel(tmp_path: Path) -> None:
    runtime = tmp_path / "runtime"
    final = tmp_path / "final"
    runtime.mkdir()
    final.mkdir()
    stop = final / "monitor_stop"
    state_path = final / "monitor_state.json"
    log_path = final / "monitor.log"
    (runtime / "t005s2b_r1_throughput_calibration_inflight.json").write_text(
        json.dumps(
            {
                "operation": "throughput_calibration",
                "app_id": "ap-calib-dead",
            }
        ),
        encoding="utf-8",
    )
    cancel_calls: list[str] = []

    def _cancel(app_id: str) -> dict[str, Any]:
        cancel_calls.append(app_id)
        return {
            "ok": True,
            "verified": True,
            "cancelled": True,
            "terminal_verified": True,
            "status": "stopped",
            "state": "STOPPED",
            "method": "test_stub",
            "app_id": app_id,
        }

    def _stop_soon() -> None:
        time.sleep(0.2)
        stop.write_text("stop\n", encoding="utf-8")

    threading.Thread(target=_stop_soon, daemon=True).start()
    run_monitor_loop(
        runtime_dir=runtime,
        final_dir=final,
        stop_path=stop,
        state_path=state_path,
        log_path=log_path,
        poll_seconds=0.05,
        heartbeat_seconds=0.05,
        limits={"throughput_calibration": 0.0},
        cancel_fn=_cancel,
    )
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert cancel_calls == ["ap-calib-dead"]
    assert state["cancellations"][0]["terminal_verified"] is True
    demo = cancel_on_deadline(
        app_id="ap-x",
        operation="op",
        cancel_fn=lambda a: {
            "ok": True,
            "verified": True,
            "cancelled": True,
            "terminal_verified": True,
            "status": "stopped",
            "state": "STOPPED",
            "app_id": a,
        },
    )
    assert demo["terminal_verified"] is True


def test_calibration_entrypoint_blocked_while_proposed() -> None:
    from modal_jobs.calibration_runtime import (
        construct_calibration_pipeline_locally,
        require_active_calibration_auth,
    )

    from routerinterp.execution.budget import PreflightError

    local = construct_calibration_pipeline_locally()
    assert local["authorized"] is False
    assert local["status"] == "proposed"
    assert local["within_ceiling"] is True
    assert local["existing_image_id"].startswith("im-")
    try:
        require_active_calibration_auth()
        raised = False
    except PreflightError:
        raised = True
    assert raised is True


def test_s2b_r1_report_and_artifacts(tmp_path: Path) -> None:
    report = build_s2b_r1_report()
    assert report["authorization_usd"] == 0
    assert report["ok"] is True
    readiness = calibration_readiness_report()
    assert readiness["ok"] is True
    out = write_s2b_r1_artifacts(out_dir=tmp_path)
    assert (tmp_path / "SUMMARY.json").is_file()
    assert (tmp_path / "ARTIFACT_HASHES.json").is_file()
    assert out["artifact_count"] >= 6
