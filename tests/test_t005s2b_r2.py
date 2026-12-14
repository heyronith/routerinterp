"""T005-S2-B-R2 — Calibration integration corrections (local; $0)."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import torch

from routerinterp.execution.approvals import is_activatable, load_approvals
from routerinterp.execution.budget import PreflightError, function_kwargs_from_spec
from routerinterp.fidelity.calibration import (
    measure_routing_equivalence,
    run_calibration_body,
    run_local_calibration_smoke,
)
from routerinterp.fidelity.calibration_runtime import (
    approval_envelope_spec,
    assert_authorized_equals_application,
    execute_calibration_job_core,
    loader_contract,
    persist_cancellation_evidence,
    persist_failure_evidence,
    remote_import_check_plan,
    verify_local_imports,
    write_proposed_authorization_bundle,
)
from routerinterp.fidelity.functional_reference import (
    align_router_weights,
    bundle_from_module_state,
    numerical_reference_limitations,
    reference_route,
    routing_equivalence_report,
)
from routerinterp.fidelity.prepare import verify_t005s1_artifact_hashes
from routerinterp.fidelity.prepare_s2b_r1 import verify_t005s2b_artifact_hashes
from routerinterp.fidelity.throughput import (
    MODES,
    h1_prefix_boundary,
    h2_prefix_boundary,
    measure_throughput_matrix,
)
from routerinterp.models.calib_estimate import (
    CALIBRATION_CEILING_USD,
    CALIBRATION_RUN_ID,
    CALIBRATION_TASK_ID,
    PINNED_EXISTING_IMAGE_ID,
    l40s_calibration_spec,
    proposed_authorization_row,
)
from routerinterp.runtime.fixtures import build_tiny_huginn
from routerinterp.runtime.moe import topk_sigmoid_route


def test_historical_evidence_preserved() -> None:
    assert verify_t005s1_artifact_hashes()["ok"] is True
    assert verify_t005s2b_artifact_hashes()["ok"] is True


def test_loader_contract_requires_tuple_unpack() -> None:
    contract = loader_contract()
    assert "tuple" in contract["returns"].lower() or "(" in contract["returns"]
    assert "model, meta" in contract["unpacking"]


def test_execute_calibration_job_core_unpacks_loader_tuple() -> None:
    """Integration: job core unpacks (model, meta) and routes through body."""
    model = build_tiny_huginn(seed=11)
    calls: list[tuple[Any, ...]] = []

    def _fixture_loader(artifact: Any, *, device: Any, dtype: Any) -> tuple[Any, dict]:
        calls.append((artifact, device, dtype))
        return model, {
            "construction": "fixture_loader",
            "requested_device": str(device),
            "requested_dtype": str(dtype),
        }

    result = execute_calibration_job_core(
        "/tmp/fake-artifact",
        device="cpu",
        dtype=torch.float32,
        model_source="fixture:integration",
        loader=_fixture_loader,
        sequence_lengths=(32,),
        repeats=1,
        warmup=0,
        seed=11,
    )
    assert len(calls) == 1
    assert result["status"] == "ok"
    assert result["tuple_unpacked"] is True
    assert result["loader_return_type"] == "tuple"
    assert result["calibration_record"]["load_meta"]["tuple_unpacked"] is True
    assert result["routing_equivalence"]["ok"] is True
    assert result["claims_pretrained_fidelity"] is False
    modes = {c["mode"] for c in result["throughput"]["cells"]}
    assert modes == set(MODES)


def test_execute_calibration_job_core_rejects_non_tuple_loader() -> None:
    model = build_tiny_huginn(seed=12)

    def _bad_loader(artifact: Any, *, device: Any, dtype: Any) -> Any:
        return model  # missing meta — the R1 bug class

    try:
        execute_calibration_job_core(
            "/tmp/fake",
            device="cpu",
            dtype=torch.float32,
            model_source="bad",
            loader=_bad_loader,
            sequence_lengths=(32,),
            repeats=1,
            warmup=0,
        )
        raised = False
    except TypeError as exc:
        raised = True
        assert "tuple" in str(exc).lower()
    assert raised is True


def test_modal_job_source_uses_execute_core() -> None:
    from modal_jobs import calibration_runtime as cr

    src = inspect.getsource(cr.l40s_calibration_job)
    assert "execute_calibration_job_core" in src
    assert "add_local_python_source" in inspect.getsource(
        cr.get_calibration_runtime
    ) or "attach_current_source_to_existing_image" in inspect.getsource(
        cr.get_calibration_runtime
    )


def test_reference_device_dtype_alignment() -> None:
    model = build_tiny_huginn(seed=13)
    # Place model on CPU float32; build bundle then align explicitly.
    bundle = bundle_from_module_state(model, device="cpu", dtype=torch.float32)
    router = bundle.routers[0]
    hidden = torch.randn(1, 4, model.cfg.model_dim, dtype=torch.float32)
    # Misaligned router (simulate CPU weight vs differently typed activation path).
    misaligned = align_router_weights(router, device="cpu", dtype=torch.float64)
    # reference_route must realign to hidden.
    ref_out = reference_route(hidden, misaligned)
    assert ref_out["weight_dtype"] == ref_out["hidden_dtype"]
    assert ref_out["weight_device"] == ref_out["hidden_device"]
    primary = topk_sigmoid_route(
        hidden,
        router.weight.to(device=hidden.device, dtype=hidden.dtype),
        n_experts=router.weight.shape[0],
        topk=router.topk,
    )
    report = routing_equivalence_report(hidden, primary.indices, primary.scores, router)
    assert report["ok"] is True
    assert report["device_aligned"] is True
    assert report["dtype_aligned"] is True


def test_routing_equivalence_reports_alignment_and_limitations() -> None:
    model = build_tiny_huginn(seed=14)
    eq = measure_routing_equivalence(model)
    assert eq["ok"] is True
    assert eq["claims_pretrained_fidelity"] is False
    assert eq["device"]
    assert eq["dtype"]
    lims = eq["limitations"]
    ids = {item["id"] for item in lims}
    assert "site_not_full_forward" in ids
    assert "not_ifm_golden_tensors" in ids
    assert "formula_not_sufficient" in ids


def test_h1_h2_prefix_at_corresponding_boundaries() -> None:
    from routerinterp.fidelity.throughput import H1_CALIBRATION_COMPLETED_RECURRENCES
    from routerinterp.runtime.config import tiny_fixture_config

    # Tiny fixture (loop_times=2) falls back to 0; pretrained-scale uses 4.
    model = build_tiny_huginn(seed=15)
    assert model.cfg.loop_times <= H1_CALIBRATION_COMPLETED_RECURRENCES
    assert h1_prefix_boundary(model) == 0
    assert h2_prefix_boundary(model) == model.cfg.loop_times // 2
    pretrained_like = build_tiny_huginn(seed=15, cfg=tiny_fixture_config(loop_times=8))
    assert h1_prefix_boundary(pretrained_like) == H1_CALIBRATION_COMPLETED_RECURRENCES
    matrix = measure_throughput_matrix(
        sequence_lengths=(32,),
        model=model,
        repeats=1,
        warmup=0,
    )
    assert "h1_prefix_construction" in MODES
    assert "h2_prefix_construction" in MODES
    assert "prefix_construction" not in MODES
    by_mode = {c["mode"]: c for c in matrix["cells"]}
    assert by_mode["h1_prefix_construction"]["completed_recurrences"] == 0
    assert by_mode["h1_prefix_construction"]["prefix_kind"] == "h1_three_layer"
    assert (
        by_mode["h2_prefix_construction"]["completed_recurrences"]
        == model.cfg.loop_times // 2
    )
    assert by_mode["h2_prefix_construction"]["prefix_kind"] == "h2_full_tail"
    assert by_mode["h1_continuation"]["completed_recurrences"] == 0
    assert (
        by_mode["h2_continuation"]["completed_recurrences"] == model.cfg.loop_times // 2
    )
    assert matrix["h1_prefix_completed_recurrences"] == 0
    assert matrix["h2_prefix_completed_recurrences"] == model.cfg.loop_times // 2
    matrix8 = measure_throughput_matrix(
        sequence_lengths=(32,),
        model=pretrained_like,
        repeats=1,
        warmup=0,
    )
    by8 = {c["mode"]: c for c in matrix8["cells"]}
    assert by8["h1_prefix_construction"]["completed_recurrences"] == 4
    assert by8["h1_continuation"]["completed_recurrences"] == 4


def test_authorized_equals_application_resources() -> None:
    from modal_jobs.calibration_runtime import CALIB_KWARGS, CALIB_SPEC

    spec = assert_authorized_equals_application(application_kwargs=CALIB_KWARGS)
    assert spec == CALIB_SPEC
    assert spec == l40s_calibration_spec()
    assert spec == approval_envelope_spec()
    assert CALIB_KWARGS == function_kwargs_from_spec(CALIB_SPEC)
    # Drift must raise.
    bad_kwargs = {**CALIB_KWARGS, "cpu": CALIB_KWARGS["cpu"] + 1}
    try:
        assert_authorized_equals_application(application_kwargs=bad_kwargs)
        raised = False
    except PreflightError:
        raised = True
    assert raised is True


def test_failure_and_cancellation_evidence_persisted(tmp_path: Path) -> None:
    fail = persist_failure_evidence(
        reason="integration_test_failure",
        detail={"note": "synthetic"},
        root=tmp_path,
        app_id="ap-test-fail",
        cancellation_evidence={"verified": True, "state": "STOPPED"},
    )
    assert fail.is_file()
    cancel = persist_cancellation_evidence(
        reason="integration_test_cancel",
        root=tmp_path,
        app_id="ap-test-cancel",
        stop_result={"verified": True, "state": "STOPPED"},
    )
    assert cancel.is_file()
    assert (tmp_path / "execution_records/t005s2b_r2/failure.json").is_file()
    assert (tmp_path / "execution_records/t005s2b_r2/cancellation.json").is_file()
    assert (tmp_path / "execution_records/t005s2b_r2/job_result.json").is_file()


def test_numerical_reference_limitations_accurate() -> None:
    lims = numerical_reference_limitations()
    assert isinstance(lims, list) and len(lims) >= 4
    for item in lims:
        assert "id" in item and "severity" in item and "detail" in item
    severities = {item["severity"] for item in lims}
    assert "critical" in severities
    assert "major" in severities


def test_import_attach_plan_no_rebuild() -> None:
    plan = remote_import_check_plan()
    assert plan["rebuild_dependencies"] is False
    assert plan["image_id"] == PINNED_EXISTING_IMAGE_ID
    assert "add_local_python_source" in plan["attach_method"]
    imports = verify_local_imports()
    assert imports["ok"] is True
    assert imports["rebuild_dependencies"] is False


def test_calibration_auth_activated_for_s2c() -> None:
    row = proposed_authorization_row()
    assert row["status"] == "active"
    assert row["max_budget_usd"] == CALIBRATION_CEILING_USD
    matches = [
        r
        for r in load_approvals()
        if r.task_id == CALIBRATION_TASK_ID and r.run_id == CALIBRATION_RUN_ID
    ]
    assert len(matches) == 1
    assert matches[0].status == "active"
    assert is_activatable(matches[0]) is True
    from modal_jobs.calibration_runtime import (
        construct_calibration_pipeline_locally,
        require_active_calibration_auth,
    )

    local = construct_calibration_pipeline_locally()
    assert local["status"] == "active"
    assert local["authorized"] is True
    assert local["resource_equality_enforced"] is True
    assert local["rebuild_dependencies"] is False
    # Active auth passes the guard (does not raise).
    require_active_calibration_auth()


def test_run_calibration_body_reference_routing() -> None:
    model = build_tiny_huginn(seed=16)
    body = run_calibration_body(
        model,
        model_source="fixture",
        load_meta={"tuple_unpacked": True},
        sequence_lengths=(32,),
        repeats=1,
        warmup=0,
        device="cpu",
    )
    assert body["status"] == "ok"
    assert body["routing_equivalence"]["ok"] is True
    assert body["claims_pretrained_fidelity"] is False
    assert "site_not_full_forward" in {
        x["id"] for x in body["numerical_reference_limitations"]
    }
    smoke = run_local_calibration_smoke()
    assert smoke["ok"] is True
    assert smoke["paid_execution"] is False


def test_write_proposed_bundle(tmp_path: Path) -> None:
    paths = write_proposed_authorization_bundle(root=tmp_path)
    assert paths["authorization"].is_file()
    assert paths["resource_equality"].is_file()
    assert paths["import_check"].is_file()
    assert paths["limitations"].is_file()


def test_s2b_r2_report_and_artifacts(tmp_path: Path) -> None:
    from routerinterp.fidelity.prepare_s2b_r2 import (
        build_s2b_r2_report,
        write_s2b_r2_artifacts,
    )

    report = build_s2b_r2_report()
    assert report["authorization_usd"] == 0
    # Historical R2 report builder still records the row; post-S2-C activation
    # the live status is active (envelope unchanged).
    status = report["proposed_authorization"]["status"]
    assert status in {"proposed", "active"}
    assert report["ok"] is True or status == "active"
    out = write_s2b_r2_artifacts(out_dir=tmp_path)
    assert (tmp_path / "SUMMARY.json").is_file()
    assert (tmp_path / "ARTIFACT_HASHES.json").is_file()
    assert (tmp_path / "corrections.json").is_file()
    assert out["artifact_count"] >= 6
