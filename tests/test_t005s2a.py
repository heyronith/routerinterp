"""T005-S2-A — Pretrained fidelity preparation (local; $0)."""

from __future__ import annotations

from pathlib import Path

from routerinterp.execution.campaign_monitor import diagnose_t005s1_monitor
from routerinterp.fidelity.frozen_expert import frozen_expert_arc_easy_protocol
from routerinterp.fidelity.hellaswag import (
    HELLASWAG_MAX_TEXT_LEN,
    HELLASWAG_N_FULL,
    hellaswag_native_protocol,
)
from routerinterp.fidelity.l40s_plan import staged_l40s_fidelity_plan
from routerinterp.fidelity.prepare import (
    build_s2a_preparation_report,
    verify_t005s1_artifact_hashes,
)
from routerinterp.fidelity.thresholds import fidelity_acceptance_thresholds
from routerinterp.fidelity.throughput import (
    SEQUENCE_LENGTHS,
    throughput_benchmark_protocol,
)
from routerinterp.fidelity.xllm_reference import independent_xllm_reference_path


def test_t005s1_artifact_hashes_preserved() -> None:
    check = verify_t005s1_artifact_hashes()
    assert check["ok"] is True
    assert check["n_recorded"] >= 50
    assert check["mismatches"] == []
    assert check["missing"] == []


def test_monitor_diagnosis_explains_empty_events() -> None:
    report = diagnose_t005s1_monitor()
    assert report["events_empty"] is True
    ids = {f["id"] for f in report["findings"]}
    assert "events_never_appended" in ids
    assert "process_died_after_start" in ids
    assert report["historical_artifacts_preserved"] is True


def test_hellaswag_protocol_pinned() -> None:
    proto = hellaswag_native_protocol()
    assert proto["split"] == "validation"
    assert proto["shots"] == 0
    assert proto["max_text_len"] == HELLASWAG_MAX_TEXT_LEN == 256
    assert proto["n_full"] == HELLASWAG_N_FULL == 10042
    assert proto["metric"] == "acc"
    assert proto["executed"] is False
    assert proto["dataset_downloaded"] is False
    assert proto["xllm_pin"]["code_commit"].startswith("755c7b3")


def test_frozen_expert_arc_easy_prep() -> None:
    proto = frozen_expert_arc_easy_protocol()
    assert proto["primary_benchmark"] == "arc_easy"
    assert proto["loop_times"] == 8
    assert proto["recurrent_physical_layers"] == list(range(8, 20))
    assert "recompute" in proto["intervention"]["iterations_2_through_8"].lower()
    assert proto["executed"] is False
    assert proto["sealed_test_access"] is False


def test_independent_xllm_reference_not_self_consistency() -> None:
    path = independent_xllm_reference_path()
    assert path["independent_of_runtime_self_consistency"] is True
    assert "run_twice_same_runtime" in path["forbidden_as_independent_validation"]
    assert path["ok"] is True
    assert path["paths"]["formula_level"]["ok"] is True


def test_throughput_matrix_includes_full_and_cached() -> None:
    proto = throughput_benchmark_protocol()
    assert proto["sequence_lengths"] == list(SEQUENCE_LENGTHS) == [32, 128, 256]
    for cell in proto["matrix"]:
        modes = {m["mode"] for m in cell["modes"]}
        assert "full_forward" in modes
        assert "h1_continuation" in modes
        assert "h2_continuation" in modes
    assert proto["executed"] is False


def test_thresholds_locked_before_execution() -> None:
    thr = fidelity_acceptance_thresholds()
    assert thr["locked_before_execution"] is True
    assert thr["self_consistency_is_independent"] is False
    assert thr["numerical"]["F7_schedule_length"]["pass_if_eq"] == 112
    b1 = thr["behavioral"]["B1_hellaswag_val_0shot_acc"]
    assert b1["absolute_tolerance_pp"] == 1.0
    assert b1["published_target_pp"] == 55.10
    assert thr["behavioral"]["B2_arc_easy_frozen_expert"]["benchmark"] == "arc_easy"


def test_staged_l40s_plan_conservative() -> None:
    plan = staged_l40s_fidelity_plan()
    assert plan["authorized"] is False
    assert plan["executed"] is False
    assert plan["gpu"] == "L40S"
    assert plan["conservative_total_usd_with_debug"] > 0
    assert plan["within_phase2_ceiling"] is True
    names = [s["name"] for s in plan["stages"]]
    assert "throughput_calibration" in names
    deferred_src = plan.get("deferred_stages") or plan.get("optional_stages") or []
    deferred = [s["name"] for s in deferred_src]
    assert any(n.startswith("hellaswag_") for n in deferred)
    assert any(n.startswith("arc_easy_") for n in deferred)


def test_preparation_report_ok(tmp_path: Path) -> None:
    # billing_execute=False keeps CI offline for Modal CLI variance.
    report = build_s2a_preparation_report(billing_execute=False)
    assert report["authorization_usd"] == 0
    assert report["ok"] is True
    assert report["ci"]["t005s1_artifact_hashes_preserved"]["ok"] is True
    assert "no_T006" in report["prohibitions"]
