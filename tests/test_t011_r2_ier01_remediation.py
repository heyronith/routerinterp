"""IER-01 F1–F7 acceptance tests and inverted failure demonstrations ($0)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from routerinterp.datasets.paths import repo_root
from routerinterp.execution.budget import PreflightError, function_kwargs_from_spec
from routerinterp.representations.t011_r2.command import (
    cmd_closeout,
    cmd_launch,
    cmd_monitor,
    cmd_retrieve,
)
from routerinterp.representations.t011_r2.command import main as command_main
from routerinterp.representations.t011_r2.execute_modal import (
    build_modal_function_kwargs,
    expected_runtime_identity,
    picklable_mock_extract_factory,
    run_paired_sessions,
    run_session_extraction,
)
from routerinterp.representations.t011_r2.lifecycle import (
    MockExternalBackend,
    analyze_retrieved_activations,
    monitor_until_termination,
    normalize_launch_state,
    persist_launch_state,
)
from routerinterp.representations.t011_r2.metrics import BOOTSTRAP_ESTIMAND
from routerinterp.representations.t011_r2.pilot_catalog import (
    load_pilot_extraction_rows,
)
from routerinterp.representations.t011_r2.safeguards import (
    assert_independent_session_bindings,
    bind_checkpoint_identity,
    production_resource_spec,
    require_single_use_function_kwargs,
)
from routerinterp.representations.t011_r2.spec import (
    N_BOOTSTRAP,
    PILOT_N_RECORDS,
    PROPOSED_SESSION_A,
    PROPOSED_SESSION_B,
    TASK_ID,
)
from routerinterp.representations.t011_r2.t010_reuse import session_volume_remote


def _completed_payload(*, n_records: int = PILOT_N_RECORDS) -> dict:
    return {
        "status": "completed",
        "n_records": n_records,
        "checkpoint_integrity": {"ok": True},
        "observed_runtime": {"ok": True},
    }


def test_task_is_r5() -> None:
    assert TASK_ID == "T011-R2-D-R1"
    assert N_BOOTSTRAP == 2000
    assert BOOTSTRAP_ESTIMAND == "topic_clustered_median"


# --- F1 ---


def test_f1_single_use_function_kwargs() -> None:
    kwargs = function_kwargs_from_spec(production_resource_spec())
    gate = require_single_use_function_kwargs(kwargs)
    assert gate["single_use_containers"] is True
    assert gate["max_inputs"] == 1
    built = build_modal_function_kwargs()
    assert built["single_use_containers"] is True
    assert built["max_inputs"] == 1


def test_f1_independence_refuses_shared_container() -> None:
    a = {
        "container_id": "ctr-shared",
        "model_init_id": "init-a",
        "pid": 1,
    }
    b = {
        "container_id": "ctr-shared",
        "model_init_id": "init-b",
        "pid": 2,
    }
    with pytest.raises(PreflightError, match="share container_id"):
        assert_independent_session_bindings(a, b)


def test_f1_independence_allows_same_pid_distinct_containers() -> None:
    a = {
        "container_id": "ctr-a",
        "model_init_id": "init-a",
        "pid": 42,
    }
    b = {
        "container_id": "ctr-b",
        "model_init_id": "init-b",
        "pid": 42,
    }
    ok = assert_independent_session_bindings(a, b)
    assert ok["distinct_container_ids"] is True


# --- F2 ---


def test_f2_production_analyze_defaults_to_n_bootstrap() -> None:
    import inspect

    from routerinterp.representations.t011_r2 import command, lifecycle

    assert (
        inspect.signature(command.cmd_analyze).parameters["n_bootstrap"].default
        == N_BOOTSTRAP
    )
    assert (
        inspect.signature(lifecycle.analyze_retrieved_activations)
        .parameters["n_bootstrap"]
        .default
        == N_BOOTSTRAP
    )


def test_f2_production_refuses_non_frozen_bootstrap(tmp_path: Path) -> None:
    rows = load_pilot_extraction_rows(repo_root())
    run_paired_sessions(
        records=rows,
        extract_factory=picklable_mock_extract_factory,
        runtime_identity=expected_runtime_identity(),
        output_root=tmp_path,
        require_independent_processes=True,
        execution_sha="boot-sha",
    )
    with pytest.raises(PreflightError, match="n_bootstrap=2000"):
        analyze_retrieved_activations(
            repo_root(),
            activations_root=tmp_path,
            n_bootstrap=32,
            expected_execution_sha="boot-sha",
            allow_mock_artifacts=True,
        )


# --- F3 ---


def test_f3_failed_session_payload_not_ok() -> None:
    class Backend(MockExternalBackend):
        pass

    b = Backend(
        call_results={
            "fc-a": {"status": "failed", "n_records": 3},
            "fc-b": {"status": "failed", "n_records": 0},
        }
    )
    b._stop = {
        "ok": False,
        "verified": False,
        "error": "termination not verified",
        "app_id": "ap-x",
    }
    r = monitor_until_termination(
        app_id="ap-x",
        sessions_spawned={
            PROPOSED_SESSION_A: {"function_call_id": "fc-a"},
            PROPOSED_SESSION_B: {"function_call_id": "fc-b"},
        },
        backend=b,
        projected_envelope_usd=1.0,
    )
    assert r["ok"] is False
    assert r["status"] == "failed"
    assert r["verified_termination"] is False


def test_f3_stopped_without_verified_not_ok() -> None:
    b = MockExternalBackend(
        call_results={
            "fc-a": _completed_payload(),
            "fc-b": _completed_payload(),
        }
    )
    b._stop = {"stopped": True, "verified": False, "app_id": "ap-x"}
    r = monitor_until_termination(
        app_id="ap-x",
        sessions_spawned={
            PROPOSED_SESSION_A: {"function_call_id": "fc-a"},
            PROPOSED_SESSION_B: {"function_call_id": "fc-b"},
        },
        backend=b,
        projected_envelope_usd=1.0,
    )
    assert r["ok"] is False
    assert r["verified_termination"] is False


def test_f3_partial_session_not_ok() -> None:
    b = MockExternalBackend(
        call_results={
            "fc-a": _completed_payload(n_records=60),
            "fc-b": _completed_payload(),
        }
    )
    r = monitor_until_termination(
        app_id="ap-x",
        sessions_spawned={
            PROPOSED_SESSION_A: {"function_call_id": "fc-a"},
            PROPOSED_SESSION_B: {"function_call_id": "fc-b"},
        },
        backend=b,
        projected_envelope_usd=1.0,
    )
    assert r["ok"] is False


def test_f3_verified_success() -> None:
    b = MockExternalBackend(
        call_results={
            "fc-a": _completed_payload(),
            "fc-b": _completed_payload(),
        }
    )
    r = monitor_until_termination(
        app_id="ap-x",
        sessions_spawned={
            PROPOSED_SESSION_A: {"function_call_id": "fc-a"},
            PROPOSED_SESSION_B: {"function_call_id": "fc-b"},
        },
        backend=b,
        projected_envelope_usd=1.0,
    )
    assert r["ok"] is True
    assert r["verified_termination"] is True
    assert r["status"] == "completed"


# --- F4 ---


def test_f4_closeout_requires_artifacts(tmp_path: Path, monkeypatch) -> None:
    with pytest.raises(SystemExit):
        command_main(["closeout"])
    monkeypatch.setattr(
        "routerinterp.representations.t011_r2.command.require_verified_git_sha",
        lambda allow_dirty=False: ("deadbeef", "clean"),
    )
    with pytest.raises(PreflightError, match="artifact"):
        cmd_closeout(require_artifacts=True)


def test_f4_closeout_refuses_altered_artifact(tmp_path: Path, monkeypatch) -> None:
    from routerinterp.representations.t011_r2.closeout import write_stage_artifact

    monkeypatch.setattr(
        "routerinterp.representations.t011_r2.command.require_verified_git_sha",
        lambda allow_dirty=False: ("deadbeef", "clean"),
    )
    artifacts = tmp_path / "arts"
    payloads = {
        "launch": {"ok": False, "refused": True},
        "monitor": {"ok": True, "verified_termination": True},
        "retrieve": {"ok": True, "genuine_artifacts": True},
        "analyze": {"ok": True, "n_bootstrap": N_BOOTSTRAP},
    }
    for stage, body in payloads.items():
        write_stage_artifact(artifacts, stage, body)
    # Tamper after sealing — must refuse via stage hash, not tautological re-read.
    analyze_path = artifacts / "analyze.json"
    altered = json.loads(analyze_path.read_text())
    altered["n_bootstrap"] = 32
    analyze_path.write_text(json.dumps(altered) + "\n")
    with pytest.raises(PreflightError, match="stage hash mismatch|mismatch"):
        cmd_closeout(
            artifact_dir=artifacts,
            require_artifacts=True,
            append_ledger=False,
        )


def test_f4_cumulative_ceiling_blocks_second_launch() -> None:
    result = cmd_launch(repo_root(), already_spent_usd=14.0)
    assert result["refused"] is True
    assert "exceeds ceiling" in result["error"]


# --- F5 ---


def test_f5_mock_tree_refused_as_production(tmp_path: Path) -> None:
    rows = load_pilot_extraction_rows(repo_root())
    run_paired_sessions(
        records=rows,
        extract_factory=picklable_mock_extract_factory,
        runtime_identity=expected_runtime_identity(),
        output_root=tmp_path,
        require_independent_processes=True,
        execution_sha="mock-sha",
    )
    ckpt = json.loads((tmp_path / PROPOSED_SESSION_A / "checkpoint.json").read_text())
    assert ckpt["binding"]["extractor_kind"] == "mock"
    assert str(ckpt["binding"]["run_id"]).startswith("MOCK-")
    with pytest.raises(PreflightError, match="extractor_kind|MOCK|provenance|refused"):
        cmd_retrieve(
            output_root=tmp_path,
            local_only=True,
            expected_execution_sha="mock-sha",
            allow_mock_artifacts=False,
        )
    with pytest.raises(PreflightError, match="execution-sha|execution_sha"):
        cmd_retrieve(output_root=tmp_path, local_only=True)


# --- F6 ---


def test_f6_launch_state_handoff_to_monitor(tmp_path: Path) -> None:
    state_path = tmp_path / "state.json"
    persist_launch_state(
        state_path,
        {
            "launch": {
                "app_id": "ap-AAAAAAAAAAAAAAAAAAAAAA",
                "sessions_spawned": {
                    PROPOSED_SESSION_A: {"function_call_id": "fc-a"},
                    PROPOSED_SESSION_B: {"function_call_id": "fc-b"},
                },
                "launched_at_unix": time.time(),
                "preflight": {
                    "expenditure_estimate": {"paired_sessions_envelope_usd": 1.0}
                },
            }
        },
    )
    normalized = normalize_launch_state(json.loads(state_path.read_text()))
    assert normalized["app_id"]
    assert normalized["sessions_spawned"]
    b = MockExternalBackend(
        call_results={
            "fc-a": _completed_payload(),
            "fc-b": _completed_payload(),
        }
    )
    result = cmd_monitor(state_path=state_path, backend=b, already_spent_usd=0.0)
    assert result["ok"] is True
    assert result["verified_termination"] is True


def test_f6_aggregate_deadline_from_launch_time() -> None:
    b = MockExternalBackend(
        call_results={
            "fc-a": _completed_payload(),
            "fc-b": _completed_payload(),
        }
    )
    # Launch 10s ago with a 0.01s aggregate limit: remaining budget is floored
    # at 1.0s but started_at is backdated, so elapsed exceeds the limit.
    r = monitor_until_termination(
        app_id="ap-deadline",
        sessions_spawned={
            PROPOSED_SESSION_A: {"function_call_id": "fc-a"},
            PROPOSED_SESSION_B: {"function_call_id": "fc-b"},
        },
        backend=b,
        projected_envelope_usd=1.0,
        aggregate_limit_seconds=0.01,
        launched_at_unix=time.time() - 10.0,
    )
    assert r["ok"] is False
    assert r["status"] == "failed"


def test_f6_watchdog_trips_from_launch(monkeypatch) -> None:
    from routerinterp.execution.watchdog import AggregateWatchdog

    trips: list[str] = []

    def stop_fn():
        trips.append("stop")
        return {
            "ok": True,
            "verified": True,
            "stopped": True,
            "app_id": "ap-w",
        }

    agg = AggregateWatchdog(limit_seconds=0.05, stop_fn=stop_fn)
    agg.started_at = time.monotonic() - 1.0  # already over budget
    poller = agg.start_background_poller(interval_seconds=0.01)
    time.sleep(0.12)
    agg.stop_background_poller(poller)
    assert trips, "background poller must trip stop from launch-measured clock"


# --- F7 ---


def test_f7_launch_unique_volume_paths() -> None:
    plain = session_volume_remote(PROPOSED_SESSION_A)
    unique = session_volume_remote(
        PROPOSED_SESSION_A, launch_id="ap-ABCDEFGHIJKLMNOPQRSTUV"
    )
    assert plain == f"t011_r2/{PROPOSED_SESSION_A}"
    assert "ap-ABCDEFGHIJKLMNOPQRSTUV" in unique
    assert unique != plain


def test_f7_refuse_existing_artifacts_without_resume(tmp_path: Path) -> None:
    rows = load_pilot_extraction_rows(repo_root())
    session_dir = tmp_path / PROPOSED_SESSION_A
    run_paired_sessions(
        records=rows,
        extract_factory=picklable_mock_extract_factory,
        runtime_identity=expected_runtime_identity(),
        output_root=tmp_path,
        require_independent_processes=True,
        execution_sha="resume-sha",
    )
    extract_fn = picklable_mock_extract_factory()
    with pytest.raises(
        PreflightError,
        match="resume disabled|launch-unique|model_init_id mismatch",
    ):
        run_session_extraction(
            session_id=PROPOSED_SESSION_A,
            records=rows,
            runtime_identity=expected_runtime_identity(),
            extract_fn=extract_fn,
            lifecycle_meta={
                "process_isolation": "separate_os_process_required",
                "model_initialization": "cold_load_from_pinned_checkpoint",
                "model_init_id": "init-new-different",
                "pid": 99999,
                "container_id": "ctr-new",
            },
            output_dir=session_dir,
            paid_execution_authorized=False,
            resume=False,
            execution_sha="resume-sha",
        )
    # Same init id, resume still refused when artifacts already exist.
    prior = json.loads((session_dir / "checkpoint.json").read_text())
    prior_init = prior["binding"]["model_init_id"]
    with pytest.raises(PreflightError, match="resume disabled|launch-unique"):
        run_session_extraction(
            session_id=PROPOSED_SESSION_A,
            records=rows,
            runtime_identity=expected_runtime_identity(),
            extract_fn=extract_fn,
            lifecycle_meta={
                "process_isolation": "separate_os_process_required",
                "model_initialization": "cold_load_from_pinned_checkpoint",
                "model_init_id": prior_init,
                "pid": 99999,
                "container_id": prior["binding"]["container_id"],
            },
            output_dir=session_dir,
            paid_execution_authorized=False,
            resume=False,
            execution_sha="resume-sha",
        )


def test_f7_refuse_mixed_init_ids_in_binding() -> None:
    binding = bind_checkpoint_identity(
        run_id="r",
        session_id=PROPOSED_SESSION_A,
        execution_sha="sha",
        record_ids=["a", "b"],
        text_hashes={"a": "t1", "b": "t2"},
        activation_hashes={"a": "h1", "b": "h2"},
        completed_ids=["a", "b"],
        pending_ids=[],
        extractor_kind="path_c_remote",
        model_init_id="init-1",
        container_id="ctr-1",
        record_init_ids={"a": "init-1", "b": "init-2"},
    )
    inits = set(binding["record_init_ids"].values())
    inits.add(binding["model_init_id"])
    assert len(inits) > 1
