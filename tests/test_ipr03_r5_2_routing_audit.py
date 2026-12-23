"""IPR-03-R5.2 routing-audit authorization, launch safeguards and recovery."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r2 import authorization as r2_auth
from routerinterp.representations.ipr03_r4 import spec
from routerinterp.representations.ipr03_r5 import audit_authorization as audit_auth

INVOCATION = "IPR-03-R5_2-routing-trace-audit"
ROOT = Path(__file__).resolve().parents[1]


def _enable(monkeypatch: pytest.MonkeyPatch, invocation: str = INVOCATION) -> None:
    monkeypatch.setenv(spec.PAID_EXECUTE_ENV, "1")
    monkeypatch.setenv(audit_auth.ROUTING_AUDIT_EXECUTE_ENV, "1")
    monkeypatch.setenv(audit_auth.ROUTING_AUDIT_INVOCATION_ENV, invocation)


def test_audit_authorization_is_disabled_after_execution(monkeypatch):
    _enable(monkeypatch)
    assert audit_auth.ROUTING_AUDIT_AUTHORIZED is False
    assert audit_auth.ROUTING_AUDIT_PAID_EXECUTION_AUTHORIZED is False
    assert not audit_auth.routing_audit_permitted(INVOCATION)
    with pytest.raises(PreflightError):
        audit_auth.require_routing_audit_authorized(INVOCATION)


def test_audit_authorization_is_limited_to_exact_invocation(monkeypatch):
    monkeypatch.setattr(audit_auth, "ROUTING_AUDIT_AUTHORIZED", True)
    monkeypatch.setattr(audit_auth, "ROUTING_AUDIT_PAID_EXECUTION_AUTHORIZED", True)
    _enable(monkeypatch)
    assert audit_auth.routing_audit_permitted(INVOCATION)
    assert not audit_auth.routing_audit_permitted("IPR-03-R5.2-other")
    assert not audit_auth.routing_audit_permitted(None)
    _enable(monkeypatch, invocation="IPR-03-R5.2-other")
    assert not audit_auth.routing_audit_permitted(INVOCATION)


def test_audit_authorization_requires_environment(monkeypatch):
    monkeypatch.delenv(spec.PAID_EXECUTE_ENV, raising=False)
    monkeypatch.delenv(audit_auth.ROUTING_AUDIT_EXECUTE_ENV, raising=False)
    monkeypatch.delenv(audit_auth.ROUTING_AUDIT_INVOCATION_ENV, raising=False)
    assert not audit_auth.routing_audit_permitted(INVOCATION)
    with pytest.raises(PreflightError):
        audit_auth.require_routing_audit_authorized(INVOCATION)


def test_cpu_production_remains_prohibited(monkeypatch):
    _enable(monkeypatch)
    monkeypatch.setenv(r2_auth.CPU_ANALYSIS_EXECUTE_ENV, "1")
    monkeypatch.setenv(r2_auth.GPU_ENGINEERING_EXECUTE_ENV, "1")
    monkeypatch.setenv(r2_auth.BENCHMARK_EXECUTE_ENV, "1")
    assert spec.CPU_ANALYSIS_AUTHORIZED is False
    assert spec.GPU_ENGINEERING_AUTHORIZED is False
    assert spec.HARDWARE_BENCHMARK_AUTHORIZED is False
    assert not r2_auth.cpu_analysis_permitted()
    assert not r2_auth.gpu_engineering_permitted()
    assert not r2_auth.benchmark_permitted()
    for check in (
        r2_auth.require_gpu_authorized,
        r2_auth.require_cpu_authorized,
        r2_auth.require_benchmark_authorized,
    ):
        with pytest.raises(PreflightError):
            check()


def test_cpu_production_flag_blocks_audit_authorization(monkeypatch):
    _enable(monkeypatch)
    monkeypatch.setattr(audit_auth, "CPU_ANALYSIS_AUTHORIZED", True)
    assert not audit_auth.routing_audit_permitted(INVOCATION)


def test_stage_entry_points_refuse_production_and_other_stages(monkeypatch):
    import sys

    sys.path.insert(0, str(ROOT))
    from modal_jobs import ipr03_r5_stages as stages

    _enable(monkeypatch)
    with pytest.raises(PreflightError):
        stages.require_stage_authorized("routing_trace_audit")
    from routerinterp.representations.ipr03_r5.production_authorization import (
        FIRST_PRODUCTION_CHUNK_AUTHORIZED,
    )

    for stage in (
        "cpu_statistical_analysis",
        "gpu_engineering_validation",
        "cpu_production_statistics_calibration",
        "routing_reextraction",
    ):
        if stage == "cpu_statistical_analysis" and FIRST_PRODUCTION_CHUNK_AUTHORIZED:
            stages.require_stage_authorized(stage)
            continue
        with pytest.raises(PreflightError):
            stages.require_stage_authorized(stage)


def test_audit_worker_refuses_other_invocation_and_missing_sha(monkeypatch):
    import sys

    sys.path.insert(0, str(ROOT))
    from modal_jobs import ipr03_r5_stages as stages

    _enable(monkeypatch)
    with pytest.raises(PreflightError, match="refused"):
        stages.routing_trace_audit_worker({"invocation_id": "other"})
    with pytest.raises(PreflightError, match="refused"):
        stages.routing_trace_audit_worker({"invocation_id": INVOCATION})
    monkeypatch.setattr(audit_auth, "ROUTING_AUDIT_AUTHORIZED", True)
    monkeypatch.setattr(audit_auth, "ROUTING_AUDIT_PAID_EXECUTION_AUTHORIZED", True)
    with pytest.raises(PreflightError, match="execution git SHA"):
        stages.routing_trace_audit_worker({"invocation_id": INVOCATION})


def test_audit_launch_refuses_other_identity_before_reservation(monkeypatch):
    import sys

    sys.path.insert(0, str(ROOT))
    from modal_jobs import ipr03_r5_stages as stages

    _enable(monkeypatch)
    with pytest.raises(PreflightError, match="refused"):
        stages.launch_stage(
            "routing_trace_audit",
            run_id="IPR-03-R5.2-duplicate",
            campaign_id=INVOCATION,
            reservation_usd=0.63,
        )


def test_audit_resource_limits():
    from routerinterp.representations.ipr03_r5.campaign import stage_limits

    limits = stage_limits()["routing_trace_audit"]
    assert limits["timeout_seconds"] == 1800
    assert limits["ceiling_usd"] == 0.63
    assert limits["cpu_cores"] == 8
    assert limits["memory_gib"] == 32


class _Backend:
    contacted_modal = False

    def __init__(self, spawn_fn):
        self.spawn_fn = spawn_fn
        self.last_app_id = ""
        self.stopped = []

    def spawn(self, payload):
        return self.spawn_fn(payload)

    def stop_app(self, app_id):
        self.stopped.append(app_id)
        return {
            "ok": True,
            "verified": True,
            "verified_termination": True,
            "app_id": app_id,
            "state": "STOPPED",
        }

    def poll_call(self, function_call_id, *, timeout_seconds=None):
        return {"ok": True, "function_call_id": function_call_id}

    def capture_billing(self, app_id):
        return {"ok": True, "app_id": app_id, "measured_usd": 0.0}

    def volume_get(self, remote, dest):
        Path(dest).mkdir(parents=True, exist_ok=True)
        return {"returncode": 1}


def test_spawn_failure_stops_persisted_app(monkeypatch, tmp_path):
    from routerinterp.representations.ipr03_r4.lifecycle import execute_lifecycle

    monkeypatch.setattr(audit_auth, "ROUTING_AUDIT_AUTHORIZED", True)
    monkeypatch.setattr(audit_auth, "ROUTING_AUDIT_PAID_EXECUTION_AUTHORIZED", True)
    _enable(monkeypatch)
    (tmp_path / "app_identity.json").write_text(
        json.dumps({"app_id": "ap-persisted"}), encoding="utf-8"
    )

    def fail(_payload):
        raise RuntimeError("spawn failed")

    backend = _Backend(fail)
    with pytest.raises(RuntimeError, match="spawn failed"):
        execute_lifecycle(
            kind="routing_audit",
            payload={"invocation_id": INVOCATION},
            backend=backend,
            output_dir=tmp_path,
            reserve=False,
        )
    assert backend.stopped == ["ap-persisted"]
    failure = json.loads(
        (tmp_path / "failures" / "launch_failure.json").read_text(encoding="utf-8")
    )
    assert failure["stop"]["verified_termination"] is True


def test_missing_function_call_id_stops_app(monkeypatch, tmp_path):
    from routerinterp.representations.ipr03_r4.lifecycle import execute_lifecycle

    monkeypatch.setattr(audit_auth, "ROUTING_AUDIT_AUTHORIZED", True)
    monkeypatch.setattr(audit_auth, "ROUTING_AUDIT_PAID_EXECUTION_AUTHORIZED", True)
    _enable(monkeypatch)
    backend = _Backend(lambda _payload: {"app_id": "ap-missing-call"})
    with pytest.raises(PreflightError, match="missing"):
        execute_lifecycle(
            kind="routing_audit",
            payload={"invocation_id": INVOCATION},
            backend=backend,
            output_dir=tmp_path,
            reserve=False,
        )
    assert backend.stopped == ["ap-missing-call"]
    identity = json.loads((tmp_path / "launch_identity.json").read_text())
    assert identity["app_id"] == "ap-missing-call"


def test_recovery_reconnects_without_spawning(tmp_path):
    from routerinterp.representations.ipr03_r5.audit_recovery import recover_audit

    (tmp_path / "app_identity.json").write_text(
        json.dumps(
            {
                "app_id": "ap-recover",
                "invocation_id": INVOCATION,
                "campaign_id": INVOCATION,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "launch_identity.json").write_text(
        json.dumps(
            {
                "app_id": "ap-recover",
                "function_call_id": "fc-recover",
                "invocation_id": INVOCATION,
                "execution_git_sha": "a" * 40,
            }
        ),
        encoding="utf-8",
    )
    spawned = []

    def spawn(_payload):
        spawned.append(True)
        raise AssertionError("recovery must not spawn")

    backend = _Backend(spawn)
    result = recover_audit(
        tmp_path, backend=backend, remote_volume_path="ipr03_r5_1/routing_trace_audit/x"
    )
    assert spawned == []
    assert backend.stopped == ["ap-recover"]
    assert result["spawn_called"] is False
    assert result["identity"]["function_call_id"] == "fc-recover"
    assert result["monitor_ok"] is True


def test_recovery_without_app_id_does_not_launch(tmp_path):
    from routerinterp.representations.ipr03_r5.audit_recovery import recover_audit

    (tmp_path / "launch_intent.json").write_text(
        json.dumps({"invocation_id": INVOCATION}), encoding="utf-8"
    )
    backend = _Backend(lambda _payload: (_ for _ in ()).throw(AssertionError()))
    result = recover_audit(tmp_path, backend=backend, remote_volume_path="x")
    assert result["status"] == "no_persisted_app_id"
    assert backend.stopped == []


def test_retrospective_hash_comparison_detects_mismatch():
    from routerinterp.representations.ipr03_r5.audit_verification import (
        compare_retrospective_hashes,
    )

    frozen = {
        "records": [
            {
                "record_id": "a",
                "status": "verified",
                "retrospective_routing_sha256": "1",
            },
            {
                "record_id": "b",
                "status": "verified",
                "retrospective_routing_sha256": "2",
            },
        ]
    }
    remote = {
        "records": [
            {
                "record_id": "a",
                "status": "verified",
                "retrospective_routing_sha256": "1",
            },
            {
                "record_id": "b",
                "status": "verified",
                "retrospective_routing_sha256": "3",
            },
        ]
    }
    result = compare_retrospective_hashes(remote, frozen)
    assert result["matching_records"] == 1
    assert result["mismatches"] == ["b"]
    assert result["all_match"] is False


def test_frozen_selection_is_expert_4():
    frozen = json.loads(
        (
            ROOT / "execution_records/ipr_03_r5_1/engineering_expert_selection.json"
        ).read_text()
    )
    assert frozen["selected_expert_id"] == 4
    from routerinterp.representations.ipr03_r5.audit_verification import (
        compare_selection,
    )

    assert compare_selection(frozen, frozen, source="self")["all_match"]


def test_authorization_record_matches_scope():
    path = ROOT / "execution_records/ipr_03_r5_2/authorization.json"
    if not path.is_file():
        pytest.skip("authorization record is written with the authorization commit")
    record = json.loads(path.read_text())
    assert record["invocation_id"] == INVOCATION
    assert record["owner_authorized_expenditure_ceiling_usd"] == 0.63
    assert record["authorization_flags"]["CPU_ANALYSIS_AUTHORIZED"] is False
    assert record["authorization_flags"]["ROUTING_AUDIT_AUTHORIZED"] is True
    disabled = ROOT / "execution_records/ipr_03_r5_2/authorization_disabled.json"
    if disabled.is_file():
        after = json.loads(disabled.read_text())
        assert after["authorization_flags"]["ROUTING_AUDIT_AUTHORIZED"] is False
        assert after["authorization_flags"]["ROUTING_AUDIT_AUTHORIZED"] is (
            audit_auth.ROUTING_AUDIT_AUTHORIZED
        )
