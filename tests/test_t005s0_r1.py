"""T005-S0-R1 — Guarded execution path (mocked; no remote launch)."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from routerinterp.execution.approvals import Ledger, load_approvals, write_approvals
from routerinterp.execution.budget import Authorization, PreflightError, estimate_cost
from routerinterp.execution.s0_lifecycle import (
    CAMPAIGN_RUN_ID,
    OPERATION_RUN_IDS,
    assert_checkpoint_acquired,
    assert_live_workspace,
    campaign_consumed_usd,
    consume_authorization,
    resource_spec_for,
)
from routerinterp.execution.watchdog import (
    AggregateWatchdog,
    WatchdogTimeoutError,
)
from routerinterp.models.billing_reconciliation import billing_reconciliation
from routerinterp.models.s0_estimate import volume_create_spec
from tests.helpers import s0_campaign_approval_row, s0_operation_approval_row


def _auth(run_id: str) -> Authorization:
    return Authorization(task_id="T005-S0", run_id=run_id)


def _write_s0_auths(
    path: Path,
    *operations: str,
    campaign_overrides: dict[str, Any] | None = None,
    op_overrides: dict[str, dict[str, Any]] | None = None,
) -> None:
    rows: list[dict[str, Any]] = [
        s0_campaign_approval_row(**(campaign_overrides or {}))
    ]
    for op in operations:
        rows.append(
            s0_operation_approval_row(op, **((op_overrides or {}).get(op, {})))
        )
    write_approvals(path, rows)


def test_production_authorizations_active_after_s1() -> None:
    rows = [r for r in load_approvals() if r.task_id == "T005-S0"]
    assert rows
    assert all(r.status == "active" for r in rows)
    assert all(r.workspace_id == "ronithworks" for r in rows)


def test_billing_reconciliation_preserves_both_workspaces() -> None:
    recon = billing_reconciliation()
    assert recon["ledger"]["consumed_usd"] == pytest.approx(13.0473914)
    assert recon["campaign"]["prepared_revised_cap_usd"] == 18.0
    ws = recon["workspaces"]
    assert ws["historical"]["workspace_id"] == "historical"
    assert ws["historical"]["execution_records_root"] == "execution_records/t005b"
    assert ws["ronithworks"]["workspace_id"] == "ronithworks"
    assert ws["ronithworks"]["campaign_ceiling_usd"] == 5.0
    assert ws["ronithworks"]["authorizations_status"] == "active"
    assert ws["ronithworks"]["execution_records_root"] == "execution_records/t005s1"
    assert Path("execution_records/t005b").is_dir()
    assert Path("execution_records/migration").is_dir()
    assert Path("execution_records/t005s1").is_dir()


def test_consume_active_authorization_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    auth_path = tmp_path / "auth.toml"
    ledger_path = tmp_path / "ledger.json"
    _write_s0_auths(auth_path, "volume_create")
    monkeypatch.setenv("ROUTERINTERP_APPROVALS", str(auth_path))
    monkeypatch.setenv("ROUTERINTERP_LEDGER", str(ledger_path))
    Ledger(reserved={}, consumed={}).save(ledger_path)

    spec, amount, ws = consume_authorization(
        "volume_create",
        _auth(OPERATION_RUN_IDS["volume_create"]),
        identity_fn=lambda: "ronithworks",
    )
    assert ws == "ronithworks"
    assert spec == volume_create_spec()
    assert amount == pytest.approx(estimate_cost(spec).total_usd)
    ledger = Ledger.load(ledger_path)
    assert OPERATION_RUN_IDS["volume_create"] in ledger.consumed

    with pytest.raises(PreflightError, match="already consumed"):
        consume_authorization(
            "volume_create",
            _auth(OPERATION_RUN_IDS["volume_create"]),
            identity_fn=lambda: "ronithworks",
        )


def test_expired_authorization_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    auth_path = tmp_path / "auth.toml"
    ledger_path = tmp_path / "ledger.json"
    expired = (datetime.now(UTC) - timedelta(days=1)).isoformat()
    _write_s0_auths(
        auth_path,
        "volume_create",
        op_overrides={"volume_create": {"expires_at": expired}},
    )
    monkeypatch.setenv("ROUTERINTERP_APPROVALS", str(auth_path))
    monkeypatch.setenv("ROUTERINTERP_LEDGER", str(ledger_path))
    Ledger(reserved={}, consumed={}).save(ledger_path)

    with pytest.raises(PreflightError, match="Expired"):
        consume_authorization(
            "volume_create",
            _auth(OPERATION_RUN_IDS["volume_create"]),
            identity_fn=lambda: "ronithworks",
        )
    assert Ledger.load(ledger_path).consumed == {}


def test_wrong_workspace_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    auth_path = tmp_path / "auth.toml"
    ledger_path = tmp_path / "ledger.json"
    _write_s0_auths(
        auth_path,
        "volume_create",
        op_overrides={"volume_create": {"workspace_id": "other-workspace"}},
    )
    monkeypatch.setenv("ROUTERINTERP_APPROVALS", str(auth_path))
    monkeypatch.setenv("ROUTERINTERP_LEDGER", str(ledger_path))
    Ledger(reserved={}, consumed={}).save(ledger_path)

    with pytest.raises(PreflightError, match="workspace"):
        consume_authorization(
            "volume_create",
            _auth(OPERATION_RUN_IDS["volume_create"]),
            identity_fn=lambda: "ronithworks",
        )


def test_live_workspace_mismatch_rejected() -> None:
    with pytest.raises(PreflightError, match="live workspace"):
        assert_live_workspace(identity_fn=lambda: "not-ronithworks")


def test_over_budget_aggregate_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    auth_path = tmp_path / "auth.toml"
    ledger_path = tmp_path / "ledger.json"
    _write_s0_auths(
        auth_path,
        "volume_create",
        campaign_overrides={"max_budget_usd": 1.0},
    )
    monkeypatch.setenv("ROUTERINTERP_APPROVALS", str(auth_path))
    monkeypatch.setenv("ROUTERINTERP_LEDGER", str(ledger_path))
    # volume create estimate ≈ $1.80 > $1 campaign
    Ledger(reserved={}, consumed={}).save(ledger_path)

    with pytest.raises(PreflightError, match="exceed|campaign"):
        consume_authorization(
            "volume_create",
            _auth(OPERATION_RUN_IDS["volume_create"]),
            identity_fn=lambda: "ronithworks",
        )


def test_smoke_requires_checkpoint_acquisition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    auth_path = tmp_path / "auth.toml"
    ledger_path = tmp_path / "ledger.json"
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    final = tmp_path / "final"
    final.mkdir()
    _write_s0_auths(auth_path, "l40s_smoke", "checkpoint_download")
    monkeypatch.setenv("ROUTERINTERP_APPROVALS", str(auth_path))
    monkeypatch.setenv("ROUTERINTERP_LEDGER", str(ledger_path))
    monkeypatch.setenv("ROUTERINTERP_S0_RUNTIME_DIR", str(runtime))
    monkeypatch.setenv("ROUTERINTERP_S0_FINAL_RECORDS_DIR", str(final))
    # Consumed auth alone is not enough.
    Ledger(
        reserved={},
        consumed={OPERATION_RUN_IDS["checkpoint_download"]: 1.18},
    ).save(ledger_path)

    with pytest.raises(PreflightError, match="checkpoint acquisition record"):
        assert_checkpoint_acquired()


def test_watchdog_timeout_verifies_cancellation() -> None:
    events: list[str] = []

    def stop_fn() -> dict[str, Any]:
        events.append("stop")
        return {
            "ok": True,
            "verified": True,
            "app_id": "ap-watchdogtest0001",
            "state": "STOPPED",
        }

    clock = {"t": 0.0}

    def now() -> float:
        return clock["t"]

    watchdog = AggregateWatchdog(
        limit_seconds=1.0, stop_fn=stop_fn, clock=now
    )
    watchdog.start()
    clock["t"] = 2.0
    with pytest.raises(WatchdogTimeoutError):
        watchdog.check(stage="forced")
    assert events == ["stop"]
    assert watchdog.stop_result["app_id"] == "ap-watchdogtest0001"
    assert watchdog.stop_result["verified"] is True


def test_execute_volume_create_mocked_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import modal_jobs.pytorch_runtime as pipeline

    auth_path = tmp_path / "auth.toml"
    ledger_path = tmp_path / "ledger.json"
    records_dir = tmp_path / "records"
    runtime = tmp_path / "runtime"
    records_dir.mkdir()
    runtime.mkdir()
    _write_s0_auths(auth_path, "volume_create")
    monkeypatch.setenv("ROUTERINTERP_APPROVALS", str(auth_path))
    monkeypatch.setenv("ROUTERINTERP_LEDGER", str(ledger_path))
    monkeypatch.setenv("ROUTERINTERP_S0_RUNTIME_DIR", str(runtime))
    final_dir = tmp_path / "execution_records" / "migration"
    monkeypatch.setenv("ROUTERINTERP_S0_FINAL_RECORDS_DIR", str(final_dir))
    Ledger(reserved={}, consumed={}).save(ledger_path)

    monkeypatch.setattr(pipeline, "_git_sha", lambda: "a" * 40)
    monkeypatch.setattr(
        pipeline,
        "write_execution_record",
        lambda name, payload: (records_dir / name).write_text("ok")
        or (records_dir / name),
    )
    monkeypatch.setattr(
        pipeline,
        "write_runtime_record",
        lambda name, payload: runtime / name,
    )
    monkeypatch.setattr(
        pipeline,
        "create_volumes_verified",
        lambda modal_module=None: {
            "operation": "volume_create",
            "volumes": [{"name": "routerinterp-models", "hydrated": True}],
        },
    )

    result = pipeline.execute_volume_create(
        _auth(OPERATION_RUN_IDS["volume_create"]),
        identity_fn=lambda: "ronithworks",
    )
    assert result["status"] == "ok"
    assert result["workspace_id"] == "ronithworks"
    assert result["watchdog_stages"][0]["stage"] == "watchdog_armed_pre_remote"
    ledger = Ledger.load(ledger_path)
    assert OPERATION_RUN_IDS["volume_create"] in ledger.consumed
    # Historical T005-B keys untouched.
    assert not any(k.startswith("T005-B-") for k in ledger.consumed)


def test_execute_image_create_mocked_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import modal_jobs.pytorch_runtime as pipeline

    auth_path = tmp_path / "auth.toml"
    ledger_path = tmp_path / "ledger.json"
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    _write_s0_auths(auth_path, "image_create")
    monkeypatch.setenv("ROUTERINTERP_APPROVALS", str(auth_path))
    monkeypatch.setenv("ROUTERINTERP_LEDGER", str(ledger_path))
    monkeypatch.setenv("ROUTERINTERP_S0_RUNTIME_DIR", str(runtime))
    final_dir = tmp_path / "execution_records" / "migration"
    monkeypatch.setenv("ROUTERINTERP_S0_FINAL_RECORDS_DIR", str(final_dir))
    Ledger(reserved={}, consumed={}).save(ledger_path)

    events: list[str] = []

    class _App:
        def __init__(self) -> None:
            self.app_id = "ap-s0image00000001"
            self._state = "EPHEMERAL"

        @contextmanager
        def run(self):
            events.append("app.run.enter")
            yield self
            events.append("app.run.exit")

        def stop(self) -> None:
            events.append("app.stop")
            self._state = "STOPPED"

        def info(self, refresh: bool = False) -> Any:
            return SimpleNamespace(
                app_id=self.app_id,
                lifecycle=SimpleNamespace(
                    state=SimpleNamespace(name=self._state),
                    stopped_at="2026-12-14T00:00:00+00:00",
                    stopped_by="test",
                    version=1,
                ),
            )

    class _Image:
        def build(self, app: Any) -> Any:
            events.append("image.build")
            return SimpleNamespace(object_id="im-s0-1")

    class _Probe:
        def remote(self) -> dict[str, Any]:
            events.append("probe.remote")
            return {
                "ok": True,
                "huggingface_hub": "2.7.0",
                "model_hub_revision": "f1321d5272a11348d5093ad7ab1d310eb9de2e11",
                "pinned": pipeline.pinned_dependency_manifest(),
            }

    monkeypatch.setattr(pipeline, "_git_sha", lambda: "b" * 40)
    monkeypatch.setattr(
        pipeline,
        "write_execution_record",
        lambda name, payload: tmp_path / name,
    )
    monkeypatch.setattr(
        pipeline,
        "write_runtime_record",
        lambda name, payload: runtime / name,
    )
    monkeypatch.setattr(
        pipeline,
        "get_image_runtime",
        lambda: {
            "app": _App(),
            "image": _Image(),
            "image_probe_job": _Probe(),
        },
    )

    result = pipeline.execute_image_create(
        _auth(OPERATION_RUN_IDS["image_create"]),
        identity_fn=lambda: "ronithworks",
    )
    assert result["status"] == "ok"
    assert result["image_id"] == "im-s0-1"
    assert result["probe"]["ok"] is True
    assert events[0] == "app.run.enter"
    assert "image.build" in events
    assert "probe.remote" in events
    assert result["watchdog_stages"][0]["stage"] == "watchdog_armed_pre_remote"


def test_execute_smoke_mocked_success_and_failure_propagation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import modal_jobs.pytorch_runtime as pipeline

    from routerinterp.execution.s0_records import write_checkpoint_success_record

    auth_path = tmp_path / "auth.toml"
    ledger_path = tmp_path / "ledger.json"
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    _write_s0_auths(auth_path, "l40s_smoke", "checkpoint_download")
    monkeypatch.setenv("ROUTERINTERP_APPROVALS", str(auth_path))
    monkeypatch.setenv("ROUTERINTERP_LEDGER", str(ledger_path))
    monkeypatch.setenv("ROUTERINTERP_S0_RUNTIME_DIR", str(runtime))
    final_dir = tmp_path / "execution_records" / "migration"
    monkeypatch.setenv("ROUTERINTERP_S0_FINAL_RECORDS_DIR", str(final_dir))
    download_id = OPERATION_RUN_IDS["checkpoint_download"]
    Ledger(
        reserved={},
        consumed={download_id: 1.18},
    ).save(ledger_path)
    # Verified success record required (not merely ledger consume).
    (tmp_path / "execution_records" / "migration").mkdir(parents=True)
    from routerinterp.models.pins import load_huginn_pins

    pins = load_huginn_pins()
    write_checkpoint_success_record(
        {
            "status": "verified",
            "manifest_verified": True,
            "manifest_sha256": pins.manifest_sha256,
            "workspace_id": "ronithworks",
            "run_id": download_id,
        }
    )

    class _App:
        app_id = "ap-s0smoke00000001"

        @contextmanager
        def run(self):
            yield self

    class _Volume:
        def hydrate(self) -> None:
            return None

        def info(self) -> Any:
            return SimpleNamespace(name="routerinterp-models")

    class _OkJob:
        def remote(self) -> dict[str, Any]:
            return {
                "smoke": {"passed": True},
                "cuda": True,
                "device_name": "NVIDIA L40S",
            }

    class _FailJob:
        def remote(self) -> dict[str, Any]:
            raise RuntimeError("L40S smoke checks failed: errors=['x']")

    monkeypatch.setattr(pipeline, "_git_sha", lambda: "c" * 40)
    monkeypatch.setattr(
        pipeline,
        "write_execution_record",
        lambda name, payload: tmp_path / name,
    )
    monkeypatch.setattr(
        pipeline,
        "write_runtime_record",
        lambda name, payload: runtime / name,
    )
    monkeypatch.setattr(
        pipeline,
        "_persist_failure_evidence",
        lambda name, payload: runtime / name,
    )
    monkeypatch.setattr(
        pipeline,
        "get_smoke_runtime",
        lambda: {
            "app": _App(),
            "models_volume": _Volume(),
            "l40s_smoke_job": _OkJob(),
        },
    )

    ok = pipeline.execute_l40s_smoke(
        _auth(OPERATION_RUN_IDS["l40s_smoke"]),
        identity_fn=lambda: "ronithworks",
    )
    assert ok["status"] == "ok"
    assert ok["result"]["device_name"] == "NVIDIA L40S"
    assert campaign_consumed_usd(Ledger.load(ledger_path)) > 1.18

    # Fresh smoke auth for failure path.
    _write_s0_auths(auth_path, "l40s_smoke", "checkpoint_download")
    Ledger(
        reserved={},
        consumed={download_id: 1.18},
    ).save(ledger_path)
    write_checkpoint_success_record(
        {
            "status": "verified",
            "manifest_verified": True,
            "manifest_sha256": pins.manifest_sha256,
            "workspace_id": "ronithworks",
            "run_id": download_id,
        }
    )
    monkeypatch.setattr(
        pipeline,
        "get_smoke_runtime",
        lambda: {
            "app": _App(),
            "models_volume": _Volume(),
            "l40s_smoke_job": _FailJob(),
        },
    )
    with pytest.raises(RuntimeError, match="smoke checks failed"):
        pipeline.execute_l40s_smoke(
            _auth(OPERATION_RUN_IDS["l40s_smoke"]),
            identity_fn=lambda: "ronithworks",
        )


def test_l40s_smoke_job_rejects_cpu_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    import modal_jobs.pytorch_runtime as pipeline
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CPU fallback is forbidden"):
        pipeline.l40s_smoke_job()


def test_image_packages_are_pinned() -> None:
    import modal_jobs.pytorch_runtime as pipeline

    packages = pipeline.pytorch_image_packages()
    assert any(p.startswith("huggingface_hub==2.7.0") for p in packages)
    assert any(p.startswith("safetensors==") for p in packages)
    assert pipeline.APPROVED_CONFIG_FILES == (
        "configs/model.toml",
        "configs/compute.toml",
    )
    for rel in pipeline.APPROVED_CONFIG_FILES:
        assert Path(rel).is_file()


def test_resource_specs_match_operation_bindings() -> None:
    for op, run_id in OPERATION_RUN_IDS.items():
        assert run_id.startswith("T005-S0-")
        spec = resource_spec_for(op)
        assert estimate_cost(spec).total_usd > 0
    assert CAMPAIGN_RUN_ID == "T005-S0-total"
