"""T005-B-R4-A-R1: critical remediation (local only, $0)."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from routerinterp.execution.campaign_guards import (
    PROPOSED_REVISED_CAMPAIGN_CAP_USD,
    R3_PLATFORM_OVERAGE_HOLDBACK_USD,
    SMOKE_RESERVE_USD,
    assert_recovery_authorization_bound,
    evaluate_recovery_budget,
)
from routerinterp.execution.lifecycle import PreflightError
from routerinterp.execution.modal_cancel import stop_and_verify_app
from routerinterp.execution.watchdog import (
    AggregateWatchdog,
    WatchdogCancellationError,
    WatchdogTimeoutError,
)
from routerinterp.models.bounded_compile import (
    AGREED_RECOVERY_AUTHORIZATION_USD,
    FA3_ENVELOPE,
    pricing_reconciliation,
    recovery_authorization_usd,
    recovery_cost_plan,
)


def _verified_stop(**overrides: Any) -> dict[str, Any]:
    payload = {
        "ok": True,
        "verified": True,
        "app_id": "ap-test-123",
        "state": "STOPPED",
        "stopped_at": "2026-12-13T12:00:00+00:00",
        "method": "app.stop+info",
    }
    payload.update(overrides)
    return payload


def test_proposed_revised_campaign_ceiling_is_eighteen() -> None:
    assert PROPOSED_REVISED_CAMPAIGN_CAP_USD == 18.0
    assert AGREED_RECOVERY_AUTHORIZATION_USD == pytest.approx(4.25055)
    assert R3_PLATFORM_OVERAGE_HOLDBACK_USD == pytest.approx(0.4766896)
    assert SMOKE_RESERVE_USD == 4.0
    # Envelopes not shrunk for the old $15 ceiling.
    assert FA3_ENVELOPE.timeout_seconds == 3600
    assert FA3_ENVELOPE.cpu == 8.0
    assert FA3_ENVELOPE.memory_mib == 32768


def test_agreed_recovery_rejected_under_15_allowed_under_18() -> None:
    consumed = 8.7968414
    recovery = recovery_authorization_usd()
    assert recovery == pytest.approx(4.25055)

    under_15 = evaluate_recovery_budget(
        campaign_consumed_usd=consumed,
        requested_usd=recovery,
        campaign_cap_usd=15.0,
    )
    assert under_15.allowed is False

    with pytest.raises(PreflightError, match="environment recovery"):
        assert_recovery_authorization_bound(
            campaign_consumed_usd=consumed,
            recovery_usd=recovery,
            campaign_cap_usd=15.0,
        )

    under_18 = evaluate_recovery_budget(
        campaign_consumed_usd=consumed,
        requested_usd=recovery,
        campaign_cap_usd=PROPOSED_REVISED_CAMPAIGN_CAP_USD,
    )
    assert under_18.allowed is True
    assert_recovery_authorization_bound(
        campaign_consumed_usd=consumed,
        recovery_usd=recovery,
        campaign_cap_usd=PROPOSED_REVISED_CAMPAIGN_CAP_USD,
    )


def test_pricing_reconciliation_082_vs_189792() -> None:
    recon = pricing_reconciliation()
    assert recon["r4_fa3_only_table_usd"] == pytest.approx(0.82)
    assert recon["r4a_inflated_stage_usd"] == pytest.approx(1.89792)
    assert recon["r4_fa3_only_recomputed_with_image_overheads_usd"] == pytest.approx(
        0.8202864
    )
    assert recon["r4a_inflated_recomputed_usd"] == pytest.approx(1.89792)
    assert recon["cpu_rate_inflation_factor"] == pytest.approx(0.0000391 / 0.0000131)
    assert recon["memory_rate_inflation_factor"] == pytest.approx(
        0.0000067 / 0.00000222
    )
    plan = recovery_cost_plan()
    assert plan.assumptions["pricing_source"] == "configs/compute.toml"
    assert "compute.toml" in recon["explanation"]


def test_stop_and_verify_requires_evidence() -> None:
    class _FakeApp:
        def __init__(self, *, app_id: str | None, state: str = "STOPPED") -> None:
            self.app_id = app_id
            self._state = state
            self.stop_calls = 0

        def stop(self) -> None:
            self.stop_calls += 1
            # Only transition to STOPPED when constructed to allow verification.
            if self._state != "EPHEMERAL":
                self._state = "STOPPED"

        def info(self, refresh: bool = False) -> Any:
            return SimpleNamespace(
                app_id=self.app_id,
                lifecycle=SimpleNamespace(
                    state=SimpleNamespace(name=self._state),
                    stopped_at="2026-12-13T12:00:00+00:00",
                    stopped_by="test",
                    version=1,
                ),
            )

    missing = stop_and_verify_app(
        _FakeApp(app_id=None), poll_attempts=1, sleep_fn=lambda _: None
    )
    assert missing["ok"] is False
    assert missing["verified"] is False

    unverified = _FakeApp(app_id="ap-1", state="EPHEMERAL")

    def _no_transition(_: float) -> None:
        return None

    bad = stop_and_verify_app(
        unverified, poll_attempts=2, poll_interval_seconds=0.0, sleep_fn=_no_transition
    )
    assert bad["ok"] is False
    assert bad["verified"] is False
    assert unverified.stop_calls == 1

    good = stop_and_verify_app(
        _FakeApp(app_id="ap-2"), poll_attempts=2, sleep_fn=lambda _: None
    )
    assert good["ok"] is True
    assert good["verified"] is True
    assert good["app_id"] == "ap-2"
    assert good["state"] == "STOPPED"


def test_watchdog_never_reports_success_without_verification() -> None:
    def stop_ok_unverified() -> dict[str, Any]:
        return {"ok": True, "verified": False, "app_id": "ap-x", "state": "STOPPED"}

    clock = {"t": 0.0}
    watchdog = AggregateWatchdog(
        limit_seconds=1.0,
        stop_fn=stop_ok_unverified,
        clock=lambda: clock["t"],
    )
    watchdog.start()
    clock["t"] = 2.0
    with pytest.raises(WatchdogCancellationError, match="verif"):
        watchdog.check(stage="cancel")


def test_background_watchdog_failure_propagates() -> None:
    clock = {"t": 0.0}

    def stop_fn() -> dict[str, Any]:
        return _verified_stop()

    watchdog = AggregateWatchdog(
        limit_seconds=1.0,
        stop_fn=stop_fn,
        clock=lambda: clock["t"],
    )
    poller = watchdog.start_background_poller(interval_seconds=0.05)
    try:
        clock["t"] = 2.0
        # Allow poller to observe timeout.
        import time

        deadline = time.time() + 2.0
        while watchdog.background_error is None and time.time() < deadline:
            time.sleep(0.05)
        assert watchdog.background_error is not None
        with pytest.raises((WatchdogTimeoutError, WatchdogCancellationError)):
            watchdog.raise_if_failed()
    finally:
        watchdog.stop_background_poller(poller)


def test_execute_image_build_rejects_recovery_under_15_before_remote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Integration: recovery bind + watchdog arming before app.run (mocked)."""
    import modal_jobs.huginn_integration as huginn_job

    from routerinterp.execution import lifecycle as life
    from routerinterp.execution.approvals import Ledger, write_approvals
    from routerinterp.execution.budget import Authorization
    from tests.helpers import campaign_approval_row, default_approval_row

    write_approvals(
        tmp_path / "auth.toml",
        [
            campaign_approval_row(max_budget_usd=15.0),
            default_approval_row(
                task_id="T005-B",
                run_id="T005-B-image-build-R4",
                max_budget_usd=6.0,
                max_runtime_seconds=7200.0,
                max_cpu_cores=8.0,
                max_memory_gib=32.0,
                network_egress_gib=2.0,
                startup_timeout_seconds=600.0,
                startup_overhead_seconds=600.0,
            ),
        ],
    )
    monkeypatch.setenv("ROUTERINTERP_APPROVALS", str(tmp_path / "auth.toml"))
    ledger_path = tmp_path / "ledger.json"
    monkeypatch.setenv("ROUTERINTERP_LEDGER", str(ledger_path))
    prior = {
        "T005-B-volume-create": 1.8033326,
        "T005-B-checkpoint-download": 1.1802672,
        "T005-B-image-build": 1.4533104,
        "T005-B-image-build-R1": 1.4533104,
        "T005-B-image-build-R2": 1.4533104,
        "T005-B-image-build-R3": 1.4533104,
    }
    Ledger(reserved={}, consumed=dict(prior)).save(ledger_path)
    monkeypatch.setitem(
        life.OPERATION_RETRY_RUN_IDS,
        "image_build",
        frozenset(
            {
                *life.OPERATION_RETRY_RUN_IDS["image_build"],
                "T005-B-image-build-R4",
            }
        ),
    )

    remote_contacts: list[str] = []

    class _App:
        app_id = "ap-should-not-run"

        @contextmanager
        def run(self):
            remote_contacts.append("app.run")
            yield self

        def stop(self) -> None:
            remote_contacts.append("app.stop")

    class _Image:
        def build(self, app: Any) -> Any:
            remote_contacts.append("image.build")
            return SimpleNamespace(object_id="im-x")

    def _runtime(*, allow_rebuild: bool = True) -> dict[str, Any]:
        remote_contacts.append("get_gpu_runtime")
        return {"app": _App(), "image": _Image()}

    monkeypatch.setattr(huginn_job, "_git_sha", lambda: "deadbeef" * 5)
    monkeypatch.setattr(huginn_job, "get_gpu_runtime", _runtime)

    with pytest.raises(PreflightError, match="smoke reserve|rejected|exceed"):
        huginn_job.execute_image_build(
            Authorization(
                task_id="T005-B",
                run_id="T005-B-image-build-R4",
                authorized_budget_usd=6.0,
            )
        )
    assert remote_contacts == []
    # Ledger unchanged (no consumption on rejection).
    reloaded = Ledger.load(ledger_path)
    assert abs(sum(reloaded.consumed.values()) - 8.7968414) < 1e-9
    assert "T005-B-gpu-smoke" not in reloaded.consumed
    assert "T005-B-image-build-R4" not in reloaded.consumed


def test_execute_image_build_integration_under_18_with_mocked_modal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Integration path: watchdog before app.run, cancel verification, ledger bind."""
    import modal_jobs.huginn_integration as huginn_job

    from routerinterp.execution.approvals import Ledger, write_approvals
    from routerinterp.execution.budget import Authorization
    from tests.helpers import campaign_approval_row, default_approval_row

    write_approvals(
        tmp_path / "auth.toml",
        [
            campaign_approval_row(max_budget_usd=PROPOSED_REVISED_CAMPAIGN_CAP_USD),
            default_approval_row(
                task_id="T005-B",
                run_id="T005-B-image-build-R4",
                max_budget_usd=6.0,
                max_runtime_seconds=7200.0,
                max_cpu_cores=8.0,
                max_memory_gib=32.0,
                network_egress_gib=2.0,
                startup_timeout_seconds=600.0,
                startup_overhead_seconds=600.0,
            ),
        ],
    )
    monkeypatch.setenv("ROUTERINTERP_APPROVALS", str(tmp_path / "auth.toml"))
    ledger_path = tmp_path / "ledger.json"
    monkeypatch.setenv("ROUTERINTERP_LEDGER", str(ledger_path))
    Ledger(
        reserved={},
        consumed={
            "T005-B-volume-create": 1.8033326,
            "T005-B-checkpoint-download": 1.1802672,
            "T005-B-image-build": 1.4533104,
            "T005-B-image-build-R1": 1.4533104,
            "T005-B-image-build-R2": 1.4533104,
            "T005-B-image-build-R3": 1.4533104,
        },
    ).save(ledger_path)

    from routerinterp.execution import lifecycle as life

    monkeypatch.setitem(
        life.OPERATION_RETRY_RUN_IDS,
        "image_build",
        frozenset(
            {
                *life.OPERATION_RETRY_RUN_IDS["image_build"],
                "T005-B-image-build-R4",
            }
        ),
    )

    events: list[str] = []

    class _App:
        def __init__(self) -> None:
            self.app_id = "ap-integration-1"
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
                    stopped_at="2026-12-13T12:00:00+00:00",
                    stopped_by="watchdog",
                    version=1,
                ),
            )

    class _Image:
        def build(self, app: Any) -> Any:
            events.append("image.build")
            return SimpleNamespace(object_id="im-integration-1")

    monkeypatch.setattr(huginn_job, "_git_sha", lambda: "a" * 40)
    monkeypatch.setattr(
        huginn_job,
        "get_gpu_runtime",
        lambda allow_rebuild=True: {"app": _App(), "image": _Image()},
    )
    monkeypatch.setattr(huginn_job, "save_image_record", lambda *a, **k: None)
    monkeypatch.setattr(huginn_job, "reset_runtimes", lambda: None)
    monkeypatch.setattr(
        huginn_job, "approved_config_hashes", lambda: {"configs/model.toml": "x"}
    )
    monkeypatch.setattr(
        huginn_job,
        "parse_gpu_constraints",
        lambda: {"sha256": "y"},
    )
    monkeypatch.setattr(huginn_job, "image_recipe_hash", lambda: "z" * 64)
    monkeypatch.setattr(huginn_job, "image_recipe", lambda: {"bounded_compile": {}})

    result = huginn_job.execute_image_build(
        Authorization(
            task_id="T005-B",
            run_id="T005-B-image-build-R4",
            authorized_budget_usd=6.0,
        )
    )
    assert result["status"] == "built"
    assert result["estimated_cost_usd"] == pytest.approx(4.25055)
    assert result["app_id"] == "ap-integration-1"
    assert events[0] == "app.run.enter"
    assert "image.build" in events
    # Watchdog armed before remote entry.
    assert result["watchdog_stages"][0]["stage"] == "watchdog_armed_pre_remote"
    assert any(s["stage"] == "pre_app_run" for s in result["watchdog_stages"])
    ledger = Ledger.load(ledger_path)
    assert ledger.consumed["T005-B-image-build-R4"] == pytest.approx(4.25055)
    assert "T005-B-gpu-smoke" not in ledger.consumed
    # Prior entries preserved.
    assert ledger.consumed["T005-B-image-build-R3"] == pytest.approx(1.4533104)


def test_execute_image_build_arms_watchdog_before_app_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Controlling process observes pre_app_run before mocked app.run entry."""
    import modal_jobs.huginn_integration as huginn_job

    from routerinterp.execution import lifecycle as life
    from routerinterp.execution.approvals import Ledger, write_approvals
    from routerinterp.execution.budget import Authorization
    from tests.helpers import campaign_approval_row, default_approval_row

    write_approvals(
        tmp_path / "auth.toml",
        [
            campaign_approval_row(max_budget_usd=PROPOSED_REVISED_CAMPAIGN_CAP_USD),
            default_approval_row(
                task_id="T005-B",
                run_id="T005-B-image-build-R4",
                max_budget_usd=6.0,
                max_runtime_seconds=7200.0,
                max_cpu_cores=8.0,
                max_memory_gib=32.0,
                network_egress_gib=2.0,
                startup_timeout_seconds=600.0,
                startup_overhead_seconds=600.0,
            ),
        ],
    )
    monkeypatch.setenv("ROUTERINTERP_APPROVALS", str(tmp_path / "auth.toml"))
    ledger_path = tmp_path / "ledger.json"
    monkeypatch.setenv("ROUTERINTERP_LEDGER", str(ledger_path))
    Ledger(reserved={}, consumed={}).save(ledger_path)
    monkeypatch.setitem(
        life.OPERATION_RETRY_RUN_IDS,
        "image_build",
        frozenset(
            {
                *life.OPERATION_RETRY_RUN_IDS["image_build"],
                "T005-B-image-build-R4",
            }
        ),
    )

    order: list[str] = []

    class _App:
        app_id = "ap-order"

        @contextmanager
        def run(self):
            order.append("app.run")
            yield self

        def stop(self) -> None:
            order.append("stop")

        def info(self, refresh: bool = False) -> Any:
            return SimpleNamespace(
                app_id=self.app_id,
                lifecycle=SimpleNamespace(
                    state=SimpleNamespace(name="STOPPED"),
                    stopped_at="t",
                    stopped_by="w",
                    version=1,
                ),
            )

    class _Image:
        def build(self, app: Any) -> Any:
            order.append("build")
            return SimpleNamespace(object_id="im-order")

    monkeypatch.setattr(huginn_job, "_git_sha", lambda: "c" * 40)
    monkeypatch.setattr(
        huginn_job,
        "get_gpu_runtime",
        lambda allow_rebuild=True: {"app": _App(), "image": _Image()},
    )
    monkeypatch.setattr(huginn_job, "save_image_record", lambda *a, **k: None)
    monkeypatch.setattr(huginn_job, "reset_runtimes", lambda: None)
    monkeypatch.setattr(huginn_job, "approved_config_hashes", lambda: {})
    monkeypatch.setattr(huginn_job, "parse_gpu_constraints", lambda: {"sha256": "s"})
    monkeypatch.setattr(huginn_job, "image_recipe_hash", lambda: "h" * 64)
    monkeypatch.setattr(huginn_job, "image_recipe", lambda: {})

    result = huginn_job.execute_image_build(
        Authorization(
            task_id="T005-B",
            run_id="T005-B-image-build-R4",
            authorized_budget_usd=6.0,
        )
    )
    stages = [s["stage"] for s in result["watchdog_stages"]]
    assert stages.index("watchdog_armed_pre_remote") < stages.index("pre_app_run")
    assert stages.index("pre_app_run") < stages.index("app_started")
    assert order == ["app.run", "build"]


def test_xllm_reuse_installs_requirements(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import modal_jobs.compile_stages as stages

    calls: list[list[str]] = []

    def _check_call(cmd: list[str], **kwargs: Any) -> None:
        calls.append(list(cmd))

    monkeypatch.setattr(stages.subprocess, "check_call", _check_call)
    monkeypatch.setattr(stages, "_try_reuse_wheel", lambda **k: tmp_path / "xllm.whl")
    (tmp_path / "xllm.whl").write_bytes(b"whl")
    monkeypatch.setattr(
        stages, "_pip_install_wheel", lambda *a, **k: calls.append(["wheel"])
    )
    monkeypatch.setattr(stages, "_ensure_xllm_repo", lambda repo: None)
    monkeypatch.setattr(
        stages,
        "_pip_install_requirements",
        lambda repo: calls.append(["requirements", str(repo)]),
    )
    monkeypatch.setattr(
        stages, "_start_diagnostics_poller", lambda **k: (object(), object())
    )
    monkeypatch.setattr(stages, "_stop_diagnostics_poller", lambda *a, **k: None)
    monkeypatch.setattr(stages, "_resource_diagnostics", lambda: {})
    monkeypatch.setattr(
        stages, "_collect_fingerprints", lambda rev: {"source_revision": rev}
    )

    result = stages.compile_xllm_bounded()
    assert result["reused"] is True
    assert result["dependencies_installed"] is True
    assert any(c[:1] == ["requirements"] for c in calls)
    assert ["wheel"] in calls


def test_local_modal_definition_still_valid() -> None:
    import modal
    import modal_jobs.huginn_integration as huginn_job

    result = huginn_job.validate_gpu_image_definition_local(modal)
    assert result["ok"] is True
    assert result["remote_build_executed"] is False
    bounded = result["bounded_compile"]
    assert bounded["recovery_authorization_usd"] == pytest.approx(4.25055)
    assert bounded["proposed_revised_campaign_cap_usd"] == 18.0
