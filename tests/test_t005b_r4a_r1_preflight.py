"""T005-B-R4-A-R1 final preflight (local only; no consume / no remote compile)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from routerinterp.execution.lifecycle import OPERATION_RETRY_RUN_IDS, allowed_run_ids
from routerinterp.execution.modal_cancel import (
    cli_info_command,
    cli_stop_and_verify,
    cli_stop_command,
    pre_app_id_timeout_result,
    stop_and_verify_app,
    stop_and_verify_by_app_id,
    verify_modal_sdk_cancel_interfaces,
)
from routerinterp.execution.watchdog import (
    AggregateWatchdog,
    WatchdogCancellationError,
)
from routerinterp.models.billing_reconciliation import billing_reconciliation
from routerinterp.models.bounded_compile import AGREED_RECOVERY_AUTHORIZATION_USD
from routerinterp.models.estimate import PROPOSED_T005B_BUDGET_USD


def test_modal_170_cancel_interfaces() -> None:
    import modal

    evidence = verify_modal_sdk_cancel_interfaces(modal)
    assert evidence["ok"] is True
    assert evidence["sdk_version"] == "1.7.0"
    assert "client" in evidence["App.stop"]
    assert "refresh" in evidence["App.info"]
    assert "create_if_missing" in evidence["App.lookup"]


def test_pre_app_id_timeout_never_claims_success() -> None:
    result = pre_app_id_timeout_result(detail="init blocked")
    assert result["ok"] is False
    assert result["verified"] is False
    assert result["app_id"] is None
    assert result["pre_app_id_timeout"] is True
    assert "modal app stop -y" in result["cli_fallback_template"]

    class _NoId:
        app_id = None

    failed = stop_and_verify_app(_NoId())
    assert failed["ok"] is False
    assert failed["verified"] is False
    assert failed.get("pre_app_id_timeout") is True


def test_watchdog_pre_app_id_timeout_path() -> None:
    clock = {"t": 0.0}
    calls: list[dict[str, Any]] = []

    def stop_fn() -> dict[str, Any]:
        payload = pre_app_id_timeout_result(detail="blocked before app_id")
        calls.append(payload)
        return payload

    watchdog = AggregateWatchdog(
        limit_seconds=1.0,
        stop_fn=stop_fn,
        clock=lambda: clock["t"],
    )
    watchdog.start()
    clock["t"] = 2.0
    with pytest.raises(WatchdogCancellationError):
        watchdog.check(stage="app_run_init")
    assert calls and calls[0]["pre_app_id_timeout"] is True


def test_termination_evidence_must_match_exact_app_id() -> None:
    class _App:
        def __init__(
            self, app_id: str, evidence_id: str, state: str = "STOPPED"
        ) -> None:
            self.app_id = app_id
            self._evidence_id = evidence_id
            self._state = state

        def stop(self) -> None:
            self._state = "STOPPED"

        def info(self, refresh: bool = False) -> Any:
            return SimpleNamespace(
                app_id=self._evidence_id,
                lifecycle=SimpleNamespace(
                    state=SimpleNamespace(name=self._state),
                    stopped_at="t",
                    stopped_by="test",
                    version=1,
                ),
            )

    mismatch = stop_and_verify_app(
        _App("ap-Expected0001", "ap-Other0000002"),
        app_id="ap-Expected0001",
        sleep_fn=lambda _: None,
    )
    assert mismatch["ok"] is False
    assert "mismatch" in mismatch["error"]

    matched = stop_and_verify_app(
        _App("ap-Expected0001", "ap-Expected0001"),
        app_id="ap-Expected0001",
        sleep_fn=lambda _: None,
    )
    assert matched["ok"] is True
    assert matched["verified"] is True
    assert matched["app_id_matched"] is True
    assert matched["app_id"] == matched["evidence_app_id"] == "ap-Expected0001"


def test_cli_fallback_stop_and_verify_exact_app_id() -> None:
    app_id = "ap-CLITestAppId00001"
    assert cli_stop_command(app_id) == ["modal", "app", "stop", "-y", app_id]
    assert cli_info_command(app_id) == ["modal", "app", "info", "--json", app_id]

    class _Proc:
        def __init__(self, rc: int, stdout: str = "", stderr: str = "") -> None:
            self.returncode = rc
            self.stdout = stdout
            self.stderr = stderr

    calls: list[list[str]] = []

    def runner(cmd: list[str]) -> _Proc:
        calls.append(cmd)
        if cmd[1:3] == ["app", "stop"]:
            return _Proc(0)
        payload = {
            "app_id": app_id,
            "lifecycle": {"state": "STOPPED", "stopped_at": "t"},
        }
        return _Proc(0, stdout=json.dumps(payload))

    ok = cli_stop_and_verify(app_id, runner=runner)  # type: ignore[arg-type]
    assert ok["ok"] is True
    assert ok["verified"] is True
    assert ok["app_id_matched"] is True
    assert ok["evidence_app_id"] == app_id
    assert calls[0][-1] == app_id
    assert calls[1][-1] == app_id

    def bad_runner(cmd: list[str]) -> _Proc:
        if cmd[1:3] == ["app", "stop"]:
            return _Proc(0)
        return _Proc(
            0,
            stdout=json.dumps(
                {"app_id": "ap-WrongId00000002", "lifecycle": {"state": "STOPPED"}}
            ),
        )

    bad = cli_stop_and_verify(app_id, runner=bad_runner)  # type: ignore[arg-type]
    assert bad["ok"] is False
    assert "mismatch" in bad["error"]


def test_stop_and_verify_by_app_id_uses_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    class _App:
        app_id = "ap-LookupTest000001"

        def stop(self) -> None:
            return None

        def info(self, refresh: bool = False) -> Any:
            return SimpleNamespace(
                app_id=self.app_id,
                lifecycle=SimpleNamespace(
                    state=SimpleNamespace(name="STOPPED"),
                    stopped_at="t",
                    stopped_by="sdk",
                    version=1,
                ),
            )

    class _Modal:
        class App:
            @staticmethod
            def lookup(name: str, create_if_missing: bool = False) -> _App:
                assert name == "ap-LookupTest000001"
                assert create_if_missing is False
                return _App()

    result = stop_and_verify_by_app_id(
        "ap-LookupTest000001",
        modal_module=_Modal,
        sleep_fn=lambda _: None,
    )
    assert result["ok"] is True
    assert result["app_id"] == "ap-LookupTest000001"


def test_billing_and_storage_reconciliation() -> None:
    recon = billing_reconciliation()
    assert recon["no_remote_contact"] is True
    assert recon["pricing"]["cpu_usd_per_core_per_sec"] == pytest.approx(0.0000131)
    assert recon["pricing"]["volume_usd_per_gib_per_month"] == pytest.approx(0.09)
    assert recon["ongoing_storage"]["checkpoint_gib_approx"] == pytest.approx(17.0)
    assert recon["ongoing_storage"]["checkpoint_usd_per_month"] == pytest.approx(
        17.0 * 0.09
    )
    assert recon["ledger"]["smoke_untouched"] is True
    # Live ledger is post-R4 (authorization consume ≠ platform metered).
    assert recon["ledger"]["consumed_usd"] == pytest.approx(13.0473914)
    assert recon["ledger"]["consumed_usd_post_r3"] == pytest.approx(8.7968414)
    assert recon["ledger"]["r4_authorization_consumed_usd"] == pytest.approx(4.25055)
    assert recon["ledger"]["r4_platform_metered_usd"] == pytest.approx(0.00001152)
    assert recon["campaign_ceiling_usd"] == pytest.approx(18.0)
    assert recon["campaign"]["recovery_fits_under_15"] is False
    # R4 already consumed; further $4.25055 recovery does not fit under $18 headroom.
    assert recon["campaign"]["recovery_fits_under_18"] is False
    assert recon["recovery"]["agreed_authorization_usd"] == pytest.approx(4.25055)


def test_prepared_authorizations_eighteen_and_recovery() -> None:
    text = Path("configs/authorizations.toml").read_text(encoding="utf-8")
    assert 'run_id = "T005-B-total"' in text
    assert "max_budget_usd = 18.0" in text
    assert 'run_id = "T005-B-image-build-R4"' in text
    assert "max_budget_usd = 4.25055" in text
    assert 'run_id = "T005-B-gpu-smoke"' in text
    assert "max_budget_usd = 4.0" in text
    assert "T005-B-image-build-R4" in OPERATION_RETRY_RUN_IDS["image_build"]
    assert "T005-B-image-build-R4" in allowed_run_ids("image_build")
    assert PROPOSED_T005B_BUDGET_USD == 18.0
    assert AGREED_RECOVERY_AUTHORIZATION_USD == pytest.approx(4.25055)


def test_proposed_execution_command_and_preflight_cli() -> None:
    from routerinterp.execution.t005b_ops import cmd_plan, cmd_preflight_r4

    plan = cmd_plan()
    expected = (
        "python -m routerinterp.execution.t005b_ops "
        "image-build --which gpu --run-id T005-B-image-build-R4"
    )
    assert plan["proposed_execution_command"] == expected
    assert plan["invocations"]["image-build-R4-recovery"] == expected

    preflight = cmd_preflight_r4()
    assert preflight["ok"] is True
    assert preflight["remote_compile_executed"] is False
    assert preflight["authorization_consumed"] is False
    assert preflight["proposed_execution_command"] == expected
    assert preflight["prepared_authorizations"]["campaign_max_budget_usd"] == 18.0
    assert preflight["prepared_authorizations"]["recovery_max_budget_usd"] == 4.25055
    assert preflight["prepared_authorizations"]["consumed"] is False


def test_preflight_document_exists() -> None:
    path = Path("tasks/T005-B-R4-A-R1-PREFLIGHT.md")
    assert path.is_file()
    text = path.read_text(encoding="utf-8")
    assert "9ca0f938e806f2ad5e1f63a7c79f5222b56d3cc6" in text
    assert "T005-B-image-build-R4" in text
    assert "4.25055" in text
    assert "modal app stop -y" in text
    assert "18.0" in text or "$18" in text
    assert "execution clearance" in text.lower()
