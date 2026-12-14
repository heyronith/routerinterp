"""T005-B-R4-A: bounded compilation implementation (local only, $0)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from routerinterp.execution.campaign_guards import (
    R3_PLATFORM_OVERAGE_HOLDBACK_USD,
    SMOKE_RESERVE_USD,
    assert_recovery_budget,
    assert_smoke_reserve_intact,
    evaluate_recovery_budget,
)
from routerinterp.execution.lifecycle import PreflightError
from routerinterp.execution.watchdog import (
    AggregateWatchdog,
    WatchdogCancellationError,
    WatchdogTimeoutError,
)
from routerinterp.models.bounded_compile import (
    AGGREGATE_WATCHDOG_SECONDS,
    FA3_ENVELOPE,
    FLASH_ATTENTION_DISABLE_BACKWARD_PROPOSED,
    FLASH_ATTENTION_DISABLE_SM80,
    XLLM_ENVELOPE,
    fa3_compile_env,
    recovery_cost_plan,
)
from routerinterp.models.versions import version_matches_approved
from routerinterp.models.wheels import (
    WheelManifest,
    can_reuse_wheel,
    sha256_file,
    validate_wheel_artifact,
    write_manifest,
)


def test_fa3_envelope_and_disable_sm80() -> None:
    assert FA3_ENVELOPE.cpu == 8.0
    assert FA3_ENVELOPE.memory_mib == 32 * 1024
    assert FA3_ENVELOPE.timeout_seconds == 3600
    assert FA3_ENVELOPE.max_jobs == 2
    assert FA3_ENVELOPE.nvcc_threads == 2
    env = fa3_compile_env()
    assert env["FLASH_ATTENTION_DISABLE_SM80"] == "TRUE"
    assert env["FLASH_ATTENTION_DISABLE_SM80"] == FLASH_ATTENTION_DISABLE_SM80
    assert env["MAX_JOBS"] == "2"
    assert env["NVCC_THREADS"] == "2"
    assert "FLASH_ATTENTION_DISABLE_BACKWARD" not in env
    assert FLASH_ATTENTION_DISABLE_BACKWARD_PROPOSED is False


def test_disable_backward_not_adopted_pending_interventions() -> None:
    import modal_jobs.huginn_integration as huginn_job

    from routerinterp.interventions import __doc__ as interventions_doc
    from routerinterp.models.bounded_compile import (
        FLASH_ATTENTION_DISABLE_BACKWARD_INVESTIGATION,
    )

    assert FLASH_ATTENTION_DISABLE_BACKWARD_PROPOSED is False
    assert "NOT proposed" in FLASH_ATTENTION_DISABLE_BACKWARD_INVESTIGATION
    assert "interventions" in FLASH_ATTENTION_DISABLE_BACKWARD_INVESTIGATION.lower()
    assert interventions_doc is not None
    recipe = huginn_job.image_recipe()
    proposed = recipe["bounded_compile"]["flash_attention_disable_backward_proposed"]
    assert proposed is False
    assert "FLASH_ATTENTION_DISABLE_BACKWARD" not in huginn_job.fa3_stage_env()


def test_watchdog_timeout_invokes_remote_stop() -> None:
    calls: list[str] = []

    def stop_fn() -> dict[str, object]:
        calls.append("stop")
        return {
            "ok": True,
            "verified": True,
            "app_id": "ap-test",
            "state": "STOPPED",
            "stopped_at": "2026-12-13T00:00:00+00:00",
        }

    clock = {"t": 0.0}

    def now() -> float:
        return clock["t"]

    watchdog = AggregateWatchdog(limit_seconds=10.0, stop_fn=stop_fn, clock=now)
    watchdog.start()
    clock["t"] = 11.0
    with pytest.raises(WatchdogTimeoutError, match="remote stop verified"):
        watchdog.check(stage="image_construction")
    assert calls == ["stop"]
    assert watchdog.stopped is True


def test_watchdog_failed_cancellation() -> None:
    def stop_fn() -> dict[str, bool]:
        return {"ok": False, "status": "failed"}

    clock = {"t": 0.0}
    watchdog = AggregateWatchdog(
        limit_seconds=5.0,
        stop_fn=stop_fn,
        clock=lambda: clock["t"],
    )
    watchdog.start()
    clock["t"] = 6.0
    with pytest.raises(WatchdogCancellationError, match="remote stop reported failure"):
        watchdog.mark_stage("compile")


def test_watchdog_stop_fn_exception() -> None:
    def stop_fn() -> None:
        raise RuntimeError("modal unreachable")

    clock = {"t": 0.0}
    watchdog = AggregateWatchdog(
        limit_seconds=1.0,
        stop_fn=stop_fn,
        clock=lambda: clock["t"],
    )
    watchdog.start()
    clock["t"] = 2.0
    with pytest.raises(WatchdogCancellationError, match="remote stop failed"):
        watchdog.check(stage="cancellation")


def test_budget_holdback_and_smoke_reserve() -> None:
    consumed = 8.7968414
    assert abs(R3_PLATFORM_OVERAGE_HOLDBACK_USD - 0.4766896) < 1e-12
    assert SMOKE_RESERVE_USD == 4.0

    decision = evaluate_recovery_budget(
        campaign_consumed_usd=consumed,
        requested_usd=1.70,
    )
    assert decision.allowed is True
    assert decision.available_for_recovery_usd == pytest.approx(1.726469)

    with pytest.raises(PreflightError, match="smoke reserve"):
        assert_smoke_reserve_intact(
            campaign_consumed_usd=consumed,
            pending_usd=2.0,
        )

    with pytest.raises(PreflightError, match="rejected"):
        assert_recovery_budget(
            campaign_consumed_usd=consumed,
            requested_usd=1.80,
            label="recovery",
        )


def test_lifecycle_holdback_preserves_smoke_and_prior_ledger(
    tmp_path, monkeypatch
) -> None:
    from routerinterp.execution.approvals import Ledger, write_approvals
    from routerinterp.execution.lifecycle import assert_within_campaign_total
    from tests.helpers import campaign_approval_row

    write_approvals(tmp_path / "auth.toml", [campaign_approval_row()])
    monkeypatch.setenv("ROUTERINTERP_APPROVALS", str(tmp_path / "auth.toml"))
    ledger_path = tmp_path / "ledger.json"
    monkeypatch.setenv("ROUTERINTERP_LEDGER", str(ledger_path))
    ledger = Ledger(
        reserved={},
        consumed={
            "T005-B-volume-create": 1.8033326,
            "T005-B-checkpoint-download": 1.1802672,
            "T005-B-image-build": 1.4533104,
            "T005-B-image-build-R1": 1.4533104,
            "T005-B-image-build-R2": 1.4533104,
            "T005-B-image-build-R3": 1.4533104,
        },
    )
    ledger.save(ledger_path)
    assert "T005-B-gpu-smoke" not in ledger.consumed
    assert abs(sum(ledger.consumed.values()) - 8.7968414) < 1e-9

    # Under hard cap but invades smoke reserve after holdback → reject.
    with pytest.raises(PreflightError, match="smoke reserve"):
        assert_within_campaign_total(ledger, 2.0, protect_smoke_reserve=True)

    # Within conservative recovery headroom → allow.
    assert_within_campaign_total(ledger, 1.70, protect_smoke_reserve=True)

    # Smoke may consume its reserve but still respects holdback.
    assert_within_campaign_total(ledger, 4.0, protect_smoke_reserve=False)


def test_wheel_integrity_provenance_and_reuse(tmp_path: Path) -> None:
    wheel = tmp_path / "flash_attn_3-3.0.0-cp312.whl"
    wheel.write_bytes(b"fake-wheel-bytes")
    digest = sha256_file(wheel)
    env = {"MAX_JOBS": "2", "FLASH_ATTENTION_DISABLE_SM80": "TRUE"}
    revision = "e2743ab5b3803bb672b16437ba98a3b1d4576c50"
    fingerprints = {
        "python": "3.12.0",
        "pytorch": "2.11.0+cu128",
        "cuda": "12.8",
        "compiler_cc": "/usr/bin/gcc-13",
        "compiler_cxx": "/usr/bin/g++-13",
        "abi": "ok",
        "source_revision": revision,
        "build_configuration": "abc123",
    }
    manifest = WheelManifest(
        stage="fa3",
        filename=wheel.name,
        sha256=digest,
        source_revision=revision,
        package_name="flash_attn_3",
        package_version="3.0.0",
        env=env,
        volume_committed=True,
        fingerprints=fingerprints,
    )
    manifest_path = tmp_path / "manifest.json"
    write_manifest(manifest_path, manifest)
    validate_wheel_artifact(
        wheel,
        manifest,
        expected_stage="fa3",
        expected_revision=revision,
        expected_env=env,
        expected_fingerprints=fingerprints,
    )
    assert can_reuse_wheel(
        wheel,
        manifest_path,
        expected_stage="fa3",
        expected_revision=revision,
        expected_env=env,
        expected_fingerprints=fingerprints,
    )
    # Tamper → reuse rejected.
    wheel.write_bytes(b"tampered")
    assert not can_reuse_wheel(
        wheel,
        manifest_path,
        expected_stage="fa3",
        expected_revision=revision,
        expected_env=env,
        expected_fingerprints=fingerprints,
    )


def test_exact_dependency_identity_rejects_prerelease_postrelease() -> None:
    assert version_matches_approved("2.11.0+cu128", "2.11.0+cu128")
    assert not version_matches_approved("2.11.0", "2.11.0+cu128")
    assert not version_matches_approved("2.11.0rc1+cu128", "2.11.0+cu128")
    assert version_matches_approved("3.0.0", "3.0.0")
    assert not version_matches_approved("3.0.0a1", "3.0.0")
    assert not version_matches_approved("3.0.0.post1", "3.0.0")
    assert not version_matches_approved("3.0.0.dev1", "3.0.0")
    # Validate script shares the same policy.
    from modal_jobs.scripts.gpu_image_validate import (
        version_matches_approved as script_match,
    )

    assert script_match("2.11.0+cu128", "2.11.0+cu128")
    assert not script_match("2.11.0rc1+cu128", "2.11.0+cu128")
    assert not script_match("3.0.0.post1", "3.0.0")


def test_local_modal_sdk_bounded_definition() -> None:
    import modal
    import modal_jobs.huginn_integration as huginn_job

    assert modal.__version__ == "1.7.0"
    result = huginn_job.validate_gpu_image_definition_local(modal)
    assert result["ok"] is True
    assert result["remote_build_executed"] is False
    assert result["fa3_compiled"] is False
    assert result["xllm_compiled"] is False
    assert result["run_function_stages"] == 2
    assert result["shell_run_stages"] == 2
    bounded = result["bounded_compile"]
    assert bounded["fa3"]["cpu"] == 8.0
    assert bounded["fa3"]["memory_mib"] == 32768
    assert bounded["fa3"]["timeout_seconds"] == 3600
    assert bounded["fa3"]["max_jobs"] == 2
    assert bounded["flash_attention_disable_sm80"] == "TRUE"
    assert result["disable_backward_proposed"] is False


def test_recovery_cost_plan_complete() -> None:
    from routerinterp.models.bounded_compile import (
        AGREED_RECOVERY_AUTHORIZATION_USD,
    )

    plan = recovery_cost_plan()
    labels = {line.label for line in plan.lines}
    assert labels == {
        "base_image_construction",
        "fa3_compile_stage",
        "xllm_compile_stage",
        "startup_cancel_overhead",
        "volume_storage_hold",
    }
    # Rate-corrected plan uses compute.toml; authorization binds to agreed amount.
    assert plan.authorization_usd == AGREED_RECOVERY_AUTHORIZATION_USD
    assert plan.authorization_usd == pytest.approx(4.25055)
    assert plan.total_usd < plan.authorization_usd
    assert plan.assumptions["planning_only"] is True
    assert plan.assumptions["no_remote_execution"] is True
    # Agreed recovery exceeds conservative headroom under the $15 campaign.
    available = evaluate_recovery_budget(
        campaign_consumed_usd=8.7968414,
        requested_usd=plan.authorization_usd,
    )
    assert available.allowed is False
    assert AGGREGATE_WATCHDOG_SECONDS == 7200
    assert XLLM_ENVELOPE.timeout_seconds == 3600


def test_r4a_task_document_exists() -> None:
    path = Path("tasks/T005-B-R4-A.md")
    assert path.is_file()
    text = path.read_text(encoding="utf-8")
    assert "FLASH_ATTENTION_DISABLE_SM80" in text
    assert "DISABLE_BACKWARD" in text
    assert "0.4766896" in text
    assert "Image.run_function" in text
    assert "4.25055" in text or "4.25" in text
    assert "T006" in text
    assert json.loads(
        Path("execution_records/t005b/ledger_after_r3.json").read_text(encoding="utf-8")
    )["consumed_usd"] == pytest.approx(8.7968414)


def test_r4a_r1_task_document_exists() -> None:
    path = Path("tasks/T005-B-R4-A-R1.md")
    assert path.is_file()
    text = path.read_text(encoding="utf-8")
    assert "4.25055" in text
    assert "18" in text
    assert "0.82" in text
    assert "1.89792" in text
