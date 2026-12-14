"""Modal app definition is local, limited, and does not launch jobs on import."""

from __future__ import annotations

from pathlib import Path

import pytest

from routerinterp.execution.budget import (
    Authorization,
    PreflightError,
    clear_remote_contact_hooks,
    dry_run,
    load_compute_config,
    register_remote_contact_hook,
    validate_preflight,
)


def _repo() -> Path:
    return Path(__file__).resolve().parents[1]


def test_compute_toml_resource_limits() -> None:
    cfg = load_compute_config()
    limits = cfg["limits"]
    assert limits["cpu_only_default"] is True
    # IPR-01-R3 planning candidate for Huginn FA3 stack; still not authorized to spend.
    assert limits["pilot_gpu_candidate"] == "L40S"  # T005-P-R1
    gpus = cfg["pricing"]["gpu_usd_per_sec"]
    assert gpus["H100"] == pytest.approx(0.001192)
    assert gpus["H200"] == pytest.approx(0.001386)
    assert limits["max_containers"] == 1
    assert limits["min_containers"] == 0
    assert limits["retries"] == 0
    assert limits["scheduled_jobs"] is False
    assert limits["public_endpoints"] is False
    assert limits["persistent_deploy"] is False
    assert limits["create_remote_volumes"] is False
    assert cfg["budget"]["default_authorized_usd"] == 0.0
    assert cfg["budget"]["treat_free_credits_as_authorization"] is False


def test_app_source_has_limits_and_no_deploy_hooks() -> None:
    source = (_repo() / "modal_jobs" / "app.py").read_text()
    assert "APP_NAME = \"routerinterp\"" in source
    assert "function_kwargs_from_spec" in source
    assert "default_resource_spec" in source
    assert "schedule" not in source
    assert "web_endpoint" not in source
    assert "fastapi_endpoint" not in source
    assert "asgi_app" not in source
    assert "create_if_missing" not in source
    assert "PINNED_MODAL_SDK = \"1.7.0\"" in source


def test_import_app_does_not_launch_jobs() -> None:
    contacts: list[str] = []
    register_remote_contact_hook(lambda: contacts.append("remote"))
    try:
        import modal_jobs.app as modal_app

        assert modal_app.PINNED_MODAL_SDK == "1.7.0"
        assert modal_app.FUNCTION_KWARGS["max_containers"] == 1
        assert modal_app.FUNCTION_KWARGS["min_containers"] == 0
        assert modal_app.FUNCTION_KWARGS["retries"] == 0
        assert "gpu" not in modal_app.FUNCTION_KWARGS
        assert contacts == []
    finally:
        clear_remote_contact_hooks()


def test_submit_smoke_test_blocked_at_zero_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import modal_jobs.app as modal_app

    def boom(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("remote must not be called")

    monkeypatch.setattr(
        modal_app, "smoke_test", type("F", (), {"remote": staticmethod(boom)})
    )
    auth = Authorization(
        task_id="T003",
        run_id="blocked",
        authorized_budget_usd=0.0,
        remaining_budget_usd=0.0,
    )
    contacts: list[str] = []
    register_remote_contact_hook(lambda: contacts.append("remote"))
    try:
        with pytest.raises(PreflightError):
            modal_app.submit_smoke_test(auth)
        assert contacts == []
    finally:
        clear_remote_contact_hooks()


def test_dry_run_independent_of_modal_submit() -> None:
    contacts: list[str] = []
    register_remote_contact_hook(lambda: contacts.append("remote"))
    try:
        report = dry_run(
            Authorization(
                task_id="T003",
                run_id="dry",
                authorized_budget_usd=0.0,
                remaining_budget_usd=0.0,
            )
        )
        assert report["would_contact_modal"] is False
        assert contacts == []
    finally:
        clear_remote_contact_hooks()


def test_validate_preflight_uses_app_spec_limits() -> None:
    import modal_jobs.app as modal_app

    spec = modal_app.resource_spec_from_app()
    assert spec.gpu is None
    assert spec.max_containers == 1
    with pytest.raises(PreflightError):
        validate_preflight(
            Authorization(
                task_id="T003",
                run_id="x",
                authorized_budget_usd=0.0,
                remaining_budget_usd=0.0,
            ),
            spec,
        )
