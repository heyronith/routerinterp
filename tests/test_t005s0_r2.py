"""T005-S0-R2 — Final launch readiness (local only; no spend)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from routerinterp.execution.approvals import Ledger, load_approvals, write_approvals
from routerinterp.execution.budget import Authorization, PreflightError, estimate_cost
from routerinterp.execution.s0_deps import (
    PINNED_PYTHON,
    PINNED_TORCH,
    resolve_torch_cuda_wheel_from_index,
    verify_s0_dependency_resolution,
)
from routerinterp.execution.s0_lifecycle import (
    OPERATION_RUN_IDS,
    aggregate_watchdog_seconds,
    assert_checkpoint_acquired,
    assert_live_workspace,
    credential_profile_overrides,
)
from routerinterp.execution.s0_records import (
    CHECKPOINT_SUCCESS_RECORD,
    promote_execution_record,
    runtime_records_dir,
    write_checkpoint_success_record,
    write_runtime_record,
)
from routerinterp.execution.t005s0_ops import (
    cmd_plan,
    cmd_readiness,
    sequential_launch_plan,
)
from routerinterp.models.pins import load_huginn_pins
from routerinterp.models.s0_estimate import (
    checkpoint_download_spec,
    image_create_spec,
    l40s_smoke_spec,
    t005s0_cost_plan,
    volume_create_spec,
)
from tests.helpers import s0_campaign_approval_row, s0_operation_approval_row


def test_production_auths_still_proposed() -> None:
    rows = [r for r in load_approvals() if r.task_id == "T005-S0"]
    assert rows and all(r.status == "proposed" for r in rows)


def test_checkpoint_record_required_not_just_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ROUTERINTERP_S0_RUNTIME_DIR", str(tmp_path / "rt"))
    final_dir = tmp_path / "execution_records" / "migration"
    monkeypatch.setenv("ROUTERINTERP_S0_FINAL_RECORDS_DIR", str(final_dir))
    monkeypatch.setenv("ROUTERINTERP_LEDGER", str(tmp_path / "ledger.json"))
    Ledger(
        reserved={},
        consumed={OPERATION_RUN_IDS["checkpoint_download"]: 1.0},
    ).save(tmp_path / "ledger.json")
    with pytest.raises(PreflightError, match="record"):
        assert_checkpoint_acquired()
    pins = load_huginn_pins()
    write_checkpoint_success_record(
        {
            "status": "verified",
            "manifest_verified": True,
            "manifest_sha256": pins.manifest_sha256,
            "workspace_id": "ronithworks",
            "run_id": OPERATION_RUN_IDS["checkpoint_download"],
        }
    )
    record = assert_checkpoint_acquired()
    assert record["manifest_sha256"] == pins.manifest_sha256


def test_runtime_records_outside_working_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = tmp_path / "outside"
    monkeypatch.setenv("ROUTERINTERP_S0_RUNTIME_DIR", str(runtime))
    path = write_runtime_record("inflight.json", {"status": "inflight"})
    assert path.is_file()
    assert path.parent == runtime
    assert runtime_records_dir() == runtime


def test_promote_on_conclusion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ROUTERINTERP_S0_RUNTIME_DIR", str(tmp_path / "rt"))
    final_dir = tmp_path / "execution_records" / "migration"
    monkeypatch.setenv("ROUTERINTERP_S0_FINAL_RECORDS_DIR", str(final_dir))
    final = promote_execution_record(
        "t005s0_demo_result.json", {"status": "ok", "app_id": "ap-demo"}
    )
    assert final.is_file()
    assert "execution_records" in final.parts
    assert (tmp_path / "rt" / "t005s0_demo_result.json").is_file()


def test_git_before_consume_ordering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import modal_jobs.pytorch_runtime as pipeline

    auth_path = tmp_path / "a.toml"
    ledger_path = tmp_path / "l.json"
    runtime = tmp_path / "rt"
    runtime.mkdir()
    write_approvals(
        auth_path,
        [
            s0_campaign_approval_row(),
            s0_operation_approval_row("volume_create"),
        ],
    )
    monkeypatch.setenv("ROUTERINTERP_APPROVALS", str(auth_path))
    monkeypatch.setenv("ROUTERINTERP_LEDGER", str(ledger_path))
    monkeypatch.setenv("ROUTERINTERP_S0_RUNTIME_DIR", str(runtime))
    final_dir = tmp_path / "execution_records" / "migration"
    monkeypatch.setenv("ROUTERINTERP_S0_FINAL_RECORDS_DIR", str(final_dir))
    Ledger(reserved={}, consumed={}).save(ledger_path)

    order: list[str] = []

    def _git() -> str:
        order.append("git")
        return "d" * 40

    def _consume(*args: Any, **kwargs: Any) -> tuple[Any, float, str]:
        order.append("consume")
        from routerinterp.models.s0_estimate import volume_create_spec

        return volume_create_spec(), 0.01, "ronithworks"

    monkeypatch.setattr(pipeline, "_git_sha", _git)
    monkeypatch.setattr(pipeline, "consume_authorization", _consume)
    monkeypatch.setattr(
        pipeline,
        "create_volumes_verified",
        lambda modal_module=None: {"volumes": []},
    )
    monkeypatch.setattr(
        pipeline, "write_execution_record", lambda n, p: runtime / n
    )
    monkeypatch.setattr(pipeline, "write_runtime_record", lambda n, p: runtime / n)
    monkeypatch.setattr(
        pipeline, "_persist_failure_evidence", lambda n, p: runtime / n
    )

    pipeline.execute_volume_create(
        Authorization(task_id="T005-S0", run_id=OPERATION_RUN_IDS["volume_create"]),
        identity_fn=lambda: "ronithworks",
    )
    assert order[:2] == ["git", "consume"]


def test_modal_profile_override_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MODAL_PROFILE", "wrong-profile")
    with pytest.raises(PreflightError, match="MODAL_PROFILE"):
        assert_live_workspace(identity_fn=lambda: "ronithworks")


def test_credential_overrides_do_not_leak_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-SECRETVALUE")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "as-SECRETVALUE")
    monkeypatch.setenv("MODAL_PROFILE", "ronithworks")
    info = credential_profile_overrides()
    blob = str(info)
    assert "ak-SECRETVALUE" not in blob
    assert "as-SECRETVALUE" not in blob
    assert info["MODAL_TOKEN_ID_present"] is True
    assert info["MODAL_TOKEN_SECRET_present"] is True
    assert info["MODAL_PROFILE"] == "ronithworks"


def test_dependency_resolution_python311_cuda_torch() -> None:
    html = (
        '<a href="torch-2.6.0%2Bcu124-cp311-cp311-manylinux_2_28_x86_64.whl">'
        "torch-2.6.0+cu124</a>"
    )

    class _Resp:
        def __enter__(self) -> _Resp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return html.encode()

    result = resolve_torch_cuda_wheel_from_index(
        opener=lambda url, timeout=30: _Resp()
    )
    assert result["ok"] is True
    assert result["python"] == PINNED_PYTHON == "3.11"
    assert result["torch_exact"] == PINNED_TORCH
    assert result["cuda_enabled_wheel_present"] is True

    full = verify_s0_dependency_resolution(
        allow_network=True,
        index_opener=lambda url, timeout=30: _Resp(),
        skip_pip_dry_run=True,
    )
    assert full["ok"] is True
    assert full["python_target"] == "3.11"
    assert full["mocked"] is True  # synthetic opener for unit test only


def test_watchdog_reconciled_with_cost_estimate() -> None:
    plan = t005s0_cost_plan()
    assert plan["watchdog_reconciled_with_estimates"] is True
    for name, factory in [
        ("volume_create", volume_create_spec),
        ("image_create", image_create_spec),
        ("checkpoint_download", checkpoint_download_spec),
        ("l40s_smoke", l40s_smoke_spec),
    ]:
        spec = factory()
        assert aggregate_watchdog_seconds(spec) == pytest.approx(
            estimate_cost(spec).billable_seconds
        )
        assert plan["operations"][name]["watchdog_matches_billable"] is True
    assert plan["combined_maximum_estimated_usd"] <= 5.0


def test_sequential_launch_order_independently_monitored() -> None:
    plan = sequential_launch_plan()
    assert plan["independently_monitored"] is True
    assert plan["order"] == [
        "image_create",
        "volume_create",
        "checkpoint_download",
        "l40s_smoke",
    ]
    assert plan["commands"][0].endswith("image-create")
    assert plan["commands"][1].endswith("volume-create")
    assert plan["commands"][2].endswith("checkpoint-download")
    assert plan["commands"][3].endswith("l40s-smoke")
    assert plan["activated"] is False
    cmd = cmd_plan()
    assert cmd["proposed_launch_sequence"] == plan["commands"]


def test_failure_evidence_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import contextmanager

    import modal_jobs.pytorch_runtime as pipeline

    auth_path = tmp_path / "a.toml"
    ledger_path = tmp_path / "l.json"
    runtime = tmp_path / "rt"
    runtime.mkdir()
    write_approvals(
        auth_path,
        [
            s0_campaign_approval_row(),
            s0_operation_approval_row("image_create"),
        ],
    )
    monkeypatch.setenv("ROUTERINTERP_APPROVALS", str(auth_path))
    monkeypatch.setenv("ROUTERINTERP_LEDGER", str(ledger_path))
    monkeypatch.setenv("ROUTERINTERP_S0_RUNTIME_DIR", str(runtime))
    final_dir = tmp_path / "execution_records" / "migration"
    monkeypatch.setenv("ROUTERINTERP_S0_FINAL_RECORDS_DIR", str(final_dir))
    Ledger(reserved={}, consumed={}).save(ledger_path)

    class _App:
        app_id = "ap-failpreserve00001"

        @contextmanager
        def run(self):
            raise RuntimeError("boom during app.run")
            yield  # pragma: no cover

    monkeypatch.setattr(pipeline, "_git_sha", lambda: "e" * 40)
    monkeypatch.setattr(
        pipeline,
        "get_image_runtime",
        lambda: {"app": _App(), "image": object(), "image_probe_job": object()},
    )

    with pytest.raises(RuntimeError, match="boom"):
        pipeline.execute_image_create(
            Authorization(
                task_id="T005-S0",
                run_id=OPERATION_RUN_IDS["image_create"],
            ),
            identity_fn=lambda: "ronithworks",
        )
    failure = (
        tmp_path
        / "execution_records"
        / "migration"
        / "t005s0_image_create_failure.json"
    )
    assert failure.is_file()
    text = failure.read_text(encoding="utf-8")
    assert "ap-failpreserve00001" in text
    assert "boom" in text
    assert (runtime / "t005s0_image_create_failure.json").is_file()


def test_readiness_command_local() -> None:
    report = cmd_readiness()
    assert report["launched"] is False
    assert report["authorizations_activated"] is False
    assert report["watchdog_reconciled"] is True
    assert report["sequential_launch"]["order"][0] == "image_create"
    assert report["checkpoint_success_record_name"] == CHECKPOINT_SUCCESS_RECORD
    assert report["dependency_resolution_mocked"] is False
    assert report["dependency_resolution"]["mocked"] is False
    # Genuine resolution may fail offline; structure must still be present.
    assert "pip_dry_run" in report["dependency_resolution"]
    assert "pytorch_index" in report["dependency_resolution"]
    assert report["record_dirs"]["outside_working_tree"] is True
