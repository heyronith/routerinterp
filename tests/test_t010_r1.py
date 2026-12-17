"""T010-R1 targeted launch-context and ledger-preservation gates."""

from __future__ import annotations

import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
from modal_jobs import t010_runtime

from routerinterp.execution.budget import PreflightError
from routerinterp.representations import execute_t010_smoke
from routerinterp.representations.job import (
    MockModalExtractionBackend,
    execute_extraction_lifecycle,
)
from routerinterp.representations.spec import (
    AUTHORIZED_EXPENDITURE_USD,
    BASELINE,
    DENOISING_POOL,
    FAILED_T010_APP_ID,
    FULL_RUN_DISABLED,
    PRIMARY_POOL,
    PROPOSED_SMOKE_CEILING_USD,
    SMOKE_PRIMARY_CATEGORIES,
    SMOKE_RUN_ID,
    T010_BASELINE,
    T010_R1_ADDITIONAL_EXPENDITURE_USD,
    T010_R1_BASELINE,
)
from routerinterp.representations.tokenize import FixtureCharTokenizer
from routerinterp.representations.verify import _denoising_row, _primary_row
from routerinterp.runtime.config import tiny_fixture_config
from routerinterp.runtime.fixtures import build_tiny_huginn
from tests.test_t010 import smoke_fixture_rows


class _FakeAppRun:
    def __init__(self, app: _FakeApp) -> None:
        self.app = app

    def __enter__(self) -> _FakeApp:
        self.app.running = True
        self.app.app_id = "ap-t010r1context01"
        return self.app

    def __exit__(self, *args: object) -> None:
        self.app.running = False


class _FakeApp:
    def __init__(self) -> None:
        self.running = False
        self.app_id = ""

    def run(self, detach: bool = False) -> _FakeAppRun:
        assert detach is True
        return _FakeAppRun(self)


class _FakeOrchestrator:
    def __init__(self, app: _FakeApp) -> None:
        self.app = app
        self.spawned: list[dict] = []

    def spawn(self, payload: dict) -> SimpleNamespace:
        if not self.app.running:
            raise RuntimeError(
                "Function has not been hydrated with the metadata it needs "
                "to run on Modal, because the App it is defined on is not running."
            )
        self.spawned.append(payload)
        return SimpleNamespace(object_id="fc-t010r1context01")


def test_r1_baseline_zero_additional_spend_and_preserved_science() -> None:
    assert T010_R1_BASELINE == "070a0ed51b59178b313fbe15ac1a2e43daf333ac"
    assert BASELINE == "a702058328c6b1e47325adbc477249584db101fa"
    assert T010_BASELINE == "69dfe4437914d1c4ba8e3dbd4513140cf20c3143"
    assert T010_R1_ADDITIONAL_EXPENDITURE_USD == 0.00
    assert AUTHORIZED_EXPENDITURE_USD == 7.00
    assert PROPOSED_SMOKE_CEILING_USD == 1.00
    assert FULL_RUN_DISABLED is False
    assert FAILED_T010_APP_ID == "ap-6QgHwZbZK9Nlpm9n4zxAhA"
    assert SMOKE_PRIMARY_CATEGORIES == (
        "desperation",
        "relaxation",
        "calmness",
        "anxiety",
    )


def test_spawn_rejected_outside_running_application_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    t010_runtime.reset_t010_runtime()
    app = _FakeApp()
    orchestrator = _FakeOrchestrator(app)
    t010_runtime._gpu_runtime = {
        "orchestrator": orchestrator,
        "image_id": "im-test",
    }
    t010_runtime._detached_app_id = "ap-t010r1context01"
    monkeypatch.setattr(t010_runtime, "repo_root", lambda: tmp_path)
    with pytest.raises(PreflightError, match="running application context"):
        t010_runtime.spawn_detached_extraction(
            {
                "run_id": SMOKE_RUN_ID,
                "git_commit_sha": BASELINE,
                "attempt_id": "r1attempt01",
            }
        )
    assert orchestrator.spawned == []

    t010_runtime.open_detached_app_context(app)
    assert t010_runtime.app_run_context_is_active() is True
    launch = t010_runtime.spawn_detached_extraction(
        {
            "run_id": SMOKE_RUN_ID,
            "git_commit_sha": BASELINE,
            "attempt_id": "r1attempt01",
        }
    )
    assert launch["function_call_id"] == "fc-t010r1context01"
    assert orchestrator.spawned
    t010_runtime.close_detached_app_context()
    assert t010_runtime.app_run_context_is_active() is False
    with pytest.raises(PreflightError, match="running application context"):
        t010_runtime.spawn_detached_extraction(
            {
                "run_id": SMOKE_RUN_ID,
                "git_commit_sha": BASELINE,
                "attempt_id": "r1attempt01",
            }
        )
    t010_runtime.reset_t010_runtime()


def test_create_register_ack_and_spawn_share_one_app_run_context(
    tmp_path: Path,
) -> None:
    model = build_tiny_huginn(seed=0, cfg=tiny_fixture_config(loop_times=4))
    tokenizer = FixtureCharTokenizer(vocab_size=model.cfg.vocab_size)
    backend = MockModalExtractionBackend(model=model, tokenizer=tokenizer)
    rows = smoke_fixture_rows()
    from routerinterp.representations.authorization import mocked_authorized_gate

    result = execute_extraction_lifecycle(
        SMOKE_RUN_ID,
        gate=mocked_authorized_gate(ledger_path=tmp_path / "ledger.json"),
        backend=backend,
        primary_rows=rows[PRIMARY_POOL],
        denoising_rows=rows[DENOISING_POOL],
        output_dir=tmp_path / "extract",
        git_commit_sha=BASELINE,
    )
    assert result["ok"] is True
    source = inspect.getsource(t010_runtime.create_detached_app)
    assert "open_detached_app_context" in source
    assert "with app.run(detach=True)" not in source
    spawn_source = inspect.getsource(t010_runtime.spawn_detached_extraction)
    assert "require_running_app_context" in spawn_source


def test_execute_does_not_reset_authorization_ledger() -> None:
    source = inspect.getsource(execute_t010_smoke.execute)
    assert "consumed.pop" not in source
    assert "preflight_ledger_restore" not in source
    assert "Restored so the authorized" not in source


def test_smoke_fixture_helper_still_uses_six_narratives() -> None:
    rows = smoke_fixture_rows()
    assert len(rows[PRIMARY_POOL]) == 4
    assert len(rows[DENOISING_POOL]) == 2
    _ = (_primary_row, _denoising_row)
