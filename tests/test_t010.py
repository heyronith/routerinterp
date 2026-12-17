"""T010 pretrained extraction smoke authorization and lifecycle gates."""

from __future__ import annotations

from pathlib import Path

import pytest

from routerinterp.execution.approvals import is_activatable, load_approvals
from routerinterp.execution.budget import PreflightError
from routerinterp.representations.authorization import (
    budget_status,
    mocked_authorized_gate,
    require_pretrained_extraction_authorization,
)
from routerinterp.representations.job import (
    MockModalExtractionBackend,
    bind_termination_evidence,
    execute_extraction_lifecycle,
    launch_modal_pretrained_extraction,
    smoke_resource_envelope,
)
from routerinterp.representations.spec import (
    AUTHORIZED_EXPENDITURE_USD,
    BASELINE,
    DENOISING_POOL,
    FULL_RUN_DISABLED,
    FULL_RUN_ID,
    PRIMARY_POOL,
    PROPOSED_SMOKE_CEILING_USD,
    SMOKE_AGGREGATE_WATCHDOG_SECONDS,
    SMOKE_PRIMARY_CATEGORIES,
    SMOKE_RUN_ID,
    T010_BASELINE,
)
from routerinterp.representations.tokenize import FixtureCharTokenizer
from routerinterp.representations.verify import _denoising_row, _primary_row
from routerinterp.runtime.config import tiny_fixture_config
from routerinterp.runtime.fixtures import build_tiny_huginn


def _model():
    cfg = tiny_fixture_config(loop_times=4)
    model = build_tiny_huginn(seed=0, cfg=cfg)
    tokenizer = FixtureCharTokenizer(vocab_size=model.cfg.vocab_size)
    return model, tokenizer


def smoke_fixture_rows() -> dict[str, list[dict]]:
    primary = []
    for index, category in enumerate(SMOKE_PRIMARY_CATEGORIES):
        row = _primary_row(
            f"p-{index:03d}-{category}",
            f"{category} fixture narrative {index} beside the well.",
        )
        row["research_category"] = category
        primary.append(row)
    denoising = [
        _denoising_row("d-001", "The clerk filed the ledger after noon."),
        _denoising_row("d-002", "Rain kept the market closed until dusk."),
    ]
    return {PRIMARY_POOL: primary, DENOISING_POOL: denoising}


def test_t010_baseline_ceiling_and_smoke_only_authorization() -> None:
    assert T010_BASELINE == "69dfe4437914d1c4ba8e3dbd4513140cf20c3143"
    assert BASELINE == "9593fcbf9546f38886407e1ff42e440951aef125"
    assert AUTHORIZED_EXPENDITURE_USD == 3.00
    assert PROPOSED_SMOKE_CEILING_USD == 1.00
    assert FULL_RUN_DISABLED is True
    envelope = smoke_resource_envelope()
    assert envelope["total_usd"] <= PROPOSED_SMOKE_CEILING_USD
    assert envelope["watchdog_seconds"] == SMOKE_AGGREGATE_WATCHDOG_SECONDS
    rows = {(row.task_id, row.run_id): row for row in load_approvals()}
    smoke = rows[("T010", SMOKE_RUN_ID)]
    full = rows[("T010", FULL_RUN_ID)]
    assert is_activatable(smoke) is True
    assert float(smoke.max_budget_usd) == 1.00
    assert int(smoke.retries) == 0
    assert is_activatable(full) is False
    status = budget_status()
    assert status["pretrained_extraction_authorized"] is False
    assert status["additional_paid_execution_authorized"] is False
    assert status["full_run_authorized"] is False
    require_pretrained_extraction_authorization(SMOKE_RUN_ID)
    with pytest.raises(PreflightError):
        require_pretrained_extraction_authorization(FULL_RUN_ID)
    with pytest.raises(PreflightError, match="ROUTERINTERP_T010_EXECUTE"):
        launch_modal_pretrained_extraction(SMOKE_RUN_ID)


def test_monitor_acknowledges_registered_app_id(tmp_path: Path) -> None:
    model, tokenizer = _model()
    backend = MockModalExtractionBackend(model=model, tokenizer=tokenizer)
    rows = smoke_fixture_rows()
    result = execute_extraction_lifecycle(
        SMOKE_RUN_ID,
        gate=mocked_authorized_gate(ledger_path=tmp_path / "ledger.json"),
        backend=backend,
        primary_rows=rows[PRIMARY_POOL],
        denoising_rows=rows[DENOISING_POOL],
        output_dir=tmp_path / "extract",
        git_commit_sha=BASELINE,
    )
    monitor = result["independent_monitor"]
    assert monitor["registered_app_id"] == backend.app_id
    assert monitor["acknowledged_app_id"] == backend.app_id
    assert result["ok"] is True
    assert result["result"]["reproduction"]["ok"] is True


def test_termination_id_mismatch_blocks_success(tmp_path: Path) -> None:
    model, tokenizer = _model()

    class MismatchBackend(MockModalExtractionBackend):
        def stop(self, app_id: str | None) -> dict:
            evidence = super().stop(app_id)
            evidence["app_id"] = "ap-mismatched-id"
            evidence["evidence_app_id"] = "ap-mismatched-id"
            return evidence

    backend = MismatchBackend(model=model, tokenizer=tokenizer)
    rows = smoke_fixture_rows()
    with pytest.raises(PreflightError, match="verified terminal Modal state"):
        execute_extraction_lifecycle(
            SMOKE_RUN_ID,
            gate=mocked_authorized_gate(ledger_path=tmp_path / "ledger.json"),
            backend=backend,
            primary_rows=rows[PRIMARY_POOL],
            denoising_rows=rows[DENOISING_POOL],
            output_dir=tmp_path / "extract",
            git_commit_sha=BASELINE,
        )


def test_bind_termination_evidence_keeps_original_app_id() -> None:
    bound = bind_termination_evidence(
        {
            "ok": True,
            "verified": True,
            "app_id": "ap-reported",
            "evidence_app_id": "ap-reported",
            "state": "STOPPED",
        },
        original_app_id="ap-original",
    )
    assert bound["app_id"] == "ap-original"
    assert bound["evidence_app_id"] == "ap-reported"
    assert bound["original_app_id"] == "ap-original"
