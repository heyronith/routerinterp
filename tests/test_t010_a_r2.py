"""T010-A-R2 executable Modal runner. Mocked Modal. No GPU. No sealed test."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.authorization import (
    launch_pretrained_extraction,
    mocked_authorized_gate,
    require_pretrained_extraction_authorization,
)
from routerinterp.representations.completeness import (
    verify_extraction_output,
    verify_reproducibility,
)
from routerinterp.representations.errors import ExtractionError
from routerinterp.representations.extract import (
    extract_discovery_partitions,
    extract_pool,
)
from routerinterp.representations.identity import (
    IDENTITY_KEYS,
    bind_identity,
    fixture_identity,
)
from routerinterp.representations.job import (
    MockModalExtractionBackend,
    cancel_extraction_run,
    execute_extraction_lifecycle,
    launch_modal_pretrained_extraction,
    run_pretrained_extraction_body,
    smoke_resource_envelope,
    smoke_resource_spec,
)
from routerinterp.representations.spec import (
    AUTHORIZED_EXPENDITURE_USD,
    DENOISING_POOL,
    FULL_RUN_DISABLED,
    FULL_RUN_ID,
    PRIMARY_POOL,
    PROPOSED_SMOKE_CEILING_USD,
    SMOKE_MAX_RUNTIME_SECONDS,
    SMOKE_PRIMARY_CATEGORIES,
    SMOKE_RUN_ID,
    T010_A_R1_BASELINE,
    T010_A_R2_BASELINE,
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


def test_r2_baseline_runtime_and_ceiling() -> None:
    assert T010_A_R2_BASELINE == "27f121af8aabbc1e4ed85f47f219d3cc3a43a2c8"
    assert T010_A_R1_BASELINE == "d3a9e8e5babff78e77f0a40294aac3a78bf47202"
    assert FULL_RUN_DISABLED is True
    assert AUTHORIZED_EXPENDITURE_USD == 0.0
    assert SMOKE_MAX_RUNTIME_SECONDS == 600.0
    assert PROPOSED_SMOKE_CEILING_USD == 1.00
    spec = smoke_resource_spec()
    envelope = smoke_resource_envelope()
    assert spec.max_runtime_seconds == 600.0
    assert envelope["total_usd"] <= PROPOSED_SMOKE_CEILING_USD
    assert envelope["within_proposed_ceiling"] is True
    assert envelope["startup_included"] is True
    assert envelope["cpu_usd"] > 0
    assert envelope["memory_usd"] > 0
    assert envelope["gpu_usd"] > 0
    assert envelope["storage_usd"] > 0


def test_production_launch_remains_fail_closed() -> None:
    with pytest.raises(PreflightError):
        require_pretrained_extraction_authorization(SMOKE_RUN_ID)
    with pytest.raises(PreflightError):
        launch_modal_pretrained_extraction(SMOKE_RUN_ID)
    with pytest.raises(PreflightError):
        launch_modal_pretrained_extraction(FULL_RUN_ID)
    with pytest.raises(PreflightError):
        launch_pretrained_extraction(SMOKE_RUN_ID)
    with pytest.raises(PreflightError):
        run_pretrained_extraction_body(
            run_id=SMOKE_RUN_ID,
            artifact_dir=Path("."),
            output_dir=Path("."),
            git_commit_sha=T010_A_R2_BASELINE,
            paid_execution_authorized=False,
        )
    with pytest.raises(PreflightError):
        run_pretrained_extraction_body(
            run_id=FULL_RUN_ID,
            artifact_dir=Path("."),
            output_dir=Path("."),
            git_commit_sha=T010_A_R2_BASELINE,
            paid_execution_authorized=True,
            allow_cpu_fixture=True,
        )


def test_authorized_mocked_lifecycle_executes_cpu_fixture(tmp_path: Path) -> None:
    model, tokenizer = _model()
    rows = smoke_fixture_rows()
    backend = MockModalExtractionBackend(model=model, tokenizer=tokenizer)
    gate = mocked_authorized_gate(ledger_path=tmp_path / "ledger.json")
    result = launch_modal_pretrained_extraction(
        SMOKE_RUN_ID,
        gate=gate,
        backend=backend,
        primary_rows=rows[PRIMARY_POOL],
        denoising_rows=rows[DENOISING_POOL],
        output_dir=tmp_path / "extract",
        git_commit_sha=T010_A_R2_BASELINE,
    )
    assert result["ok"] is True
    assert result["mocked_backend"] is True
    assert result["contacted_modal"] is False
    assert result["gpu_jobs_executed"] is False
    assert result["full_run_disabled"] is True
    assert backend.contacted_modal is False
    assert backend.submitted
    assert backend.stopped
    assert result["termination_evidence"]["verified"] is True
    assert result["measured_expenditure"]["measured_usd"] is None
    assert result["measured_expenditure"]["platform_billing_status"] == "unavailable"
    assert result["termination_verification"]["ok"] is True
    assert result["independent_monitor"]["registered_app_id"] == backend.app_id
    assert result["independent_monitor"]["stopped"] is True
    body = result["result"]
    assert body["ok"] is True
    assert len(body["primary_record_ids"]) == 4
    assert len(body["denoising_record_ids"]) == 2
    assert body["smoke_sample"]["primary_categories"] == list(
        SMOKE_PRIMARY_CATEGORIES
    )
    verification = verify_extraction_output(
        tmp_path / "extract",
        expected_primary_ids=body["primary_record_ids"],
        expected_denoising_ids=body["denoising_record_ids"],
    )
    assert verification["ok"] is True
    assert verification["finite"] is True
    assert verification["aligned"] is True
    identity = verification[PRIMARY_POOL]["identity"]
    for key in IDENTITY_KEYS:
        assert identity[key]


def test_authorized_body_refuses_unverified_caller_lexicon(tmp_path: Path) -> None:
    model, tokenizer = _model()
    rows = smoke_fixture_rows()
    with pytest.raises(ExtractionError, match="caller-supplied lexicons"):
        extract_pool(
            model,
            rows[PRIMARY_POOL],
            tokenizer,
            pool=PRIMARY_POOL,
            output_root=tmp_path,
            tokenizer_id="pinned_huginn",
            allow_cpu_fixture=False,
            lexicon={"fake": (0.0, 0.0, 0.0)},
        )


def test_identity_binds_vad_and_execution_config() -> None:
    rows = smoke_fixture_rows()[PRIMARY_POOL]
    identity = bind_identity(
        fixture_identity(
            pool=PRIMARY_POOL,
            rows=rows,
            loop_times=4,
            model_dim=64,
            lexicon={},
        ),
        rows,
    )
    assert identity["vad_lexicon_status"] == "cpu_fixture"
    assert identity["execution_config_sha256"]
    assert identity["execution_config"]["runtime_mode"] == "cpu_fixture"
    assert identity["execution_config"]["special_token_policy"] == "cpu_fixture_char"


def test_cpu_fixture_artifacts_are_reproducible() -> None:
    model, tokenizer = _model()
    rows = smoke_fixture_rows()
    with TemporaryDirectory() as tmp_a, TemporaryDirectory() as tmp_b:
        extract_discovery_partitions(
            model,
            tokenizer,
            output_root=Path(tmp_a),
            tokenizer_id="cpu_fixture_char",
            primary_rows=rows[PRIMARY_POOL],
            denoising_rows=rows[DENOISING_POOL],
            lexicon={},
        )
        extract_discovery_partitions(
            model,
            tokenizer,
            output_root=Path(tmp_b),
            tokenizer_id="cpu_fixture_char",
            primary_rows=rows[PRIMARY_POOL],
            denoising_rows=rows[DENOISING_POOL],
            lexicon={},
        )
        report = verify_reproducibility(Path(tmp_a), Path(tmp_b))
        assert report["ok"] is True
        assert report["reproducible"] is True


def test_mocked_lifecycle_cancels_on_submit_failure(tmp_path: Path) -> None:
    model, tokenizer = _model()
    rows = smoke_fixture_rows()
    backend = MockModalExtractionBackend(
        model=model, tokenizer=tokenizer, fail=True
    )
    gate = mocked_authorized_gate(ledger_path=tmp_path / "ledger.json")
    with pytest.raises(RuntimeError, match="mocked Modal submission failed"):
        execute_extraction_lifecycle(
            SMOKE_RUN_ID,
            gate=gate,
            backend=backend,
            primary_rows=rows[PRIMARY_POOL],
            denoising_rows=rows[DENOISING_POOL],
            output_dir=tmp_path / "extract",
            git_commit_sha=T010_A_R2_BASELINE,
        )
    assert backend.stopped
    assert backend.stopped[-1]["verified"] is True
    cancelled = cancel_extraction_run(
        app_id=backend.app_id,
        stop_fn=lambda: backend.stop(backend.app_id),
        reason="unit_cancel",
    )
    assert cancelled["cancelled"] is True
    assert cancelled["verified"] is True


def test_historical_t010_evidence_preserved() -> None:
    assert Path("execution_records/t010_a/summary.json").is_file()
    assert Path("execution_records/t010_a_r1/summary.json").is_file()
    r1 = Path("execution_records/t010_a_r1/summary.json").read_text(
        encoding="utf-8"
    )
    assert '"task": "T010-A-R1"' in r1
