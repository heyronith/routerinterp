"""T010-A-R3 production lifecycle safety. Mocked Modal. No GPU."""

from __future__ import annotations

from pathlib import Path

import pytest

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.watchdog import WatchdogTimeoutError
from routerinterp.representations.artifacts import (
    read_json,
    write_canonical_json,
    write_manifest,
)
from routerinterp.representations.authorization import mocked_authorized_gate
from routerinterp.representations.completeness import verify_extraction_output
from routerinterp.representations.errors import ExtractionError
from routerinterp.representations.extract import extract_discovery_partitions
from routerinterp.representations.job import (
    MockModalExtractionBackend,
    execute_extraction_lifecycle,
    extraction_watchdog,
    launch_modal_pretrained_extraction,
    smoke_resource_envelope,
    smoke_resource_spec,
)
from routerinterp.representations.spec import (
    AUTHORIZED_EXPENDITURE_USD,
    BASELINE,
    DENOISING_POOL,
    FULL_RUN_DISABLED,
    MODEL_DIM,
    N_RECURRENCES,
    PRIMARY_POOL,
    PROPOSED_SMOKE_CEILING_USD,
    SMOKE_AGGREGATE_WATCHDOG_SECONDS,
    SMOKE_PRIMARY_CATEGORIES,
    SMOKE_RUN_ID,
    T010_A_R2_BASELINE,
    T010_A_R3_BASELINE,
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


def _lifecycle(tmp_path: Path, backend: MockModalExtractionBackend, **kwargs):
    rows = smoke_fixture_rows()
    gate = mocked_authorized_gate(ledger_path=tmp_path / "ledger.json")
    return execute_extraction_lifecycle(
        SMOKE_RUN_ID,
        gate=gate,
        backend=backend,
        primary_rows=rows[PRIMARY_POOL],
        denoising_rows=rows[DENOISING_POOL],
        output_dir=tmp_path / "extract",
        git_commit_sha=BASELINE,
        **kwargs,
    )


def test_r3_baseline_ceiling_and_watchdog() -> None:
    assert T010_A_R3_BASELINE == "d026e0eee36254889a5f99badafea554f7fb6c4b"
    assert BASELINE == "a702058328c6b1e47325adbc477249584db101fa"
    assert T010_A_R2_BASELINE == "27f121af8aabbc1e4ed85f47f219d3cc3a43a2c8"
    assert FULL_RUN_DISABLED is False
    assert AUTHORIZED_EXPENDITURE_USD == 7.00
    assert PROPOSED_SMOKE_CEILING_USD == 1.00
    assert SMOKE_AGGREGATE_WATCHDOG_SECONDS == 910.0
    envelope = smoke_resource_envelope()
    assert envelope["watchdog_seconds"] == 910.0
    assert envelope["total_usd"] <= PROPOSED_SMOKE_CEILING_USD
    watchdog = extraction_watchdog(
        smoke_resource_spec(),
        stop_fn=lambda: {
            "ok": True,
            "verified": True,
            "app_id": "ap-t010r3mock01",
            "state": "STOPPED",
        },
    )
    assert watchdog.limit_seconds == 910.0


def test_monitor_registers_app_id_before_spawn(tmp_path: Path) -> None:
    model, tokenizer = _model()
    backend = MockModalExtractionBackend(model=model, tokenizer=tokenizer)
    result = _lifecycle(tmp_path, backend)
    inflight = tmp_path / "extract" / "runtime" / (
        "t010_pretrained_extraction_smoke_inflight.json"
    )
    assert inflight.is_file()
    payload = inflight.read_text(encoding="utf-8")
    assert backend.app_id in payload
    assert result["independent_monitor"]["registered_app_id"] == backend.app_id
    assert backend.app_created is True
    assert backend.submitted
    assert result["ok"] is True
    assert result["termination_verification"]["app_id_matched"] is True
    assert result["independent_monitor"]["stopped"] is True


def test_cancel_after_app_create_before_spawn(tmp_path: Path) -> None:
    model, tokenizer = _model()
    backend = MockModalExtractionBackend(
        model=model,
        tokenizer=tokenizer,
        fail_after_app_create=True,
    )
    with pytest.raises(RuntimeError, match="mocked Modal submission failed"):
        _lifecycle(tmp_path, backend)
    assert backend.app_created is True
    assert backend.stopped
    assert backend.stopped[-1]["app_id"] == backend.app_id
    assert backend.stopped[-1]["verified"] is True


def test_failed_termination_blocks_success(tmp_path: Path) -> None:
    model, tokenizer = _model()
    backend = MockModalExtractionBackend(
        model=model,
        tokenizer=tokenizer,
        fail_termination=True,
    )
    with pytest.raises(PreflightError, match="verified terminal Modal state"):
        _lifecycle(tmp_path, backend)
    assert backend.stopped
    assert backend.stopped[-1]["verified"] is False
    final_stop = tmp_path / "extract" / "final" / "monitor_stop"
    assert not final_stop.exists()


def test_watchdog_timeout_cancels_mocked_run(tmp_path: Path) -> None:
    model, tokenizer = _model()
    backend = MockModalExtractionBackend(
        model=model,
        tokenizer=tokenizer,
        hang_seconds=0.4,
    )
    with pytest.raises(WatchdogTimeoutError):
        _lifecycle(
            tmp_path,
            backend,
            watchdog_limit_seconds=0.12,
            poller_interval_seconds=0.04,
        )
    assert backend.stopped
    assert backend.stopped[-1]["app_id"] == backend.app_id
    assert backend.stopped[-1]["verified"] is True


def test_expenditure_distinguishes_estimate_ledger_and_billing(
    tmp_path: Path,
) -> None:
    model, tokenizer = _model()
    backend = MockModalExtractionBackend(model=model, tokenizer=tokenizer)
    result = launch_modal_pretrained_extraction(
        SMOKE_RUN_ID,
        gate=mocked_authorized_gate(ledger_path=tmp_path / "ledger.json"),
        backend=backend,
        primary_rows=smoke_fixture_rows()[PRIMARY_POOL],
        denoising_rows=smoke_fixture_rows()[DENOISING_POOL],
        output_dir=tmp_path / "extract",
        git_commit_sha=BASELINE,
    )
    spend = result["measured_expenditure"]
    assert spend["estimated_total_usd"] == pytest.approx(
        smoke_resource_envelope()["total_usd"]
    )
    assert spend["ledger_consumed_usd"] == pytest.approx(
        result["estimated_cost_usd"]
    )
    assert spend["platform_billing_usd"] is None
    assert spend["platform_billing_status"] == "unavailable"
    assert spend["measured_usd"] is None
    assert spend["measured_cost_status"] == "unavailable"
    assert spend["ledger_is_not_platform_billing"] is True


def test_cpu_fixture_completeness_checks_all_iterations(tmp_path: Path) -> None:
    model, tokenizer = _model()
    rows = smoke_fixture_rows()
    extract_discovery_partitions(
        model,
        tokenizer,
        output_root=tmp_path,
        tokenizer_id="cpu_fixture_char",
        primary_rows=rows[PRIMARY_POOL],
        denoising_rows=rows[DENOISING_POOL],
        lexicon={},
    )
    report = verify_extraction_output(tmp_path)
    assert report["ok"] is True
    assert report["n_iterations"] == 4
    assert report["model_dim"] == 64
    assert report["manifest_checksum_verified"] is True


def _write_pretrained_pool(
    directory: Path,
    *,
    pool: str,
    record_id: str,
    n_iterations: int,
    model_dim: int,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    iterations = []
    for it in range(n_iterations):
        values = [0.01 * (it + 1)] * model_dim
        iterations.append(
            {
                "recurrent_iteration": it,
                "physical_layer": 19,
                "token_index": 7,
                "model_dim": model_dim,
                "last_token_values": values,
            }
        )
    payload = {
        "record_id": record_id,
        "pool": pool,
        "partition": "discovery",
        "direction_estimated": False,
        "n_tokens": 8,
        "last_token_index": 7,
        "token_metadata": {"n_tokens": 8, "last_token_index": 7},
        "capture": {
            "n_iterations": n_iterations,
            "geometry": {
                "ok": True,
                "physical_layer": 19,
                "pre_reinjection_aligned": True,
                "model_dim": model_dim,
                "loop_times": n_iterations,
            },
            "iterations": iterations,
        },
    }
    digest = write_canonical_json(directory / f"{record_id}.json", payload)
    write_manifest(
        directory,
        pool=pool,
        record_ids=[record_id],
        artifact_sha256={record_id: digest},
        extra={"identity": {"runtime_mode": "pretrained_path_c"}},
    )


def test_pretrained_completeness_requires_eight_by_1536(tmp_path: Path) -> None:
    _write_pretrained_pool(
        tmp_path / PRIMARY_POOL,
        pool=PRIMARY_POOL,
        record_id="p-ok",
        n_iterations=N_RECURRENCES,
        model_dim=MODEL_DIM,
    )
    _write_pretrained_pool(
        tmp_path / DENOISING_POOL,
        pool=DENOISING_POOL,
        record_id="d-ok",
        n_iterations=N_RECURRENCES,
        model_dim=MODEL_DIM,
    )
    report = verify_extraction_output(tmp_path)
    assert report["n_iterations"] == 8
    assert report["model_dim"] == 1536

    _write_pretrained_pool(
        tmp_path / PRIMARY_POOL,
        pool=PRIMARY_POOL,
        record_id="p-ok",
        n_iterations=7,
        model_dim=MODEL_DIM,
    )
    with pytest.raises(ExtractionError):
        verify_extraction_output(tmp_path)


def test_manifest_checksum_mismatch_is_rejected(tmp_path: Path) -> None:
    model, tokenizer = _model()
    rows = smoke_fixture_rows()
    extract_discovery_partitions(
        model,
        tokenizer,
        output_root=tmp_path,
        tokenizer_id="cpu_fixture_char",
        primary_rows=rows[PRIMARY_POOL],
        denoising_rows=rows[DENOISING_POOL],
        lexicon={},
    )
    manifest_path = tmp_path / PRIMARY_POOL / "manifest.json"
    manifest = read_json(manifest_path)
    manifest["manifest_sha256"] = "0" * 64
    write_canonical_json(manifest_path, manifest)
    with pytest.raises(ExtractionError, match="manifest checksum"):
        verify_extraction_output(tmp_path)


def test_unmonitored_detached_helpers_are_refused() -> None:
    from modal_jobs.t010_runtime import (
        launch_detached_t010,
        submit_detached_extraction,
    )

    with pytest.raises(PreflightError, match="execute_extraction_lifecycle"):
        submit_detached_extraction({"run_id": SMOKE_RUN_ID})
    with pytest.raises(PreflightError, match="execute_extraction_lifecycle"):
        launch_detached_t010(
            authorization=None,
            payload={"run_id": SMOKE_RUN_ID},
        )


def test_historical_evidence_preserved() -> None:
    assert Path("execution_records/t010_a/summary.json").is_file()
    assert Path("execution_records/t010_a_r1/summary.json").is_file()
    assert Path("execution_records/t010_a_r2/summary.json").is_file()
    r2 = Path("execution_records/t010_a_r2/summary.json").read_text(
        encoding="utf-8"
    )
    assert '"task": "T010-A-R2"' in r2
