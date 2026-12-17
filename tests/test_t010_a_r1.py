"""T010-A-R1 pretrained extraction readiness. No GPU. No sealed test access."""

from __future__ import annotations

from pathlib import Path

import pytest

from routerinterp.datasets.qc import QCEngine
from routerinterp.execution.budget import PreflightError
from routerinterp.representations.artifacts import (
    read_json,
    resume_completed_ids,
    write_canonical_json,
)
from routerinterp.representations.authorization import (
    launch_pretrained_extraction,
)
from routerinterp.representations.capture import (
    assert_finite_values,
    capture_end_of_core,
)
from routerinterp.representations.catalog import load_extraction_catalogs
from routerinterp.representations.covariates import load_verified_lexicon_or_none
from routerinterp.representations.errors import ExtractionError, PartitionIsolationError
from routerinterp.representations.estimate import (
    select_smoke_sample,
    updated_full_run_estimate,
)
from routerinterp.representations.extract import extract_one, extract_pool
from routerinterp.representations.identity import bind_identity, fixture_identity
from routerinterp.representations.job import (
    cancel_extraction_run,
    dry_run_modal_extraction,
    extraction_watchdog,
    full_resource_envelope,
    launch_modal_pretrained_extraction,
    measured_expenditure_log,
    run_pretrained_extraction_body,
    smoke_resource_envelope,
    smoke_resource_spec,
)
from routerinterp.representations.runtime import (
    SPECIAL_TOKEN_POLICY,
    assert_special_token_policy,
    place_tokens,
    verify_pretrained_checkpoint,
)
from routerinterp.representations.spec import (
    AUTHORIZED_EXPENDITURE_USD,
    DENOISING_POOL,
    FULL_RUN_DISABLED,
    FULL_RUN_ID,
    PRIMARY_POOL,
    SMOKE_PRIMARY_CATEGORIES,
    SMOKE_RUN_ID,
    T010_A_BASELINE,
    T010_A_R1_BASELINE,
)
from routerinterp.representations.tokenize import (
    FixtureCharTokenizer,
    tokenize_narrative,
)
from routerinterp.representations.verify import fixture_rows
from routerinterp.runtime.config import tiny_fixture_config
from routerinterp.runtime.fixtures import build_tiny_huginn


def _model():
    cfg = tiny_fixture_config(loop_times=4)
    model = build_tiny_huginn(seed=0, cfg=cfg)
    tokenizer = FixtureCharTokenizer(vocab_size=model.cfg.vocab_size)
    return model, tokenizer


def test_r1_baseline_and_full_run_disabled() -> None:
    assert T010_A_R1_BASELINE == "d3a9e8e5babff78e77f0a40294aac3a78bf47202"
    assert T010_A_BASELINE == "32607af924125331b89025ab18fbf09e06437ad8"
    assert FULL_RUN_DISABLED is False
    assert AUTHORIZED_EXPENDITURE_USD == 7.00


def test_atomic_writes_leave_no_temp_file(tmp_path: Path) -> None:
    path = tmp_path / "artifact.json"
    digest = write_canonical_json(path, {"ok": True, "n": 1})
    assert path.is_file()
    assert not path.with_name(path.name + ".tmp").exists()
    assert digest == write_canonical_json(path, {"ok": True, "n": 1})


def test_non_finite_activations_are_rejected() -> None:
    with pytest.raises(ExtractionError):
        assert_finite_values([0.1, float("nan")], context="unit")
    with pytest.raises(ExtractionError):
        assert_finite_values([float("inf")], context="unit")


def test_resume_identity_mismatch_is_rejected(tmp_path: Path) -> None:
    model, tokenizer = _model()
    rows = sorted(fixture_rows()[PRIMARY_POOL], key=lambda row: row["record_id"])
    extract_pool(
        model,
        rows,
        tokenizer,
        pool=PRIMARY_POOL,
        output_root=tmp_path,
        tokenizer_id="cpu_fixture_char",
        lexicon={},
    )
    identity = bind_identity(
        fixture_identity(
            pool=PRIMARY_POOL,
            rows=rows,
            loop_times=model.cfg.loop_times,
            model_dim=model.cfg.model_dim,
        ),
        rows,
    )
    directory = tmp_path / PRIMARY_POOL
    checkpoint = read_json(directory / "checkpoint.json")
    checkpoint["identity"]["checkpoint_hash"] = "0" * 64
    write_canonical_json(directory / "checkpoint.json", checkpoint)
    with pytest.raises(ExtractionError):
        resume_completed_ids(directory, pool=PRIMARY_POOL, identity=identity)


def test_resume_text_hash_mismatch_is_rejected(tmp_path: Path) -> None:
    model, tokenizer = _model()
    rows = sorted(fixture_rows()[PRIMARY_POOL], key=lambda row: row["record_id"])
    extract_pool(
        model,
        rows,
        tokenizer,
        pool=PRIMARY_POOL,
        output_root=tmp_path,
        tokenizer_id="cpu_fixture_char",
        lexicon={},
    )
    identity = bind_identity(
        fixture_identity(
            pool=PRIMARY_POOL,
            rows=rows,
            loop_times=model.cfg.loop_times,
            model_dim=model.cfg.model_dim,
        ),
        rows,
    )
    identity["record_text_hashes"][rows[0]["record_id"]] = "f" * 64
    with pytest.raises(ExtractionError):
        resume_completed_ids(
            tmp_path / PRIMARY_POOL, pool=PRIMARY_POOL, identity=identity
        )


def test_extract_one_enforces_partition_and_pool() -> None:
    model, tokenizer = _model()
    row = fixture_rows()[PRIMARY_POOL][0]
    engine = QCEngine()
    with pytest.raises(PartitionIsolationError):
        extract_one(
            model,
            {**row, "partition": "validation"},
            tokenizer,
            pool=PRIMARY_POOL,
            tokenizer_id="cpu_fixture_char",
            lexicon={},
            engine=engine,
            allow_cpu_fixture=True,
        )
    with pytest.raises(PartitionIsolationError):
        extract_one(
            model,
            {**row, "pool": DENOISING_POOL},
            tokenizer,
            pool=PRIMARY_POOL,
            tokenizer_id="cpu_fixture_char",
            lexicon={},
            engine=engine,
            allow_cpu_fixture=True,
        )
    with pytest.raises(PartitionIsolationError):
        load_extraction_catalogs(
            primary_rows=[{**row, "pool": None}],
            denoising_rows=fixture_rows()[DENOISING_POOL],
        )


def test_lexicon_checksum_required_when_present(monkeypatch, tmp_path: Path) -> None:
    fake = tmp_path / "NRC-VAD-Lexicon-v2.1.txt"
    fake.write_text(
        "term\tvalence\tarousal\tdominance\nfoo\t0\t0\t0\n", encoding="utf-8"
    )
    monkeypatch.setattr(
        "routerinterp.representations.covariates._lexicon_path", lambda: fake
    )
    monkeypatch.setattr(
        "routerinterp.representations.covariates.verify_local_lexicon",
        lambda download=False: {
            "ok": True,
            "checksums": {"lexicon_sha256": "0" * 64},
        },
    )
    with pytest.raises(ExtractionError):
        load_verified_lexicon_or_none()


def test_absent_lexicon_returns_none(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        "routerinterp.representations.covariates._lexicon_path",
        lambda: tmp_path / "missing.txt",
    )
    assert load_verified_lexicon_or_none() is None


def test_token_device_inference_and_fixture_specials() -> None:
    model, tokenizer = _model()
    text = fixture_rows()[PRIMARY_POOL][0]["raw_text"]
    tokenized = tokenize_narrative(
        text,
        tokenizer,
        max_positions=model.cfg.max_positions,
        tokenizer_id="cpu_fixture_char",
        special_token_policy="cpu_fixture_char",
        add_bos=False,
        add_eos=False,
    )
    tokens = place_tokens(tokenized.token_ids, model=model)
    assert tokens.device == next(model.parameters()).device
    capture = capture_end_of_core(
        model,
        tokenized.token_ids,
        last_token_index=tokenized.last_token_index,
    )
    assert capture["inference_mode"]["inference_mode"] is True
    assert capture["token_placement"]["placed_on_model_device"] is True
    assert capture["finite_activations"] is True
    specials = assert_special_token_policy(
        tokenized.token_ids, tokenizer=tokenizer, pretrained=False
    )
    assert specials["policy"] == "cpu_fixture_char"


def test_pretrained_special_token_policy_and_checkpoint_gate() -> None:
    assert SPECIAL_TOKEN_POLICY["add_bos"] is True
    assert SPECIAL_TOKEN_POLICY["add_eos"] is False
    model, tokenizer = _model()
    with pytest.raises(ExtractionError):
        verify_pretrained_checkpoint(model, {"manifest_sha256": "0" * 64})
    with pytest.raises(ExtractionError):
        capture_end_of_core(
            model,
            [1, 2, 3],
            last_token_index=2,
            allow_cpu_fixture=False,
            load_meta=None,
        )
    try:
        from routerinterp.fidelity.tokenizer_prompts import ensure_pinned_tokenizer

        pinned = ensure_pinned_tokenizer()
    except Exception:
        pytest.skip("pinned tokenizer unavailable")
    ids = pinned.encode("river bank", add_bos=True, add_eos=False)
    specials = assert_special_token_policy(ids, tokenizer=pinned, pretrained=True)
    assert specials["bos_present"] is True
    assert ids[0] == pinned.bos_token_id
    assert specials["eos_forced"] is False


def test_smoke_sampling_covers_required_categories() -> None:
    primary = []
    for category in ("anxiety", "calmness", "desperation", "fear", "relaxation"):
        primary.append(
            {
                "record_id": f"id-{category}",
                "research_category": category,
                "n_tokens": 10,
            }
        )
    denoising = [
        {"record_id": "n-2", "n_tokens": 8},
        {"record_id": "n-1", "n_tokens": 9},
        {"record_id": "n-3", "n_tokens": 7},
    ]
    sample = select_smoke_sample(primary, denoising)
    assert sample["primary_categories"] == list(SMOKE_PRIMARY_CATEGORIES)
    assert sample["denoising_record_ids"] == ["n-1", "n-2"]
    assert sample["n_primary"] == 4
    assert sample["n_denoising"] == 2


def test_complete_smoke_envelope_includes_startup_cpu_memory_gpu_storage() -> None:
    envelope = smoke_resource_envelope()
    spec = smoke_resource_spec()
    assert envelope["startup_included"] is True
    assert envelope["cpu_usd"] > 0
    assert envelope["memory_usd"] > 0
    assert envelope["gpu_usd"] > 0
    assert envelope["storage_usd"] > 0
    assert envelope["storage_gib_months"] == spec.storage_gib_months
    assert envelope["startup_overhead_seconds"] == spec.startup_overhead_seconds
    assert envelope["total_usd"] == pytest.approx(
        envelope["cpu_usd"]
        + envelope["memory_usd"]
        + envelope["gpu_usd"]
        + envelope["storage_usd"]
        + envelope["network_usd"]
    )
    estimate = updated_full_run_estimate(None)
    assert estimate["smoke"]["resource_envelope"]["total_usd"] == envelope["total_usd"]
    assert estimate["full_run_disabled"] is False
    assert full_resource_envelope()["full_run_disabled"] is False


def test_modal_runner_fail_closed_and_cancellation() -> None:
    dry = dry_run_modal_extraction(SMOKE_RUN_ID)
    assert dry["would_contact_modal"] is False
    assert dry["submission_allowed"] is False
    assert dry["gpu_jobs_executed"] is False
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
            git_commit_sha=T010_A_R1_BASELINE,
            paid_execution_authorized=False,
        )
    cancelled = cancel_extraction_run(
        app_id=None,
        stop_fn=lambda: {"verified": True, "stopped": True},
        reason="unit_cancel",
    )
    assert cancelled["cancelled"] is True
    assert cancelled["verified"] is True
    watchdog = extraction_watchdog(
        smoke_resource_spec(),
        stop_fn=lambda: {"verified": True},
    )
    assert watchdog.limit_seconds == smoke_resource_envelope()["watchdog_seconds"]
    log = measured_expenditure_log(
        run_id=SMOKE_RUN_ID,
        estimated=smoke_resource_envelope(),
        measured_usd=0.0,
        ledger_consumed_usd=0.0,
    )
    assert log["measured_usd"] is None
    assert log["platform_billing_status"] == "unavailable"
    assert log["ledger_consumed_usd"] == 0.0
    assert log["estimated_total_usd"] == smoke_resource_envelope()["total_usd"]
    assert log["gpu_jobs_executed"] is False
    assert log["startup_included"] is True


def test_historical_t010_a_evidence_still_present() -> None:
    root = Path("execution_records/t010_a")
    assert (root / "summary.json").is_file()
    summary = read_json(root / "summary.json")
    assert summary["task"] == "T010-A"
    assert summary["gpu_jobs_executed"] is False
