"""T010-A CPU-fixture extraction verification. No GPU. No sealed test access."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from routerinterp.datasets import isolation as iso
from routerinterp.execution.budget import PreflightError
from routerinterp.fidelity.numerical_policy import POLICY_ID, SCIENTIFIC_BATCH_SIZE
from routerinterp.instrumentation.conditions import run_causal_condition
from routerinterp.representations.artifacts import (
    aligned_last_token_index,
    read_json,
    sha256_file,
    verify_record_artifact,
)
from routerinterp.representations.authorization import (
    budget_status,
    launch_pretrained_extraction,
    require_pretrained_extraction_authorization,
)
from routerinterp.representations.capture import capture_end_of_core
from routerinterp.representations.catalog import load_extraction_catalogs
from routerinterp.representations.errors import (
    ExtractionTerminated,
    PartitionIsolationError,
    SilentTruncationError,
)
from routerinterp.representations.estimate import updated_full_run_estimate
from routerinterp.representations.extract import (
    extract_discovery_partitions,
    extract_pool,
)
from routerinterp.representations.spec import (
    AUTHORIZED_EXPENDITURE_USD,
    DENOISING_POOL,
    FULL_RUN_ID,
    PRIMARY_POOL,
    SMOKE_RUN_ID,
    T010_A_BASELINE,
    locked_extraction_policy,
)
from routerinterp.representations.tokenize import (
    FixtureCharTokenizer,
    tokenize_narrative,
)
from routerinterp.representations.verify import (
    fixture_rows,
    run_cpu_fixture_verification,
)
from routerinterp.runtime.config import tiny_fixture_config
from routerinterp.runtime.fixtures import build_tiny_huginn


def _model():
    cfg = tiny_fixture_config(loop_times=4)
    model = build_tiny_huginn(seed=0, cfg=cfg)
    tokenizer = FixtureCharTokenizer(vocab_size=model.cfg.vocab_size)
    return model, tokenizer


def test_locked_policy_and_baseline() -> None:
    policy = locked_extraction_policy()
    assert T010_A_BASELINE == "32607af924125331b89025ab18fbf09e06437ad8"
    assert policy["policy_id"] == POLICY_ID
    assert policy["batch_size"] == SCIENTIFIC_BATCH_SIZE == 1
    assert policy["dtype"] == "bfloat16"
    assert policy["physical_layer"] == 19
    assert policy["n_recurrences"] == 8
    assert policy["silent_truncation_forbidden"] is True
    assert policy["authorized_expenditure_usd"] == 4.00
    assert AUTHORIZED_EXPENDITURE_USD == 4.00


def test_extraction_geometry_and_iteration_indexing() -> None:
    model, tokenizer = _model()
    rows = fixture_rows()
    text = rows[PRIMARY_POOL][0]["raw_text"]
    tokenized = tokenize_narrative(
        text,
        tokenizer,
        max_positions=model.cfg.max_positions,
        tokenizer_id="cpu_fixture_char",
        special_token_policy="cpu_fixture_char",
        add_bos=False,
        add_eos=False,
    )
    capture = capture_end_of_core(
        model,
        tokenized.token_ids,
        last_token_index=tokenized.last_token_index,
    )
    assert capture["n_iterations"] == model.cfg.loop_times
    assert [row["recurrent_iteration"] for row in capture["iterations"]] == list(
        range(model.cfg.loop_times)
    )
    for row in capture["iterations"]:
        assert row["physical_layer"] == model.cfg.loop_end_layer - 1
        assert row["token_index"] == tokenized.last_token_index
        assert row["seq_len"] == tokenized.n_tokens
        assert row["model_dim"] == model.cfg.model_dim
        assert len(row["last_token_values"]) == model.cfg.model_dim
    assert capture["geometry"]["seq_len"] == tokenized.n_tokens
    assert tokenized.truncated is False
    assert tokenized.n_tokens == len(text)


def test_hook_correctness_matches_instrumentation() -> None:
    model, tokenizer = _model()
    text = fixture_rows()[PRIMARY_POOL][1]["raw_text"]
    tokenized = tokenize_narrative(
        text,
        tokenizer,
        max_positions=model.cfg.max_positions,
        tokenizer_id="cpu_fixture_char",
        special_token_policy="cpu_fixture_char",
        add_bos=False,
        add_eos=False,
    )
    capture = capture_end_of_core(
        model,
        tokenized.token_ids,
        last_token_index=tokenized.last_token_index,
    )
    tokens = torch.tensor([list(tokenized.token_ids)], dtype=torch.long)
    hooked = run_causal_condition(model, tokens, condition="A")
    for it in range(model.cfg.loop_times):
        expected = hooked.end_of_core_states[it][0, tokenized.last_token_index]
        got = torch.tensor(
            capture["iterations"][it]["last_token_values"], dtype=expected.dtype
        )
        assert torch.equal(got, expected)
        if it + 1 < model.cfg.loop_times:
            assert torch.equal(
                hooked.injection_records[it + 1].before_injection,
                hooked.end_of_core_states[it],
            )
    assert capture["geometry"]["pre_reinjection_aligned"] is True


def test_silent_truncation_is_rejected() -> None:
    model, tokenizer = _model()
    with pytest.raises(SilentTruncationError):
        tokenize_narrative(
            "a" * (model.cfg.max_positions + 3),
            tokenizer,
            max_positions=model.cfg.max_positions,
            tokenizer_id="cpu_fixture_char",
            special_token_policy="cpu_fixture_char",
            add_bos=False,
            add_eos=False,
        )


def test_batch_size_not_one_is_rejected() -> None:
    model, tokenizer = _model()
    tokenized = tokenize_narrative(
        "hello",
        tokenizer,
        max_positions=model.cfg.max_positions,
        tokenizer_id="cpu_fixture_char",
        special_token_policy="cpu_fixture_char",
        add_bos=False,
        add_eos=False,
    )
    tokens = torch.tensor(
        [list(tokenized.token_ids), list(tokenized.token_ids)], dtype=torch.long
    )
    with pytest.raises(Exception):
        run_causal_condition(model, tokens, condition="A")


def test_deterministic_reproduction_and_sha256(tmp_path: Path) -> None:
    model, tokenizer = _model()
    rows = fixture_rows()
    first = extract_discovery_partitions(
        model,
        tokenizer,
        output_root=tmp_path / "a",
        tokenizer_id="cpu_fixture_char",
        primary_rows=rows[PRIMARY_POOL],
        denoising_rows=rows[DENOISING_POOL],
        lexicon={},
    )
    second = extract_discovery_partitions(
        model,
        tokenizer,
        output_root=tmp_path / "b",
        tokenizer_id="cpu_fixture_char",
        primary_rows=rows[PRIMARY_POOL],
        denoising_rows=rows[DENOISING_POOL],
        lexicon={},
    )
    assert (
        first[PRIMARY_POOL]["manifest"]["artifact_sha256"]
        == second[PRIMARY_POOL]["manifest"]["artifact_sha256"]
    )
    assert (
        first[DENOISING_POOL]["manifest"]["artifact_sha256"]
        == second[DENOISING_POOL]["manifest"]["artifact_sha256"]
    )
    primary_dir = tmp_path / "a" / PRIMARY_POOL
    manifest = read_json(primary_dir / "manifest.json")
    assert manifest["record_ids"] == sorted(manifest["record_ids"])
    artifacts = {}
    for record_id in manifest["record_ids"]:
        path = primary_dir / f"{record_id}.json"
        digest = verify_record_artifact(
            path, expected_sha256=manifest["artifact_sha256"][record_id]
        )
        assert digest == sha256_file(path)
        artifacts[record_id] = read_json(path)
        assert artifacts[record_id]["n_tokens"] == artifacts[record_id][
            "token_metadata"
        ]["n_tokens"]
        assert artifacts[record_id]["truncated"] is False
        assert artifacts[record_id]["covariates"]["imputed"] is False
        assert artifacts[record_id]["covariates"]["vad"]["vad_missing"] is True
    stacked = aligned_last_token_index(manifest, artifacts, iteration=0)
    assert len(stacked) == len(manifest["record_ids"])
    for idx, record_id in enumerate(manifest["record_ids"]):
        values = artifacts[record_id]["capture"]["iterations"][0]["last_token_values"]
        assert stacked[idx] == values


def test_checkpoint_resume_skips_completed(tmp_path: Path) -> None:
    model, tokenizer = _model()
    rows = fixture_rows()
    first = extract_pool(
        model,
        sorted(rows[PRIMARY_POOL], key=lambda row: row["record_id"]),
        tokenizer,
        pool=PRIMARY_POOL,
        output_root=tmp_path,
        tokenizer_id="cpu_fixture_char",
        lexicon={},
    )
    second = extract_pool(
        model,
        sorted(rows[PRIMARY_POOL], key=lambda row: row["record_id"]),
        tokenizer,
        pool=PRIMARY_POOL,
        output_root=tmp_path,
        tokenizer_id="cpu_fixture_char",
        resume=True,
        lexicon={},
    )
    assert first["n_written"] == 2
    assert second["n_written"] == 0
    assert second["n_resumed"] == 2
    assert first["manifest"]["artifact_sha256"] == second["manifest"]["artifact_sha256"]


def test_termination_control(tmp_path: Path) -> None:
    model, tokenizer = _model()
    rows = fixture_rows()
    with pytest.raises(ExtractionTerminated):
        extract_pool(
            model,
            sorted(rows[PRIMARY_POOL], key=lambda row: row["record_id"]),
            tokenizer,
            pool=PRIMARY_POOL,
            output_root=tmp_path,
            tokenizer_id="cpu_fixture_char",
            terminate_after=1,
            lexicon={},
        )
    checkpoint = read_json(tmp_path / PRIMARY_POOL / "checkpoint.json")
    assert checkpoint["terminated"] is True
    assert checkpoint["termination_reason"] == "terminate_after"
    assert len(checkpoint["completed"]) == 1


def test_partition_isolation_and_pool_separation(tmp_path: Path) -> None:
    rows = fixture_rows()
    with pytest.raises((PartitionIsolationError, iso.TestPartitionSealedError)):
        load_extraction_catalogs(
            primary_rows=[{**rows[PRIMARY_POOL][0], "partition": "test"}],
            denoising_rows=rows[DENOISING_POOL],
        )
    with pytest.raises(PartitionIsolationError):
        load_extraction_catalogs(
            primary_rows=[{**rows[PRIMARY_POOL][0], "partition": "validation"}],
            denoising_rows=rows[DENOISING_POOL],
        )
    with pytest.raises(PartitionIsolationError):
        load_extraction_catalogs(
            primary_rows=rows[PRIMARY_POOL],
            denoising_rows=[{**rows[DENOISING_POOL][0], "pool": PRIMARY_POOL}],
        )
    model, tokenizer = _model()
    extract_discovery_partitions(
        model,
        tokenizer,
        output_root=tmp_path,
        tokenizer_id="cpu_fixture_char",
        primary_rows=rows[PRIMARY_POOL],
        denoising_rows=rows[DENOISING_POOL],
        lexicon={},
    )
    primary_ids = set(
        read_json(tmp_path / PRIMARY_POOL / "manifest.json")["record_ids"]
    )
    denoising_ids = set(
        read_json(tmp_path / DENOISING_POOL / "manifest.json")["record_ids"]
    )
    assert primary_ids.isdisjoint(denoising_ids)
    assert (tmp_path / PRIMARY_POOL).is_dir()
    assert (tmp_path / DENOISING_POOL).is_dir()


def test_budget_enforcement_fail_closed() -> None:
    status = budget_status()
    assert status["authorized_expenditure_usd"] == 4.00
    assert status["gpu_jobs_authorized"] is False
    assert status["full_run_authorized"] is False
    assert status["full_run_disabled"] is True
    assert status["fail_closed"] is True
    require_pretrained_extraction_authorization(SMOKE_RUN_ID)
    with pytest.raises(PreflightError):
        launch_pretrained_extraction(SMOKE_RUN_ID)
    with pytest.raises(PreflightError):
        launch_pretrained_extraction(FULL_RUN_ID)


def test_updated_estimate_does_not_execute() -> None:
    estimate = updated_full_run_estimate(None)
    assert estimate["gpu_jobs_executed"] is False
    assert estimate["execution_authorized"] is False
    assert estimate["authorized_expenditure_usd"] == 4.00
    assert estimate["n_extract_narratives"] == 960
    assert estimate["smoke"]["executed"] is False
    assert estimate["smoke"]["gpu_jobs_executed"] is False
    assert estimate["test_narratives_accessed"] is False


def test_cpu_fixture_verification_suite() -> None:
    result = run_cpu_fixture_verification()
    assert result["checks"]["ok"] is True
    assert result["checks"]["gpu_jobs_executed"] is False
    assert result["fixture"]["runtime_mode"] == "cpu_fixture"
