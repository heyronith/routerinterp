"""Discovery-only representation extraction driver."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from routerinterp.datasets.qc import QCEngine
from routerinterp.representations.artifacts import (
    load_checkpoint,
    resume_completed_ids,
    sha256_file,
    write_checkpoint,
    write_manifest,
    write_record_artifact,
)
from routerinterp.representations.capture import capture_end_of_core
from routerinterp.representations.catalog import (
    assert_discovery_row,
    load_extraction_catalogs,
    narrative_text,
)
from routerinterp.representations.covariates import (
    narrative_covariates,
    resolve_extraction_lexicon,
)
from routerinterp.representations.errors import (
    ExtractionError,
    ExtractionTerminated,
)
from routerinterp.representations.identity import (
    attach_execution_binding,
    bind_identity,
    execution_config_record,
    fixture_identity,
    pretrained_identity,
    sha256_text,
)
from routerinterp.representations.runtime import assert_special_token_policy
from routerinterp.representations.spec import (
    DENOISING_POOL,
    PRIMARY_POOL,
    locked_extraction_policy,
)
from routerinterp.representations.tokenize import TokenizerLike, tokenize_narrative
from routerinterp.runtime.huginn import HuginnMinimal
from routerinterp.runtime.tokenizer import CheckpointTokenizer


def pool_directory(root: Path, pool: str) -> Path:
    if pool not in {PRIMARY_POOL, DENOISING_POOL}:
        raise ExtractionError(f"unknown pool {pool!r}")
    path = root / pool
    path.mkdir(parents=True, exist_ok=True)
    return path


def resolve_identity(
    *,
    pool: str,
    rows: list[dict[str, Any]],
    allow_cpu_fixture: bool,
    identity: dict[str, Any] | None,
    model: HuginnMinimal,
) -> dict[str, Any]:
    if identity is None:
        if allow_cpu_fixture:
            identity = fixture_identity(
                pool=pool,
                rows=rows,
                loop_times=int(model.cfg.loop_times),
                model_dim=int(model.cfg.model_dim),
            )
        else:
            identity = pretrained_identity(pool=pool)
    return bind_identity(identity, rows)


def extract_one(
    model: HuginnMinimal,
    row: dict[str, Any],
    tokenizer: TokenizerLike,
    *,
    pool: str,
    tokenizer_id: str,
    lexicon: dict[str, tuple[float, float, float]] | None,
    engine: QCEngine,
    allow_cpu_fixture: bool,
    load_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    assert_discovery_row(row, pool=pool)
    text = narrative_text(row)
    special_policy = "cpu_fixture_char" if allow_cpu_fixture else "bos_no_eos"
    tokenized = tokenize_narrative(
        text,
        tokenizer,
        max_positions=int(model.cfg.max_positions),
        tokenizer_id=tokenizer_id,
        special_token_policy=special_policy,
        add_bos=False if allow_cpu_fixture else True,
        add_eos=False,
    )
    specials = assert_special_token_policy(
        tokenized.token_ids,
        tokenizer=tokenizer,
        pretrained=not allow_cpu_fixture,
    )
    capture = capture_end_of_core(
        model,
        tokenized.token_ids,
        last_token_index=tokenized.last_token_index,
        allow_cpu_fixture=allow_cpu_fixture,
        load_meta=load_meta,
    )
    covariates = narrative_covariates(text, lexicon=lexicon, engine=engine)
    return {
        "record_id": str(row["record_id"]),
        "pool": pool,
        "partition": "discovery",
        "research_category": row.get("research_category"),
        "topic_or_scenario_family": row.get("topic_or_scenario_family"),
        "text_sha256": sha256_text(text),
        "token_metadata": tokenized.as_dict(),
        "n_tokens": tokenized.n_tokens,
        "last_token_index": tokenized.last_token_index,
        "truncated": False,
        "special_token_policy": specials,
        "capture": capture,
        "covariates": covariates,
        "direction_estimated": False,
    }


def extract_pool(
    model: HuginnMinimal,
    rows: list[dict[str, Any]],
    tokenizer: TokenizerLike,
    *,
    pool: str,
    output_root: Path,
    tokenizer_id: str,
    resume: bool = True,
    terminate_after: int | None = None,
    stop_requested: bool = False,
    allow_cpu_fixture: bool = True,
    load_meta: dict[str, Any] | None = None,
    lexicon: dict[str, tuple[float, float, float]] | None = None,
    identity: dict[str, Any] | None = None,
    cancel_requested: bool = False,
    persist_fn: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    for row in rows:
        assert_discovery_row(row, pool=pool)
        narrative_text(row)
    directory = pool_directory(output_root, pool)
    bound = resolve_identity(
        pool=pool,
        rows=rows,
        allow_cpu_fixture=allow_cpu_fixture,
        identity=identity,
        model=model,
    )
    if stop_requested or cancel_requested:
        checkpoint = load_checkpoint(directory, pool=pool)
        checkpoint["terminated"] = True
        checkpoint["termination_reason"] = (
            "cancel_requested" if cancel_requested else "stop_requested"
        )
        checkpoint["identity"] = bound
        write_checkpoint(directory, checkpoint)
        raise ExtractionTerminated(checkpoint["termination_reason"])
    lex, vad = resolve_extraction_lexicon(
        allow_cpu_fixture=allow_cpu_fixture,
        lexicon=lexicon,
    )
    if not allow_cpu_fixture and vad.get("vad_lexicon_status") != "verified":
        raise ExtractionError(
            "pretrained extraction requires the verified NRC VAD lexicon"
        )
    bound = bind_identity(
        attach_execution_binding(
            bound,
            vad=vad,
            execution_config=execution_config_record(
                allow_cpu_fixture=allow_cpu_fixture
            ),
        ),
        rows,
    )
    completed = (
        resume_completed_ids(directory, pool=pool, identity=bound) if resume else {}
    )
    engine = QCEngine()
    hashes = dict(completed)
    written = 0
    skipped = 0
    for row in rows:
        record_id = str(row["record_id"])
        if record_id in completed:
            skipped += 1
            continue
        payload = extract_one(
            model,
            row,
            tokenizer,
            pool=pool,
            tokenizer_id=tokenizer_id,
            lexicon=lex,
            engine=engine,
            allow_cpu_fixture=allow_cpu_fixture,
            load_meta=load_meta,
        )
        info = write_record_artifact(directory, payload)
        hashes[record_id] = info["sha256"]
        written += 1
        checkpoint = {
            "pool": pool,
            "completed": hashes,
            "terminated": False,
            "termination_reason": None,
            "identity": bound,
        }
        write_checkpoint(directory, checkpoint)
        if persist_fn is not None:
            persist_fn()
        if terminate_after is not None and written >= terminate_after:
            checkpoint["terminated"] = True
            checkpoint["termination_reason"] = "terminate_after"
            write_checkpoint(directory, checkpoint)
            if persist_fn is not None:
                persist_fn()
            raise ExtractionTerminated("terminate_after")
    record_ids = [str(row["record_id"]) for row in rows]
    if set(hashes) != set(record_ids):
        raise ExtractionError("checkpoint hashes are not aligned to catalog ids")
    for record_id, digest in hashes.items():
        path = directory / f"{record_id}.json"
        if sha256_file(path) != digest:
            raise ExtractionError(f"SHA-256 drift for {record_id}")
    manifest = write_manifest(
        directory,
        pool=pool,
        record_ids=record_ids,
        artifact_sha256=hashes,
        extra={
            "policy": locked_extraction_policy(),
            "identity": bound,
            "n_written": written,
            "n_resumed": skipped,
        },
    )
    return {
        "pool": pool,
        "directory": str(directory),
        "n_records": len(rows),
        "n_written": written,
        "n_resumed": skipped,
        "manifest": manifest,
        "record_ids": record_ids,
        "identity": bound,
    }


def extract_discovery_partitions(
    model: HuginnMinimal,
    tokenizer: TokenizerLike,
    *,
    output_root: Path,
    tokenizer_id: str,
    primary_rows: list[dict[str, Any]] | None = None,
    denoising_rows: list[dict[str, Any]] | None = None,
    require_full_count: bool = False,
    resume: bool = True,
    allow_cpu_fixture: bool = True,
    load_meta: dict[str, Any] | None = None,
    lexicon: dict[str, tuple[float, float, float]] | None = None,
    persist_fn: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    if not allow_cpu_fixture and not isinstance(tokenizer, CheckpointTokenizer):
        raise ExtractionError(
            "pretrained extraction requires the pinned CheckpointTokenizer"
        )
    catalogs = load_extraction_catalogs(
        primary_rows=primary_rows,
        denoising_rows=denoising_rows,
        require_full_count=require_full_count,
    )
    for pool, rows in catalogs.items():
        for row in rows:
            assert_discovery_row(row, pool=pool)
    primary = extract_pool(
        model,
        catalogs[PRIMARY_POOL],
        tokenizer,
        pool=PRIMARY_POOL,
        output_root=output_root,
        tokenizer_id=tokenizer_id,
        resume=resume,
        allow_cpu_fixture=allow_cpu_fixture,
        load_meta=load_meta,
        lexicon=lexicon,
        persist_fn=persist_fn,
    )
    denoising = extract_pool(
        model,
        catalogs[DENOISING_POOL],
        tokenizer,
        pool=DENOISING_POOL,
        output_root=output_root,
        tokenizer_id=tokenizer_id,
        resume=resume,
        allow_cpu_fixture=allow_cpu_fixture,
        load_meta=load_meta,
        lexicon=lexicon,
        persist_fn=persist_fn,
    )
    return {
        PRIMARY_POOL: primary,
        DENOISING_POOL: denoising,
        "pools_isolated": True,
        "direction_estimated": False,
        "test_narratives_accessed": False,
    }
