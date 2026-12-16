"""Discovery-only representation extraction driver."""

from __future__ import annotations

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
    load_extraction_catalogs,
    narrative_text,
)
from routerinterp.representations.covariates import (
    load_local_lexicon_or_none,
    narrative_covariates,
)
from routerinterp.representations.errors import (
    ExtractionError,
    ExtractionTerminated,
)
from routerinterp.representations.spec import (
    DENOISING_POOL,
    PRIMARY_POOL,
    locked_extraction_policy,
)
from routerinterp.representations.tokenize import TokenizerLike, tokenize_narrative
from routerinterp.runtime.huginn import HuginnMinimal


def pool_directory(root: Path, pool: str) -> Path:
    if pool not in {PRIMARY_POOL, DENOISING_POOL}:
        raise ExtractionError(f"unknown pool {pool!r}")
    path = root / pool
    path.mkdir(parents=True, exist_ok=True)
    return path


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
    text = narrative_text(row)
    tokenized = tokenize_narrative(
        text,
        tokenizer,
        max_positions=int(model.cfg.max_positions),
        tokenizer_id=tokenizer_id,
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
        "text_sha256": _sha256_text(text),
        "token_metadata": tokenized.as_dict(),
        "n_tokens": tokenized.n_tokens,
        "last_token_index": tokenized.last_token_index,
        "truncated": False,
        "capture": capture,
        "covariates": covariates,
        "direction_estimated": False,
    }


def _sha256_text(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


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
) -> dict[str, Any]:
    directory = pool_directory(output_root, pool)
    if stop_requested:
        checkpoint = load_checkpoint(directory, pool=pool)
        checkpoint["terminated"] = True
        checkpoint["termination_reason"] = "stop_requested"
        write_checkpoint(directory, checkpoint)
        raise ExtractionTerminated("stop_requested")
    completed = resume_completed_ids(directory, pool=pool) if resume else {}
    engine = QCEngine()
    lex = load_local_lexicon_or_none() if lexicon is None else lexicon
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
        }
        write_checkpoint(directory, checkpoint)
        if terminate_after is not None and written >= terminate_after:
            checkpoint["terminated"] = True
            checkpoint["termination_reason"] = "terminate_after"
            write_checkpoint(directory, checkpoint)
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
) -> dict[str, Any]:
    catalogs = load_extraction_catalogs(
        primary_rows=primary_rows,
        denoising_rows=denoising_rows,
        require_full_count=require_full_count,
    )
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
    )
    return {
        PRIMARY_POOL: primary,
        DENOISING_POOL: denoising,
        "pools_isolated": True,
        "direction_estimated": False,
        "test_narratives_accessed": False,
    }
