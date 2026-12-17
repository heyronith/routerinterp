"""Load T010-B-R1 discovery activations. Validation and test stay closed."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.datasets.isolation import (
    PartitionSealedError,
    load_development_records,
)
from routerinterp.datasets.paths import repo_root
from routerinterp.datasets.t009b_r1 import PRIMARY_HASHES
from routerinterp.representations.artifacts import sha256_file
from routerinterp.representations.catalog import (
    load_extraction_catalogs,
    narrative_text,
)
from routerinterp.representations.completeness import verify_extraction_output
from routerinterp.representations.spec import (
    DENOISING_POOL,
    MODEL_DIM,
    N_RECURRENCES,
    PRIMARY_POOL,
)
from routerinterp.representations.t011.spec import (
    ARTIFACT_ROOT,
    FORBIDDEN_PARTITIONS,
    RECOVERED_PRIMARY_COUNT,
    SESSION_RECOVERED,
    SESSION_RESUME,
)


class T011IsolationError(RuntimeError):
    """Raised when T011 would load a forbidden partition."""


def artifact_root(*, root: Path | None = None) -> Path:
    return (root or repo_root()) / ARTIFACT_ROOT


def refuse_forbidden_partition(partition: str | None) -> None:
    if partition in FORBIDDEN_PARTITIONS or partition != "discovery":
        raise T011IsolationError(
            f"T011 refuses partition {partition!r}; discovery only"
        )


def assert_test_file_not_opened() -> dict[str, Any]:
    """Confirm the default discovery loader does not return sealed rows."""
    rows = load_development_records(include_validation=False)
    if any(row.get("partition") != "discovery" for row in rows):
        raise T011IsolationError("development loader returned a non-discovery row")
    return {
        "n_discovery_rows": len(rows),
        "validation_loaded": False,
        "test_loaded": False,
        "include_validation": False,
    }


def _load_pool_matrix(
    directory: Path,
    record_ids: list[str],
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    n = len(record_ids)
    matrix = np.zeros((n, N_RECURRENCES, MODEL_DIM), dtype=np.float64)
    payloads: list[dict[str, Any]] = []
    for i, record_id in enumerate(record_ids):
        path = directory / f"{record_id}.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        refuse_forbidden_partition(payload.get("partition"))
        if payload.get("record_id") != record_id:
            raise T011IsolationError("artifact record_id mismatch")
        if payload.get("direction_estimated") is not False:
            raise T011IsolationError("T011 requires unestimated extraction artifacts")
        iterations = payload["capture"]["iterations"]
        if len(iterations) != N_RECURRENCES:
            raise T011IsolationError("expected eight recurrent iterations")
        for item in iterations:
            iteration = int(item["recurrent_iteration"])
            values = np.asarray(item["last_token_values"], dtype=np.float64)
            if values.shape != (MODEL_DIM,):
                raise T011IsolationError("activation dimension mismatch")
            if not np.isfinite(values).all():
                raise T011IsolationError("non-finite activation values")
            matrix[i, iteration] = values
        payloads.append(payload)
    return matrix, payloads


def load_discovery_dataset(*, root: Path | None = None) -> dict[str, Any]:
    isolation = assert_test_file_not_opened()
    catalogs = load_extraction_catalogs(require_full_count=True)
    primary_rows = catalogs[PRIMARY_POOL]
    denoising_rows = catalogs[DENOISING_POOL]
    for row in primary_rows + denoising_rows:
        refuse_forbidden_partition(row.get("partition"))
    base = artifact_root(root=root)
    primary_ids = [str(row["record_id"]) for row in primary_rows]
    denoising_ids = [str(row["record_id"]) for row in denoising_rows]
    recovered_ids = set(primary_ids[:RECOVERED_PRIMARY_COUNT])
    completeness = verify_extraction_output(
        base,
        expected_primary_ids=primary_ids,
        expected_denoising_ids=denoising_ids,
    )
    if not completeness.get("ok"):
        raise T011IsolationError("T010-B-R1 extraction artifacts failed completeness")
    primary_x, primary_payloads = _load_pool_matrix(base / PRIMARY_POOL, primary_ids)
    denoising_x, denoising_payloads = _load_pool_matrix(
        base / DENOISING_POOL, denoising_ids
    )
    records: list[dict[str, Any]] = []
    for row, payload in zip(primary_rows, primary_payloads, strict=True):
        record_id = str(row["record_id"])
        records.append(
            {
                "record_id": record_id,
                "pool": PRIMARY_POOL,
                "partition": "discovery",
                "research_category": str(row["research_category"]),
                "topic": str(row["topic_or_scenario_family"]),
                "text": narrative_text(row),
                "n_words": int(row.get("n_words") or 0),
                "n_chars": int(row.get("n_chars") or 0),
                "n_tokens": int(payload.get("n_tokens") or 0),
                "perspective": row.get("perspective"),
                "has_dialogue": bool(row.get("has_dialogue")),
                "covariates": payload.get("covariates") or {},
                "session": (
                    SESSION_RECOVERED
                    if record_id in recovered_ids
                    else SESSION_RESUME
                ),
                "text_sha256": payload.get("text_sha256"),
            }
        )
    denoising_records: list[dict[str, Any]] = []
    for row, payload in zip(denoising_rows, denoising_payloads, strict=True):
        denoising_records.append(
            {
                "record_id": str(row["record_id"]),
                "pool": DENOISING_POOL,
                "partition": "discovery",
                "research_category": "neutral",
                "topic": str(row["topic_or_scenario_family"]),
                "text": narrative_text(row),
                "n_words": int(row.get("n_words") or 0),
                "n_chars": int(row.get("n_chars") or 0),
                "n_tokens": int(payload.get("n_tokens") or 0),
                "perspective": row.get("perspective"),
                "has_dialogue": bool(row.get("has_dialogue")),
                "covariates": payload.get("covariates") or {},
                "session": SESSION_RESUME,
                "text_sha256": payload.get("text_sha256"),
            }
        )
    artifact_hashes = {
        PRIMARY_POOL: sha256_file(base / PRIMARY_POOL / "manifest.json"),
        DENOISING_POOL: sha256_file(base / DENOISING_POOL / "manifest.json"),
    }
    return {
        "primary_records": records,
        "denoising_records": denoising_records,
        "primary_activations": primary_x,
        "denoising_activations": denoising_x,
        "isolation": isolation,
        "completeness_ok": True,
        "dataset_hashes": PRIMARY_HASHES,
        "manifest_sha256": artifact_hashes,
        "n_primary": len(records),
        "n_denoising": len(denoising_records),
        "n_topics": len({row["topic"] for row in records}),
    }


def refuse_test_path_open() -> None:
    from routerinterp.datasets.isolation import load_test_records

    try:
        load_test_records()
    except PartitionSealedError:
        return
    raise T011IsolationError("sealed test loader did not refuse access")
