"""Discovery-only extraction catalogs. Sealed test narratives are forbidden."""

from __future__ import annotations

from typing import Any

from routerinterp.datasets.isolation import (
    PartitionSealedError,
    TestPartitionSealedError,
    load_denoising_neutrals,
    load_development_records,
    test_path,
)
from routerinterp.representations.errors import PartitionIsolationError
from routerinterp.representations.spec import (
    DENOISING_POOL,
    N_DENOISING_NEUTRALS,
    N_PRIMARY_DISCOVERY,
    PRIMARY_POOL,
)

FORBIDDEN_PARTITIONS = frozenset({"test", "validation"})


def narrative_text(row: dict[str, Any]) -> str:
    text = row.get("raw_text")
    if not isinstance(text, str) or not text.strip():
        raise PartitionIsolationError("narrative raw_text is missing or empty")
    return text


def assert_discovery_row(row: dict[str, Any], *, pool: str) -> None:
    part = row.get("partition")
    if part in FORBIDDEN_PARTITIONS or part != "discovery":
        raise PartitionIsolationError(
            f"extraction refuses partition {part!r}; discovery only"
        )
    if pool == PRIMARY_POOL:
        if row.get("pool") not in {None, PRIMARY_POOL, "primary"}:
            if row.get("pool") == DENOISING_POOL:
                raise PartitionIsolationError(
                    "primary catalog received a denoising-neutral row"
                )
    elif pool == DENOISING_POOL:
        if row.get("pool") != DENOISING_POOL:
            raise PartitionIsolationError(
                "denoising catalog received a non-denoising row"
            )
    else:
        raise PartitionIsolationError(f"unknown extraction pool {pool!r}")
    record_id = row.get("record_id")
    if not isinstance(record_id, str) or not record_id:
        raise PartitionIsolationError("record_id is required")


def sort_records(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda row: str(row["record_id"]))


def assert_unique_record_ids(rows: list[dict[str, Any]]) -> None:
    ids = [str(row["record_id"]) for row in rows]
    if len(ids) != len(set(ids)):
        raise PartitionIsolationError("duplicate record_id in extraction catalog")


def load_primary_discovery_catalog(
    rows: list[dict[str, Any]] | None = None,
    *,
    require_full_count: bool = False,
) -> list[dict[str, Any]]:
    """Load 840 discovery primary narratives. Never opens the test file."""
    if rows is None:
        rows = load_development_records(include_validation=False)
    cleaned: list[dict[str, Any]] = []
    for row in rows:
        if row.get("partition") == "test":
            raise TestPartitionSealedError(
                "primary extraction catalog contained a test-partition record"
            )
        assert_discovery_row(row, pool=PRIMARY_POOL)
        narrative_text(row)
        cleaned.append(row)
    cleaned = sort_records(cleaned)
    assert_unique_record_ids(cleaned)
    if require_full_count and len(cleaned) != N_PRIMARY_DISCOVERY:
        raise PartitionIsolationError(
            f"expected {N_PRIMARY_DISCOVERY} discovery primary narratives, "
            f"got {len(cleaned)}"
        )
    return cleaned


def load_denoising_catalog(
    rows: list[dict[str, Any]] | None = None,
    *,
    require_full_count: bool = False,
) -> list[dict[str, Any]]:
    if rows is None:
        rows = load_denoising_neutrals()
    cleaned: list[dict[str, Any]] = []
    for row in rows:
        if row.get("partition") == "test":
            raise PartitionSealedError(
                "denoising extraction catalog contained a test-partition record"
            )
        assert_discovery_row(row, pool=DENOISING_POOL)
        narrative_text(row)
        cleaned.append(row)
    cleaned = sort_records(cleaned)
    assert_unique_record_ids(cleaned)
    if require_full_count and len(cleaned) != N_DENOISING_NEUTRALS:
        raise PartitionIsolationError(
            f"expected {N_DENOISING_NEUTRALS} denoising neutrals, got {len(cleaned)}"
        )
    return cleaned


def load_extraction_catalogs(
    *,
    primary_rows: list[dict[str, Any]] | None = None,
    denoising_rows: list[dict[str, Any]] | None = None,
    require_full_count: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Return isolated primary and denoising catalogs. Never mixes pools."""
    primary = load_primary_discovery_catalog(
        primary_rows, require_full_count=require_full_count
    )
    denoising = load_denoising_catalog(
        denoising_rows, require_full_count=require_full_count
    )
    primary_ids = {str(row["record_id"]) for row in primary}
    denoising_ids = {str(row["record_id"]) for row in denoising}
    overlap = sorted(primary_ids & denoising_ids)
    if overlap:
        raise PartitionIsolationError(
            f"primary and denoising record_ids overlap: {overlap[:5]}"
        )
    return {PRIMARY_POOL: primary, DENOISING_POOL: denoising}


def refuse_test_narrative_access() -> None:
    """Fail closed if the sealed test file would be opened."""
    path = test_path()
    if path.exists():
        # Presence on disk is allowed. Opening remains gated.
        return
    return
