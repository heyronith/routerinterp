"""Post-run extraction artifact completeness and alignment checks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from routerinterp.representations.artifacts import (
    aligned_last_token_index,
    read_json,
    sha256_file,
    verify_record_artifact,
)
from routerinterp.representations.capture import assert_finite_values
from routerinterp.representations.errors import ExtractionError
from routerinterp.representations.spec import DENOISING_POOL, PRIMARY_POOL


def _load_pool_artifacts(
    directory: Path,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        raise ExtractionError(f"missing manifest under {directory}")
    manifest = read_json(manifest_path)
    record_ids = list(manifest.get("record_ids") or [])
    if record_ids != sorted(record_ids):
        raise ExtractionError("manifest record_ids are not sorted")
    artifacts: dict[str, dict[str, Any]] = {}
    for record_id in record_ids:
        path = directory / f"{record_id}.json"
        digest = manifest.get("artifact_sha256", {}).get(record_id)
        if not digest:
            raise ExtractionError(f"manifest missing SHA-256 for {record_id}")
        verify_record_artifact(path, expected_sha256=str(digest))
        if sha256_file(path) != digest:
            raise ExtractionError(f"SHA-256 drift for {record_id}")
        payload = read_json(path)
        if payload.get("record_id") != record_id:
            raise ExtractionError("artifact record_id is not aligned")
        artifacts[str(record_id)] = payload
    if set(artifacts) != set(record_ids):
        raise ExtractionError("artifact files are not aligned to manifest ids")
    return manifest, artifacts


def _assert_finite_artifact(payload: dict[str, Any]) -> None:
    iterations = payload.get("capture", {}).get("iterations") or []
    if not iterations:
        raise ExtractionError(
            f"{payload.get('record_id')!r} is missing captured iterations"
        )
    for row in iterations:
        values = list(row.get("last_token_values") or [])
        assert_finite_values(
            values,
            context=f"{payload.get('record_id')} iteration "
            f"{row.get('recurrent_iteration')}",
        )


def verify_pool_artifacts(
    directory: Path,
    *,
    pool: str,
    expected_record_ids: list[str] | None = None,
) -> dict[str, Any]:
    manifest, artifacts = _load_pool_artifacts(directory)
    if manifest.get("pool") != pool:
        raise ExtractionError(
            f"manifest pool {manifest.get('pool')!r} != {pool!r}"
        )
    record_ids = list(manifest["record_ids"])
    if expected_record_ids is not None:
        expected = sorted(expected_record_ids)
        if record_ids != expected:
            raise ExtractionError(
                f"{pool} record_ids {record_ids} != expected {expected}"
            )
    for payload in artifacts.values():
        if payload.get("pool") != pool:
            raise ExtractionError("artifact pool is not aligned")
        if payload.get("partition") != "discovery":
            raise ExtractionError("artifact partition is not discovery")
        _assert_finite_artifact(payload)
        if payload.get("direction_estimated") is not False:
            raise ExtractionError("extraction artifacts must not estimate directions")
    if record_ids:
        stacked = aligned_last_token_index(manifest, artifacts, iteration=0)
        if len(stacked) != len(record_ids):
            raise ExtractionError("stacked representations are not record-aligned")
    identity = manifest.get("identity") or {}
    return {
        "ok": True,
        "pool": pool,
        "n_records": len(record_ids),
        "record_ids": record_ids,
        "finite": True,
        "aligned": True,
        "complete": True,
        "identity": identity,
        "manifest_sha256": manifest.get("manifest_sha256"),
        "artifact_sha256": dict(manifest.get("artifact_sha256") or {}),
    }


def verify_extraction_output(
    root: Path,
    *,
    expected_primary_ids: list[str] | None = None,
    expected_denoising_ids: list[str] | None = None,
) -> dict[str, Any]:
    primary = verify_pool_artifacts(
        root / PRIMARY_POOL,
        pool=PRIMARY_POOL,
        expected_record_ids=expected_primary_ids,
    )
    denoising = verify_pool_artifacts(
        root / DENOISING_POOL,
        pool=DENOISING_POOL,
        expected_record_ids=expected_denoising_ids,
    )
    overlap = sorted(set(primary["record_ids"]) & set(denoising["record_ids"]))
    if overlap:
        raise ExtractionError(f"primary/denoising record_ids overlap: {overlap}")
    return {
        "ok": True,
        "complete": True,
        "finite": True,
        "aligned": True,
        "pools_isolated": True,
        "direction_estimated": False,
        PRIMARY_POOL: primary,
        DENOISING_POOL: denoising,
    }


def verify_reproducibility(root_a: Path, root_b: Path) -> dict[str, Any]:
    left = verify_extraction_output(root_a)
    right = verify_extraction_output(root_b)
    hashes_a = {
        PRIMARY_POOL: left[PRIMARY_POOL]["artifact_sha256"],
        DENOISING_POOL: left[DENOISING_POOL]["artifact_sha256"],
    }
    hashes_b = {
        PRIMARY_POOL: right[PRIMARY_POOL]["artifact_sha256"],
        DENOISING_POOL: right[DENOISING_POOL]["artifact_sha256"],
    }
    if hashes_a != hashes_b:
        raise ExtractionError("independent extraction hashes are not reproducible")
    return {"ok": True, "reproducible": True, "artifact_sha256": hashes_a}
