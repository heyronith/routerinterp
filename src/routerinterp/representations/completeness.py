"""Post-run extraction artifact completeness and alignment checks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from routerinterp.representations.artifacts import (
    aligned_last_token_index,
    canonical_json_bytes,
    read_json,
    sha256_bytes,
    sha256_file,
    verify_record_artifact,
)
from routerinterp.representations.capture import assert_finite_values
from routerinterp.representations.errors import ExtractionError
from routerinterp.representations.spec import (
    DENOISING_POOL,
    END_OF_CORE_PHYSICAL_LAYER,
    MODEL_DIM,
    N_RECURRENCES,
    PRIMARY_POOL,
)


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
    unsigned = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    expected_manifest = sha256_bytes(canonical_json_bytes(unsigned))
    if manifest.get("manifest_sha256") != expected_manifest:
        raise ExtractionError("manifest checksum mismatch")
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


def _expected_geometry(
    identity: dict[str, Any],
    artifacts: dict[str, dict[str, Any]],
) -> tuple[int, int]:
    runtime_mode = str(identity.get("runtime_mode") or "")
    if runtime_mode == "pretrained_path_c":
        return N_RECURRENCES, MODEL_DIM
    if not artifacts:
        raise ExtractionError("cannot infer fixture geometry from empty artifacts")
    sample = next(iter(artifacts.values()))
    capture = sample.get("capture") or {}
    n_iterations = int(capture.get("n_iterations") or 0)
    if n_iterations <= 0:
        raise ExtractionError("fixture capture is missing iteration count")
    first = (capture.get("iterations") or [{}])[0]
    model_dim = int(first.get("model_dim") or len(first.get("last_token_values") or []))
    if model_dim <= 0:
        raise ExtractionError("fixture capture is missing model dimension")
    return n_iterations, model_dim


def _assert_capture_geometry(
    payload: dict[str, Any],
    *,
    n_iterations: int,
    model_dim: int,
) -> None:
    capture = payload.get("capture") or {}
    iterations = list(capture.get("iterations") or [])
    if int(capture.get("n_iterations") or 0) != n_iterations:
        raise ExtractionError(
            f"{payload.get('record_id')!r} n_iterations "
            f"{capture.get('n_iterations')!r} != {n_iterations}"
        )
    if len(iterations) != n_iterations:
        raise ExtractionError(
            f"{payload.get('record_id')!r} captured {len(iterations)} "
            f"iterations, expected {n_iterations}"
        )
    observed = [int(row.get("recurrent_iteration")) for row in iterations]
    if observed != list(range(n_iterations)):
        raise ExtractionError(
            f"{payload.get('record_id')!r} iterations {observed} "
            f"!= {list(range(n_iterations))}"
        )
    for row in iterations:
        values = list(row.get("last_token_values") or [])
        if int(row.get("model_dim") or 0) != model_dim or len(values) != model_dim:
            raise ExtractionError(
                f"{payload.get('record_id')!r} iteration "
                f"{row.get('recurrent_iteration')} dim "
                f"{row.get('model_dim')!r}/{len(values)} != {model_dim}"
            )
        assert_finite_values(
            values,
            context=f"{payload.get('record_id')} iteration "
            f"{row.get('recurrent_iteration')}",
        )
        token_index = row.get("token_index")
        n_tokens = payload.get("n_tokens")
        last_token_index = payload.get("last_token_index")
        if last_token_index is not None and n_tokens is not None:
            if int(last_token_index) != int(n_tokens) - 1:
                raise ExtractionError("last-token index is not aligned to n_tokens")
            if token_index is not None and int(token_index) != int(last_token_index):
                raise ExtractionError("iteration token_index is not last-token aligned")
        metadata = payload.get("token_metadata") or {}
        if metadata and n_tokens is not None:
            if int(metadata.get("n_tokens") or 0) != int(n_tokens):
                raise ExtractionError("token_metadata n_tokens is not aligned")
            if int(metadata.get("last_token_index") or -1) != int(
                last_token_index if last_token_index is not None else n_tokens - 1
            ):
                raise ExtractionError("token_metadata last_token_index is not aligned")


def _assert_pretrained_geometry(payload: dict[str, Any]) -> None:
    capture = payload.get("capture") or {}
    geometry = capture.get("geometry") or {}
    if geometry.get("ok") is not True:
        raise ExtractionError("pretrained capture geometry is not verified")
    if int(geometry.get("physical_layer") or 0) != END_OF_CORE_PHYSICAL_LAYER:
        raise ExtractionError("pretrained physical end-of-core layer is not 19")
    if geometry.get("pre_reinjection_aligned") is not True:
        raise ExtractionError("pretrained pre-reinjection alignment failed")
    if int(geometry.get("model_dim") or 0) != MODEL_DIM:
        raise ExtractionError("pretrained geometry model_dim is not 1536")
    if int(geometry.get("loop_times") or 0) != N_RECURRENCES:
        raise ExtractionError("pretrained geometry does not cover eight recurrences")
    for row in capture.get("iterations") or []:
        if int(row.get("physical_layer") or 0) != END_OF_CORE_PHYSICAL_LAYER:
            raise ExtractionError("pretrained iteration physical_layer is not 19")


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
    identity = manifest.get("identity") or {}
    n_iterations, model_dim = _expected_geometry(identity, artifacts)
    for payload in artifacts.values():
        if payload.get("pool") != pool:
            raise ExtractionError("artifact pool is not aligned")
        if payload.get("partition") != "discovery":
            raise ExtractionError("artifact partition is not discovery")
        _assert_capture_geometry(
            payload, n_iterations=n_iterations, model_dim=model_dim
        )
        if str(identity.get("runtime_mode") or "") == "pretrained_path_c":
            _assert_pretrained_geometry(payload)
        if payload.get("direction_estimated") is not False:
            raise ExtractionError("extraction artifacts must not estimate directions")
    if record_ids:
        for iteration in range(n_iterations):
            stacked = aligned_last_token_index(
                manifest, artifacts, iteration=iteration
            )
            if len(stacked) != len(record_ids):
                raise ExtractionError(
                    "stacked representations are not record-aligned"
                )
            for vector in stacked:
                if len(vector) != model_dim:
                    raise ExtractionError(
                        f"iteration {iteration} stacked dim "
                        f"{len(vector)} != {model_dim}"
                    )
    return {
        "ok": True,
        "pool": pool,
        "n_records": len(record_ids),
        "record_ids": record_ids,
        "finite": True,
        "aligned": True,
        "complete": True,
        "n_iterations": n_iterations,
        "model_dim": model_dim,
        "manifest_checksum_verified": True,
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
        "n_iterations": primary["n_iterations"],
        "model_dim": primary["model_dim"],
        "manifest_checksum_verified": True,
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
