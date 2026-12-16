"""Deterministic artifact serialization, SHA-256 verification, resume."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from routerinterp.representations.errors import ExtractionError

CHECKPOINT_NAME = "checkpoint.json"
MANIFEST_NAME = "manifest.json"


def canonical_json_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        + "\n"
    ).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write via a sibling temp file and replace the destination atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    if tmp.exists():
        raise ExtractionError(f"temporary artifact remained after replace: {tmp}")


def write_canonical_json(path: Path, payload: Any) -> str:
    data = canonical_json_bytes(payload)
    atomic_write_bytes(path, data)
    digest = sha256_file(path)
    if digest != sha256_bytes(data):
        raise ExtractionError(f"atomic write hash mismatch for {path.name}")
    return digest


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def record_artifact_name(record_id: str) -> str:
    if not record_id or "/" in record_id or "\\" in record_id:
        raise ExtractionError(f"unsafe record_id {record_id!r}")
    return f"{record_id}.json"


def write_record_artifact(directory: Path, payload: dict[str, Any]) -> dict[str, str]:
    record_id = str(payload["record_id"])
    path = directory / record_artifact_name(record_id)
    digest = write_canonical_json(path, payload)
    return {"record_id": record_id, "path": path.name, "sha256": digest}


def verify_record_artifact(path: Path, *, expected_sha256: str | None = None) -> str:
    if not path.is_file():
        raise ExtractionError(f"missing artifact {path}")
    digest = sha256_file(path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ExtractionError(
            f"SHA-256 mismatch for {path.name}: {digest} != {expected_sha256}"
        )
    payload = read_json(path)
    rewritten = canonical_json_bytes(payload)
    if sha256_bytes(rewritten) != digest:
        raise ExtractionError(f"{path.name} is not canonical JSON")
    return digest


def empty_checkpoint(
    *, pool: str, identity: dict[str, Any] | None = None
) -> dict[str, Any]:
    return {
        "pool": pool,
        "completed": {},
        "terminated": False,
        "termination_reason": None,
        "identity": identity,
    }


def load_checkpoint(directory: Path, *, pool: str) -> dict[str, Any]:
    path = directory / CHECKPOINT_NAME
    if not path.is_file():
        return empty_checkpoint(pool=pool)
    payload = read_json(path)
    if payload.get("pool") != pool:
        raise ExtractionError(
            f"checkpoint pool {payload.get('pool')!r} != {pool!r}"
        )
    return payload


def write_checkpoint(directory: Path, payload: dict[str, Any]) -> str:
    return write_canonical_json(directory / CHECKPOINT_NAME, payload)


def resume_completed_ids(
    directory: Path,
    *,
    pool: str,
    identity: dict[str, Any],
) -> dict[str, str]:
    from routerinterp.representations.identity import assert_identity_match

    checkpoint = load_checkpoint(directory, pool=pool)
    if checkpoint.get("terminated"):
        raise ExtractionError(
            "checkpoint is terminated; resume requires an explicit reset"
        )
    if checkpoint.get("completed"):
        assert_identity_match(identity, checkpoint.get("identity"))
    completed = dict(checkpoint.get("completed") or {})
    verified: dict[str, str] = {}
    expected_hashes = dict(identity.get("record_text_hashes") or {})
    for record_id, digest in completed.items():
        path = directory / record_artifact_name(str(record_id))
        verify_record_artifact(path, expected_sha256=str(digest))
        payload = read_json(path)
        text_hash = payload.get("text_sha256")
        bound = expected_hashes.get(str(record_id))
        if bound is None or text_hash != bound:
            raise ExtractionError(
                f"resume text-hash mismatch for {record_id}"
            )
        verified[str(record_id)] = str(digest)
    return verified


def write_manifest(
    directory: Path,
    *,
    pool: str,
    record_ids: list[str],
    artifact_sha256: dict[str, str],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if list(record_ids) != sorted(record_ids):
        raise ExtractionError("manifest record_ids must be sorted")
    if set(record_ids) != set(artifact_sha256):
        raise ExtractionError("manifest record_ids are not aligned to artifacts")
    payload = {
        "pool": pool,
        "record_ids": list(record_ids),
        "n_records": len(record_ids),
        "artifact_sha256": {rid: artifact_sha256[rid] for rid in record_ids},
        "alignment": "index i corresponds to record_ids[i]",
        **(extra or {}),
    }
    unsigned = {k: v for k, v in payload.items() if k != "manifest_sha256"}
    payload["manifest_sha256"] = sha256_bytes(canonical_json_bytes(unsigned))
    write_canonical_json(directory / MANIFEST_NAME, payload)
    return payload


def aligned_last_token_index(
    manifest: dict[str, Any],
    artifacts: dict[str, dict[str, Any]],
    *,
    iteration: int,
) -> list[list[float]]:
    """Stack last-token vectors in manifest record_id order."""
    stacked: list[list[float]] = []
    for record_id in manifest["record_ids"]:
        payload = artifacts[record_id]
        if payload["record_id"] != record_id:
            raise ExtractionError("artifact record_id is not aligned to the manifest")
        iterations = payload["capture"]["iterations"]
        match = [row for row in iterations if row["recurrent_iteration"] == iteration]
        if len(match) != 1:
            raise ExtractionError(
                f"{record_id} missing unique iteration {iteration}"
            )
        stacked.append(list(match[0]["last_token_values"]))
    if len(stacked) != len(manifest["record_ids"]):
        raise ExtractionError("stacked representations are not record-aligned")
    return stacked
