"""Checkpoint artifact integrity checks.

Matches upstream xLLM Part 1 semantics from
``xllm.paper_part1.artifacts`` at the pinned xllm-loop commit:

``manifest_sha256`` is the SHA-256 of the canonical JSON encoding of the
manifest object **with the ``manifest_sha256`` field removed**, not the hash
of the raw ``artifact_manifest.json`` file bytes.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

ARTIFACT_MANIFEST = "artifact_manifest.json"
ARTIFACT_FORMAT = "xllm-native-bf16-safetensors"
SCHEMA_VERSION = 1
HASH_CHUNK_BYTES = 8 * 1024**2
_SHA256_RE = re.compile(r"[0-9a-f]{64}")

# Hub / HF cache noise allowed beside the closed artifact layout.
_ALLOWED_EXTRA_NAMES = frozenset({".gitattributes", ".cache"})


class ManifestError(ValueError):
    """Artifact integrity check failed."""


def canonical_json_bytes(value: object) -> bytes:
    encoded = json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return encoded.encode("utf-8")


def sha256_json(value: object) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def sha256_file(path: Path) -> str:
    if not path.is_file() or path.is_symlink():
        raise ManifestError(f"expected a regular non-symlink file: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def require_sha256(value: object, name: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ManifestError(f"{name} must be a lowercase SHA-256 digest")
    return value


def manifest_digest(manifest: Mapping[str, Any]) -> str:
    """Upstream ``_manifest_digest``: hash payload without ``manifest_sha256``."""
    payload = dict(manifest)
    payload.pop("manifest_sha256", None)
    return sha256_json(payload)


def read_manifest(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ManifestError(f"manifest must be a regular file: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ManifestError("artifact manifest is not valid JSON") from exc
    if not isinstance(data, dict):
        raise ManifestError("artifact manifest must be a JSON object")
    return data


def verify_manifest_identity(
    manifest: Mapping[str, Any],
    *,
    expected_manifest_sha256: str,
    expected_checkpoint_id: str | None = None,
) -> str:
    """Validate schema fields and the self-describing manifest digest."""
    expected = require_sha256(expected_manifest_sha256, "expected_manifest_sha256")
    digest = require_sha256(manifest.get("manifest_sha256"), "manifest_sha256")
    computed = manifest_digest(manifest)
    if digest != computed:
        raise ManifestError(
            "artifact manifest SHA-256 mismatch "
            "(manifest_sha256 is not the raw file hash)"
        )
    if digest != expected:
        raise ManifestError(
            f"manifest_sha256 {digest} does not match approved pin {expected}"
        )
    if (
        manifest.get("schema_version") != SCHEMA_VERSION
        or manifest.get("release") != "paper-part1"
        or manifest.get("format") != ARTIFACT_FORMAT
    ):
        raise ManifestError("unsupported Part 1 artifact manifest")
    source = manifest.get("source")
    if not isinstance(source, Mapping):
        raise ManifestError("artifact manifest source must be a mapping")
    checkpoint_id = source.get("checkpoint_id")
    if not isinstance(checkpoint_id, str) or not checkpoint_id:
        raise ManifestError("artifact manifest source.checkpoint_id is required")
    if expected_checkpoint_id is not None and checkpoint_id != expected_checkpoint_id:
        raise ManifestError(
            f"checkpoint_id {checkpoint_id!r} does not match "
            f"approved pin {expected_checkpoint_id!r}"
        )
    return digest


def _file_records(manifest: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise ManifestError("artifact manifest files must be a non-empty list")
    records: dict[str, dict[str, Any]] = {}
    for entry in files:
        if not isinstance(entry, Mapping):
            raise ManifestError("each manifest file record must be a mapping")
        relative = entry.get("path")
        size = entry.get("size_bytes")
        digest = entry.get("sha256")
        if not isinstance(relative, str) or not relative or relative.startswith("/"):
            raise ManifestError(f"invalid manifest file path: {relative!r}")
        if Path(relative).is_absolute() or ".." in Path(relative).parts:
            raise ManifestError(f"manifest path escapes artifact root: {relative}")
        if not isinstance(size, int) or size < 0:
            raise ManifestError(f"invalid size_bytes for {relative}")
        require_sha256(digest, f"sha256 for {relative}")
        if relative in records:
            raise ManifestError(f"duplicate manifest path: {relative}")
        records[relative] = {
            "path": relative,
            "size_bytes": size,
            "sha256": digest,
        }
    return records


def verify_artifact_directory(
    artifact_dir: str | Path,
    *,
    expected_manifest_sha256: str,
    expected_checkpoint_id: str | None = None,
    require_license: bool = True,
) -> dict[str, Any]:
    """Fail closed before any model load if integrity checks fail."""
    root = Path(artifact_dir)
    if root.is_symlink() or not root.is_dir():
        raise ManifestError(
            f"artifact directory must be a real directory, not a symlink: {root}"
        )

    manifest_path = root / ARTIFACT_MANIFEST
    manifest = read_manifest(manifest_path)
    verify_manifest_identity(
        manifest,
        expected_manifest_sha256=expected_manifest_sha256,
        expected_checkpoint_id=expected_checkpoint_id,
    )
    expected = _file_records(manifest)

    if require_license and "LICENSE" not in expected:
        raise ManifestError("artifact manifest must list LICENSE")
    if "tokenizer/tokenizer.json" not in expected and not any(
        path.startswith("tokenizer/") for path in expected
    ):
        raise ManifestError("artifact manifest must list tokenizer files")

    # Every listed file must exist with matching size and digest.
    for relative, record in expected.items():
        path = root / relative
        if path.is_symlink():
            raise ManifestError(f"artifact must not contain symlinks: {path}")
        if not path.is_file():
            raise ManifestError(f"missing manifest file: {relative}")
        size = path.stat().st_size
        if size != record["size_bytes"]:
            raise ManifestError(
                f"size mismatch for {relative}: found {size}, "
                f"expected {record['size_bytes']}"
            )
        digest = sha256_file(path)
        if digest != record["sha256"]:
            raise ManifestError(f"SHA-256 mismatch for {relative}")

    # No unexpected files outside the closed layout (allow HF download noise).
    # The manifest file itself is required but is not listed under ``files``.
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        top = relative.split("/", 1)[0]
        if relative in expected or relative == ARTIFACT_MANIFEST:
            continue
        if top in _ALLOWED_EXTRA_NAMES or relative in _ALLOWED_EXTRA_NAMES:
            continue
        raise ManifestError(f"unexpected file outside artifact manifest: {relative}")

    return dict(manifest)
