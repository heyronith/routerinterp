"""Verify local metadata fixtures against the pinned artifact manifest."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from routerinterp.models.manifest import ManifestError, sha256_file


def verify_fixture_metadata_hashes(
    fixture_dir: str | Path,
    *,
    manifest_name: str = "artifact_manifest.json",
) -> dict[str, Any]:
    """Hash every fixture file listed in the manifest that is present locally.

    Weight shards and omitted large files (e.g. ``tokenizer.json``) are reported
    as ``skipped_absent`` — not silently treated as verified.
    """
    root = Path(fixture_dir)
    manifest_path = root / manifest_name
    if not manifest_path.is_file():
        raise ManifestError(f"missing {manifest_name} under {root}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files")
    if not isinstance(files, list):
        raise ManifestError("manifest files must be a list")
    verified: list[str] = []
    skipped_absent: list[str] = []
    mismatches: list[dict[str, Any]] = []
    for entry in files:
        if not isinstance(entry, dict):
            raise ManifestError("invalid manifest file entry")
        rel = entry["path"]
        expected_sha = entry["sha256"]
        expected_size = entry["size_bytes"]
        path = root / rel
        if not path.is_file():
            skipped_absent.append(rel)
            continue
        size = path.stat().st_size
        digest = sha256_file(path)
        if size != expected_size or digest != expected_sha:
            mismatches.append(
                {
                    "path": rel,
                    "size": size,
                    "expected_size": expected_size,
                    "sha256": digest,
                    "expected_sha256": expected_sha,
                }
            )
            continue
        verified.append(rel)
    if mismatches:
        raise ManifestError(f"fixture hash mismatch: {mismatches}")
    return {
        "manifest_sha256": manifest.get("manifest_sha256"),
        "verified": verified,
        "skipped_absent": skipped_absent,
        "mismatch_count": 0,
    }
