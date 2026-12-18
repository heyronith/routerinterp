"""Activation integrity verification without scientific analysis (T011-R2-C)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.t011_r2.safeguards import activation_sha256
from routerinterp.representations.t011_r2.spec import (
    EXECUTION_SHA_T011_R2_B,
    PROPOSED_SESSION_A,
    PROPOSED_SESSION_B,
)


def verify_activation_integrity_against_manifest(
    *,
    activations_root: Path,
    retrieve_manifest: Path | dict[str, Any],
    expected_execution_sha: str = EXECUTION_SHA_T011_R2_B,
) -> dict[str, Any]:
    """Check local activations against committed retrieve hashes; no science stats."""
    activations_root = Path(activations_root)
    if isinstance(retrieve_manifest, Path):
        retrieve = json.loads(Path(retrieve_manifest).read_text(encoding="utf-8"))
    else:
        retrieve = dict(retrieve_manifest)
    if not retrieve.get("ok") or not retrieve.get("genuine_artifacts"):
        raise PreflightError("retrieve manifest is not genuine/ok")
    sessions_out: dict[str, Any] = {}
    all_ok = True
    for session_id in (PROPOSED_SESSION_A, PROPOSED_SESSION_B):
        session = (retrieve.get("sessions") or {}).get(session_id) or {}
        binding = ((session.get("integrity") or {}).get("binding") or {})
        expected_hashes = dict(binding.get("activation_hashes") or {})
        if len(expected_hashes) != 120:
            raise PreflightError(
                f"{session_id}: expected 120 activation hashes in manifest, "
                f"got {len(expected_hashes)}"
            )
        directory = activations_root / session_id
        if not directory.is_dir():
            raise PreflightError(f"missing activation directory: {directory}")
        mismatches: list[str] = []
        missing: list[str] = []
        matched = 0
        for record_id, expected in expected_hashes.items():
            path = directory / f"{record_id}.npy"
            if not path.is_file():
                missing.append(record_id)
                continue
            digest = activation_sha256(np.load(path))
            if digest != expected:
                mismatches.append(record_id)
            else:
                matched += 1
        exec_sha = binding.get("execution_sha") or (
            (session.get("integrity") or {}).get("execution_sha")
        )
        sha_ok = str(exec_sha) == str(expected_execution_sha)
        ok = (
            not mismatches
            and not missing
            and matched == 120
            and sha_ok
            and binding.get("extractor_kind") == "path_c_remote"
        )
        all_ok = all_ok and ok
        sessions_out[session_id] = {
            "ok": ok,
            "matched": matched,
            "n_expected": 120,
            "n_mismatches": len(mismatches),
            "n_missing": len(missing),
            "mismatches_sample": mismatches[:5],
            "missing_sample": missing[:5],
            "execution_sha_ok": sha_ok,
            "execution_sha": exec_sha,
            "extractor_kind": binding.get("extractor_kind"),
            "container_id": binding.get("container_id"),
            "model_init_id": binding.get("model_init_id"),
        }
    return {
        "ok": all_ok,
        "scientific_statistics_computed": False,
        "expected_execution_sha": expected_execution_sha,
        "activations_root": str(activations_root),
        "sessions": sessions_out,
    }
