"""Dual F-N2 locks: methodology (pre-analysis) then artifact (post-freeze)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r1.fn2_lock import (
    build_fn2_lock,
    write_fn2_lock,
)
from routerinterp.representations.ipr03_r2.fn2_ops import (
    PLACEHOLDER_HASHES,
    body_digest,
)
from routerinterp.representations.ipr03_r2.spec import TOKEN_POLICY
from routerinterp.representations.ipr03_r4 import pins as r4_pins


def enforce_methodology_lock(
    path: Path,
    *,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Refuse placeholder ensembles; require committed external digest pin."""
    if not Path(path).is_file():
        raise PreflightError(f"methodology lock missing: {path}")
    lock = json.loads(Path(path).read_text(encoding="utf-8"))
    ens = (
        (lock.get("ac3_2_magnitude_rule") or {})
        .get("ensembles", {})
        .get("lexical_control", {})
        .get("ensemble_sha256")
    )
    if ens in PLACEHOLDER_HASHES or ens is None:
        raise PreflightError(f"methodology lock has placeholder ensemble hash: {ens!r}")
    digest = body_digest(lock)
    stored = str(lock.get("lock_sha256") or "")
    if digest != stored:
        raise PreflightError(
            f"methodology lock self-hash mismatch: stored={stored} computed={digest}"
        )
    expected = expected_sha256 or r4_pins.METHODOLOGY_LOCK_EXPECTED_SHA256
    if expected is None:
        expected = r4_pins.load_methodology_lock_expected_sha256()
    if expected is None:
        # Tests / execute_prep may pin via fn2_ops module attribute
        from routerinterp.representations.ipr03_r2 import fn2_ops as _fn2

        expected = getattr(_fn2, "METHODOLOGY_LOCK_EXPECTED_SHA256", None)
    if expected is None:
        raise PreflightError(
            "methodology lock requires committed external digest pin "
            "(ipr03_r4/methodology_lock_expected_sha256.txt)"
        )
    if digest != expected:
        raise PreflightError(
            "methodology lock external digest mismatch: "
            f"expected={expected} got={digest}"
        )
    policy = (lock.get("ac3_1_token_policy") or {}).get("policy")
    if policy != TOKEN_POLICY:
        raise PreflightError(f"token policy mismatch: {policy}")
    return {"ok": True, "lock_sha256": digest, "external_pin_ok": True, "lock": lock}


def write_methodology_lock(
    path: Path,
    *,
    lexical_ensemble_sha256: str,
    commit_pin: bool = False,
) -> dict[str, Any]:
    if lexical_ensemble_sha256 in PLACEHOLDER_HASHES:
        raise PreflightError("refusing placeholder lexical ensemble hash in lock")
    lock = build_fn2_lock(lexical_ensemble_sha256=lexical_ensemble_sha256)
    write_fn2_lock(path, lock)
    digest = body_digest(lock)
    if commit_pin:
        r4_pins.write_methodology_lock_expected_sha256(digest)
        r4_pins.METHODOLOGY_LOCK_EXPECTED_SHA256 = digest
    return {
        "ok": True,
        "path": str(path),
        "methodology_lock_sha256": digest,
        "lock": lock,
        "pin_committed": commit_pin,
    }


def build_artifact_lock(
    *,
    methodology_lock_sha256: str,
    direction_exports: dict[str, Any],
    lexical_ensembles: dict[str, Any],
    natural_contrast_summaries: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Post-analysis artifact lock: directions, ensembles, natural contrasts."""
    body = {
        "kind": "ipr03_r4_artifact_lock",
        "methodology_lock_sha256": methodology_lock_sha256,
        "directions": direction_exports.get("directions") or {},
        "orthogonal_target": direction_exports.get("orthogonal_target"),
        "lexical_ensembles": {
            k: {
                "ensemble_sha256": (v or {}).get("ensemble_sha256"),
                "n": (v or {}).get("n") or (v or {}).get("n_directions"),
            }
            for k, v in (lexical_ensembles or {}).items()
        },
        "natural_contrasts": natural_contrast_summaries or {},
    }
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode()).hexdigest()
    return {**body, "artifact_lock_sha256": digest}


def write_artifact_lock(path: Path, lock: dict[str, Any]) -> dict[str, Any]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "ok": True,
        "path": str(path),
        "artifact_lock_sha256": lock["artifact_lock_sha256"],
    }
