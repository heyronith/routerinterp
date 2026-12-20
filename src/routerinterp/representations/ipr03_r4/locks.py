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
    """Require the committed external digest pin.

    The methodology lock fixes the lexical-ensemble recipe. The hash of the
    ensemble actually produced by analysis belongs in the empirical artifact
    lock, so the methodology lock does not require a precomputed ensemble hash.
    A placeholder hash that is present is still refused.
    """
    if not Path(path).is_file():
        raise PreflightError(f"methodology lock missing: {path}")
    lock = json.loads(Path(path).read_text(encoding="utf-8"))
    lexical = (
        (lock.get("ac3_2_magnitude_rule") or {})
        .get("ensembles", {})
        .get("lexical_control", {})
    )
    if (
        "ensemble_sha256" in lexical
        and lexical.get("ensemble_sha256") in PLACEHOLDER_HASHES
    ):
        raise PreflightError(
            "methodology lock has placeholder ensemble hash: "
            f"{lexical.get('ensemble_sha256')!r}"
        )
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
    lexical_ensemble_sha256: str | None = None,
    commit_pin: bool = False,
) -> dict[str, Any]:
    if (
        lexical_ensemble_sha256 in PLACEHOLDER_HASHES
        and lexical_ensemble_sha256 is not None
    ):
        raise PreflightError("refusing placeholder lexical ensemble hash in lock")
    lock = build_fn2_lock(lexical_ensemble_sha256=lexical_ensemble_sha256)
    if lexical_ensemble_sha256 is None:
        lexical = lock["ac3_2_magnitude_rule"]["ensembles"]["lexical_control"]
        lexical.pop("ensemble_sha256", None)
        lexical["ensemble_hash_binding"] = "empirical_artifact_lock"
        body = {k: v for k, v in lock.items() if k != "lock_sha256"}
        lock["lock_sha256"] = body_digest(body)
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
    ensembles = {}
    for key, value in (lexical_ensembles or {}).items():
        digest = (value or {}).get("ensemble_sha256")
        if digest in PLACEHOLDER_HASHES or digest is None:
            raise PreflightError(
                f"artifact lock requires actual ensemble hash for {key}: {digest!r}"
            )
        ensembles[key] = {
            "ensemble_sha256": digest,
            "n": (value or {}).get("n") or (value or {}).get("n_directions"),
        }
    if (
        natural_contrast_summaries
        and natural_contrast_summaries.get("caller_supplied_summaries_accepted") is True
    ):
        raise PreflightError("artifact lock refuses caller-supplied natural contrasts")
    body = {
        "kind": "ipr03_r4_artifact_lock",
        "methodology_lock_sha256": methodology_lock_sha256,
        "directions": direction_exports.get("directions") or {},
        "orthogonal_target": direction_exports.get("orthogonal_target"),
        "lexical_ensembles": ensembles,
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
