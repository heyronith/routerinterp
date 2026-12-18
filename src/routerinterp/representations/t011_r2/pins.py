"""Runtime identity verification against frozen T011-R2 extraction pins."""

from __future__ import annotations

from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.t011_r2.spec import EXTRACTION_PINS, HARDWARE_PINS

REQUIRED_RUNTIME_FIELDS = (
    "policy_id",
    "path_id",
    "hub_revision",
    "checkpoint_id",
    "checkpoint_hash",
    "tokenizer_revision",
    "tokenizer_json_sha256",
    "dtype",
    "gpu",
    "pinned_image_id",
    "torch_cuda_pin",
    "n_recurrences",
    "physical_layer",
    "batch_size",
    "special_token_policy",
)


def verify_runtime_identity(observed: dict[str, Any]) -> dict[str, Any]:
    """Reject runtime identity that does not match EXTRACTION_PINS / HARDWARE_PINS."""
    if not isinstance(observed, dict) or not observed:
        raise PreflightError("runtime identity is missing")
    mismatches: list[dict[str, Any]] = []
    missing: list[str] = []
    expected = {**EXTRACTION_PINS, **HARDWARE_PINS}
    for field in REQUIRED_RUNTIME_FIELDS:
        if field not in observed or observed[field] is None:
            missing.append(field)
            continue
        if str(observed[field]) != str(expected[field]):
            mismatches.append(
                {
                    "field": field,
                    "expected": expected[field],
                    "observed": observed[field],
                }
            )
    if missing:
        raise PreflightError(f"runtime identity missing fields: {missing}")
    if mismatches:
        raise PreflightError(f"runtime identity pin mismatch: {mismatches}")
    return {
        "ok": True,
        "verified_fields": list(REQUIRED_RUNTIME_FIELDS),
        "pins": {k: expected[k] for k in REQUIRED_RUNTIME_FIELDS},
    }


def expected_runtime_identity() -> dict[str, Any]:
    return {field: EXTRACTION_PINS[field] for field in REQUIRED_RUNTIME_FIELDS}
