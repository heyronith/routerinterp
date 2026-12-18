"""Runtime identity verification against frozen T011-R2 extraction pins.

Expected metadata alone is insufficient: remote workers must verify
*observed* load provenance against the same pins.
"""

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

# Map observed remote load_meta / torch properties onto pin field names.
OBSERVED_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "checkpoint_hash": ("checkpoint_hash", "manifest_sha256"),
    "checkpoint_id": ("checkpoint_id",),
    "hub_revision": ("hub_revision",),
    "tokenizer_json_sha256": ("tokenizer_json_sha256",),
    "tokenizer_revision": ("tokenizer_revision",),
    "dtype": ("dtype", "torch_dtype"),
    "gpu": ("gpu", "gpu_name"),
    "pinned_image_id": ("pinned_image_id", "image_id"),
    "torch_cuda_pin": ("torch_cuda_pin", "torch_version_cuda"),
    "policy_id": ("policy_id",),
    "path_id": ("path_id",),
    "n_recurrences": ("n_recurrences", "loop_times"),
    "physical_layer": ("physical_layer",),
    "batch_size": ("batch_size",),
    "special_token_policy": ("special_token_policy",),
}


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
        "source": "expected_or_declared_identity",
    }


def expected_runtime_identity() -> dict[str, Any]:
    return {field: EXTRACTION_PINS[field] for field in REQUIRED_RUNTIME_FIELDS}


def _lookup_observed(observed: dict[str, Any], field: str) -> Any:
    for alias in OBSERVED_FIELD_ALIASES.get(field, (field,)):
        if alias in observed and observed[alias] is not None:
            return observed[alias]
    return None


def verify_observed_runtime_properties(
    observed: dict[str, Any],
    *,
    require_fields: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Verify *observed* remote/runtime properties against pins.

    Unlike :func:`verify_runtime_identity`, this accepts load_meta / worker
    observation dictionaries that use alternate key names and refuses when
    observed values disagree with EXTRACTION_PINS.
    """
    if not isinstance(observed, dict) or not observed:
        raise PreflightError("observed runtime properties are missing")
    fields = require_fields or (
        "checkpoint_hash",
        "checkpoint_id",
        "hub_revision",
        "tokenizer_json_sha256",
        "dtype",
        "policy_id",
        "n_recurrences",
        "batch_size",
        "special_token_policy",
    )
    expected = {**EXTRACTION_PINS, **HARDWARE_PINS}
    mismatches: list[dict[str, Any]] = []
    missing: list[str] = []
    verified: dict[str, Any] = {}
    for field in fields:
        value = _lookup_observed(observed, field)
        if value is None:
            missing.append(field)
            continue
        # Normalize dtype strings like torch.bfloat16.
        observed_str = str(value).replace("torch.", "")
        expected_str = str(expected[field]).replace("torch.", "")
        if observed_str != expected_str:
            mismatches.append(
                {
                    "field": field,
                    "expected": expected[field],
                    "observed": value,
                }
            )
        else:
            verified[field] = expected[field]
    if missing:
        raise PreflightError(
            f"observed runtime properties missing fields: {missing}"
        )
    if mismatches:
        raise PreflightError(
            f"observed runtime property mismatch: {mismatches}"
        )
    return {
        "ok": True,
        "verified_fields": list(verified),
        "pins": verified,
        "source": "observed_remote_properties",
    }
