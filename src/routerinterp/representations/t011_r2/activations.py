"""Strict recurrence activation stacking from T010 Path-C artifacts.

Never duplicates, fabricates, or substitutes missing iterations.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from routerinterp.representations.spec import MODEL_DIM, N_RECURRENCES
from routerinterp.representations.t011_r2.spec import N_ITERATIONS, REQUIRED_MODEL_DIM


class ActivationSchemaError(ValueError):
    """Raised when capture activations are incomplete or malformed."""


def stack_capture_iterations(capture: dict[str, Any]) -> np.ndarray:
    """Build ``(8, 1536)`` from ``capture.iterations[].last_token_values``.

    Requires exactly eight distinct recurrent iterations with finite vectors of
    dimension 1536. Missing, duplicate, or wrong-shaped iterations raise.
    """
    if not isinstance(capture, dict):
        raise ActivationSchemaError("capture payload must be a dict")
    iterations = capture.get("iterations")
    if not isinstance(iterations, list):
        raise ActivationSchemaError("capture.iterations must be a list")
    if len(iterations) != N_RECURRENCES:
        raise ActivationSchemaError(
            f"expected {N_RECURRENCES} recurrence activations, got {len(iterations)}"
        )
    matrix = np.full((N_ITERATIONS, REQUIRED_MODEL_DIM), np.nan, dtype=np.float64)
    seen: set[int] = set()
    for item in iterations:
        if not isinstance(item, dict):
            raise ActivationSchemaError("iteration entry must be a dict")
        if "recurrent_iteration" not in item:
            raise ActivationSchemaError("recurrent_iteration missing")
        iteration = int(item["recurrent_iteration"])
        if iteration < 0 or iteration >= N_ITERATIONS:
            raise ActivationSchemaError(f"iteration index out of range: {iteration}")
        if iteration in seen:
            raise ActivationSchemaError(f"duplicate recurrent_iteration {iteration}")
        seen.add(iteration)
        if "last_token_values" not in item:
            raise ActivationSchemaError(
                f"last_token_values missing for iteration {iteration}"
            )
        values = np.asarray(item["last_token_values"], dtype=np.float64)
        if values.shape != (REQUIRED_MODEL_DIM,):
            raise ActivationSchemaError(
                f"activation dimension mismatch at iteration {iteration}: "
                f"expected {(REQUIRED_MODEL_DIM,)}, got {values.shape}"
            )
        if not np.isfinite(values).all():
            raise ActivationSchemaError(
                f"non-finite activations at iteration {iteration}"
            )
        matrix[iteration] = values
    if seen != set(range(N_ITERATIONS)):
        missing = sorted(set(range(N_ITERATIONS)) - seen)
        raise ActivationSchemaError(f"missing recurrent iterations: {missing}")
    if not np.isfinite(matrix).all():
        raise ActivationSchemaError("stacked activations contain non-finite values")
    return matrix


def activations_from_extract_artifact(artifact: dict[str, Any]) -> np.ndarray:
    """Extract genuine ``(8, 1536)`` activations from an ``extract_one`` artifact."""
    if "activations_by_iteration" in artifact or "activation" in artifact:
        raise ActivationSchemaError(
            "refusing fabricated top-level activation fields; "
            "require capture.iterations[].last_token_values"
        )
    if "capture" not in artifact:
        raise ActivationSchemaError("extract artifact missing capture")
    return stack_capture_iterations(artifact["capture"])


def assert_activation_tensor(
    array: np.ndarray,
    *,
    record_id: str | None = None,
) -> np.ndarray:
    arr = np.asarray(array, dtype=np.float64)
    label = f" for {record_id}" if record_id else ""
    if arr.shape != (N_ITERATIONS, REQUIRED_MODEL_DIM):
        raise ActivationSchemaError(
            f"activation shape{label} must be "
            f"{(N_ITERATIONS, REQUIRED_MODEL_DIM)}, got {arr.shape}"
        )
    if not np.isfinite(arr).all():
        raise ActivationSchemaError(f"non-finite activations{label}")
    return arr


def assert_geometry_pins() -> dict[str, int]:
    if N_ITERATIONS != N_RECURRENCES:
        raise ActivationSchemaError("N_ITERATIONS must equal N_RECURRENCES")
    if REQUIRED_MODEL_DIM != MODEL_DIM:
        raise ActivationSchemaError("REQUIRED_MODEL_DIM must equal MODEL_DIM")
    return {"n_iterations": N_ITERATIONS, "model_dim": REQUIRED_MODEL_DIM}
