"""H1 routing measurements on the locked 8–10 window."""

from __future__ import annotations

from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_a.spec import (
    ISOTROPIC_SENSITIVITY_TVD,
    MEASUREMENT_ITERATION,
    N_EXPERTS,
    ROUTING_MEASUREMENT_LAYERS,
)
from routerinterp.representations.ipr03_integration.natural import pair_routing_tvd
from routerinterp.representations.ipr03_r4.engineering_model import (
    dense_routing_profile,
)


def measurement_layers_for(model: Any) -> tuple[int, ...]:
    from routerinterp.instrumentation.geometry import (
        assert_intervention_window,
        is_cpu_fixture_model,
    )

    if is_cpu_fixture_model(model):
        window = assert_intervention_window(model, intervention_iteration=0)
        return tuple(int(x) for x in window["primary_measurement_layers"])
    return ROUTING_MEASUREMENT_LAYERS


def clamp_layers_for(model: Any) -> list[int]:
    return list(range(int(model.cfg.loop_start_layer), int(model.cfg.loop_end_layer)))


def routing_profile(
    record: Any,
    *,
    token_position: int,
    layers: tuple[int, ...],
    n_experts: int,
    iteration: int = MEASUREMENT_ITERATION,
) -> np.ndarray:
    return dense_routing_profile(
        record.routing,
        iteration=iteration,
        layers=layers,
        token_position=token_position,
        n_experts=n_experts,
    )


def window_tvd(profile_a: np.ndarray, profile_b: np.ndarray) -> float:
    return pair_routing_tvd(np.asarray(profile_a) - np.asarray(profile_b))


def signed_shift(profile_a: np.ndarray, profile_b: np.ndarray) -> list[list[float]]:
    return (np.asarray(profile_b) - np.asarray(profile_a)).tolist()


def expert_selection_changes(
    profile_a: np.ndarray, profile_b: np.ndarray
) -> dict[str, Any]:
    a = np.asarray(profile_a, dtype=np.float64)
    b = np.asarray(profile_b, dtype=np.float64)
    changed = []
    for layer in range(a.shape[0]):
        top_a = int(np.argmax(a[layer]))
        top_b = int(np.argmax(b[layer]))
        changed.append(top_a != top_b)
    return {
        "n_layers_with_top_expert_change": int(sum(changed)),
        "layer_top_expert_changed": changed,
    }


def classify_isotropic_sensitivity(isotropic_mean_tvd: float) -> dict[str, Any]:
    insensitive = float(isotropic_mean_tvd) < ISOTROPIC_SENSITIVITY_TVD
    return {
        "threshold_tvd": ISOTROPIC_SENSITIVITY_TVD,
        "isotropic_mean_tvd": float(isotropic_mean_tvd),
        "instrument_insensitive": insensitive,
        "routing_null_classification": (
            "instrument-insensitive" if insensitive else "instrument-sensitive"
        ),
    }


def require_complete_window(profile: np.ndarray, *, n_experts: int = N_EXPERTS) -> None:
    array = np.asarray(profile, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != n_experts:
        raise PreflightError("routing window is missing experts or layers")
    if not np.isfinite(array).all():
        raise PreflightError("routing window contains non-finite expert weights")
