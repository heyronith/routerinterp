"""F-N3 replay fidelity: mechanical integrity versus scientific correspondence."""

from __future__ import annotations

from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_a.routing import window_tvd
from routerinterp.representations.ipr03_a.spec import CLAMP_MODE

SCIENTIFIC_REPLAY_CRITERIA = {
    "mechanical_integrity_required": True,
    "state_correspondence": "cosine of D-A onto B-A at the iteration-2 readout state",
    "readout_correspondence": "sign agreement of readout D-A with readout B-A",
    "control_relative": (
        "treatment correspondence is compared with matched-control correspondence"
    ),
    "confirmatory_replay_pass_claimed": False,
    "mechanical_is_not_scientific_correspondence": True,
}


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    va = np.asarray(a, dtype=np.float64).reshape(-1)
    vb = np.asarray(b, dtype=np.float64).reshape(-1)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def declared_window_keys(
    *,
    intervention_iteration: int,
    loop_times: int,
    clamp_layers: list[int],
) -> list[tuple[str, int, int]]:
    keys: list[tuple[str, int, int]] = []
    for iteration in range(int(intervention_iteration) + 1, int(loop_times)):
        for layer in clamp_layers:
            keys.append(("recurrent", int(iteration), int(layer)))
    return keys


def full_window_mechanical_integrity(
    *,
    observed_c: dict[Any, Any],
    source_a: dict[Any, Any],
    observed_d: dict[Any, Any],
    source_b: dict[Any, Any],
    intervention_iteration: int,
    loop_times: int,
    clamp_layers: list[int],
) -> dict[str, Any]:
    from routerinterp.instrumentation.routing_override import (
        verify_targeted_route_reproduction,
    )

    keys = declared_window_keys(
        intervention_iteration=intervention_iteration,
        loop_times=loop_times,
        clamp_layers=clamp_layers,
    )
    clamp = verify_targeted_route_reproduction(
        observed=observed_c,
        source=source_a,
        targeted_keys=keys,  # type: ignore[arg-type]
        mode=CLAMP_MODE,  # type: ignore[arg-type]
    )
    replay = verify_targeted_route_reproduction(
        observed=observed_d,
        source=source_b,
        targeted_keys=keys,  # type: ignore[arg-type]
        mode=CLAMP_MODE,  # type: ignore[arg-type]
    )
    ok = bool(clamp.get("ok") and replay.get("ok"))
    if not ok:
        raise PreflightError("full declared-window clamp/replay integrity failed")
    return {
        "ok": True,
        "kind": "mechanical_replay_integrity",
        "window": "all_recurrent_core_layers_post_intervention",
        "n_declared_sites": len(keys),
        "condition_C_matches_condition_A": True,
        "condition_D_matches_condition_B": True,
        "clamp": {"ok": True, "n_sites": len(keys)},
        "replay": {"ok": True, "n_sites": len(keys)},
    }


def mechanical_replay_integrity(
    *,
    profile_a: np.ndarray,
    profile_b: np.ndarray,
    profile_c: np.ndarray,
    profile_d: np.ndarray,
) -> dict[str, Any]:
    c_matches_a = bool(np.array_equal(profile_c, profile_a))
    d_matches_b = bool(np.array_equal(profile_d, profile_b))
    return {
        "condition_C_matches_condition_A": c_matches_a,
        "condition_D_matches_condition_B": d_matches_b,
        "ok": c_matches_a and d_matches_b,
        "kind": "measurement_window_mechanical_integrity",
        "measurement_window_only": True,
    }


def scientific_replay_correspondence(
    *,
    profile_a: np.ndarray,
    profile_b: np.ndarray,
    profile_d: np.ndarray,
    readout_a: float,
    readout_b: float,
    readout_d: float,
    state_a: np.ndarray,
    state_b: np.ndarray,
    state_d: np.ndarray,
) -> dict[str, Any]:
    ba_tvd = window_tvd(profile_a, profile_b)
    da_tvd = window_tvd(profile_a, profile_d)
    readout_ba = float(readout_b) - float(readout_a)
    readout_da = float(readout_d) - float(readout_a)
    state_ba = np.asarray(state_b, dtype=np.float64) - np.asarray(
        state_a, dtype=np.float64
    )
    state_da = np.asarray(state_d, dtype=np.float64) - np.asarray(
        state_a, dtype=np.float64
    )
    return {
        "kind": "scientific_replay_correspondence",
        "criteria": dict(SCIENTIFIC_REPLAY_CRITERIA),
        "routing_tvd_B_minus_A": ba_tvd,
        "routing_tvd_D_minus_A": da_tvd,
        "readout_B_minus_A": readout_ba,
        "readout_D_minus_A": readout_da,
        "state_cosine_DA_onto_BA": _cosine(state_da, state_ba),
        "readout_sign_agreement": bool(
            np.sign(readout_da) == np.sign(readout_ba) or readout_ba == 0.0
        ),
        "not_mechanical_identity": True,
        "confirmatory_replay_pass_claimed": False,
    }
