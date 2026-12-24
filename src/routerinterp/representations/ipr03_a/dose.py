"""Outcome-independent dose lock from discovery and calibration states."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_a.spec import (
    CALIBRATION_CARRIED_ROOT,
    CANONICAL_DIRECTION_DIR,
    EXPECTED_DISCOVERY_SD,
    LOCKED_NATURAL_SD_MULTIPLIER,
    N_CALIBRATION_PROMPTS,
    NATURAL_RANGE_SD_CAP,
    REALIZED_COSINE_MIN,
    REALIZED_NORM_RATIO_MIN,
    T010_DISCOVERY_ROOT,
    TARGET_DIRECTION_ARRAY_SHA256,
    TARGET_DIRECTION_FILE_SHA256,
    TARGET_DIRECTION_NAME,
)
from routerinterp.representations.ipr03_r2.bf16_realization import (
    realized_bf16_perturbation,
)
from routerinterp.representations.ipr03_r5.canonical_directions import (
    array_sha256,
    sha256_file,
)


def load_target_direction(root: Path | None = None) -> np.ndarray:
    base = Path(root or repo_root())
    path = base / CANONICAL_DIRECTION_DIR / f"{TARGET_DIRECTION_NAME}.npy"
    meta_path = (
        base
        / CANONICAL_DIRECTION_DIR
        / ("desperation_versus_other_affect__iter_0_meta.json")
    )
    if sha256_file(path) != TARGET_DIRECTION_FILE_SHA256:
        raise PreflightError("target direction file hash differs from the pin")
    vector = np.load(path)
    if array_sha256(vector) != TARGET_DIRECTION_ARRAY_SHA256:
        raise PreflightError("target direction array hash differs from the pin")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("sha256") != TARGET_DIRECTION_ARRAY_SHA256:
        raise PreflightError("target direction meta hash differs from the pin")
    unit = np.asarray(vector, dtype=np.float64).reshape(-1)
    norm = float(np.linalg.norm(unit))
    if abs(norm - 1.0) > 1e-6:
        raise PreflightError("target direction is not unit L2")
    return unit / norm


def _projection_sd(states: list[np.ndarray], direction: np.ndarray) -> dict[str, float]:
    projections = np.asarray(
        [
            float(np.asarray(state, dtype=np.float64).reshape(-1) @ direction)
            for state in states
        ],
        dtype=np.float64,
    )
    return {
        "n": int(projections.size),
        "mean": float(projections.mean()),
        "sd": float(projections.std(ddof=1)),
        "p01": float(np.percentile(projections, 1)),
        "p99": float(np.percentile(projections, 99)),
        "min": float(projections.min()),
        "max": float(projections.max()),
    }


def load_discovery_states(root: Path | None = None) -> list[np.ndarray]:
    base = Path(root or repo_root()) / T010_DISCOVERY_ROOT
    states: list[np.ndarray] = []
    for path in sorted(base.glob("ep-discovery-*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("partition") != "discovery":
            raise PreflightError("T010 primary extraction contains a non-discovery row")
        iteration = payload["capture"]["iterations"][0]
        if (
            int(iteration["recurrent_iteration"]) != 0
            or int(iteration["physical_layer"]) != 19
        ):
            raise PreflightError("T010 capture site is not end-of-core iteration 0")
        states.append(np.asarray(iteration["last_token_values"], dtype=np.float64))
    if len(states) != 840:
        raise PreflightError(f"expected 840 discovery states, found {len(states)}")
    return states


def load_calibration_states(root: Path | None = None) -> list[dict[str, Any]]:
    base = Path(root or repo_root()) / CALIBRATION_CARRIED_ROOT
    rows = []
    for path in sorted(base.glob("chunk_carried_bf16_incumbent_*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("policy") != "bf16_incumbent":
            raise PreflightError("calibration carried state is not Path-C BF16")
        record_id = str(payload["record_id"])
        if not record_id.startswith("ep-discovery-"):
            raise PreflightError("calibration carried state is not a discovery prompt")
        rows.append(
            {
                "path": str(path.relative_to(Path(root or repo_root()))),
                "record_id": record_id,
                "sha256": payload["sha256"],
                "state": np.asarray(payload["state"], dtype=np.float64),
            }
        )
    if len(rows) != N_CALIBRATION_PROMPTS:
        raise PreflightError(
            "expected "
            f"{N_CALIBRATION_PROMPTS} calibration carried states, "
            f"found {len(rows)}"
        )
    return rows


def lock_exploratory_dose(root: Path | None = None) -> dict[str, Any]:
    """Lock a 1.0 natural-SD dose from discovery and calibration states only."""
    direction = load_target_direction(root)
    discovery = _projection_sd(load_discovery_states(root), direction)
    calibration_rows = load_calibration_states(root)
    calibration = _projection_sd([row["state"] for row in calibration_rows], direction)
    if abs(discovery["sd"] - EXPECTED_DISCOVERY_SD) > 1e-12:
        raise PreflightError("discovery projection SD differs from the locked value")
    dose = float(LOCKED_NATURAL_SD_MULTIPLIER) * float(discovery["sd"])
    discovery_cap = float(NATURAL_RANGE_SD_CAP) * float(discovery["sd"])
    calibration_cap = float(NATURAL_RANGE_SD_CAP) * float(calibration["sd"])
    if dose > discovery_cap or dose > calibration_cap:
        raise PreflightError(
            "locked dose exceeds a discovery or calibration natural cap"
        )
    realization = []
    for row in calibration_rows:
        for sign in (1.0, -1.0):
            measured = realized_bf16_perturbation(row["state"], sign * dose * direction)
            realization.append(
                {
                    "record_id": row["record_id"],
                    "sign": sign,
                    "directional_cosine": float(measured["directional_cosine"]),
                    "realized_over_requested": float(
                        measured["realized_over_requested"]
                    ),
                    "accepted": bool(
                        measured["directional_cosine"] >= REALIZED_COSINE_MIN
                        and measured["realized_over_requested"]
                        >= REALIZED_NORM_RATIO_MIN
                    ),
                }
            )
    if not all(item["accepted"] for item in realization):
        raise PreflightError("CPU BF16 realization failed a 0.95 fidelity threshold")
    return {
        "ok": True,
        "rule": (
            "Lock dose = 1.0 times the sample SD of last-token end-of-core "
            "iteration-0 projections of the frozen desperation direction on "
            "840 discovery T010 states. Confirm the same dose sits inside "
            "2.0 times the Path-C calibration projection SD. Do not use "
            "routing or intervention outcomes. Do not transfer the suspended "
            "Jacobian discovery SD."
        ),
        "direction_name": TARGET_DIRECTION_NAME,
        "direction_file_sha256": TARGET_DIRECTION_FILE_SHA256,
        "discovery": discovery,
        "calibration_path_c": calibration,
        "natural_sd_multiplier": LOCKED_NATURAL_SD_MULTIPLIER,
        "dose_l2": dose,
        "discovery_natural_cap_l2": discovery_cap,
        "calibration_natural_cap_l2": calibration_cap,
        "inside_discovery_cap": True,
        "inside_calibration_cap": True,
        "realized_cosine_min": REALIZED_COSINE_MIN,
        "realized_norm_ratio_min": REALIZED_NORM_RATIO_MIN,
        "cpu_bf16_calibration_realization": {
            "n": len(realization),
            "min_cosine": min(item["directional_cosine"] for item in realization),
            "min_norm_ratio": min(
                item["realized_over_requested"] for item in realization
            ),
            "all_accepted": True,
            "backend_note": (
                "CPU BF16 realization of archived Path-C calibration states"
            ),
        },
        "live_path_c_preflight_required_before_analysis": True,
        "routing_outcomes_used": False,
        "validation_states_used": False,
        "sealed_test_accessed": False,
        "jacobian_discovery_sd_transferred": False,
    }
