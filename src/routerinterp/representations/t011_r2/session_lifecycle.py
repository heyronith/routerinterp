"""Independent session process/model lifecycle requirements for T011-R2."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from routerinterp.representations.t011_r2.spec import (
    EXTRACTION_PINS,
    PROPOSED_SESSION_A,
    PROPOSED_SESSION_B,
)


@dataclass(frozen=True)
class SessionLaunchPlan:
    session_id: str
    process_isolation: str
    model_initialization: str
    env: dict[str, str]
    pins: dict[str, Any]


def build_session_launch_plans() -> dict[str, SessionLaunchPlan]:
    """Prespecify independent process + model init for sessions A and B.

    Future GPU execution must launch each session in a separate OS process with
    a fresh model load (no shared CUDA context / no weight reuse across
    sessions).
    """
    plans: dict[str, SessionLaunchPlan] = {}
    for session_id in (PROPOSED_SESSION_A, PROPOSED_SESSION_B):
        plans[session_id] = SessionLaunchPlan(
            session_id=session_id,
            process_isolation="separate_os_process_required",
            model_initialization="cold_load_from_pinned_checkpoint",
            env={
                "T011_R2_SESSION_ID": session_id,
                "CUDA_VISIBLE_DEVICES": "0",
                "OMP_NUM_THREADS": "1",
            },
            pins=dict(EXTRACTION_PINS),
        )
    return plans


def assert_independent_lifecycles(
    observed: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Validate recorded lifecycle metadata from an execution (or synthetic)."""
    required = {PROPOSED_SESSION_A, PROPOSED_SESSION_B}
    if set(observed) != required:
        raise ValueError(f"expected sessions {required}, got {set(observed)}")
    pids = [observed[s].get("pid") for s in required]
    if len(set(pids)) != 2 or any(p is None for p in pids):
        raise ValueError("sessions must run in distinct process IDs")
    inits = [observed[s].get("model_init_id") for s in required]
    if len(set(inits)) != 2 or any(i is None for i in inits):
        raise ValueError("sessions must use distinct model initialization IDs")
    return {
        "ok": True,
        "distinct_pids": True,
        "distinct_model_init_ids": True,
        "pids": {s: observed[s]["pid"] for s in required},
        "model_init_ids": {s: observed[s]["model_init_id"] for s in required},
    }


def simulate_independent_lifecycles_for_tests() -> dict[str, dict[str, Any]]:
    """Synthetic lifecycle metadata for regression tests (no GPU)."""
    return {
        PROPOSED_SESSION_A: {
            "pid": 11001,
            "model_init_id": "init-a-" + str(os.getpid()),
            "process_isolation": "separate_os_process_required",
            "model_initialization": "cold_load_from_pinned_checkpoint",
        },
        PROPOSED_SESSION_B: {
            "pid": 11002,
            "model_init_id": "init-b-" + str(os.getpid()),
            "process_isolation": "separate_os_process_required",
            "model_initialization": "cold_load_from_pinned_checkpoint",
        },
    }
