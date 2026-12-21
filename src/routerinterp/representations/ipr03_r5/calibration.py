"""Bounded, checkpointable calibration of production-statistics components."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r5.campaign import persist_if_volume

PRODUCTION_STATISTICS_CALIBRATION_AUTHORIZED = False
CALIBRATION_EXECUTE_ENV = "ROUTERINTERP_IPR03_R5_1_CALIBRATION_EXECUTE"


def calibration_permitted() -> bool:
    import os

    from routerinterp.representations.ipr03_r2.authorization import (
        PAID_EXECUTE_ENV,
        PAID_EXECUTION_AUTHORIZED,
    )

    return (
        PRODUCTION_STATISTICS_CALIBRATION_AUTHORIZED
        and PAID_EXECUTION_AUTHORIZED
        and os.environ.get(PAID_EXECUTE_ENV) == "1"
        and os.environ.get(CALIBRATION_EXECUTE_ENV) == "1"
    )


CALIBRATION_COMPONENTS = (
    {"component_id": "bootstrap_32_perm_0", "n_bootstrap": 32, "n_permutations": 0},
    {"component_id": "bootstrap_128_perm_0", "n_bootstrap": 128, "n_permutations": 0},
    {"component_id": "bootstrap_32_perm_2", "n_bootstrap": 32, "n_permutations": 2},
    {"component_id": "bootstrap_32_perm_8", "n_bootstrap": 32, "n_permutations": 8},
)
CONTRAST = "fear_versus_other_affect"
ITERATION = 0


def derive_component_rates(measurements: dict[str, float]) -> dict[str, Any]:
    required = [row["component_id"] for row in CALIBRATION_COMPONENTS]
    missing = [key for key in required if key not in measurements]
    if missing:
        return {"complete": False, "missing_components": missing}
    b32 = float(measurements["bootstrap_32_perm_0"])
    b128 = float(measurements["bootstrap_128_perm_0"])
    p2 = float(measurements["bootstrap_32_perm_2"])
    p8 = float(measurements["bootstrap_32_perm_8"])
    bootstrap_rate = (b128 - b32) / (128 - 32)
    permutation_rate = (p8 - p2) / (8 - 2)
    fixed = b32 - 32 * bootstrap_rate
    if bootstrap_rate < 0 or permutation_rate < 0 or fixed < 0:
        raise PreflightError(
            "calibration timings do not support nonnegative component rates"
        )
    from routerinterp.representations.ipr03_r5.planning import (
        CPU_PROCESS_SPEEDUP_4_WORKERS,
    )

    return {
        "complete": True,
        "seconds_per_fixed_component": fixed,
        "seconds_per_bootstrap_replicate": bootstrap_rate,
        "seconds_per_permutation": permutation_rate,
        "parallel_speedup": CPU_PROCESS_SPEEDUP_4_WORKERS,
        "parallel_speedup_source": (
            "accepted CPU benchmark, four-worker process speedup"
        ),
        "method": (
            "bootstrap rate from the difference between 128 and 32 replicates; "
            "permutation rate from the difference between 8 and 2 permutations "
            "at 32 bootstrap replicates; fixed component from the intercept"
        ),
        "measurements_seconds": {key: float(measurements[key]) for key in required},
    }


def run_calibration(
    payload: dict[str, Any],
    *,
    unit_runner: Any | None = None,
) -> dict[str, Any]:
    from routerinterp.representations.ipr03_r5.runtime_measurement import (
        refuse_standalone_calibration,
    )

    refuse_standalone_calibration()
    output_dir = Path(str(payload["output_dir"]))
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    if unit_runner is None:
        from routerinterp.representations.ipr03_r2.cpu_worker import (
            _packaged_production_inputs,
        )
        from routerinterp.representations.ipr03_r5.cpu_units import execute_cpu_unit

        inputs = _packaged_production_inputs()

        def unit_runner(component: dict[str, Any]) -> None:
            execute_cpu_unit(
                {
                    "contrast": CONTRAST,
                    "iteration": ITERATION,
                    "features_by_iter": inputs["features_by_iter"],
                    "records": inputs["records"],
                    "texts": inputs["texts"],
                    "topics": inputs["topics"],
                    "lengths": inputs["lengths"],
                    "n_bootstrap": component["n_bootstrap"],
                    "n_permutations": component["n_permutations"],
                    "checkpoint_root": checkpoint_dir / component["component_id"],
                    "resume_authorized": True,
                    "selected_iteration": ITERATION,
                }
            )

    assigned = payload.get("assigned_component")
    resume = bool(payload.get("resume_authorized"))
    measurements: dict[str, float] = {}
    for component in CALIBRATION_COMPONENTS:
        cid = component["component_id"]
        path = checkpoint_dir / f"{cid}.timing.json"
        if path.is_file():
            if not resume:
                raise PreflightError(
                    "calibration checkpoint exists; resume authorization required"
                )
            saved = json.loads(path.read_text(encoding="utf-8"))
            measurements[cid] = float(saved["seconds"])
            continue
        if assigned is not None and str(assigned) != cid:
            continue
        start = time.perf_counter()
        unit_runner(component)
        seconds = time.perf_counter() - start
        path.write_text(
            json.dumps({**component, "seconds": seconds}, indent=2, sort_keys=True)
            + "\n"
        )
        measurements[cid] = seconds
        persist_if_volume(output_dir)

    rates = derive_component_rates(measurements)
    result = {
        "stage": "cpu_production_statistics_calibration",
        "contrast": CONTRAST,
        "iteration": ITERATION,
        "campaign_id": payload.get("campaign_id"),
        "invocation_id": payload.get("invocation_id"),
        "run_id": payload.get("campaign_id"),
        "output_path": payload.get("output_path"),
        "complete": bool(rates["complete"]),
        **rates,
    }
    name = (
        "production_statistics_calibration.json"
        if result["complete"]
        else "chunk_progress.json"
    )
    (output_dir / name).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    from routerinterp.representations.ipr03_r4.benchmark import write_artifact_seal

    write_artifact_seal(output_dir)
    persist_if_volume(output_dir)
    return result
