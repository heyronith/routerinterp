"""Exception-safe, resumable pre-T013 campaign plan. Paid launch stays disabled."""

from __future__ import annotations

import json
import traceback
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_prelaunch.runtime import runtime_assessment
from routerinterp.representations.ipr03_prelaunch.spec import (
    PAID_EXECUTION_AUTHORIZED,
    SEALED_TEST_ACCESSED,
    T013_STARTED,
)

STAGES = (
    "routing_reextraction",
    "integrated_routing_and_natural_contrasts",
    "pretrained_p2_engineering_validation",
    "f1_f4_evidence_assembly",
)


def campaign_plan() -> dict[str, Any]:
    runtime = runtime_assessment()
    return {
        "ok": True,
        "paid_execution_authorized": PAID_EXECUTION_AUTHORIZED,
        "t013_started": T013_STARTED,
        "sealed_test_accessed": SEALED_TEST_ACCESSED,
        "resumable": True,
        "stages": [
            {
                "order": 1,
                "stage": STAGES[0],
                "depends_on": [],
                "resource": "gpu",
                "chunk_plan": runtime["reextraction"]["chunk_plan"],
                "resume": (
                    "verify existing traces and recover interrupted "
                    "manifest entries"
                ),
            },
            {
                "order": 2,
                "stage": STAGES[1],
                "depends_on": [STAGES[0]],
                "resource": "local",
                "resume": "recompute from sealed integrated traces",
            },
            {
                "order": 3,
                "stage": STAGES[2],
                "depends_on": [STAGES[1]],
                "resource": "gpu",
                "chunk_plan": runtime["gpu_engineering"]["chunk_plan"],
                "resume": (
                    "load verified chunk checkpoints and continue "
                    "assigned chunks"
                ),
            },
            {
                "order": 4,
                "stage": STAGES[3],
                "depends_on": [STAGES[1], STAGES[2]],
                "resource": "local",
                "resume": "assemble from sealed stage outputs",
            },
        ],
        "runtime": {
            "reextraction_ok": runtime["reextraction"]["ok"],
            "gpu_engineering_ok": runtime["gpu_engineering"]["ok"],
        },
    }


def refuse_paid_launch() -> None:
    if not PAID_EXECUTION_AUTHORIZED:
        raise PreflightError(
            "IPR-03 pre-launch campaign refuses paid execution "
            "until owner authorization"
        )


def write_failure_artifact(
    path: Path,
    *,
    stage: str,
    error: BaseException,
) -> dict[str, Any]:
    payload = {
        "ok": False,
        "stage": stage,
        "error_type": type(error).__name__,
        "error": str(error),
        "traceback": traceback.format_exc(),
        "paid_execution_authorized": PAID_EXECUTION_AUTHORIZED,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return payload


def run_campaign_dry_run(output_dir: Path) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        plan = campaign_plan()
        refuse_paid_launch()
    except PreflightError as error:
        failure = write_failure_artifact(
            output_dir / "launch_refused.json",
            stage="campaign_launch",
            error=error,
        )
        plan = campaign_plan()
        plan["launch_refused"] = True
        plan["failure_artifact"] = failure
        (output_dir / "campaign_plan.json").write_text(
            json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return plan
    raise PreflightError("dry run expected paid launch to remain refused")
