"""ITR-01-R3-A launch helpers: CPU remote preflight then GPU Path-C B=1.

Requires active authorizations and a clean git tree. No automatic retries.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from routerinterp.execution.budget import Authorization
from routerinterp.fidelity.behavioral_r3a_estimate import (
    CPU_PREFLIGHT_RUN_ID,
    GPU_RUN_ID,
    TASK_ID,
)


def _auth(run_id: str) -> Authorization:
    return Authorization(task_id=TASK_ID, run_id=run_id)


def launch_cpu_preflight() -> dict[str, Any]:
    from modal_jobs.behavioral_r3a_runtime import execute_cpu_preflight

    return execute_cpu_preflight(_auth(CPU_PREFLIGHT_RUN_ID))


def launch_gpu_behavioral() -> dict[str, Any]:
    from modal_jobs.behavioral_r3a_runtime import execute_gpu_behavioral

    return execute_gpu_behavioral(_auth(GPU_RUN_ID), require_cpu_preflight_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ITR-01-R3-A launch")
    parser.add_argument(
        "stage",
        choices=("cpu-preflight", "gpu-behavioral"),
        help="cpu-preflight must succeed before gpu-behavioral",
    )
    args = parser.parse_args(argv)
    if args.stage == "cpu-preflight":
        result = launch_cpu_preflight()
    else:
        result = launch_gpu_behavioral()
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
