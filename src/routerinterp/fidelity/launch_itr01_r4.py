"""ITR-01-R4 launch helpers: CPU preflight → detached Path-C full behavioral."""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any

from routerinterp.execution.budget import Authorization
from routerinterp.fidelity.behavioral_r4_estimate import (
    CPU_PREFLIGHT_RUN_ID,
    GPU_RUN_ID,
    TASK_ID,
)


def _auth(run_id: str) -> Authorization:
    return Authorization(task_id=TASK_ID, run_id=run_id)


def launch_cpu_preflight() -> dict[str, Any]:
    from modal_jobs.behavioral_r4_runtime import execute_cpu_preflight

    return execute_cpu_preflight(_auth(CPU_PREFLIGHT_RUN_ID))


def launch_gpu_detached() -> dict[str, Any]:
    from modal_jobs.behavioral_r4_runtime import launch_detached_full_behavioral

    return launch_detached_full_behavioral(
        _auth(GPU_RUN_ID), require_cpu_preflight_ok=True
    )


def finalize(app_id: str, function_call_id: str) -> dict[str, Any]:
    from modal_jobs.behavioral_r4_runtime import finalize_detached_run

    return finalize_detached_run(
        app_id=app_id,
        function_call_id=function_call_id,
        poll_timeout_seconds=None,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ITR-01-R4 launch")
    parser.add_argument(
        "stage",
        choices=("cpu-preflight", "gpu-detached", "finalize"),
        help="cpu-preflight → gpu-detached → finalize",
    )
    parser.add_argument("--app-id", default=None)
    parser.add_argument("--function-call-id", default=None)
    parser.add_argument(
        "--poll-seconds",
        type=float,
        default=60.0,
        help="when finalize: poll interval while waiting (informational)",
    )
    args = parser.parse_args(argv)
    if args.stage == "cpu-preflight":
        result = launch_cpu_preflight()
    elif args.stage == "gpu-detached":
        result = launch_gpu_detached()
    else:
        if not args.app_id or not args.function_call_id:
            print("finalize requires --app-id and --function-call-id", file=sys.stderr)
            return 2
        # Busy-wait with status prints; FunctionCall.get blocks until done.
        print(
            json.dumps(
                {
                    "status": "waiting",
                    "app_id": args.app_id,
                    "function_call_id": args.function_call_id,
                    "poll_hint_seconds": args.poll_seconds,
                    "started_at_unix": time.time(),
                },
                indent=2,
            ),
            flush=True,
        )
        result = finalize(args.app_id, args.function_call_id)
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
