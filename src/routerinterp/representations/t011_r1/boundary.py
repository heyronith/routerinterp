"""Checkpoint-boundary termination for the live T011-R1 process."""

from __future__ import annotations

import argparse
import os
import signal
import time
from pathlib import Path
from typing import Any

from routerinterp.datasets.paths import repo_root
from routerinterp.representations.t011_r1.checkpoints import (
    stop_flag_path,
    verify_iteration_checkpoint,
)
from routerinterp.representations.t011_r1.spec import EVIDENCE_DIRNAME


def complete_iteration_checkpoints(evidence: Path) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    ckpt_root = evidence / "checkpoints"
    if not ckpt_root.is_dir():
        return found
    for path in sorted(ckpt_root.glob("*/iteration_*.json")):
        found[path.relative_to(evidence).as_posix()] = verify_iteration_checkpoint(
            path
        )
    return found


def request_stop_at_checkpoint(evidence: Path) -> Path:
    path = stop_flag_path(evidence)
    path.write_text("stop_after_next_complete_iteration_checkpoint\n", encoding="utf-8")
    return path


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def wait_for_checkpoint_boundary(
    *,
    pid: int,
    evidence: Path,
    poll_seconds: float = 15.0,
    confirm_stop: bool = False,
    timeout_seconds: float | None = None,
) -> dict[str, Any]:
    """Wait until a new complete iteration checkpoint exists, then optionally stop.

    The live process is left running unless ``confirm_stop`` is true. In-flight
    permutations are not a safe stop point.
    """
    baseline = complete_iteration_checkpoints(evidence)
    started = time.time()
    while True:
        current = complete_iteration_checkpoints(evidence)
        new_keys = sorted(set(current) - set(baseline))
        if new_keys:
            report = {
                "boundary_reached": True,
                "new_checkpoints": {key: current[key] for key in new_keys},
                "pid": pid,
                "confirm_stop": confirm_stop,
                "stopped": False,
            }
            if confirm_stop:
                if not _pid_alive(pid):
                    report["stopped"] = True
                    report["already_exited"] = True
                    return report
                os.kill(pid, signal.SIGTERM)
                deadline = time.time() + 60.0
                while time.time() < deadline and _pid_alive(pid):
                    time.sleep(0.5)
                report["stopped"] = not _pid_alive(pid)
            return report
        if not _pid_alive(pid):
            return {
                "boundary_reached": False,
                "pid": pid,
                "process_exited": True,
                "checkpoints": current,
            }
        if timeout_seconds is not None and (time.time() - started) >= timeout_seconds:
            return {
                "boundary_reached": False,
                "pid": pid,
                "timeout": True,
                "checkpoints": current,
            }
        time.sleep(poll_seconds)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Wait for the next complete T011-R1 iteration checkpoint. "
            "Does not stop the live process unless --confirm-stop is set."
        )
    )
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--confirm-stop", action="store_true")
    parser.add_argument("--timeout-seconds", type=float, default=None)
    parser.add_argument("--poll-seconds", type=float, default=15.0)
    args = parser.parse_args()
    evidence = repo_root() / "execution_records" / EVIDENCE_DIRNAME
    report = wait_for_checkpoint_boundary(
        pid=args.pid,
        evidence=evidence,
        poll_seconds=args.poll_seconds,
        confirm_stop=args.confirm_stop,
        timeout_seconds=args.timeout_seconds,
    )
    print(report)


if __name__ == "__main__":
    main()
