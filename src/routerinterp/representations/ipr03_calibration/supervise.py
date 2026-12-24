"""Durable local supervisor for one IPR-03 calibration campaign."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_calibration.authorization import (
    require_calibration_authorized,
)
from routerinterp.representations.ipr03_calibration.lifecycle import (
    ProductionCalibrationBackend,
    launch_calibration_campaign,
)
from routerinterp.representations.ipr03_calibration.spec import (
    CAMPAIGN_ID,
    MODAL_OUTPUT_DIR,
    OUTPUT_DIR,
    PAID_EXECUTION_AUTHORIZED,
    PROSPECTIVE_EVALUATION_AUTHORIZED,
    SEALED_TEST_ACCESSED,
    T013_STARTED,
)

PRODUCTION_DIR = "execution_records/ipr_03_calibration/production"
INVOCATION_ID = f"{CAMPAIGN_ID}-gpu"


def production_dir(root: Path | None = None) -> Path:
    return (root or repo_root()) / PRODUCTION_DIR


def supervise_calibration_campaign(
    *,
    root: Path | None = None,
    require_paid_authorization: bool = True,
) -> dict[str, Any]:
    """Launch exactly one calibration campaign. Automatic relaunch is refused."""
    root = Path(root) if root is not None else repo_root()
    if (
        PROSPECTIVE_EVALUATION_AUTHORIZED
        or T013_STARTED
        or SEALED_TEST_ACCESSED
    ):
        raise PreflightError(
            "calibration supervisor refuses unlocked evaluation or T013"
        )
    if require_paid_authorization:
        require_calibration_authorized()
        if not PAID_EXECUTION_AUTHORIZED:
            raise PreflightError("paid execution is not authorized")
    dest = production_dir(root)
    dest.mkdir(parents=True, exist_ok=True)
    pid_path = dest / "supervisor.pid"
    if pid_path.is_file():
        existing = pid_path.read_text(encoding="utf-8").strip()
        if existing and existing != str(os.getpid()):
            raise PreflightError(
                "calibration supervisor already recorded; automatic relaunch is refused"
            )
    pid_path.write_text(f"{os.getpid()}\n", encoding="utf-8")
    state_path = dest / "campaign_state.json"
    if state_path.is_file():
        prior = json.loads(state_path.read_text(encoding="utf-8"))
        if prior.get("status") in {"running", "launching", "complete", "failed"}:
            raise PreflightError(
                "calibration campaign already has a recorded launch; "
                "automatic relaunch is refused"
            )
    payload = {
        "stage": "jacobian_construction",
        "invocation_id": INVOCATION_ID,
        "root": "/root",
        "output_dir": MODAL_OUTPUT_DIR,
        "model_path": "/models/moe_huginn/500b",
        "resume_authorized": False,
        "t013": False,
        "sealed_test": False,
    }
    (dest / "launch_payload.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    try:
        result = launch_calibration_campaign(
            payload=payload,
            backend=ProductionCalibrationBackend(),
            output_dir=dest,
            require_paid_authorization=require_paid_authorization,
            stage_ledger=root / OUTPUT_DIR / "stage_ledger.json",
            project_ledger=root / "results" / "budget_ledger.json",
        )
    except Exception as exc:
        failure = {
            "ok": False,
            "error": {"type": type(exc).__name__, "message": str(exc)},
            "automatic_relaunch": False,
            "partial_results_preserved": True,
        }
        (dest / "supervisor_failure.json").write_text(
            json.dumps(failure, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        raise
    (dest / "supervisor_result.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    return result


def main() -> None:
    result = supervise_calibration_campaign()
    print(json.dumps({"ok": result.get("ok"), "app_id": result.get("app_id")}))


if __name__ == "__main__":
    main()
