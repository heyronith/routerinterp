"""IPR-03-R1 Modal CPU launcher — delegates to R2 genuine worker when authorized."""

from __future__ import annotations

from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r1.spec import CPU_ANALYSIS_AUTHORIZED, TASK_ID

APP_NAME = "routerinterp-ipr03-r1-cpu-analysis"


def launch_detached_cpu_analysis(payload: dict[str, Any]) -> dict[str, Any]:
    if not CPU_ANALYSIS_AUTHORIZED:
        raise PreflightError(
            "IPR-03-R1 CPU analysis launch refused: not authorized (prep only)"
        )
    # Authorized branch: genuine R2 worker/launcher (no placeholder exception).
    from modal_jobs.ipr03_r2_cpu_analysis import (
        launch_detached_cpu_analysis as _launch,
    )

    return _launch({**payload, "delegated_from": TASK_ID})
