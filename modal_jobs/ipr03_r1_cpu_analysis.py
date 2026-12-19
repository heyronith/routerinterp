"""Modal CPU analysis app for IPR-03-R1 (launch gated; prep only until authorized)."""

from __future__ import annotations

from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r1.spec import (
    CPU_ANALYSIS_AUTHORIZED,
    ENVELOPE_CPU_ANALYSIS_USD,
    TASK_ID,
)

APP_NAME = "routerinterp-ipr03-r1-cpu-analysis"


def launch_detached_cpu_analysis(payload: dict[str, Any]) -> dict[str, Any]:
    if not CPU_ANALYSIS_AUTHORIZED:
        raise PreflightError(
            "IPR-03-R1 CPU analysis launch refused: not authorized (prep only)"
        )
    raise PreflightError(
        f"{TASK_ID} live launch not enabled in this preparation commit; "
        f"envelope ${ENVELOPE_CPU_ANALYSIS_USD:.2f} awaits owner authorization"
    )
