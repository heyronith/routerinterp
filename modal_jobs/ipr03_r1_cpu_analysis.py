"""IPR-03-R1 Modal CPU launcher — refused; use IPR-03-R3/R2 explicitly."""

from __future__ import annotations

from typing import Any

from routerinterp.execution.budget import PreflightError


def launch_detached_cpu_analysis(payload: dict[str, Any]) -> dict[str, Any]:
    raise PreflightError(
        "IPR-03-R1 cannot launch R2/R3 workers (cross-task authorization forbidden)"
    )
