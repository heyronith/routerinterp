"""CPU and Path-C workers for the exploratory pilot. Paid execution refused."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_a.authorization import (
    refuse_paid_execution,
    refuse_sealed_test,
)
from routerinterp.representations.ipr03_a.directions import load_exploratory_directions
from routerinterp.representations.ipr03_a.execution import run_prompt_pack
from routerinterp.representations.ipr03_a.packaging import verify_isolated_replica
from routerinterp.representations.ipr03_a.spec import (
    EXPECTED_DISCOVERY_SD,
    PAID_EXECUTION_AUTHORIZED,
    SEALED_TEST_ACCESSED,
)


def run_cpu_fixture_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute the A–D pathway on a CPU fixture. Never contacts Modal."""
    if payload.get("sealed_test") or SEALED_TEST_ACCESSED:
        refuse_sealed_test()
    if payload.get("paid"):
        refuse_paid_execution()
    model = payload.get("model")
    tokens = payload.get("tokens")
    directions = payload.get("directions")
    if model is None or tokens is None or directions is None:
        raise PreflightError(
            "CPU fixture worker requires model, tokens and directions"
        )
    replica = verify_isolated_replica(
        Path(payload["root"]) if payload.get("root") else None
    )
    result = run_prompt_pack(
        model,
        tokens,
        directions,
        dose=float(payload.get("dose") or 0.25),
        fixture=True,
        max_signed_packs=payload.get("max_signed_packs"),
    )
    result["replica"] = {
        "ok": replica["ok"],
        "n_required_files": replica["n_required_files"],
    }
    result["paid_execution_authorized"] = False
    result["contacted_modal"] = False
    return result


def run_path_c_worker(
    payload: dict[str, Any],
    *,
    require_paid_authorization: bool = True,
    fixture_model: Any | None = None,
) -> dict[str, Any]:
    """Production Path-C worker. Refuses paid execution while locks are closed."""
    if payload.get("sealed_test") or SEALED_TEST_ACCESSED:
        refuse_sealed_test()
    if require_paid_authorization or not PAID_EXECUTION_AUTHORIZED:
        refuse_paid_execution()
    if fixture_model is None:
        raise PreflightError("Path-C paid worker remains locked pending authorization")
    directions = payload.get("directions") or load_exploratory_directions(
        Path(payload["root"]) if payload.get("root") else None
    )
    return run_prompt_pack(
        fixture_model,
        payload["tokens"],
        directions,
        dose=float(payload.get("dose") or EXPECTED_DISCOVERY_SD),
        fixture=True,
        root=payload.get("root"),
    )
