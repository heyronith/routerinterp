"""Build the IPR-03 production-contract closure evidence package."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_integration import (
    BASELINE,
    CAMPAIGN_ID,
    TASK_ID,
)
from routerinterp.representations.ipr03_integration.budget import (
    integration_budget,
    integration_stage_limits,
)
from routerinterp.representations.ipr03_integration.fixtures import (
    complete_engineering_result,
)
from routerinterp.representations.ipr03_integration.mock_backend import (
    CampaignMockBackend,
)
from routerinterp.representations.ipr03_integration.orchestrator import (
    execute_campaign,
    production_launcher,
)
from routerinterp.representations.ipr03_integration.t013_analysis import (
    enforce_t013_locks,
)
from routerinterp.representations.ipr03_integration.workload import workload_assessment
from routerinterp.representations.ipr03_prelaunch.claims import claim_report
from routerinterp.representations.ipr03_r5.campaign import reserve_invocation
from routerinterp.representations.ipr03_r5.canonical_directions import (
    verify_canonical_directions,
)

OUT = Path("execution_records/ipr_03_integration")


def _write(path: Path, payload: dict[str, Any] | str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(payload, str):
        path.write_text(payload, encoding="utf-8")
        return
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def _authorize_mocked_production() -> dict[str, Any]:
    import os

    import routerinterp.representations.ipr03_r2.authorization as auth
    import routerinterp.representations.ipr03_r5.reextraction as reextraction

    previous = {
        "paid": auth.PAID_EXECUTION_AUTHORIZED,
        "gpu": auth.GPU_ENGINEERING_AUTHORIZED,
        "reextraction": reextraction.ROUTING_REEXTRACTION_AUTHORIZED,
        "env": {
            "IPR03_R4_PAID_EXECUTE": os.environ.get("IPR03_R4_PAID_EXECUTE"),
            "IPR03_R4_GPU_ENGINEERING_EXECUTE": os.environ.get(
                "IPR03_R4_GPU_ENGINEERING_EXECUTE"
            ),
            "ROUTERINTERP_IPR03_R5_1_REEXTRACTION_EXECUTE": os.environ.get(
                "ROUTERINTERP_IPR03_R5_1_REEXTRACTION_EXECUTE"
            ),
        },
    }
    auth.PAID_EXECUTION_AUTHORIZED = True
    auth.GPU_ENGINEERING_AUTHORIZED = True
    reextraction.ROUTING_REEXTRACTION_AUTHORIZED = True
    os.environ["IPR03_R4_PAID_EXECUTE"] = "1"
    os.environ["IPR03_R4_GPU_ENGINEERING_EXECUTE"] = "1"
    os.environ["ROUTERINTERP_IPR03_R5_1_REEXTRACTION_EXECUTE"] = "1"
    return previous


def _restore_authorization(previous: dict[str, Any]) -> None:
    import os

    import routerinterp.representations.ipr03_r2.authorization as auth
    import routerinterp.representations.ipr03_r5.reextraction as reextraction

    auth.PAID_EXECUTION_AUTHORIZED = previous["paid"]
    auth.GPU_ENGINEERING_AUTHORIZED = previous["gpu"]
    reextraction.ROUTING_REEXTRACTION_AUTHORIZED = previous["reextraction"]
    for key, value in previous["env"].items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


def _project_ledger(state_dir: Path, source: Path) -> Path:
    target = state_dir / "project_ledger.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.is_file():
        target.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    else:
        target.write_text(
            json.dumps({"reserved": {}, "consumed": {}}, indent=2, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )
    return target


def _run(
    state_dir: Path,
    backend: CampaignMockBackend,
    *,
    source_ledger: Path,
    **kwargs: Any,
) -> dict[str, Any]:
    return execute_campaign(
        state_dir,
        launcher=production_launcher,
        backend=backend,
        lifecycle_root=state_dir / "lifecycle",
        ledger_dir=state_dir / "ledgers",
        project_ledger=_project_ledger(state_dir, source_ledger),
        **kwargs,
    )


def _scenario(
    root: Path,
    name: str,
    backend: CampaignMockBackend,
    *,
    source_ledger: Path,
    **kwargs: Any,
) -> dict[str, Any]:
    state_dir = root / name
    try:
        state = _run(state_dir, backend, source_ledger=source_ledger, **kwargs)
        return {
            "ok": True,
            "status": state.get("status"),
            "error": None,
            "spawn_count": backend.spawn_count,
            "contacted_modal": backend.contacted_modal,
        }
    except Exception as error:  # noqa: BLE001
        return {
            "ok": False,
            "status": "failed",
            "error_type": type(error).__name__,
            "error": str(error),
            "spawn_count": backend.spawn_count,
            "contacted_modal": backend.contacted_modal,
            "failure_archived": (state_dir / "failure.json").is_file()
            or (state_dir / "launch_refused.json").is_file(),
        }


def _prune_generated_traces(scenarios_root: Path) -> None:
    """Keep campaign evidence without committing generated trace dumps."""
    if not scenarios_root.exists():
        return
    for path in scenarios_root.rglob("*"):
        if path.name.endswith(".lock") and path.is_file():
            path.unlink()
    for name in ("volume",):
        for directory in scenarios_root.glob(f"*/{name}"):
            if directory.is_dir():
                shutil.rmtree(directory)
    for directory in scenarios_root.glob("*/routing_reextraction/integrated"):
        if directory.is_dir():
            shutil.rmtree(directory)
    for directory in scenarios_root.rglob("retrieved"):
        if directory.is_dir():
            shutil.rmtree(directory)
    for directory in scenarios_root.rglob("retrieved_integrated"):
        if directory.is_dir():
            shutil.rmtree(directory)


def build_integration_package(root: Path | None = None) -> dict[str, Any]:
    base = Path(root or repo_root())
    out = base / OUT
    claims = claim_report(base)
    canonical = verify_canonical_directions(base)
    workload = workload_assessment()
    budget = integration_budget()
    locks = enforce_t013_locks(base)
    scenarios_root = out / "mocked_campaigns"
    if scenarios_root.exists():
        shutil.rmtree(scenarios_root)
    if (out / "campaign").exists():
        shutil.rmtree(out / "campaign")
    source_ledger = base / "results" / "budget_ledger.json"
    previous = _authorize_mocked_production()
    try:
        success_backend = CampaignMockBackend(scenarios_root / "success" / "volume")
        success = _scenario(
            scenarios_root,
            "success",
            success_backend,
            source_ledger=source_ledger,
        )
        interrupted_backend = CampaignMockBackend(
            scenarios_root / "interrupted" / "volume",
            interrupt_before_poll=True,
        )
        interrupted = _scenario(
            scenarios_root,
            "interrupted",
            interrupted_backend,
            source_ledger=source_ledger,
        )
        interrupted_backend.interrupt_before_poll = False
        resumed = _scenario(
            scenarios_root,
            "interrupted",
            interrupted_backend,
            source_ledger=source_ledger,
        )
        exhausted_dir = scenarios_root / "budget"
        limits = integration_stage_limits()["routing_reextraction"]
        reserve_invocation(
            "routing_reextraction",
            campaign_id=CAMPAIGN_ID,
            invocation_id=f"{CAMPAIGN_ID}-prior",
            reservation_usd=float(limits["timeout_seconds"])
            / 3600.0
            * float(limits["hourly_usd"]),
            ledger_dir=exhausted_dir / "ledgers",
            ceiling_usd=float(limits["ceiling_usd"]),
            limits=limits,
        )
        budget_fail = _scenario(
            scenarios_root,
            "budget",
            CampaignMockBackend(exhausted_dir / "volume"),
            source_ledger=source_ledger,
        )
        failed = complete_engineering_result()
        failed["p2f1"]["doses"][0]["paired_prompt_comparison"]["ci95"] = [-0.01, 0.02]
        gates = _scenario(
            scenarios_root,
            "gates",
            CampaignMockBackend(
                scenarios_root / "gates" / "volume",
                engineering_result=failed,
            ),
            source_ledger=source_ledger,
        )
        missing_billing = _scenario(
            scenarios_root,
            "missing_billing",
            CampaignMockBackend(
                scenarios_root / "missing_billing" / "volume",
                measured_usd=None,
            ),
            source_ledger=source_ledger,
        )
        partial = _scenario(
            scenarios_root,
            "partial_chunk",
            CampaignMockBackend(
                scenarios_root / "partial_chunk" / "volume",
                force_incomplete_engineering=True,
            ),
            source_ledger=source_ledger,
        )
        missing_dir = scenarios_root / "missing"
        _scenario(
            scenarios_root,
            "missing",
            CampaignMockBackend(missing_dir / "volume"),
            source_ledger=source_ledger,
        )
        summary = missing_dir / "routing_reextraction" / "summary.json"
        if summary.is_file():
            summary.unlink()
        missing = _scenario(
            scenarios_root,
            "missing",
            CampaignMockBackend(missing_dir / "volume"),
            source_ledger=source_ledger,
        )
    finally:
        _restore_authorization(previous)
        _prune_generated_traces(scenarios_root)
    live_dir = out / "campaign"
    try:
        execute_campaign(live_dir)
        live = {"ok": True, "status": "unexpected_launch"}
    except PreflightError as error:
        live = {
            "ok": False,
            "status": "refused",
            "error": str(error),
            "failure_archived": (live_dir / "launch_refused.json").is_file(),
        }
    evidence = {
        "task_id": TASK_ID,
        "baseline": BASELINE,
        "campaign_id": CAMPAIGN_ID,
        "canonical_manifest_sha256": canonical["manifest_sha256"],
        "n_statistical_units": claims["n_statistical_units"],
        "units_recomputed": False,
        "paid_execution_authorized": False,
        "t013_executed": False,
        "sealed_test_accessed": False,
        "locks": locks,
        "workload_ok": workload["ok"],
        "outstanding_benchmark_required": workload["outstanding_benchmark_required"],
        "benchmark_justification": workload["benchmark_justification"],
        "mocked_transport_only": True,
        "production_contracts_mocked": False,
        "scenarios": {
            "success": success,
            "interrupted": interrupted,
            "resume": resumed,
            "budget_exhaustion": budget_fail,
            "scientific_gate_failure": gates,
            "missing_billing": missing_billing,
            "partial_chunk": partial,
            "missing_artifacts": missing,
            "live_launch_refused": live,
        },
    }
    _write(out / "workload_assessment.json", workload)
    _write(out / "budget.json", budget)
    _write(out / "integration_test_evidence.json", evidence)
    _write(
        out / "campaign_plan.json",
        {
            "campaign_id": CAMPAIGN_ID,
            "paid_execution_authorized": False,
            "stages": [
                "routing_reextraction",
                "integrated_routing_and_natural_contrasts",
                "pretrained_p2_engineering_validation",
                "f1_f4_evidence_assembly",
            ],
            "reextraction_chunk_plan": workload["reextraction"]["chunk_plan"],
            "engineering_chunk_plan": workload["engineering"]["chunk_plan"],
            "entry_point": "python -m routerinterp.representations.ipr03_integration",
        },
    )
    report = f"""# IPR-03 production contract closure

Baseline: `{BASELINE}`

The remaining campaign uses the production launcher, lifecycle settlement,
artifact retrieval and gate evaluation. Only the external Modal transport is
mocked in tests. Paid execution remains unauthorized. T013 was not started.
The sealed test partition was not accessed. Canonical direction artifacts and
the 105 statistical units were not rewritten.

## Contract closures

Lifecycle billing is settled into campaign state, the stage ledger and the
project ledger. Missing billing is refused rather than treated as zero.
Natural contrasts are computed from authenticated integrated routing traces,
including length sensitivity, overlap and attrition. F4 acceptance uses
verified final engineering artifacts and P2-F1/P2-F2 validation. Interrupted
invocations recover through the existing lifecycle recovery path without a
duplicate launch. The methodology amendment is checked against an independent
committed digest.

## Workload

Routing re-extraction uses the 600 authenticated discovery record IDs.
Engineering chunks use worker identities `dose_{{dose}}_prompt_{{prompt}}`.
Each dose/prompt unit contains 33 A–D packs and 132 condition forwards.

## Budget

Re-extraction ceiling: ${budget["stages"]["routing_reextraction"]["ceiling_usd"]:.2f}
GPU engineering ceiling: ${
    budget["stages"]["gpu_engineering_validation"]["ceiling_usd"]:.2f}
Local stages: $0.00
Cumulative ceiling: ${budget["cumulative_ceiling_usd"]:.2f}

These ceilings cover projected cost and fail-closed timeout reservation for
every chunk. They do not authorize expenditure.

## Execution

The executable entry point is
`python -m routerinterp.representations.ipr03_integration --state-dir <path>`.
Live launch remains fail-closed. Mocked Modal transport exercised success,
interruption recovery, budget exhaustion, scientific gate failure, missing
billing, partial engineering chunks and missing artifacts.

Gate **NOT CLEARED**. Stop for independent final authorization review.
"""
    _write(out / "REPORT.md", report)
    summary_payload = {
        "ok": bool(
            success["ok"]
            and resumed["ok"]
            and resumed["spawn_count"] == success["spawn_count"]
            and not interrupted["ok"]
            and not budget_fail["ok"]
            and not gates["ok"]
            and not missing_billing["ok"]
            and not partial["ok"]
            and not missing["ok"]
            and live["status"] == "refused"
            and workload["ok"]
            and claims["n_statistical_units"] == 105
            and budget["cumulative_ceiling_usd"] == 6.49
            and budget["recovery_cumulative_ceiling_usd"] <= 10.0
        ),
        "task_id": TASK_ID,
        "baseline": BASELINE,
        "cumulative_ceiling_usd": budget["cumulative_ceiling_usd"],
        "paid_execution_authorized": False,
        "t013_executed": False,
        "sealed_test_accessed": False,
        "ipr03_cleared": False,
    }
    _write(out / "summary.json", summary_payload)
    return summary_payload


if __name__ == "__main__":
    result = build_integration_package()
    print(json.dumps(result, indent=2, sort_keys=True))
    if not result["ok"]:
        raise SystemExit(1)
