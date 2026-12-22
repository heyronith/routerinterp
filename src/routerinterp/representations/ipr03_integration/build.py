"""Build the IPR-03 production-integration evidence package."""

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
from routerinterp.representations.ipr03_integration.budget import integration_budget
from routerinterp.representations.ipr03_integration.mock_launcher import (
    MockRemoteLauncher,
)
from routerinterp.representations.ipr03_integration.orchestrator import execute_campaign
from routerinterp.representations.ipr03_integration.t013_analysis import (
    enforce_t013_locks,
)
from routerinterp.representations.ipr03_integration.workload import workload_assessment
from routerinterp.representations.ipr03_prelaunch.claims import claim_report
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


def _scenario(root: Path, name: str, **kwargs: Any) -> dict[str, Any]:
    state_dir = root / name
    try:
        state = execute_campaign(state_dir, mock_remote=True, **kwargs)
        return {"ok": True, "status": state.get("status"), "error": None}
    except Exception as error:  # noqa: BLE001
        return {
            "ok": False,
            "status": "failed",
            "error_type": type(error).__name__,
            "error": str(error),
            "failure_archived": (state_dir / "failure.json").is_file()
            or (state_dir / "launch_refused.json").is_file(),
        }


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
    success = _scenario(scenarios_root, "success")
    assessment = workload_assessment()
    first_chunk = assessment["reextraction"]["chunk_plan"]["chunks"][0]["chunk_id"]
    interrupted = _scenario(
        scenarios_root, "interrupted", interrupt_after=first_chunk
    )
    resumed = _scenario(scenarios_root, "interrupted")
    budget_fail = _scenario(
        scenarios_root,
        "budget",
        launcher=MockRemoteLauncher(
            scenarios_root / "budget" / "ledgers",
            ceiling_override={"routing_reextraction": 0.01},
        ),
    )
    gates = _scenario(
        scenarios_root,
        "gates",
        launcher=MockRemoteLauncher(
            scenarios_root / "gates" / "ledgers", gates_passed=False
        ),
    )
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
    missing_dir = scenarios_root / "missing"
    _scenario(scenarios_root, "missing")
    summary = missing_dir / "routing_reextraction" / "summary.json"
    if summary.is_file():
        summary.unlink()
    missing = _scenario(scenarios_root, "missing")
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
        "scenarios": {
            "success": success,
            "interrupted": interrupted,
            "resume": resumed,
            "budget_exhaustion": budget_fail,
            "scientific_gate_failure": gates,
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
    report = f"""# IPR-03 production integration and final acceptance

Baseline: `{BASELINE}`

The remaining campaign is connected to the production stage launchers.
Paid execution remains unauthorized. T013 was not started. The sealed test
partition was not accessed. Canonical direction artifacts and the 105
statistical units were not rewritten.

## Workload

Routing re-extraction uses the 600 authenticated discovery record IDs.
Engineering chunks use worker identities `dose_{{dose}}_prompt_{{prompt}}`.
Each dose/prompt unit contains 33 A–D packs and 132 condition forwards.

F8 projections include measured model load and 10% checkpoint and persistence
allowances. No additional benchmark is required while those allowances and
the chunked 50% timeout gate hold.

## Inference

The T013 analysis path enforces the historical methodology lock and the
pre-launch amendment. Magnitude tests use a paired topic sign-flip null and
Holm correction over the registered strength-by-ensemble family. H1 is
contradicted only when isotropic equivalence holds at every eligible
natural-range strength. Secondary router-logit-matched analysis is retained.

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
Live launch remains fail-closed. Mocked remote execution exercised success,
interruption, resume, budget exhaustion, scientific gate failure and missing
artifacts.

Gate **NOT CLEARED**. Stop for independent final authorization review.
"""
    _write(out / "REPORT.md", report)
    summary_payload = {
        "ok": bool(
            success["ok"]
            and resumed["ok"]
            and not interrupted["ok"]
            and not budget_fail["ok"]
            and not gates["ok"]
            and not missing["ok"]
            and live["status"] == "refused"
            and workload["ok"]
            and claims["n_statistical_units"] == 105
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
