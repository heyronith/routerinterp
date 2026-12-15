"""ITR-01-R3-A prepare: CPU preflight plan, campaign auth rows, Modal prepare."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from routerinterp.execution.budget_types import repo_root
from routerinterp.fidelity.behavioral_r3a_estimate import (
    CAMPAIGN_CEILING_USD,
    TASK_ID,
    authorization_rows,
    campaign_cost_plan,
)
from routerinterp.fidelity.behavioral_r3a_preflight import (
    build_cpu_preflight_report,
    finalize_preflight_report,
)
from routerinterp.fidelity.numerical_policy import POLICY_ID, locked_policy_dict

EVIDENCE_DIR = Path("execution_records/itr01_r3a")
BASELINE_SHA = "6b60b5eaa6aad1f639c791f661df0485ac44cf25"


def _write_json(path: Path, payload: dict[str, Any] | list[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def build_prepare_report(*, root: Path | None = None) -> dict[str, Any]:
    root = root or repo_root()
    out = root / EVIDENCE_DIR
    out.mkdir(parents=True, exist_ok=True)

    policy = locked_policy_dict()
    campaign = campaign_cost_plan()
    auth_rows = authorization_rows(status="proposed")
    local_preflight = finalize_preflight_report(build_cpu_preflight_report())

    _write_json(out / "locked_numerical_policy.json", policy)
    _write_json(out / "campaign_cost_plan.json", campaign)
    _write_json(out / "proposed_authorizations.json", {"rows": auth_rows})
    _write_json(out / "local_cpu_preflight.json", local_preflight)
    (out / "BASELINE_SHA.txt").write_text(BASELINE_SHA + "\n", encoding="utf-8")

    from modal_jobs.behavioral_r3a_runtime import write_prepare_report

    modal_prep = write_prepare_report(out)

    hashes = {
        p.name: _sha256_file(p)
        for p in sorted(out.iterdir())
        if p.is_file() and p.suffix in {".json", ".txt", ".md"}
    }
    _write_json(out / "ARTIFACT_HASHES.json", hashes)

    summary = {
        "task_id": TASK_ID,
        "baseline_sha": BASELINE_SHA,
        "policy_id": POLICY_ID,
        "campaign_ceiling_usd": CAMPAIGN_CEILING_USD,
        "campaign_within_ceiling": bool(campaign.get("within_campaign_ceiling")),
        "local_cpu_preflight_ok": bool(local_preflight.get("ok")),
        "modal_prepare_ok": bool(modal_prep.get("ok")),
        "authorization_status": "proposed",
        "requires_cpu_preflight_before_gpu": True,
        "no_stock_xllm_install": True,
        "no_differential_rerun": True,
        "no_automatic_retries": True,
        "no_full_benchmark_rerun": True,
        "no_threshold_relaxation": True,
        "no_T006": True,
        "paid_execution": False,
        "ok": bool(campaign.get("ok"))
        and bool(local_preflight.get("ok"))
        and bool(modal_prep.get("ok")),
    }
    _write_json(out / "SUMMARY.json", summary)
    return summary


def main() -> None:
    report = build_prepare_report()
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
