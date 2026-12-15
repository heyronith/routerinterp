"""ITR-01-R3 prepare: lock numerical policy, governance artifacts, behavioral prep."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from routerinterp.execution.budget_types import repo_root
from routerinterp.fidelity.behavioral_r3_estimate import (
    behavioral_cost_plan,
    proposed_authorization_row,
)
from routerinterp.fidelity.numerical_policy import (
    POLICY_ID,
    bounded_fidelity_claim,
    locked_policy_dict,
)
from routerinterp.fidelity.prepare_behavioral_continuation import (
    build_behavioral_continuation_prepare_report,
)

EVIDENCE_DIR = Path("execution_records/itr01_r3")
BASELINE_SHA = "ba430356f25baec3862d53f3a1403d08cf8ffdbf"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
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
    claim = bounded_fidelity_claim()
    cost = behavioral_cost_plan()
    auth_row = proposed_authorization_row()
    behavioral = build_behavioral_continuation_prepare_report()
    behavioral = dict(behavioral)
    behavioral["task_id"] = "ITR-01-R3-behavioral-preflight"
    behavioral["path_id"] = "C"
    behavioral["scoring"] = "b1_per_choice"
    behavioral["numerical_policy_id"] = POLICY_ID

    _write_json(out / "locked_numerical_policy.json", policy)
    _write_json(out / "bounded_fidelity_claim.json", claim)
    _write_json(out / "behavioral_cost_plan.json", cost)
    _write_json(out / "proposed_authorization.json", auth_row)
    _write_json(out / "behavioral_preflight.json", behavioral)
    (out / "BASELINE_SHA.txt").write_text(BASELINE_SHA + "\n", encoding="utf-8")

    # Import modal prepare without launching.
    from modal_jobs.behavioral_r3_runtime import write_prepare_report

    modal_prep = write_prepare_report(out)

    hashes = {
        p.name: _sha256_file(p)
        for p in sorted(out.iterdir())
        if p.is_file() and p.suffix in {".json", ".txt", ".md"}
    }
    _write_json(out / "ARTIFACT_HASHES.json", hashes)

    summary = {
        "task_id": "ITR-01-R3",
        "baseline_sha": BASELINE_SHA,
        "policy_id": POLICY_ID,
        "bounded_fidelity_claim_ok": True,
        "two_x_prospective_retirement_documented": (
            out / "two_x_criterion_prospective_retirement.json"
        ).is_file(),
        "outstanding_findings_documented": (
            out / "outstanding_findings.json"
        ).is_file(),
        "behavioral_preflight_ok": bool(behavioral.get("ok")),
        "cost_within_ceiling": bool(cost.get("within_ceiling")),
        "modal_prepare_ok": bool(modal_prep.get("ok")),
        "authorization_status": auth_row.get("status"),
        "no_stock_xllm_install": True,
        "no_differential_rerun": True,
        "no_automatic_retries": True,
        "no_T006": True,
        "paid_execution": False,
        "ok": bool(behavioral.get("ok"))
        and bool(cost.get("within_ceiling"))
        and bool(modal_prep.get("ok")),
    }
    _write_json(out / "SUMMARY.json", summary)
    return summary


def main() -> None:
    report = build_prepare_report()
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
