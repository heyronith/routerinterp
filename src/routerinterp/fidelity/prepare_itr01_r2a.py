"""Write all ITR-01-R2-A audit artifacts ($0)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from routerinterp.execution.budget_types import repo_root
from routerinterp.fidelity.analyze_itr01_r2a import (
    BASELINE_SHA,
    run_full_analysis,
)
from routerinterp.fidelity.prepare_behavioral_continuation import (
    write_behavioral_continuation_artifacts,
)
from routerinterp.fidelity.reconcile_itr01_r2_spend import (
    write_spend_reconciliation_artifacts,
)
from routerinterp.fidelity.stock_fa2_env_spec import write_stock_fa2_diagnosis_artifacts

EVIDENCE_DIR = Path("execution_records/itr01_r2_a")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def write_itr01_r2a_artifacts(*, root: Path | None = None) -> dict[str, Any]:
    root = root or repo_root()
    out = root / EVIDENCE_DIR
    out.mkdir(parents=True, exist_ok=True)

    analysis = run_full_analysis(root=root)
    stock = json.loads(
        write_stock_fa2_diagnosis_artifacts(root=root).read_text(encoding="utf-8")
    )
    behavioral = write_behavioral_continuation_artifacts(root=root)
    spend = write_spend_reconciliation_artifacts(root=root)

    (out / "BASELINE_SHA.txt").write_text(BASELINE_SHA + "\n", encoding="utf-8")
    summary = {
        "task_id": "ITR-01-R2-A",
        "baseline_sha": BASELINE_SHA,
        "paid_execution": False,
        "gpu_execution": False,
        "archive_ok": bool(analysis.get("archive", {}).get("ok")),
        "B_vs_D_ok_scientific": analysis["B_vs_D"]["ok_scientific"],
        "C_vs_D_ok_scientific": analysis["C_vs_D"]["ok_scientific"],
        "path_c_ruling": analysis["path_c_preregistered_ruling"]["ruling"],
        "path_c_satisfies_preregistered": analysis["path_c_preregistered_ruling"][
            "satisfies_preregistered_criteria"
        ],
        "stock_fa2_diagnosis_ok": bool(stock.get("ok")),
        "behavioral_continuation_ready": bool(behavioral.get("ok")),
        "spend_termination_ok": bool(spend.get("ok")),
        "thresholds_unchanged": True,
        "no_T006": True,
        "no_backend_lock": True,
        "no_automatic_retries": True,
        "ok": (
            bool(analysis.get("ok"))
            and bool(stock.get("ok"))
            and bool(behavioral.get("ok"))
            and bool(spend.get("ok"))
        ),
    }
    (out / "SUMMARY.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    hashes = {
        str(p.relative_to(out)): _sha256_file(p)
        for p in sorted(out.rglob("*"))
        if p.is_file() and p.name != "ARTIFACT_HASHES.json"
    }
    (out / "ARTIFACT_HASHES.json").write_text(
        json.dumps(hashes, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    print(json.dumps(write_itr01_r2a_artifacts(), indent=2))
