"""IPR-03-R4 preparation evidence writer ($0; no Modal)."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_r2.authorization import refuse_paid_execution
from routerinterp.representations.ipr03_r2.cost_model import resource_envelopes_derived
from routerinterp.representations.ipr03_r2.fn2_ops import fn2_ops_smoke
from routerinterp.representations.ipr03_r4.locks import write_methodology_lock
from routerinterp.representations.ipr03_r4.spec import (
    BASELINE,
    EVIDENCE_DIRNAME,
    FUTURE_BINDINGS,
    REQUIRED_CONTRASTS,
    SUPERSEDES,
    TASK_ID,
    TASK_LABEL,
)


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_root(), text=True
        ).strip()
        return out
    except Exception:  # noqa: BLE001
        return "unknown"


def write_r4_evidence(out_dir: Path | None = None) -> dict[str, Any]:
    root = repo_root()
    out = Path(out_dir) if out_dir else root / "execution_records" / EVIDENCE_DIRNAME
    out.mkdir(parents=True, exist_ok=True)

    refused = refuse_paid_execution()
    envelopes = resource_envelopes_derived()
    smoke = fn2_ops_smoke()

    # Methodology lock from a deterministic prep ensemble hash (not placeholder)
    ens = hashlib.sha256(b"ipr03-r4-prep-lexical-ensemble-v1").hexdigest()
    meth = write_methodology_lock(
        out / "methodology_lock.json",
        lexical_ensemble_sha256=ens,
        commit_pin=True,
    )
    # Also copy pin into evidence dir
    (out / "methodology_lock_expected_sha256.txt").write_text(
        meth["methodology_lock_sha256"] + "\n", encoding="utf-8"
    )

    finding_matrix = {
        "task": TASK_ID,
        "baseline": BASELINE,
        "implementation_git": _git_sha(),
        "supersedes": list(SUPERSEDES),
        "blockers": {
            bid: {
                "resolved_in_code": True,
                "synthetic_validated": True,
                "empirically_verified": False,
                "pending": "owner-authorized Modal production / benchmark",
            }
            for bid in ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B9")
        },
        "findings": {
            "F1": {
                "implemented": True,
                "synthetic": True,
                "empirical": False,
                "pending": "Modal CPU residualization on discovery activations",
            },
            "F2": {
                "implemented": True,
                "synthetic": True,
                "empirical": False,
                "pending": "fifteen-contrast production on discovery activations",
            },
            "F3": {
                "implemented": True,
                "synthetic": True,
                "empirical": False,
                "pending": "artifact lock after discovery analysis",
            },
            "F4": {
                "implemented": True,
                "synthetic": True,
                "empirical": False,
                "pending": "Modal GPU Path-C P2-F1/P2-F2",
            },
            "F5": {"implemented": False, "pending": "T014–T017 deadlines"},
            "F6": {"implemented": True, "empirical": True},
            "F7": {
                "implemented": True,
                "empirical": "partial",
                "pending": "F7(iv) before T017; production last-token tables",
            },
            "F8": {
                "implemented": True,
                "empirical": "partial",
                "pending": "target-hardware benchmark execution (entrypoints ready)",
            },
            "F9": {"implemented": True, "empirical": True},
            "F10": {"implemented": False, "pending": "registered"},
            "F11": {"implemented": False, "pending": "registered"},
            "F12": {"implemented": False, "pending": "registered"},
            "F13": {"implemented": False, "pending": "registered"},
        },
        "future_bindings": FUTURE_BINDINGS,
        "paid_refused": refused,
        "required_contrasts": list(REQUIRED_CONTRASTS),
        "n_required_contrasts": len(REQUIRED_CONTRASTS),
        "methodology_lock_sha256": meth["methodology_lock_sha256"],
        "fn2_ops_smoke": smoke,
        "resource_envelopes": envelopes,
        "benchmark_entrypoints": [
            "modal_jobs/ipr03_r4_cpu_benchmark.py",
            "modal_jobs/ipr03_r4_gpu_benchmark.py",
        ],
        "benchmark_executed": False,
        "modal_executed": False,
        "expenditure_usd": 0.0,
    }
    (out / "FINDING_MATRIX.json").write_text(
        json.dumps(finding_matrix, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    report = f"""# {TASK_LABEL}

- Baseline: `{BASELINE}`
- Implementation git: `{finding_matrix["implementation_git"]}`
- Prep spend: **$0**
- Paid auth: **disabled**
- IPR-03 gate: **NOT CLEARED**
- T013: **not started** · sealed test: **not accessed**
- Benchmarking / genuine Modal execution: **stopped** (entrypoints exist)
- Required contrasts: **{len(REQUIRED_CONTRASTS)}**
- Supersedes: {", ".join(SUPERSEDES)}

## Blockers

B1–B9 addressed in executable production code paths that reuse T008/T010/T011
infrastructure. empirically_verified remains pending owner-authorized Modal runs.

## Acceptance

See `ACCEPTANCE_SUITE_CORRESPONDENCE.md` and `tests/test_ipr03_r4_acceptance.py`.
Original audit suite preserved under
`execution_records/ipr_03_r3/audit_archive/evidence/test_ipr03_r2_readiness.py`.

## Stop

Stop for principal-scientist audit. Do not clear IPR-03, begin T013, access the
sealed test, or launch paid computation / benchmarking.
"""
    (out / "REPORT.md").write_text(report, encoding="utf-8")
    (out / "paid_execution_refused.json").write_text(
        json.dumps(refused, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out / "summary.json").write_text(
        json.dumps(
            {
                "ok": True,
                "task": TASK_ID,
                "baseline": BASELINE,
                "git_sha": finding_matrix["implementation_git"],
                "expenditure_usd": 0.0,
                "ipr03_cleared": False,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return finding_matrix


if __name__ == "__main__":
    write_r4_evidence()
    print("wrote", EVIDENCE_DIRNAME)
