"""$0 IPR-03-R1 prep archive: matrix, locks, envelopes, records."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from routerinterp.datasets.paths import repo_root
from routerinterp.execution.provenance import require_verified_git_sha
from routerinterp.representations.ipr03_r1.analysis_cpu import run_cpu_prep_smoke
from routerinterp.representations.ipr03_r1.authorization import refuse_paid_execution
from routerinterp.representations.ipr03_r1.engineering_gates import (
    run_engineering_prep_smoke,
)
from routerinterp.representations.ipr03_r1.fn2_lock import (
    assert_fn2_lock_intact,
    write_fn2_lock,
)
from routerinterp.representations.ipr03_r1.infrastructure import (
    project_runtime,
    resource_envelopes,
    write_chunk_checkpoint,
)
from routerinterp.representations.ipr03_r1.records import write_records
from routerinterp.representations.ipr03_r1.spec import (
    BASELINE,
    EVIDENCE_DIRNAME,
    FUTURE_BINDINGS,
    TASK_ID,
    TASK_LABEL,
)


def evidence_dir(root: Path | None = None) -> Path:
    root = root or repo_root()
    return root / "execution_records" / EVIDENCE_DIRNAME


def _write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(payload, (dict, list)):
        path.write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
    else:
        path.write_text(str(payload), encoding="utf-8")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finding_matrix() -> dict[str, Any]:
    return {
        "task": TASK_ID,
        "baseline": BASELINE,
        "findings": {
            "F1": {
                "severity": "Major",
                "blocks": "T013",
                "acs": ["AC1.1", "AC1.2", "AC1.3", "AC1.4"],
                "implemented": True,
                "empirically_verified": False,
                "pending": "Modal CPU production residualized directions + ≥200 perms",
                "evidence": [
                    "claim_boundaries.json",
                    "cpu_prep_smoke.json",
                    "lexical_controls plan in cpu_prep_smoke",
                ],
            },
            "F2": {
                "severity": "Major",
                "blocks": "T013",
                "acs": ["AC2.1", "AC2.2", "AC2.3", "AC2.4"],
                "implemented": True,
                "empirically_verified": False,
                "pending": (
                    "Nine-contrast nested production run on discovery "
                    "activations"
                ),
                "evidence": ["contrast_plan in cpu_prep_smoke.json", "claim_narrowing"],
            },
            "F3": {
                "severity": "Major",
                "blocks": "T013",
                "acs": ["AC3.1", "AC3.2", "AC3.3", "AC3.4", "AC3.5", "AC3.6"],
                "implemented": True,
                "empirically_verified": True,
                "pending": None,
                "evidence": ["fn2_lock.json", "tests/test_ipr03_r1.py lock hash"],
            },
            "F4": {
                "severity": "Major",
                "blocks": "T013_execution",
                "acs": ["P2-F1", "P2-F2", "F11_natural_value_patching_prep"],
                "implemented": True,
                "empirically_verified": False,
                "pending": "Owner-authorized Modal GPU engineering validation",
                "evidence": ["engineering_prep_smoke.json"],
            },
            "F5": {
                "severity": "Major",
                "blocks": "T014-T017_at_deadlines",
                "implemented": False,
                "empirically_verified": False,
                "pending": "Registered only — do not implement T014–T017 science now",
                "evidence": ["future_bindings.json"],
            },
            "F6": {
                "severity": "Minor",
                "implemented": True,
                "empirically_verified": True,
                "pending": None,
                "evidence": [
                    "t012_supersession_notice.md",
                    "claim_boundaries.json",
                ],
            },
            "F7": {
                "severity": "Minor",
                "implemented": True,
                "empirically_verified": "partial",
                "pending": (
                    "F7(iv) before T017 lock; production last-token "
                    "tables on discovery"
                ),
                "evidence": [
                    "last_token_identity_plan.json",
                    "qualitative_findings_archive.json",
                ],
            },
            "F8": {
                "severity": "Minor",
                "blocks": "any_Phase4_paid_run",
                "implemented": True,
                "empirically_verified": "partial",
                "pending": (
                    "Target-hardware full-size benchmark ≤50% timeout "
                    "before production"
                ),
                "evidence": [
                    "infrastructure_prep.json",
                    "tests/test_ipr03_r1.py FunctionTimeoutError archive",
                ],
            },
            "F9": {
                "severity": "Minor",
                "implemented": True,
                "empirically_verified": True,
                "pending": None,
                "evidence": ["audit_dispositions.json", "README.md", "ROADMAP.md"],
            },
            "F10": {"severity": "Advisory", "registered": True},
            "F11": {"severity": "Advisory", "prepared_in_engineering_gates": True},
            "F12": {"severity": "Advisory", "registered": True},
            "F13": {"severity": "Advisory", "registered": True},
        },
        "future_bindings": FUTURE_BINDINGS,
    }


def run_ipr03_r1_prep(*, root: Path | None = None) -> dict[str, Any]:
    root = root or repo_root()
    out = evidence_dir(root)
    out.mkdir(parents=True, exist_ok=True)

    refuse = refuse_paid_execution()
    cpu = run_cpu_prep_smoke(seed=0)
    eng = run_engineering_prep_smoke(dim=64, seed=1)
    lock_path = out / "fn2_lock.json"
    write_fn2_lock(lock_path)
    lock_check = assert_fn2_lock_intact(lock_path)
    envelopes = resource_envelopes()
    # Example runtime projection using T011-R1 measured seconds/permutation
    runtime = project_runtime(seconds_per_unit=218.49, n_units=9 * 7 * 200)
    ckpt = write_chunk_checkpoint(
        out / "checkpoints",
        chunk_id="prep_smoke",
        payload={"kind": "prep", "ok": True},
    )
    matrix = finding_matrix()

    _write(out / "FINDING_MATRIX.json", matrix)
    _write(out / "cpu_prep_smoke.json", cpu)
    _write(out / "engineering_prep_smoke.json", eng)
    _write(out / "resource_envelopes.json", envelopes)
    _write(out / "runtime_projection_example.json", runtime)
    _write(out / "infrastructure_prep.json", {"checkpoint": ckpt, "runtime": runtime})
    _write(out / "future_bindings.json", FUTURE_BINDINGS)
    _write(out / "paid_execution_refused.json", refuse)
    records = write_records(out)
    _write(out / "records_write.json", records)

    sha, tree = require_verified_git_sha(allow_dirty=True)
    summary = {
        "ok": bool(refuse["refused"] and lock_check["ok"] and cpu["ok"] and eng["ok"]),
        "task": TASK_ID,
        "label": TASK_LABEL,
        "baseline": BASELINE,
        "git_commit_sha": sha,
        "working_tree": tree,
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "prep_spend_usd": 0.0,
        "paid_refused": refuse["refused"],
        "ipr03_cleared": False,
        "t013_started": False,
        "sealed_test_accessed": False,
        "stop_before_paid_execution": True,
    }
    _write(out / "summary.json", summary)

    report = f"""# {TASK_LABEL}

- Baseline: `{BASELINE}`
- Prep git: `{sha}` (tree={tree})
- Prep spend: **$0**
- Paid auth: **disabled**
- IPR-03 gate: **NOT CLEARED**
- T013: **not started** · sealed test: **not accessed**

## Acceptance status

See `FINDING_MATRIX.json` for implemented / empirically verified / pending.

F-N2 lock: `{lock_check["lock_sha256"]}` (`fn2_lock.json`).

## Stop

Stop before paid execution. Do not clear IPR-03, begin T013, or access the
sealed test partition.
"""
    (out / "REPORT.md").write_text(report, encoding="utf-8")
    (out / "FINDING_MATRIX.md").write_text(
        "# IPR-03-R1 finding matrix\n\n"
        "Machine-readable: `FINDING_MATRIX.json`.\n\n"
        "Distinction: **implemented** (code/docs present), "
        "**empirically_verified** (tests/smoke or production evidence), "
        "**pending** (requires owner-authorized Modal or later deadline).\n",
        encoding="utf-8",
    )

    hashes = {
        str(p.relative_to(out)): _sha(p)
        for p in sorted(out.rglob("*"))
        if p.is_file() and p.name != "artifact_hashes.json"
    }
    _write(out / "artifact_hashes.json", hashes)
    return summary


if __name__ == "__main__":
    print(json.dumps(run_ipr03_r1_prep(), indent=2, sort_keys=True))
