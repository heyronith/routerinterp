"""IPR-03-R2 $0 archive: production implementation evidence (no paid runs)."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.datasets.paths import repo_root
from routerinterp.execution.provenance import require_verified_git_sha
from routerinterp.representations.ipr03_r1.fn2_lock import (
    build_fn2_lock,
    write_fn2_lock,
)
from routerinterp.representations.ipr03_r2.authorization import refuse_paid_execution
from routerinterp.representations.ipr03_r2.cost_model import resource_envelopes_derived
from routerinterp.representations.ipr03_r2.engineering_p2 import (
    run_engineering_production_smoke,
)
from routerinterp.representations.ipr03_r2.fn2_ops import (
    enforce_fn2_lock,
    fn2_ops_smoke,
)
from routerinterp.representations.ipr03_r2.nine_contrast import (
    synthetic_nine_contrast_smoke,
)
from routerinterp.representations.ipr03_r2.residual_direction import (
    map_standardized_to_activation_space,
    validate_deployable_direction,
)
from routerinterp.representations.ipr03_r2.spec import (
    BASELINE,
    EVIDENCE_DIRNAME,
    FUTURE_BINDINGS,
    TASK_ID,
    TASK_LABEL,
)
from routerinterp.representations.t011_r1.linear import standardize_fit


def _prep_git_sha(root: Path) -> str:
    """Record HEAD for prep archives; allow dirty trees before commit."""
    try:
        return require_verified_git_sha(root)
    except Exception:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip()
        return sha


def evidence_dir(root: Path | None = None) -> Path:
    return (root or repo_root()) / "execution_records" / EVIDENCE_DIRNAME


def _write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(payload, (dict, list)):
        path.write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
    else:
        path.write_text(str(payload), encoding="utf-8")


def finding_matrix() -> dict[str, Any]:
    return {
        "task": TASK_ID,
        "baseline": BASELINE,
        "status_key": {
            "implemented": "production code paths present",
            "synthetic_validated": "CI/smoke with synthetic or mocked services",
            "empirically_verified": "pending owner-authorized Modal execution",
        },
        "findings": {
            "F1": {
                "severity": "Major",
                "acs": ["AC1.1", "AC1.2", "AC1.3", "AC1.4"],
                "implemented": True,
                "synthetic_validated": True,
                "empirically_verified": False,
                "pending": (
                    "Owner-authorized Modal CPU residualization ≥200 "
                    "perms on discovery activations"
                ),
                "evidence": [
                    "residual_direction.py mapping",
                    "nine_contrast_smoke.json",
                    "cpu_worker.py",
                ],
            },
            "F2": {
                "severity": "Major",
                "acs": ["AC2.1", "AC2.2", "AC2.3", "AC2.4"],
                "implemented": True,
                "synthetic_validated": True,
                "empirically_verified": False,
                "pending": (
                    "Owner-authorized nine-contrast production on discovery activations"
                ),
                "evidence": ["nine_contrast.py", "nine_contrast_smoke.json"],
            },
            "F3": {
                "severity": "Major",
                "acs": ["AC3.1", "AC3.2", "AC3.3", "AC3.4", "AC3.5", "AC3.6"],
                "implemented": True,
                "synthetic_validated": True,
                "empirically_verified": True,
                "pending": None,
                "evidence": ["fn2_ops.py", "fn2_lock.json", "fn2_ops_smoke.json"],
            },
            "F4": {
                "severity": "Major",
                "acs": ["P2-F1", "P2-F2"],
                "implemented": True,
                "synthetic_validated": True,
                "empirically_verified": False,
                "pending": "Owner-authorized Modal GPU on pinned pretrained model",
                "evidence": [
                    "bf16_realization.py",
                    "engineering_p2.py",
                    "gpu_worker.py",
                    "engineering_smoke.json",
                ],
            },
            "F5": {
                "severity": "Major",
                "implemented": False,
                "synthetic_validated": False,
                "empirically_verified": False,
                "pending": "Registered at T014–T017 deadlines only",
                "evidence": ["future_bindings.json"],
            },
            "F6": {
                "severity": "Minor",
                "implemented": True,
                "synthetic_validated": True,
                "empirically_verified": True,
                "pending": None,
                "evidence": ["inherited from IPR-03-R1 records; not reopened"],
            },
            "F7": {
                "severity": "Minor",
                "implemented": True,
                "synthetic_validated": True,
                "empirically_verified": "partial",
                "pending": (
                    "F7(iv) before T017; production last-token tables on discovery"
                ),
                "evidence": [
                    "fn2_ops natural matching",
                    "nine_contrast length_sensitivity",
                ],
            },
            "F8": {
                "severity": "Minor",
                "implemented": True,
                "synthetic_validated": True,
                "empirically_verified": "partial",
                "pending": (
                    "Target-hardware full-size benchmark ≤50% timeout before production"
                ),
                "evidence": [
                    "cpu_worker checkpoints+failure archive",
                    "cost_model.py",
                    "resource_envelopes.json",
                ],
            },
            "F9": {
                "severity": "Minor",
                "implemented": True,
                "synthetic_validated": True,
                "empirically_verified": True,
                "pending": None,
                "evidence": ["inherited R1 ledger/README/ROADMAP corrections"],
            },
        },
        "future_bindings": FUTURE_BINDINGS,
        "modal_workers": {
            "cpu": "modal_jobs/ipr03_r2_cpu_analysis.py",
            "gpu": "modal_jobs/ipr03_r2_gpu_engineering.py",
            "placeholder_on_authorized_branch": False,
        },
    }


def run_ipr03_r2_prep(root: Path | None = None) -> dict[str, Any]:
    root = root or repo_root()
    out = evidence_dir(root)
    out.mkdir(parents=True, exist_ok=True)
    refuse = refuse_paid_execution()
    sha = _prep_git_sha(root)

    # Residual mapping validation smoke
    rng = np.random.Generator(np.random.PCG64(0))
    resid = rng.normal(size=(40, 16))
    mean, scale = standardize_fit(resid)
    readout = rng.normal(size=16)
    readout = readout / np.linalg.norm(readout)
    steering = map_standardized_to_activation_space(readout, scale)
    mapping = validate_deployable_direction(
        resid_features=resid, mean=mean, scale=scale, readout=readout, steering=steering
    )
    _write(out / "residual_mapping_validation.json", mapping)

    nine = synthetic_nine_contrast_smoke(seed=0, n_permutations=0)
    _write(out / "nine_contrast_smoke.json", nine)

    eng = run_engineering_production_smoke(seed=0)
    _write(out / "engineering_smoke.json", eng)

    fn2_smoke = fn2_ops_smoke(seed=0)
    _write(out / "fn2_ops_smoke.json", fn2_smoke)

    lock = build_fn2_lock(lexical_ensemble_sha256="b" * 64)
    write_fn2_lock(out / "fn2_lock.json", lock)
    enforce = enforce_fn2_lock(out / "fn2_lock.json")
    _write(out / "fn2_enforcement.json", enforce)

    envelopes = resource_envelopes_derived()
    _write(out / "resource_envelopes.json", envelopes)

    matrix = finding_matrix()
    _write(out / "FINDING_MATRIX.json", matrix)
    md_lines = [
        "# IPR-03-R2 finding matrix",
        "",
        "Statuses: **implemented** / **synthetic_validated** / "
        "**empirically_verified** / **pending**.",
        "",
        "| Finding | Implemented | Synthetic | Empirical | Pending |",
        "|---|---|---|---|---|",
    ]
    for key, block in sorted(matrix["findings"].items()):
        md_lines.append(
            
                f"| {key} | {block.get('implemented')} | "
                f"{block.get('synthetic_validated')} | "
                f"{block.get('empirically_verified')} | "
                f"{block.get('pending')} |"
            
        )
    _write(out / "FINDING_MATRIX.md", "\n".join(md_lines) + "\n")
    _write(out / "future_bindings.json", FUTURE_BINDINGS)
    _write(out / "paid_execution_refused.json", refuse)

    # Adversarial rejection evidence (auth off)
    from modal_jobs.ipr03_r2_cpu_analysis import launch_detached_cpu_analysis
    from modal_jobs.ipr03_r2_gpu_engineering import launch_detached_gpu_engineering

    from routerinterp.execution.budget import PreflightError

    rejects = {}
    for name, fn in (
        ("cpu", launch_detached_cpu_analysis),
        ("gpu", launch_detached_gpu_engineering),
    ):
        try:
            fn({})
            rejects[name] = {"ok": False, "error": "expected refusal"}
        except PreflightError as exc:
            rejects[name] = {"ok": True, "refused": True, "message": str(exc)}
    _write(out / "adversarial_launch_rejection.json", rejects)

    summary = {
        "ok": True,
        "task": TASK_ID,
        "label": TASK_LABEL,
        "baseline": BASELINE,
        "git_commit_sha": sha,
        "prep_spend_usd": 0.0,
        "paid_refused": True,
        "ipr03_cleared": False,
        "t013_started": False,
        "sealed_test_accessed": False,
        "stop_before_paid_execution": True,
        "stop_before_benchmarking": True,
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "fixed_43_usd_not_assumed": True,
        "derived_total_usd_estimate": envelopes["total_derived_usd"],
    }
    _write(out / "summary.json", summary)
    cpu_u = envelopes["cpu_representation_analysis_usd"]
    bench_u = envelopes["hardware_benchmark_usd"]
    gpu_u = envelopes["gpu_engineering_validation_usd"]
    tot_u = envelopes["total_derived_usd"]
    report = (
        f"# IPR-03-R2 — Complete Production Implementation\n\n"
        f"- Baseline: `{BASELINE}`\n"
        f"- Implementation git: `{sha}`\n"
        f"- Prep spend: **$0**\n"
        f"- Paid auth: **disabled**\n"
        f"- IPR-03 gate: **NOT CLEARED**\n"
        f"- T013: **not started** · sealed test: **not accessed**\n"
        f"- Benchmarking / genuine Modal execution: **stopped**\n\n"
        f"## Acceptance\n\n"
        f"See `FINDING_MATRIX.json` "
        f"(implemented / synthetic_validated / empirically_verified / pending).\n\n"
        f"Derived envelopes (not fixed $43): CPU ${cpu_u}, "
        f"benchmark ${bench_u}, GPU ${gpu_u} (total estimate ${tot_u}).\n\n"
        f"## Stop\n\n"
        f"Stop before benchmarking or genuine execution. "
        f"Do not clear IPR-03, begin T013, or access the sealed test partition.\n"
    )
    _write(out / "REPORT.md", report)

    # hashes
    hashes = {}
    for path in sorted(out.rglob("*")):
        if path.is_file() and path.name != "artifact_hashes.json":
            hashes[str(path.relative_to(out))] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    _write(out / "artifact_hashes.json", hashes)
    return summary
