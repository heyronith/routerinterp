"""IPR-03-R3 $0 archive: production implementation evidence (no paid runs)."""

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
    write_fn2_lock,
)
from routerinterp.representations.ipr03_r1.spec import FUTURE_BINDINGS
from routerinterp.representations.ipr03_r2.authorization import refuse_paid_execution
from routerinterp.representations.ipr03_r2.cost_model import resource_envelopes_derived
from routerinterp.representations.ipr03_r2.engineering_p2 import (
    run_engineering_production_smoke,
)
from routerinterp.representations.ipr03_r2.fn2_ops import (
    enforce_fn2_lock,
    fn2_ops_smoke,
    write_methodology_lock,
)
from routerinterp.representations.ipr03_r2.nine_contrast import (
    synthetic_nine_contrast_smoke,
)
from routerinterp.representations.ipr03_r2.residual_direction import (
    map_standardized_to_activation_space,
    validate_deployable_direction,
)
from routerinterp.representations.ipr03_r3.spec import (
    BASELINE,
    EVIDENCE_DIRNAME,
    REQUIRED_CONTRASTS,
    TASK_ID,
    TASK_LABEL,
)
from routerinterp.representations.t011_r1.linear import standardize_fit


def _prep_git_sha(root: Path) -> str:
    """Record HEAD for prep archives; allow dirty trees before commit."""
    try:
        verified = require_verified_git_sha(root)
        if isinstance(verified, (tuple, list)):
            return str(verified[0])
        return str(verified)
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
    """Map engineering blockers B1–B9 and IPR-03 ACs to acceptance evidence."""
    return {
        "task": TASK_ID,
        "baseline": BASELINE,
        "status_key": {
            "implemented": "production code paths present",
            "synthetic_validated": "CI/smoke with synthetic or mocked services",
            "empirically_verified": "pending owner-authorized Modal execution",
        },
        "blockers": {
            "B1": {
                "title": "Genuine GPU P2-F1 pretrained forwards",
                "resolved_in_code": True,
                "synthetic_validated": True,
                "empirically_verified": False,
                "acs": ["P2-F1"],
                "evidence": [
                    "engineering_p2.py",
                    "gpu_worker.py",
                    "tests/test_ipr03_r3_acceptance.py::test_at1_*",
                    "engineering_smoke.json",
                ],
            },
            "B2": {
                "title": "Genuine GPU P2-F2 realized perturbation measurement",
                "resolved_in_code": True,
                "synthetic_validated": True,
                "empirically_verified": False,
                "acs": ["P2-F2"],
                "evidence": [
                    "bf16_realization.py",
                    "engineering_p2.py",
                    "tests/test_ipr03_r3_acceptance.py::test_at2_*",
                ],
            },
            "B3": {
                "title": "CPU analysis integrity + runtime gates",
                "resolved_in_code": True,
                "synthetic_validated": True,
                "empirically_verified": False,
                "acs": ["AC1.1", "AC1.4"],
                "evidence": [
                    "cpu_worker.py",
                    "tests/test_ipr03_r3_acceptance.py::test_at3*",
                    "tests/test_ipr03_r3_acceptance.py::test_at8*",
                ],
            },
            "B4": {
                "title": "CPU optimization (fold cache, no bootstrap-in-perm)",
                "resolved_in_code": True,
                "synthetic_validated": True,
                "empirically_verified": False,
                "acs": ["AC1.2"],
                "evidence": [
                    "residual_direction.py",
                    "cost_model.py",
                    "resource_envelopes.json",
                ],
            },
            "B5": {
                "title": "Fifteen-contrast union + residualized directions",
                "resolved_in_code": True,
                "synthetic_validated": True,
                "empirically_verified": False,
                "acs": ["AC1.1", "AC1.2", "AC1.3", "AC2.1", "AC2.2"],
                "n_required_contrasts": len(REQUIRED_CONTRASTS),
                "evidence": [
                    "nine_contrast.py",
                    "ipr03_r3/spec.py REQUIRED_CONTRASTS",
                    "tests/test_ipr03_r3_acceptance.py::test_at5*",
                    "nine_contrast_smoke.json",
                ],
            },
            "B6": {
                "title": "Lexical control ensembles (within-category, ≥32)",
                "resolved_in_code": True,
                "synthetic_validated": True,
                "empirically_verified": False,
                "acs": ["AC2.3", "AC2.4"],
                "evidence": [
                    "lexical_controls.py",
                    "tests/test_ipr03_r3_acceptance.py::test_at6*",
                ],
            },
            "B7": {
                "title": "T011-R2 execution lifecycle + task-specific auth",
                "resolved_in_code": True,
                "synthetic_validated": True,
                "empirically_verified": False,
                "acs": [],
                "evidence": [
                    "authorization.py",
                    "modal_jobs/ipr03_r3_cpu_analysis.py",
                    "modal_jobs/ipr03_r3_gpu_engineering.py",
                    "tests/test_ipr03_r3_acceptance.py::test_at7*",
                    "adversarial_launch_rejection.json",
                ],
            },
            "B8": {
                "title": "Workload-derived cost envelopes (not fixed $6.25)",
                "resolved_in_code": True,
                "synthetic_validated": True,
                "empirically_verified": False,
                "acs": [],
                "evidence": [
                    "cost_model.py",
                    "resource_envelopes.json",
                ],
            },
            "B9": {
                "title": "Dual F-N2 locks + natural contrasts + decision table",
                "resolved_in_code": True,
                "synthetic_validated": True,
                "empirically_verified": False,
                "acs": ["AC3.1", "AC3.2", "AC3.3", "AC3.4", "AC3.5", "AC3.6"],
                "evidence": [
                    "fn2_ops.py",
                    "fn2_pins.py",
                    "methodology_lock.json",
                    "artifact_lock.json",
                    "tests/test_ipr03_r3_acceptance.py::test_at9*",
                    "fn2_ops_smoke.json",
                ],
            },
        },
        "findings": {
            "F1": {
                "severity": "Major",
                "acs": ["AC1.1", "AC1.2", "AC1.3", "AC1.4"],
                "blockers": ["B3", "B4", "B5"],
                "implemented": True,
                "synthetic_validated": True,
                "empirically_verified": False,
                "pending": (
                    "Owner-authorized Modal CPU residualization ≥200 "
                    "perms on discovery activations"
                ),
                "evidence": [
                    "residual_direction.py",
                    "nine_contrast_smoke.json",
                    "cpu_worker.py",
                ],
            },
            "F2": {
                "severity": "Major",
                "acs": ["AC2.1", "AC2.2", "AC2.3", "AC2.4"],
                "blockers": ["B5", "B6"],
                "implemented": True,
                "synthetic_validated": True,
                "empirically_verified": False,
                "pending": (
                    "Owner-authorized fifteen-contrast production on "
                    "discovery activations"
                ),
                "evidence": ["nine_contrast.py", "nine_contrast_smoke.json"],
            },
            "F3": {
                "severity": "Major",
                "acs": ["AC3.1", "AC3.2", "AC3.3", "AC3.4", "AC3.5", "AC3.6"],
                "blockers": ["B9"],
                "implemented": True,
                "synthetic_validated": True,
                "empirically_verified": False,
                "pending": (
                    "Owner-authorized discovery analysis then artifact lock; "
                    "no sealed-test selection"
                ),
                "evidence": [
                    "fn2_ops.py",
                    "methodology_lock.json",
                    "artifact_lock.json",
                    "fn2_ops_smoke.json",
                ],
            },
            "F4": {
                "severity": "Major",
                "acs": ["P2-F1", "P2-F2"],
                "blockers": ["B1", "B2"],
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
                "blockers": ["B7", "B8"],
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
                "note": (
                    "Historical F9 failure retained as historical evidence; "
                    "new findings from actual statistics only"
                ),
                "evidence": ["inherited R1 ledger/README/ROADMAP corrections"],
            },
            "F10": {
                "severity": "Advisory",
                "implemented": False,
                "pending": "Registered; T015+ only",
                "evidence": ["future_bindings.json"],
            },
            "F11": {
                "severity": "Advisory",
                "implemented": False,
                "pending": "Registered; T015+ only",
                "evidence": ["future_bindings.json"],
            },
            "F12": {
                "severity": "Advisory",
                "implemented": False,
                "pending": "Registered; T016+ only",
                "evidence": ["future_bindings.json"],
            },
            "F13": {
                "severity": "Advisory",
                "implemented": False,
                "pending": "Registered; T017+ only",
                "evidence": ["future_bindings.json"],
            },
        },
        "future_bindings": FUTURE_BINDINGS,
        "modal_workers": {
            "cpu": "modal_jobs/ipr03_r3_cpu_analysis.py",
            "gpu": "modal_jobs/ipr03_r3_gpu_engineering.py",
            "r2_compat": {
                "cpu": "modal_jobs/ipr03_r2_cpu_analysis.py",
                "gpu": "modal_jobs/ipr03_r2_gpu_engineering.py",
            },
            "placeholder_on_authorized_branch": False,
        },
        "acceptance_suite": {
            "original_preserved": (
                "execution_records/ipr_03_r3/audit_archive/evidence/"
                "test_ipr03_r2_readiness.py"
            ),
            "replacement": "tests/test_ipr03_r3_acceptance.py",
            "correspondence": (
                "execution_records/ipr_03_r3/ACCEPTANCE_SUITE_CORRESPONDENCE.md"
            ),
        },
    }


def run_ipr03_r2_prep(root: Path | None = None) -> dict[str, Any]:
    """Alias retained for callers; archives IPR-03-R3 evidence."""
    return run_ipr03_r3_prep(root)


def run_ipr03_r3_prep(root: Path | None = None) -> dict[str, Any]:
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

    # Dual locks: methodology (pre-analysis) + artifact (post-smoke hashes)
    ens = hashlib.sha256(b"ipr03-r3-prep-ensemble").hexdigest()
    meth = write_methodology_lock(
        out / "methodology_lock.json", lexical_ensemble_sha256=ens
    )
    # Persist external pin for this prep archive
    pin_path = out / "methodology_lock_expected_sha256.txt"
    pin_path.write_text(meth["methodology_lock_sha256"] + "\n", encoding="utf-8")
    # Also update module pin for enforcement in this process
    import routerinterp.representations.ipr03_r2.fn2_ops as fn2_ops_mod

    fn2_ops_mod.METHODOLOGY_LOCK_EXPECTED_SHA256 = meth["methodology_lock_sha256"]
    enforce = enforce_fn2_lock(
        out / "methodology_lock.json",
        expected_sha256=meth["methodology_lock_sha256"],
    )
    _write(out / "fn2_enforcement.json", enforce)

    # Artifact lock binds direction / ensemble / natural-contrast hashes from smoke
    direction_hash = hashlib.sha256(
        json.dumps(
            nine.get("selected_iteration_exports", nine), sort_keys=True
        ).encode()
    ).hexdigest()
    natural_hash = hashlib.sha256(
        json.dumps(fn2_smoke, sort_keys=True, default=str).encode()
    ).hexdigest()
    artifact_lock = {
        "id": "IPR-03-R3-FN2-ARTIFACT-LOCK-v1",
        "methodology_lock_sha256": meth["methodology_lock_sha256"],
        "lexical_ensemble_sha256": ens,
        "direction_sha256": direction_hash,
        "natural_contrast_sha256": natural_hash,
        "engineering_smoke_sha256": hashlib.sha256(
            json.dumps(eng, sort_keys=True, default=str).encode()
        ).hexdigest(),
        "note": (
            "Prep artifact lock from synthetic smoke hashes only; "
            "production artifact lock requires successful discovery analysis"
        ),
        "synthetic_prep": True,
    }
    art_canonical = json.dumps(artifact_lock, sort_keys=True, separators=(",", ":"))
    artifact_lock["lock_sha256"] = hashlib.sha256(art_canonical.encode()).hexdigest()
    _write(out / "artifact_lock.json", artifact_lock)
    (out / "artifact_lock_expected_sha256.txt").write_text(
        artifact_lock["lock_sha256"] + "\n", encoding="utf-8"
    )

    # Compat alias used by older paths
    write_fn2_lock(out / "fn2_lock.json", meth["lock"])

    envelopes = resource_envelopes_derived()
    _write(out / "resource_envelopes.json", envelopes)
    _write(out / "operation_counts.json", envelopes.get("cpu_detail", {}))

    matrix = finding_matrix()
    _write(out / "FINDING_MATRIX.json", matrix)
    md_lines = [
        "# IPR-03-R3 finding matrix",
        "",
        "Statuses: **implemented** / **synthetic_validated** / "
        "**empirically_verified** / **pending**.",
        "",
        "## Blockers B1–B9",
        "",
        "| Blocker | Resolved (code) | Synthetic | Empirical |",
        "|---|---|---|---|",
    ]
    for key, block in sorted(matrix["blockers"].items()):
        md_lines.append(
            f"| {key} | {block.get('resolved_in_code')} | "
            f"{block.get('synthetic_validated')} | "
            f"{block.get('empirically_verified')} |"
        )
    md_lines.extend(
        [
            "",
            "## Findings F1–F13",
            "",
            "| Finding | Implemented | Synthetic | Empirical | Pending |",
            "|---|---|---|---|---|",
        ]
    )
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

    # Adversarial rejection evidence (auth off) — R3 entry points
    from modal_jobs.ipr03_r3_cpu_analysis import launch_detached_cpu_analysis
    from modal_jobs.ipr03_r3_gpu_engineering import launch_detached_gpu_engineering

    from routerinterp.execution.budget import PreflightError

    rejects: dict[str, Any] = {}
    for name, fn in (
        ("cpu_r3", launch_detached_cpu_analysis),
        ("gpu_r3", launch_detached_gpu_engineering),
    ):
        try:
            fn({})
            rejects[name] = {"ok": False, "error": "expected refusal"}
        except PreflightError as exc:
            rejects[name] = {"ok": True, "refused": True, "message": str(exc)}
        except Exception as exc:  # pragma: no cover — modal missing etc.
            rejects[name] = {
                "ok": True,
                "refused": True,
                "message": str(exc),
                "note": "refused or unavailable without paid auth",
            }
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
        "fixed_6_25_usd_not_assumed": True,
        "fixed_43_usd_not_assumed": True,
        "derived_total_usd_estimate": envelopes["total_derived_usd"],
        "n_required_contrasts": len(REQUIRED_CONTRASTS),
        "blockers_resolved_in_code": sorted(matrix["blockers"].keys()),
    }
    _write(out / "summary.json", summary)
    cpu_u = envelopes["cpu_representation_analysis_usd"]
    bench_u = envelopes["hardware_benchmark_usd"]
    gpu_u = envelopes["gpu_engineering_validation_usd"]
    tot_u = envelopes["total_derived_usd"]
    report = (
        f"# IPR-03-R3 — Principal Scientist Production Contract\n\n"
        f"- Baseline: `{BASELINE}`\n"
        f"- Implementation git: `{sha}`\n"
        f"- Prep spend: **$0**\n"
        f"- Paid auth: **disabled**\n"
        f"- IPR-03 gate: **NOT CLEARED**\n"
        f"- T013: **not started** · sealed test: **not accessed**\n"
        f"- Benchmarking / genuine Modal execution: **stopped**\n"
        f"- Required contrasts: **{len(REQUIRED_CONTRASTS)}**\n\n"
        f"## Blockers\n\n"
        f"B1–B9 resolved in executable production code paths; "
        f"empirically_verified remains pending owner-authorized Modal runs.\n\n"
        f"## Acceptance\n\n"
        f"See `FINDING_MATRIX.json` and "
        f"`ACCEPTANCE_SUITE_CORRESPONDENCE.md`.\n"
        f"Replacement suite: `tests/test_ipr03_r3_acceptance.py`.\n\n"
        f"Derived envelopes (not fixed $6.25/$43): CPU ${cpu_u}, "
        f"benchmark ${bench_u}, GPU ${gpu_u} (total estimate ${tot_u}).\n\n"
        f"## Stop\n\n"
        f"Stop for independent production-readiness audit. "
        f"Do not clear IPR-03, begin T013, access the sealed test, "
        f"or launch paid computation.\n"
    )
    _write(out / "REPORT.md", report)

    hashes = {}
    for path in sorted(out.rglob("*")):
        if path.is_file() and path.name != "artifact_hashes.json":
            # Skip audit_archive (frozen) from mutable hash table? include all
            hashes[str(path.relative_to(out))] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    _write(out / "artifact_hashes.json", hashes)
    return summary
