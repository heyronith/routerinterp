"""T012-D-R2 closeout: hardened gates + authorized Modal cal→analysis."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from routerinterp.datasets.paths import repo_root
from routerinterp.execution.budget import PreflightError
from routerinterp.execution.provenance import require_verified_git_sha
from routerinterp.representations.t012.calibration_d import (
    REQUIRED_CALIBRATION_SCENARIOS,
    run_calibration_suite,
)
from routerinterp.representations.t012.integrity_d import correction_dir
from routerinterp.representations.t012.readiness_d import (
    justify_resource_envelope,
    seal_calibration_artifacts,
    verify_routing_input_provenance,
)
from routerinterp.representations.t012.spec_d import (
    AMENDMENT_ID,
    CALIBRATION_AUTHORIZED,
    CALIBRATION_EXECUTE_ENV,
    CALIBRATION_RUN_ID,
    CLAIM_BOUNDARIES,
    CPU_ANALYSIS_AUTHORIZED,
    CPU_ANALYSIS_EXECUTE_ENV,
    GPU_REEXTRACTION_AUTHORIZED,
    N_NULL_RESAMPLES_TARGET,
    PAID_EXECUTE_ENV,
    PAID_EXECUTION_AUTHORIZED,
    PROJECTED_COMBINED_CPU_ENVELOPE_USD,
    ROUTING_ANALYSIS_RUN_ID,
    STATISTICAL_AMENDMENT,
    TASK_ID,
)

READINESS_TASK_ID = "T012-D-R2"
READINESS_BASELINE = "2eb9cb9c1d148ab6ac19bc6a9665fa510c5205b2"


def _write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(payload, (dict, list)):
        path.write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
    else:
        path.write_text(str(payload), encoding="utf-8")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def r2_evidence_dir(root: Path | None = None) -> Path:
    return correction_dir(root) / "r2_closeout"


def run_t012_d_r2_prep(*, root: Path | None = None) -> dict[str, Any]:
    """$0 prep: MC-bounded acceptance wiring, seals, provenance, envelope."""
    root = root or repo_root()
    out = r2_evidence_dir(root)
    out.mkdir(parents=True, exist_ok=True)

    unit = run_calibration_suite(
        mode="unit", n_sims=3, n_resamples=24, n_family_reps=1
    )
    _write(out / "calibration_unit_suite.json", unit)

    envelope = justify_resource_envelope(n_bench_iters=1, production_size=True)
    _write(out / "resource_envelope_justification.json", envelope)

    provenance = verify_routing_input_provenance(root=root)
    _write(out / "routing_input_provenance.json", provenance)

    # Synthetic seal exercise on unit suite artifact
    tmp_cal = out / "seal_exercise"
    tmp_cal.mkdir(parents=True, exist_ok=True)
    _write(tmp_cal / "calibration.json", unit)
    sha, tree = require_verified_git_sha(allow_dirty=True)
    seal = seal_calibration_artifacts(
        retrieved_dir=tmp_cal, git_commit_sha=sha, billing=None
    )
    _write(out / "calibration_seal_exercise.json", seal)

    gates = {
        "required_scenarios": list(REQUIRED_CALIBRATION_SCENARIOS),
        "unit_declares_success": unit.get("declares_calibration_success"),
        "unit_has_mc_bounds": bool(unit.get("mc_bounds")),
        "unit_checks": unit.get("checks"),
        "envelope_ok": envelope.get("ok"),
        "envelope_reconciled": envelope.get("reconciled"),
        "provenance_ok": provenance.get("ok"),
        "seal_ok": seal.get("ok"),
        "n_null_resamples_target": N_NULL_RESAMPLES_TARGET,
        "complete_resample_counts_required": True,
        "statistical_amendment_id": AMENDMENT_ID,
        "hypothesis_family_unchanged": True,
        "exploratory_claim_boundaries": CLAIM_BOUNDARIES.get("exploratory_only"),
        "auth_flags": {
            "PAID_EXECUTION_AUTHORIZED": PAID_EXECUTION_AUTHORIZED,
            "CALIBRATION_AUTHORIZED": CALIBRATION_AUTHORIZED,
            "CPU_ANALYSIS_AUTHORIZED": CPU_ANALYSIS_AUTHORIZED,
            "GPU_REEXTRACTION_AUTHORIZED": GPU_REEXTRACTION_AUTHORIZED,
        },
        "combined_envelope_usd": PROJECTED_COMBINED_CPU_ENVELOPE_USD,
    }
    _write(out / "readiness_gates.json", gates)

    unresolved: list[str] = []
    if unit.get("declares_calibration_success"):
        unresolved.append("unit_must_not_declare_success")
    if not envelope.get("ok"):
        unresolved.append("envelope_not_reconciled")
    if not provenance.get("ok"):
        unresolved.append("routing_provenance_failed")
    if not seal.get("ok"):
        unresolved.append("seal_exercise_failed")

    summary = {
        "ok": bool(
            not unresolved
            and not PAID_EXECUTION_AUTHORIZED
            and not GPU_REEXTRACTION_AUTHORIZED
            and STATISTICAL_AMENDMENT["id"] == AMENDMENT_ID
        ),
        "task": READINESS_TASK_ID,
        "parent_task": TASK_ID,
        "baseline": READINESS_BASELINE,
        "git_commit_sha": sha,
        "working_tree": tree,
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "prep_spend_usd": 0.0,
        "unresolved_findings": unresolved,
        "stop_before_paid_until_ci_and_auth": True,
        "no_gpu": True,
        "no_automatic_retries": True,
    }
    hashes = {
        str(p.relative_to(out)): _sha256_file(p)
        for p in sorted(out.rglob("*"))
        if p.is_file()
    }
    summary["artifact_hashes"] = hashes
    _write(out / "summary.json", summary)
    (out / "REPORT.md").write_text(
        f"""# {READINESS_TASK_ID} — Integrated Calibration and Analysis Closeout

- Baseline: `{READINESS_BASELINE}`
- Prep git: `{sha}` (tree={tree})
- Envelope reconciled: {envelope.get('reconciled')}
- Provenance: {'PASS' if provenance.get('ok') else 'FAIL'}
- Amendment: `{AMENDMENT_ID}` (unchanged; exploratory)
- Paid auth: **{PAID_EXECUTION_AUTHORIZED}**
- Prep spend: $0

## Next

After green CI and owner-authorized flag flip: one detached Modal calibration;
genuine analysis only if acceptance+integrity pass. No retries/GPU.
""",
        encoding="utf-8",
    )
    return summary


def enable_paid_env() -> None:
    os.environ[PAID_EXECUTE_ENV] = "1"
    os.environ[CALIBRATION_EXECUTE_ENV] = "1"
    os.environ[CPU_ANALYSIS_EXECUTE_ENV] = "1"


def disable_paid_env() -> None:
    for key in (PAID_EXECUTE_ENV, CALIBRATION_EXECUTE_ENV, CPU_ANALYSIS_EXECUTE_ENV):
        os.environ.pop(key, None)


def archive_calibration_failure(
    *,
    root: Path | None = None,
    launch: dict[str, Any] | None = None,
    monitor: dict[str, Any] | None = None,
    reason: str,
) -> dict[str, Any]:
    root = root or repo_root()
    out = r2_evidence_dir(root) / "calibration_failure"
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "ok": False,
        "failed": True,
        "reason": reason,
        "launch": launch,
        "monitor": monitor,
        "no_redesign": True,
        "no_retry": True,
        "recorded_at_utc": datetime.now(UTC).isoformat(),
    }
    _write(out / "failure.json", payload)
    (out / "FAILURE.md").write_text(
        f"# Calibration failure archived\n\nReason: {reason}\n\n"
        "No methodology redesign or automatic retry.\n",
        encoding="utf-8",
    )
    return payload


def run_authorized_calibration_then_analysis(
    *,
    root: Path | None = None,
    backend: Any | None = None,
) -> dict[str, Any]:
    """One-shot Modal calibration → gated analysis. No retries."""
    from routerinterp.representations.t012.execute_modal_d import (
        analysis_evidence_dir,
        calibration_evidence_dir,
        launch_calibration_live,
        launch_cpu_analysis_live,
        recover_monitor_from_launch_state,
        retrieve_and_seal,
    )
    from routerinterp.representations.t012.readiness_d import (
        calibration_acceptance_path,
        calibration_acceptance_satisfied,
    )

    root = root or repo_root()
    if not (
        PAID_EXECUTION_AUTHORIZED
        and CALIBRATION_AUTHORIZED
        and CPU_ANALYSIS_AUTHORIZED
    ):
        raise PreflightError("paid authorization flags must be enabled for R2 run")
    if GPU_REEXTRACTION_AUTHORIZED:
        raise PreflightError("GPU re-extraction must remain disabled")
    enable_paid_env()
    out = r2_evidence_dir(root)
    out.mkdir(parents=True, exist_ok=True)

    cal_launch = launch_calibration_live(
        root=root, backend=backend, allow_dirty=False
    )
    _write(out / "calibration_launch.json", cal_launch)
    cal_state_path = calibration_evidence_dir(root) / "launch_state.json"
    cal_mon = recover_monitor_from_launch_state(
        launch_state_path=cal_state_path, backend=backend
    )
    _write(out / "calibration_monitor.json", cal_mon)
    if not cal_mon.get("ok"):
        return archive_calibration_failure(
            root=root,
            launch=cal_launch,
            monitor=cal_mon,
            reason="calibration_monitor_not_ok",
        )

    cal_retrieved = calibration_evidence_dir(root) / "retrieved"
    if backend is not None:
        retrieve_and_seal(
            backend=backend,
            remote=f"t012/{CALIBRATION_RUN_ID}",
            retrieved_dir=cal_retrieved,
            git_commit_sha=cal_launch["state"]["git_commit_sha"],
            billing=cal_mon.get("billing"),
            calibration=True,
        )
    else:
        from routerinterp.representations.t011_r2.t010_reuse import (
            modal_volume_get_directory,
        )

        modal_volume_get_directory(f"t012/{CALIBRATION_RUN_ID}", cal_retrieved)

    seal = seal_calibration_artifacts(
        retrieved_dir=cal_retrieved,
        git_commit_sha=cal_launch["state"]["git_commit_sha"],
        billing=cal_mon.get("billing"),
    )
    # Promote acceptance into canonical gate path
    src_acc = cal_retrieved / "acceptance.json"
    if not src_acc.is_file():
        return archive_calibration_failure(
            root=root,
            launch=cal_launch,
            monitor=cal_mon,
            reason="acceptance_artifact_missing",
        )
    dest_acc = calibration_acceptance_path(root)
    dest_acc.parent.mkdir(parents=True, exist_ok=True)
    dest_acc.write_bytes(src_acc.read_bytes())
    if not calibration_acceptance_satisfied(root):
        return archive_calibration_failure(
            root=root,
            launch=cal_launch,
            monitor={**cal_mon, "seal": seal},
            reason="calibration_acceptance_gate_failed",
        )

    # Genuine analysis — same SHA, no redesign
    an_launch = launch_cpu_analysis_live(
        root=root, backend=backend, allow_dirty=False
    )
    _write(out / "analysis_launch.json", an_launch)
    an_state = analysis_evidence_dir(root) / "launch_state.json"
    an_mon = recover_monitor_from_launch_state(
        launch_state_path=an_state, backend=backend
    )
    _write(out / "analysis_monitor.json", an_mon)
    an_retrieved = analysis_evidence_dir(root) / "retrieved"
    if backend is not None:
        retrieve_and_seal(
            backend=backend,
            remote=f"t012/{ROUTING_ANALYSIS_RUN_ID}",
            retrieved_dir=an_retrieved,
            git_commit_sha=an_launch["state"]["git_commit_sha"],
            billing=an_mon.get("billing"),
            calibration=False,
        )
    else:
        from routerinterp.representations.t011_r2.t010_reuse import (
            modal_volume_get_directory,
        )

        modal_volume_get_directory(
            f"t012/{ROUTING_ANALYSIS_RUN_ID}", an_retrieved
        )

    result = {
        "ok": bool(an_mon.get("ok") and seal.get("ok")),
        "task": READINESS_TASK_ID,
        "calibration": {
            "launch": cal_launch,
            "monitor": cal_mon,
            "seal": seal,
            "accepted": True,
        },
        "analysis": {"launch": an_launch, "monitor": an_mon},
        "billing": {
            "calibration": cal_mon.get("billing"),
            "analysis": an_mon.get("billing"),
        },
        "verified_termination": {
            "calibration": cal_mon.get("termination"),
            "analysis": an_mon.get("termination"),
        },
        "no_gpu": True,
        "no_automatic_retries": True,
        "exploratory": True,
        "statistical_amendment_id": AMENDMENT_ID,
    }
    _write(out / "execution_result.json", result)
    return result
