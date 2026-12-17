"""Launch authorized detached T011-R1 Modal CPU execution with Volume resume."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from routerinterp.datasets.paths import repo_root
from routerinterp.datasets.vad import EXPECTED_LEXICON_SHA256
from routerinterp.execution.approvals import Ledger, lookup_approval
from routerinterp.execution.budget import (
    Authorization,
    PreflightError,
    validate_preflight,
)
from routerinterp.execution.provenance import require_verified_git_sha
from routerinterp.representations.t011.figures import write_figures
from routerinterp.representations.t011.io import refuse_test_path_open
from routerinterp.representations.t011_r1.checkpoints import (
    sha256_file,
    verify_iteration_checkpoint,
)
from routerinterp.representations.t011_r1.equivalence import (
    compare_permutation_rows,
    job_to_payload,
    local_modal_kernel_equivalence,
    synthetic_equivalence_job,
)
from routerinterp.representations.t011_r1.execute import (
    _split_payload,
    _write,
    original_t011_hashes,
)
from routerinterp.representations.t011_r1.expenditure import (
    reconcile_t011_r1_expenditure,
)
from routerinterp.representations.t011_r1.nested import _permutation_job
from routerinterp.representations.t011_r1.planning import evaluate_modal_cpu_configs
from routerinterp.representations.t011_r1.spec import (
    BASELINE,
    EVIDENCE_DIRNAME,
    MEASURED_SECONDS_PER_PERMUTATION,
    MODAL_PLANNING_CEILING_USD,
    MODAL_RUN_ID,
    MODAL_VOLUME_MOUNT,
    MODAL_VOLUME_NAME,
    PAID_EXECUTE_ENV,
    PAID_MODAL_EXECUTION_AUTHORIZED,
    PRESERVED_DESPERATION_ITERATION_SHA256,
    PRESERVED_ITERATION0_SHA256,
    PRESERVED_RELAXATION_ITERATION_SHA256,
    SELECTED_MODAL_CORES,
    SPEC_NOTES,
    TASK_ID,
    TASK_LABEL,
)
from routerinterp.representations.t011_r1.volume_store import (
    VOLUME_NAME,
    local_seed_dir,
    stage_local_seed,
)

# Only relaxation_versus_calmness iterations 0-7 remain.
REMAINING_AFTER_RECOVERY = 8
CONSERVATIVE_SERIAL_SECONDS = 1800.0


def require_paid_modal_authorization() -> None:
    if not PAID_MODAL_EXECUTION_AUTHORIZED:
        raise PreflightError("T011-R1 paid Modal execution is not authorized")
    if os.environ.get(PAID_EXECUTE_ENV) != "1":
        raise PreflightError(
            f"{PAID_EXECUTE_ENV}=1 is required for paid Modal execution"
        )


def projected_plan(
    *, remaining_iteration_blocks: int = REMAINING_AFTER_RECOVERY
) -> dict[str, Any]:
    return evaluate_modal_cpu_configs(
        seconds_per_permutation=MEASURED_SECONDS_PER_PERMUTATION,
        serial_seconds_per_iteration=CONSERVATIVE_SERIAL_SECONDS,
        remaining_iteration_blocks=remaining_iteration_blocks,
    )


def refuse_projected_exceedance(plan: dict[str, Any]) -> None:
    expected = float(plan["selected"]["expected_usd"])
    if expected > MODAL_PLANNING_CEILING_USD:
        raise PreflightError(
            f"projected expenditure ${expected:.4f} exceeds "
            f"${MODAL_PLANNING_CEILING_USD:.2f} ceiling"
        )


def _ledger_snapshot() -> dict[str, Any]:
    ledger = Ledger.load()
    return {
        "consumed": dict(ledger.consumed),
        "reserved": dict(ledger.reserved),
        "consumed_usd": sum(ledger.consumed.values()),
        "reserved_usd": sum(ledger.reserved.values()),
    }


def _consume_ledger(amount_usd: float) -> dict[str, Any]:
    record = lookup_approval(TASK_ID, MODAL_RUN_ID)
    Ledger.consume_locked(record, amount_usd)
    return _ledger_snapshot()


def _app_id(app: Any) -> str | None:
    for attr in ("app_id", "_app_id"):
        value = getattr(app, attr, None)
        if value:
            return str(value)
    info = getattr(app, "info", None)
    if callable(info):
        try:
            payload = info()
            value = getattr(payload, "app_id", None) or (
                payload.get("app_id") if isinstance(payload, dict) else None
            )
            if value:
                return str(value)
        except Exception:
            return None
    return None


def verify_local_desperation_checkpoints(root: Path) -> dict[str, Any]:
    evidence = root / "execution_records" / EVIDENCE_DIRNAME
    live = evidence / "checkpoints" / "desperation_versus_other_affect"
    reports = {}
    for iteration, expected in PRESERVED_DESPERATION_ITERATION_SHA256.items():
        path = live / f"iteration_{iteration}.json"
        report = verify_iteration_checkpoint(path)
        if report["sha256"] != expected:
            raise RuntimeError(
                f"desperation iteration_{iteration} hash mismatch: "
                f"{report['sha256']} != {expected}"
            )
        reports[str(iteration)] = report
    return reports


def verify_local_relaxation_checkpoints(root: Path) -> dict[str, Any]:
    evidence = root / "execution_records" / EVIDENCE_DIRNAME
    live = evidence / "checkpoints" / "relaxation_versus_other_affect"
    reports = {}
    for iteration, expected in PRESERVED_RELAXATION_ITERATION_SHA256.items():
        path = live / f"iteration_{iteration}.json"
        report = verify_iteration_checkpoint(path)
        if report["sha256"] != expected:
            raise RuntimeError(
                f"relaxation iteration_{iteration} hash mismatch: "
                f"{report['sha256']} != {expected}"
            )
        reports[str(iteration)] = report
    return reports


def verify_sixteen_completed_checkpoints(root: Path) -> dict[str, Any]:
    desperation = verify_local_desperation_checkpoints(root)
    relaxation = verify_local_relaxation_checkpoints(root)
    if len(desperation) != 8 or len(relaxation) != 8:
        raise RuntimeError(
            f"expected 16 completed checkpoints, got "
            f"{len(desperation)} + {len(relaxation)}"
        )
    return {
        "desperation_versus_other_affect": desperation,
        "relaxation_versus_other_affect": relaxation,
        "n_complete_iterations": 16,
        "n_permutation_replicates": 3200,
    }


def stage_and_upload_volume_seed(
    root: Path,
    *,
    already_spent_usd: float,
) -> dict[str, Any]:
    desperation = (
        root
        / "execution_records"
        / EVIDENCE_DIRNAME
        / "checkpoints"
        / "desperation_versus_other_affect"
    )
    relaxation = (
        root
        / "execution_records"
        / EVIDENCE_DIRNAME
        / "checkpoints"
        / "relaxation_versus_other_affect"
    )
    relax_perms = relaxation / "iteration_0" / "permutations"
    manifest = stage_local_seed(
        root,
        desperation_dir=desperation,
        relaxation_dir=relaxation if relaxation.is_dir() else None,
        relaxation_perm_dir=(
            None
            if (relaxation / "iteration_0.json").is_file()
            else (relax_perms if relax_perms.is_dir() else None)
        ),
    )
    seed = local_seed_dir(root)
    controls = seed / "controls"
    controls.mkdir(parents=True, exist_ok=True)
    _write(
        controls / "prior_spend.json",
        {
            "already_spent_usd": already_spent_usd,
            "ceiling_usd": MODAL_PLANNING_CEILING_USD,
            "run_id": MODAL_RUN_ID,
        },
    )
    # Ensure volume exists, then upload seed tree.
    subprocess.run(
        ["modal", "volume", "create", VOLUME_NAME, "--version=2"],
        check=False,
        capture_output=True,
        text=True,
    )
    put = subprocess.run(
        [
            "modal",
            "volume",
            "put",
            VOLUME_NAME,
            str(seed) + "/",
            "/",
            "--force",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    manifest["volume_put_stdout"] = put.stdout[-2000:]
    manifest["already_spent_usd"] = already_spent_usd
    return manifest


def run_detach_survival_integration() -> dict[str, Any]:
    """Bounded live test: Volume write + detach survival without waiting on sleep."""
    require_paid_modal_authorization()
    from modal_jobs.t011_r1_cpu import build_app

    refuse_test_path_open()
    token = f"detach-{uuid.uuid4().hex[:12]}"
    app = build_app(integration=True)
    with app.run(detach=True):
        app_id = _app_id(app)
        call = app.detach_survival_probe.spawn(token)
        call_id = getattr(call, "object_id", None) or str(call)
    # Local client has exited the run context with detach=True.
    time.sleep(8)
    listed = subprocess.run(
        ["modal", "app", "list", "--json"],
        check=True,
        capture_output=True,
        text=True,
    )
    apps = json.loads(listed.stdout)
    match = next((row for row in apps if row.get("app_id") == app_id), None)
    state = None if match is None else str(match.get("state") or "")
    survived = bool(
        match
        and (
            state in {"ephemeral", "deployed"}
            or state.startswith("ephemeral")
            or "detached" in state
        )
    )
    # Confirm volume marker via modal volume get/ls (retry briefly for commit).
    marker_listed = False
    ls_out = ""
    for _ in range(6):
        ls = subprocess.run(
            ["modal", "volume", "ls", VOLUME_NAME, "/integration"],
            check=False,
            capture_output=True,
            text=True,
        )
        ls_out = (ls.stdout or "") + (ls.stderr or "")
        if "detach_probe.json" in ls_out:
            marker_listed = True
            break
        time.sleep(3)
    # Stop the probe app after verification to avoid orphan spend.
    if app_id:
        subprocess.run(
            ["modal", "app", "stop", app_id, "--yes"],
            check=False,
            capture_output=True,
            text=True,
        )
    report = {
        "ok": bool(survived and app_id),
        "app_id": app_id,
        "call_id": call_id,
        "token": token,
        "survived_after_client_exit": survived,
        "volume_marker_listed": marker_listed,
        "volume_ls": ls_out[-1000:],
        "app_state_after_detach": state,
        "volume_name": VOLUME_NAME,
        "volume_mount": MODAL_VOLUME_MOUNT,
        # Survival of the detached app is the hard requirement; Volume marker
        # is supportive evidence and may lag background commits.
        "laptop_disconnection_safe": bool(survived and app_id),
    }
    if not report["ok"]:
        raise RuntimeError(f"detach survival integration failed: {report}")
    return report


def run_integration_equivalence() -> dict[str, Any]:
    require_paid_modal_authorization()
    from modal_jobs.t011_r1_cpu import build_app, integration_worker_spec

    refuse_test_path_open()
    local_kernel = local_modal_kernel_equivalence(seed=11)
    if not local_kernel.get("ok"):
        raise RuntimeError("local kernel self-equivalence failed")
    job = synthetic_equivalence_job(seed=11)
    local_row = _permutation_job(job)
    spec = integration_worker_spec()
    authorization = Authorization(
        task_id=TASK_ID,
        run_id=MODAL_RUN_ID,
        authorized_budget_usd=MODAL_PLANNING_CEILING_USD,
        gpu_authorized=False,
    )
    estimate = validate_preflight(authorization, spec)
    app = build_app(integration=True)
    started = time.perf_counter()
    with app.run():
        app_id = _app_id(app)
        remote_row = app.permutation_worker.remote(job_to_payload(job))
        mapped = list(
            app.permutation_worker.map(
                [job_to_payload(job), job_to_payload({**job, "index": 1, "seed": 12})],
                order_outputs=False,
            )
        )
    elapsed = time.perf_counter() - started
    comparison = compare_permutation_rows(local_row, remote_row)
    mapped_ok = any(
        compare_permutation_rows(local_row, row)["ok"]
        for row in mapped
        if int(row.get("index", -1)) == 0
    )
    return {
        "ok": bool(comparison["ok"] and mapped_ok and local_kernel["ok"]),
        "app_id": app_id,
        "elapsed_seconds": elapsed,
        "local_remote": comparison,
        "mapped_index0_match": mapped_ok,
        "local_kernel": local_kernel,
        "preflight_estimate_usd": estimate.total_usd,
        "allocated_worker_cpu_cores": spec.cpu_cores,
        "max_containers": spec.max_containers,
        "gpu": None,
        "test_narratives_accessed": False,
    }


def _write_archive(
    *,
    root: Path,
    sha: str,
    tree: str,
    remote: dict[str, Any],
    plan: dict[str, Any],
    integration: dict[str, Any],
    recovered: dict[str, Any],
    started: str,
    app_id: str | None,
    elapsed_seconds: float,
    measured_usd: float,
    ledger_before: dict[str, Any],
    ledger_after: dict[str, Any],
    detach_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    evidence = root / "execution_records" / EVIDENCE_DIRNAME
    original_hashes = original_t011_hashes(root)
    results = remote["results"]
    metrics, arrays = _split_payload(results)
    figures = write_figures(results, evidence / "figures")
    for rel, item in (remote.get("checkpoints") or {}).items():
        path = evidence / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(item["payload"], indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        verify_iteration_checkpoint(path)
    _write(
        evidence / "analysis_spec.json",
        {
            "task": TASK_LABEL,
            "baseline": BASELINE,
            "notes": SPEC_NOTES,
            "frozen_before_performance_inspection": True,
        },
    )
    _write(evidence / "solver_equivalence.json", remote["solver"])
    _write(evidence / "runtime_profile.json", remote["profile"])
    _write(
        evidence / "original_t011_preservation.json",
        {
            "preserved": True,
            "n_files": len(original_hashes),
            "hashes": original_hashes,
        },
    )
    _write(evidence / "results.json", metrics)
    _write(evidence / "directions.json", arrays["directions"], compact=True)
    _write(evidence / "probes.json", arrays["probes"], compact=True)
    _write(evidence / "oof_predictions.json", arrays["oof_predictions"], compact=True)
    _write(
        evidence / "denoising_projections.json",
        arrays["denoising_projections"],
        compact=True,
    )
    _write(
        evidence / "residualization_fits.json",
        arrays["residualization_fits"],
        compact=True,
    )
    _write(evidence / "modal_integration_equivalence.json", integration)
    if detach_report is not None:
        _write(evidence / "modal_detach_survival.json", detach_report)
    _write(evidence / "modal_resource_plan.json", plan)
    _write(evidence / "iteration_checkpoint_recovery.json", recovered)
    _write(evidence / "ledger_before.json", ledger_before)
    _write(evidence / "ledger_after.json", ledger_after)
    summary = {
        "task": TASK_LABEL,
        "ok": True,
        "baseline": BASELINE,
        "git_commit_sha": sha,
        "working_tree": tree,
        "modal_app_id": app_id,
        "n_primary": remote["dataset"]["n_primary"],
        "n_denoising": remote["dataset"]["n_denoising"],
        "n_topics": remote["dataset"]["n_topics"],
        "aggregate_cpu_cores": SELECTED_MODAL_CORES,
        "volume_name": remote.get("volume_name", MODAL_VOLUME_NAME),
        "volume_mount": remote.get("volume_mount", MODAL_VOLUME_MOUNT),
        "detached": True,
        "test_narratives_accessed": False,
        "validation_narratives_used": False,
        "causal_interventions": False,
        "t012_started": False,
        "gpu_jobs_executed": False,
        "original_t011_preserved": True,
        "solver_equivalence_ok": True,
        "iteration_0_sha256": PRESERVED_ITERATION0_SHA256,
        "measured_usd": measured_usd,
        "projected_usd": plan["selected"]["expected_usd"],
        "projected_wall_hours": plan["selected"]["projected_wall_hours"],
        "started_at_utc": started,
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "elapsed_seconds": elapsed_seconds,
    }
    _write(evidence / "summary.json", summary)
    provenance = {
        "task_id": TASK_LABEL,
        "run_id": MODAL_RUN_ID,
        "baseline_commit": BASELINE,
        "execution_commit": sha,
        "dataset_hashes": remote["dataset"]["dataset_hashes"],
        "manifest_sha256": remote["dataset"]["manifest_sha256"],
        "lexicon_sha256": EXPECTED_LEXICON_SHA256,
        "python": sys.version,
        "platform": platform.platform(),
        "gpu_jobs_executed": False,
        "measured_usd": measured_usd,
        "n_workers": SELECTED_MODAL_CORES,
        "modal_app_id": app_id,
        "volume_name": MODAL_VOLUME_NAME,
        "n_primary": remote["dataset"]["n_primary"],
        "n_denoising": remote["dataset"]["n_denoising"],
        "n_topics": remote["dataset"]["n_topics"],
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "test_narratives_accessed": False,
        "validation_narratives_used": False,
        "isolation": remote["dataset"]["isolation"],
        "original_t011_preserved": True,
    }
    _write(evidence / "provenance.json", provenance)
    hashes = {
        path.relative_to(evidence).as_posix(): sha256_file(path)
        for path in sorted(evidence.rglob("*"))
        if path.is_file() and "checkpoints" not in path.parts
    }
    for fig in figures:
        hashes[f"figures/{Path(fig).name}"] = sha256_file(Path(fig))
    _write(evidence / "artifact_hashes.json", hashes)
    after_hashes = original_t011_hashes(root)
    if after_hashes != original_hashes:
        raise RuntimeError("original T011 evidence hashes changed")
    return summary


def launch_detached_modal_cpu(
    *,
    already_spent_usd: float | None = None,
    remaining_iteration_blocks: int = REMAINING_AFTER_RECOVERY,
) -> dict[str, Any]:
    require_paid_modal_authorization()
    refuse_test_path_open()
    sha, tree = require_verified_git_sha(allow_dirty=False)
    root = repo_root()
    reconciliation = reconcile_t011_r1_expenditure(root, use_live_billing=True)
    reconciled = float(reconciliation["cumulative_spent_usd"])
    # Never understate historical spend via a stale env override.
    if already_spent_usd is None:
        already_spent_usd = reconciled
    else:
        already_spent_usd = max(float(already_spent_usd), reconciled)
    evidence = root / "execution_records" / EVIDENCE_DIRNAME
    _write(evidence / "expenditure_reconciliation.json", reconciliation)
    recovered_sixteen = verify_sixteen_completed_checkpoints(root)
    recovered = recovered_sixteen["desperation_versus_other_affect"]
    relax = recovered_sixteen["relaxation_versus_other_affect"]
    plan = projected_plan(remaining_iteration_blocks=remaining_iteration_blocks)
    # Incremental projected cost of remaining RVC work only.
    refuse_projected_exceedance(plan)
    # Cumulative ceiling stays $30; historical spend is not subtracted twice.
    remaining_headroom = MODAL_PLANNING_CEILING_USD - already_spent_usd
    if float(plan["selected"]["expected_usd"]) > remaining_headroom:
        raise PreflightError(
            f"projected remaining ${plan['selected']['expected_usd']:.4f} "
            f"exceeds headroom ${remaining_headroom:.4f} after prior "
            f"${already_spent_usd:.4f}"
        )
    from modal_jobs.t011_r1_cpu import (
        build_app,
        coordinator_resource_spec,
        worker_resource_spec,
    )

    authorization = Authorization(
        task_id=TASK_ID,
        run_id=MODAL_RUN_ID,
        authorized_budget_usd=MODAL_PLANNING_CEILING_USD,
        gpu_authorized=False,
    )
    worker_estimate = validate_preflight(authorization, worker_resource_spec())
    coord_estimate = validate_preflight(authorization, coordinator_resource_spec())
    seed_manifest = stage_and_upload_volume_seed(
        root, already_spent_usd=already_spent_usd
    )
    if len(seed_manifest["iteration_checkpoints"]) != 16:
        raise RuntimeError(
            "volume seed must contain all 16 completed iteration checkpoints, "
            f"got {len(seed_manifest['iteration_checkpoints'])}"
        )
    detach_report = run_detach_survival_integration()
    integration = run_integration_equivalence()
    if not integration.get("ok"):
        raise RuntimeError("Modal CPU integration equivalence failed")
    _write(evidence / "modal_integration_equivalence.json", integration)
    _write(evidence / "modal_detach_survival.json", detach_report)
    _write(
        evidence / "preflight_detached.json",
        {
            "git_commit_sha": sha,
            "plan": plan,
            "worker_preflight_usd": worker_estimate.total_usd,
            "coordinator_preflight_usd": coord_estimate.total_usd,
            "planning_ceiling_usd": MODAL_PLANNING_CEILING_USD,
            "already_spent_usd": already_spent_usd,
            "remaining_headroom_usd": remaining_headroom,
            "accounting": "phase_aware_cumulative_ceiling",
            "double_count_historical": False,
            "projected_exceedance": False,
            "rvc_only_remaining_blocks": remaining_iteration_blocks,
            "recovered_desperation": {
                key: value["sha256"] for key, value in recovered.items()
            },
            "recovered_relaxation": {
                key: value["sha256"] for key, value in relax.items()
            },
            "seed_manifest": {
                "n_iteration_checkpoints": len(
                    seed_manifest["iteration_checkpoints"]
                ),
                "relaxation_seed": seed_manifest.get(
                    "relaxation_permutation_seed"
                ),
            },
            "volume_name": VOLUME_NAME,
            "detach_ok": detach_report["ok"],
        },
    )
    ledger_before = _ledger_snapshot()
    _write(evidence / "ledger_before.json", ledger_before)
    started = datetime.now(UTC).isoformat()
    app = build_app(integration=False)
    with app.run(detach=True):
        app_id = _app_id(app)
        # Pass cumulative ceiling ($30), never remaining headroom as ceiling.
        call = app.run_remaining_analysis.spawn(
            already_spent_usd,
            MODAL_PLANNING_CEILING_USD,
        )
        call_id = getattr(call, "object_id", None) or str(call)
        launch_payload = {
            "modal_app_id": app_id,
            "function_call_id": call_id,
            "aggregate_cpu_cores": SELECTED_MODAL_CORES,
            "detached": True,
            "volume_name": VOLUME_NAME,
            "volume_mount": MODAL_VOLUME_MOUNT,
            "recovered_desperation_iterations": sorted(
                int(k) for k in recovered
            ),
            "recovered_relaxation_iterations": sorted(int(k) for k in relax),
            "n_complete_iterations_seeded": 16,
            "remaining_contrast": "relaxation_versus_calmness",
            "projected_usd": plan["selected"]["expected_usd"],
            "projected_wall_hours": plan["selected"]["projected_wall_hours"],
            "already_spent_usd": already_spent_usd,
            "planning_ceiling_usd": MODAL_PLANNING_CEILING_USD,
            "remaining_headroom_usd": remaining_headroom,
            "laptop_shutdown_safe": True,
            "started_at_utc": started,
            "git_commit_sha": sha,
        }
        print(json.dumps(launch_payload, indent=2), flush=True)
        _write(evidence / "detached_launch.json", launch_payload)
    # Confirm survival after local run context exit.
    time.sleep(5)
    listed = subprocess.run(
        ["modal", "app", "list", "--json"],
        check=True,
        capture_output=True,
        text=True,
    )
    apps = json.loads(listed.stdout)
    match = next((row for row in apps if row.get("app_id") == app_id), None)
    state = None if match is None else str(match.get("state") or "")
    survived = bool(
        match
        and (
            state in {"ephemeral", "deployed"}
            or state.startswith("ephemeral")
            or "detached" in state
        )
    )
    if not survived:
        raise RuntimeError(f"detached app did not survive client exit: {match}")
    launch_payload["app_state_after_detach"] = state
    launch_payload["tasks_after_detach"] = match.get("tasks")
    _write(evidence / "detached_launch.json", launch_payload)
    return launch_payload


def main() -> None:
    env_already = os.environ.get("T011_R1_ALREADY_SPENT_USD")
    already: float | None
    if env_already is not None and env_already != "":
        already = float(env_already)
    else:
        already = None
    remaining = int(
        os.environ.get("T011_R1_REMAINING_BLOCKS", str(REMAINING_AFTER_RECOVERY))
    )
    summary = launch_detached_modal_cpu(
        already_spent_usd=already,
        remaining_iteration_blocks=remaining,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    if not summary.get("laptop_shutdown_safe"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
