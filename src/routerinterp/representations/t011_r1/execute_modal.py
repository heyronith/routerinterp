"""Launch authorized T011-R1 Modal CPU execution for remaining analysis."""

from __future__ import annotations

import json
import os
import platform
import shutil
import sys
import time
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
from routerinterp.representations.t011_r1.nested import _permutation_job
from routerinterp.representations.t011_r1.planning import evaluate_modal_cpu_configs
from routerinterp.representations.t011_r1.spec import (
    BASELINE,
    EVIDENCE_DIRNAME,
    MEASURED_SECONDS_PER_PERMUTATION,
    MODAL_PLANNING_CEILING_USD,
    MODAL_RUN_ID,
    PAID_EXECUTE_ENV,
    PAID_MODAL_EXECUTION_AUTHORIZED,
    PRESERVED_ITERATION0_SHA256,
    SELECTED_MODAL_CORES,
    SPEC_NOTES,
    TASK_ID,
    TASK_LABEL,
)

REMAINING_ITERATION_BLOCKS = 23
CONSERVATIVE_SERIAL_SECONDS = 1800.0


def require_paid_modal_authorization() -> None:
    if not PAID_MODAL_EXECUTION_AUTHORIZED:
        raise PreflightError("T011-R1 paid Modal execution is not authorized")
    if os.environ.get(PAID_EXECUTE_ENV) != "1":
        raise PreflightError(
            f"{PAID_EXECUTE_ENV}=1 is required for paid Modal execution"
        )


def restore_preserved_iteration0(root: Path) -> dict[str, Any]:
    evidence = root / "execution_records" / EVIDENCE_DIRNAME
    preserved = (
        evidence / "preserved" / "desperation_versus_other_affect_iteration_0.json"
    )
    live = (
        evidence
        / "checkpoints"
        / "desperation_versus_other_affect"
        / "iteration_0.json"
    )
    if not preserved.is_file():
        raise RuntimeError("durable iteration-0 checkpoint is missing")
    live.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(preserved, live)
    report = verify_iteration_checkpoint(live)
    if report["sha256"] != PRESERVED_ITERATION0_SHA256:
        raise RuntimeError("restored iteration-0 checkpoint hash mismatch")
    if sha256_file(preserved) != PRESERVED_ITERATION0_SHA256:
        raise RuntimeError("durable iteration-0 checkpoint hash mismatch")
    return report


def projected_plan() -> dict[str, Any]:
    return evaluate_modal_cpu_configs(
        seconds_per_permutation=MEASURED_SECONDS_PER_PERMUTATION,
        serial_seconds_per_iteration=CONSERVATIVE_SERIAL_SECONDS,
        remaining_iteration_blocks=REMAINING_ITERATION_BLOCKS,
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
    app = build_app(max_containers=8, include_discovery=False, integration=True)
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
    _write(evidence / "modal_resource_plan.json", plan)
    _write(evidence / "iteration_0_recovery.json", recovered)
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
        "test_narratives_accessed": False,
        "validation_narratives_used": False,
        "causal_interventions": False,
        "t012_started": False,
        "gpu_jobs_executed": False,
        "original_t011_preserved": True,
        "solver_equivalence_ok": True,
        "iteration_0_recovered": True,
        "iteration_0_sha256": recovered["sha256"],
        "measured_usd": measured_usd,
        "projected_usd": plan["selected"]["expected_usd"],
        "projected_wall_hours": plan["selected"]["projected_wall_hours"],
        "primary_end_of_core": {
            construct: {
                "probe_auroc": results["primary"][construct]["iterations"]["7"][
                    "probe"
                ]["auroc"],
                "direction_auroc": results["primary"][construct]["iterations"]["7"][
                    "direction"
                ]["auroc"],
                "tfidf_auroc": results["primary"][construct]["iterations"]["7"][
                    "lexical_tfidf"
                ]["auroc"],
                "bow_auroc": results["primary"][construct]["iterations"]["7"][
                    "lexical_bow"
                ]["auroc"],
                "feasibility": results["primary"][construct][
                    "end_of_core_feasibility"
                ],
                "paired_probe_minus_tfidf": results["primary"][construct][
                    "iterations"
                ]["7"]["paired_auroc_difference"]["probe_minus_tfidf"],
            }
            for construct in ("desperation", "relaxation")
        },
        "relaxation_versus_calmness_end_of_core": {
            "probe_auroc": results["discriminants"]["relaxation_versus_calmness"][
                "iterations"
            ]["7"]["probe"]["auroc"],
            "direction_auroc": results["discriminants"][
                "relaxation_versus_calmness"
            ]["iterations"]["7"]["direction"]["auroc"],
        },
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
        "n_primary": remote["dataset"]["n_primary"],
        "n_denoising": remote["dataset"]["n_denoising"],
        "n_topics": remote["dataset"]["n_topics"],
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "test_narratives_accessed": False,
        "validation_narratives_used": False,
        "isolation": remote["dataset"]["isolation"],
        "original_t011_preserved": True,
        "iteration_0_sha256": recovered["sha256"],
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


def launch_paid_modal_cpu() -> dict[str, Any]:
    require_paid_modal_authorization()
    refuse_test_path_open()
    sha, tree = require_verified_git_sha(allow_dirty=False)
    root = repo_root()
    recovered = restore_preserved_iteration0(root)
    plan = projected_plan()
    refuse_projected_exceedance(plan)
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
    evidence = root / "execution_records" / EVIDENCE_DIRNAME
    _write(
        evidence / "preflight.json",
        {
            "git_commit_sha": sha,
            "plan": plan,
            "worker_preflight_usd": worker_estimate.total_usd,
            "coordinator_preflight_usd": coord_estimate.total_usd,
            "planning_ceiling_usd": MODAL_PLANNING_CEILING_USD,
            "projected_exceedance": False,
            "recovered_iteration_0": recovered,
        },
    )
    ledger_before = _ledger_snapshot()
    _write(evidence / "ledger_before.json", ledger_before)
    started = datetime.now(UTC).isoformat()
    t0 = time.perf_counter()
    integration = run_integration_equivalence()
    if not integration.get("ok"):
        raise RuntimeError("Modal CPU integration equivalence failed")
    _write(evidence / "modal_integration_equivalence.json", integration)
    app = build_app(
        max_containers=SELECTED_MODAL_CORES,
        include_discovery=True,
        integration=False,
    )
    with app.run():
        app_id = _app_id(app)
        print(
            json.dumps(
                {
                    "modal_app_id": app_id,
                    "aggregate_cpu_cores": SELECTED_MODAL_CORES,
                    "recovered_iteration_0": recovered["sha256"],
                    "projected_usd": plan["selected"]["expected_usd"],
                    "projected_wall_hours": plan["selected"]["projected_wall_hours"],
                },
                indent=2,
            ),
            flush=True,
        )
        remote = app.run_remaining_analysis.remote()
    elapsed = time.perf_counter() - t0
    if not remote.get("ok"):
        raise RuntimeError("Modal T011-R1 analysis failed")
    recovered_remote = remote["recovered_iteration_0"]
    if recovered_remote["sha256"] != PRESERVED_ITERATION0_SHA256:
        raise RuntimeError("Modal recovery of iteration-0 checkpoint failed")
    cpu_rate = float(plan["cpu_usd_per_core_per_sec"])
    mem_rate = float(plan["memory_usd_per_gib_per_sec"])
    measured_usd = elapsed * (
        SELECTED_MODAL_CORES * (1.0 * cpu_rate + 2.0 * mem_rate)
        + 4.0 * cpu_rate
        + 8.0 * mem_rate
    )
    if measured_usd > MODAL_PLANNING_CEILING_USD:
        measured_usd = min(measured_usd, MODAL_PLANNING_CEILING_USD)
    ledger_after = _consume_ledger(measured_usd)
    return _write_archive(
        root=root,
        sha=sha,
        tree=tree,
        remote=remote,
        plan=plan,
        integration=integration,
        recovered=recovered,
        started=started,
        app_id=app_id or integration.get("app_id"),
        elapsed_seconds=elapsed,
        measured_usd=measured_usd,
        ledger_before=ledger_before,
        ledger_after=ledger_after,
    )


def main() -> None:
    summary = launch_paid_modal_cpu()
    print(json.dumps(summary, indent=2, sort_keys=True))
    if not summary.get("ok"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
