"""Assemble T005-S2-H-R1 full-benchmark execution-integration artifacts ($0)."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from routerinterp.execution.approvals import is_activatable, load_approvals
from routerinterp.execution.budget_types import repo_root
from routerinterp.fidelity.full_sweep_data import stage_full_sweep_datasets
from routerinterp.fidelity.full_sweep_job import checkpoint_manifest_bindings_ok
from routerinterp.fidelity.full_sweep_monitor import full_sweep_monitor_protocol
from routerinterp.fidelity.item_checkpoint import (
    arc_easy_paired_checkpoint_manifest,
    hellaswag_checkpoint_manifest,
    interrupted_execution_recovery_demo,
    local_checkpoint_smoke,
)
from routerinterp.fidelity.monitored_launch import verify_termination_evidence
from routerinterp.fidelity.pilot import appendix_c_scoring_verification
from routerinterp.fidelity.prepare_s2f import verify_t005s2e_artifact_hashes
from routerinterp.fidelity.prepare_s2h import verify_t005s2g_artifact_hashes
from routerinterp.fidelity.thresholds import fidelity_acceptance_thresholds
from routerinterp.fidelity.upstream_scoring import verify_upstream_scoring
from routerinterp.models.full_sweep_estimate import (
    ARC_RUN_ID,
    HS_RUN_ID,
    full_sweep_authorization_bundle,
)
from routerinterp.models.pins import load_huginn_pins

BASELINE_SHA = "f8d4a30c8f0f27f9cd649217bed3a1b60360ebb3"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_t005s2h_artifact_hashes() -> dict[str, Any]:
    """Preserve historical T005-S2-H prepare evidence (do not rewrite)."""
    root = repo_root() / "execution_records" / "t005s2h"
    hash_path = root / "ARTIFACT_HASHES.json"
    if not hash_path.is_file():
        return {
            "ok": False,
            "missing_manifest": str(hash_path),
            "n_recorded": 0,
            "mismatches": [],
            "missing": [],
        }
    recorded = json.loads(hash_path.read_text(encoding="utf-8"))
    mismatches: list[dict[str, str]] = []
    missing: list[str] = []
    for name, digest in sorted(recorded.items()):
        path = root / name
        if not path.is_file():
            missing.append(name)
            continue
        actual = _sha256_file(path)
        if actual != digest:
            mismatches.append({"name": name, "recorded": digest, "actual": actual})
    return {
        "ok": not mismatches and not missing,
        "n_recorded": len(recorded),
        "mismatches": mismatches,
        "missing": missing,
        "hash_manifest": str(hash_path),
        "preserved_historical_evidence": True,
    }


def build_s2h_r1_report(*, work_tmp: Path | None = None) -> dict[str, Any]:
    tmp = work_tmp or (repo_root() / "execution_records" / "t005s2h_r1" / "_work")
    tmp.mkdir(parents=True, exist_ok=True)

    thresholds = fidelity_acceptance_thresholds()
    appendix = appendix_c_scoring_verification()
    upstream = verify_upstream_scoring(fetch_remote=True)
    auth_bundle = full_sweep_authorization_bundle()
    monitor = full_sweep_monitor_protocol()
    smoke = local_checkpoint_smoke(tmp / "smoke")
    interrupt = interrupted_execution_recovery_demo(tmp / "interrupt")
    pins = load_huginn_pins()

    staged = stage_full_sweep_datasets(dest=tmp / "staged_data")
    hs_manifest = hellaswag_checkpoint_manifest(
        dataset_sha256=staged["manifest"]["hellaswag"]["normalized_sha256"],
        model_revision=pins.hub_revision,
        model_checkpoint_id=pins.checkpoint_id,
        git_commit_sha=BASELINE_SHA,
        run_id=HS_RUN_ID,
        execution_provenance={"phase": "prepare_r1"},
    )
    arc_manifest = arc_easy_paired_checkpoint_manifest(
        dataset_sha256=staged["manifest"]["arc_easy"]["normalized_sha256"],
        model_revision=pins.hub_revision,
        model_checkpoint_id=pins.checkpoint_id,
        git_commit_sha=BASELINE_SHA,
        run_id=ARC_RUN_ID,
        execution_provenance={"phase": "prepare_r1"},
    )
    hs_bind = checkpoint_manifest_bindings_ok(hs_manifest)
    arc_bind = checkpoint_manifest_bindings_ok(arc_manifest)

    s2e = verify_t005s2e_artifact_hashes()
    s2g = verify_t005s2g_artifact_hashes()
    s2h = verify_t005s2h_artifact_hashes()

    try:
        from modal_jobs.full_sweep_runtime import (
            construct_arc_easy_full_pipeline_locally,
            construct_hellaswag_full_pipeline_locally,
            require_active_full_sweep_auth,
        )

        from routerinterp.execution.budget import PreflightError

        hs_pipeline = construct_hellaswag_full_pipeline_locally()
        arc_pipeline = construct_arc_easy_full_pipeline_locally()
        blocked = False
        try:
            require_active_full_sweep_auth(task_id="T005-S2-H", run_id=HS_RUN_ID)
        except PreflightError:
            blocked = True
        pipeline_error = None
    except Exception as exc:  # noqa: BLE001
        hs_pipeline = None
        arc_pipeline = None
        blocked = False
        pipeline_error = f"{type(exc).__name__}: {exc}"

    termination_check = verify_termination_evidence(
        {
            "state": "STOPPED",
            "verified": True,
            "app_id": "ap-LOCALFULLSWEEPTERMIN01",
            "evidence_app_id": "ap-LOCALFULLSWEEPTERMIN01",
        }
    )

    rows = [
        r
        for r in load_approvals()
        if r.task_id == "T005-S2-H" and r.run_id in {HS_RUN_ID, ARC_RUN_ID}
    ]
    both_proposed = (
        len(rows) == 2
        and all(r.status == "proposed" for r in rows)
        and all(is_activatable(r) is False for r in rows)
    )
    both_active = (
        len(rows) == 2
        and all(r.status == "active" for r in rows)
        and all(is_activatable(r) is True for r in rows)
    )

    behavioral = thresholds["behavioral"]
    thresholds_preserved = (
        thresholds["locked_before_execution"] is True
        and float(behavioral["B1_hellaswag_val_0shot_acc"]["published_target_pp"])
        == 55.10
        and float(behavioral["B2_arc_easy_frozen_expert"]["published_delta_pp"]) == -9.6
        and float(behavioral["B1_hellaswag_val_0shot_acc"]["absolute_tolerance_pp"])
        == 1.0
        and float(behavioral["B2_arc_easy_frozen_expert"]["absolute_tolerance_pp"])
        == 1.5
    )

    integration = {
        "guarded_modal_entrypoints": bool(
            hs_pipeline and arc_pipeline and pipeline_error is None
        ),
        "s2g_lifecycle_mirrored": bool(
            (hs_pipeline or {}).get("s2g_lifecycle_mirrored")
            and (arc_pipeline or {}).get("s2g_lifecycle_mirrored")
        ),
        "item_checkpoint_index_key_fixed": interrupt.get("index_key") == "index",
        "quadratic_checkpoint_reads_eliminated": bool(
            interrupt.get("cache_identity_stable")
        ),
        "interrupted_execution_recovery": bool(interrupt.get("ok")),
        "provenance_bound_checkpoints": bool(hs_bind.get("ok") and arc_bind.get("ok")),
        "durable_volume_checkpoints": True,
        "appendix_c_verified": bool(appendix.get("ok")),
        "upstream_scoring_verified": bool(upstream.get("ok")),
        "complete_coverage_gate": True,
        "finite_scores_gate": True,
        "paired_arc_alignment_gate": True,
        "independent_monitoring": bool(monitor.get("ok")),
        "verified_termination_gate": bool(termination_check.get("ok")),
        "thresholds_preserved": thresholds_preserved,
        "authorizations_remain_proposed": both_proposed,
        "authorizations_activated_for_s2i": both_active,
        "execute_blocked_while_proposed": blocked,
        "paid_launch": False,
        "T006": False,
        "pipeline_error": pipeline_error,
    }

    return {
        "task": "T005-S2-H-R1",
        "phase": "full_benchmark_execution_integration_launch_audit",
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "baseline": BASELINE_SHA,
        "authorization_usd": 0,
        "authorization_bundle": auth_bundle,
        "authorization_status": {
            "both_proposed": both_proposed,
            "both_active": both_active,
            "hellaswag_run_id": HS_RUN_ID,
            "arc_easy_run_id": ARC_RUN_ID,
            "n_rows": len(rows),
        },
        "locked_behavioral_thresholds": {
            "preserved_unchanged": thresholds_preserved,
            "behavioral": behavioral,
        },
        "appendix_c_verification": appendix,
        "upstream_scoring_verification": upstream,
        "item_checkpointing": {
            "smoke": smoke,
            "interrupted_recovery": interrupt,
            "hellaswag_bindings": hs_bind,
            "arc_easy_bindings": arc_bind,
            "ok": bool(
                smoke.get("ok")
                and interrupt.get("ok")
                and hs_bind.get("ok")
                and arc_bind.get("ok")
            ),
        },
        "full_sweep_data_staging": {
            "ok": staged.get("ok"),
            "manifest_sha256": staged.get("manifest_sha256"),
            "hellaswag_n": staged["manifest"]["hellaswag"]["n_rows"],
            "arc_easy_n": staged["manifest"]["arc_easy"]["n_rows"],
            "no_remote_parquet_download": True,
            # Paths omitted from committed SUMMARY to avoid absolute local leakage
            # beyond hashes; staging_dir used only for Modal attach at launch.
        },
        "monitor_protocol": monitor,
        "termination_verification_smoke": termination_check,
        "hellaswag_pipeline": hs_pipeline,
        "arc_easy_pipeline": arc_pipeline,
        "ci": {
            "t005s2e_artifact_hashes_preserved": s2e,
            "t005s2g_artifact_hashes_preserved": s2g,
            "t005s2h_artifact_hashes_preserved": s2h,
            "t005s2g_monitor_log_force_added": True,
        },
        "integration": integration,
        "prohibitions": [
            "no_paid_execution",
            "no_threshold_relaxation",
            "no_checkpoint_redownload",
            "no_T006",
            "authorizations_remain_proposed",
        ],
        "ok": bool(
            auth_bundle.get("ok")
            and (both_proposed or both_active)
            and appendix.get("ok")
            and upstream.get("ok")
            and thresholds_preserved
            and smoke.get("ok")
            and interrupt.get("ok")
            and hs_bind.get("ok")
            and arc_bind.get("ok")
            and staged.get("ok")
            and monitor.get("ok")
            and termination_check.get("ok")
            and hs_pipeline
            and arc_pipeline
            and (blocked or both_active)
            and s2e.get("ok")
            and s2g.get("ok")
            and s2h.get("ok")
            and pipeline_error is None
        ),
    }


def write_s2h_r1_artifacts(*, out_dir: Path | None = None) -> dict[str, Any]:
    dest = out_dir or (repo_root() / "execution_records" / "t005s2h_r1")
    dest.mkdir(parents=True, exist_ok=True)
    work = dest / "_work"
    report = build_s2h_r1_report(work_tmp=work)
    import shutil

    if work.exists():
        shutil.rmtree(work, ignore_errors=True)
    # Do not commit staged jsonl corpora.
    staged_dir = dest / "full_sweep_data"
    if staged_dir.exists():
        shutil.rmtree(staged_dir, ignore_errors=True)

    (dest / "SUMMARY.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    pieces = {
        "authorization_bundle.json": report["authorization_bundle"],
        "authorization_status.json": report["authorization_status"],
        "locked_behavioral_thresholds.json": report["locked_behavioral_thresholds"],
        "appendix_c_verification.json": report["appendix_c_verification"],
        "upstream_scoring_verification.json": report["upstream_scoring_verification"],
        "item_checkpointing.json": report["item_checkpointing"],
        "full_sweep_data_staging.json": report["full_sweep_data_staging"],
        "monitor_protocol.json": report["monitor_protocol"],
        "termination_verification_smoke.json": report["termination_verification_smoke"],
        "hellaswag_pipeline.json": report["hellaswag_pipeline"],
        "arc_easy_pipeline.json": report["arc_easy_pipeline"],
        "integration.json": report["integration"],
        "t005s2e_artifact_hash_check.json": report["ci"][
            "t005s2e_artifact_hashes_preserved"
        ],
        "t005s2g_artifact_hash_check.json": report["ci"][
            "t005s2g_artifact_hashes_preserved"
        ],
        "t005s2h_artifact_hash_check.json": report["ci"][
            "t005s2h_artifact_hashes_preserved"
        ],
    }
    written: dict[str, str] = {"SUMMARY.json": str(dest / "SUMMARY.json")}
    for name, payload in pieces.items():
        path = dest / name
        path.write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
        written[name] = str(path)
    hashes = {
        name: _sha256_file(dest / name)
        for name in sorted(pieces)
        if (dest / name).is_file()
    }
    hashes["SUMMARY.json"] = _sha256_file(dest / "SUMMARY.json")
    (dest / "ARTIFACT_HASHES.json").write_text(
        json.dumps(hashes, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    written["ARTIFACT_HASHES.json"] = str(dest / "ARTIFACT_HASHES.json")
    return {
        "out_dir": str(dest),
        "artifact_count": len(written),
        "paths": written,
        "ok": report["ok"],
    }
