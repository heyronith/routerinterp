"""Assemble T005-S2-F-R1 numerical fidelity execution-integration artifacts ($0)."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from routerinterp.execution.approvals import is_activatable, load_approvals
from routerinterp.execution.budget_types import repo_root
from routerinterp.fidelity.eval_plans import full_benchmark_evaluation_plans
from routerinterp.fidelity.monitored_launch import (
    local_monitor_heartbeat_smoke,
    monitored_launch_protocol,
    verify_termination_evidence,
)
from routerinterp.fidelity.numerical_compare import (
    detect_reference_perturbation,
    multi_input_comparison,
    run_f1_f8_threshold_suite,
)
from routerinterp.fidelity.numerical_job import (
    pretrained_numerical_protocol,
    run_local_synthetic_numerical_job,
)
from routerinterp.fidelity.prepare_s2d import verify_t005s2c_artifact_hashes
from routerinterp.fidelity.prepare_s2f import verify_t005s2e_artifact_hashes
from routerinterp.fidelity.upstream_scoring import verify_upstream_scoring
from routerinterp.models.numerical_estimate import (
    NUMERICAL_CEILING_USD,
    NUMERICAL_RUN_ID,
    NUMERICAL_TASK_ID,
    numerical_cost_plan,
    proposed_numerical_authorization_row,
)

BASELINE_SHA = "bd89e14468b8c62fa8f9be559ced2cbaffe03907"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_t005s2f_artifact_hashes() -> dict[str, Any]:
    """Preserve historical T005-S2-F prepare evidence (do not rewrite)."""
    root = repo_root() / "execution_records" / "t005s2f"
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


def build_s2f_r1_report(*, monitor_tmp: Path | None = None) -> dict[str, Any]:
    auth = proposed_numerical_authorization_row()
    cost = numerical_cost_plan()
    multi = multi_input_comparison(seed=0)
    f1f8 = run_f1_f8_threshold_suite(seed=0)
    pert = detect_reference_perturbation(seed=0)
    upstream = verify_upstream_scoring(fetch_remote=True)
    plans = full_benchmark_evaluation_plans()
    monitor = monitored_launch_protocol()
    protocol = pretrained_numerical_protocol()
    local_job = run_local_synthetic_numerical_job()
    s2c = verify_t005s2c_artifact_hashes()
    s2e = verify_t005s2e_artifact_hashes()
    s2f = verify_t005s2f_artifact_hashes()

    matches = [
        r
        for r in load_approvals()
        if r.task_id == NUMERICAL_TASK_ID and r.run_id == NUMERICAL_RUN_ID
    ]
    proposed_record = matches[0] if matches else None
    proposed_not_active = (
        proposed_record is not None and proposed_record.status == "proposed"
    )

    try:
        from modal_jobs.numerical_runtime import construct_numerical_pipeline_locally

        pipeline = construct_numerical_pipeline_locally()
        pipeline_error = None
    except Exception as exc:  # noqa: BLE001
        pipeline = None
        pipeline_error = f"{type(exc).__name__}: {exc}"

    hb_dir = monitor_tmp or (repo_root() / "execution_records" / "t005s2f_r1" / "_hb")
    hb_dir.mkdir(parents=True, exist_ok=True)
    heartbeat = local_monitor_heartbeat_smoke(hb_dir)
    termination_check = verify_termination_evidence(
        {
            "state": "STOPPED",
            "verified": True,
            "app_id": "ap-LOCALTERMINATIONCHECK01",
            "evidence_app_id": "ap-LOCALTERMINATIONCHECK01",
        }
    )
    termination_reject = verify_termination_evidence(
        {
            "state": "RUNNING",
            "verified": False,
            "app_id": "ap-LOCALTERMINATIONCHECK01",
        }
    )

    shared_ok = all(
        bool(r.get("shared_storage_verified")) for r in multi.get("reports", [])
    )
    return {
        "task": "T005-S2-F-R1",
        "phase": "execution_integration_prepare",
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "baseline": BASELINE_SHA,
        "authorization_usd": NUMERICAL_CEILING_USD,
        "proposed_authorization": auth,
        "cost_plan": cost,
        "authorization_row_present": proposed_not_active,
        "authorization_activatable": (
            is_activatable(proposed_record) if proposed_record is not None else False
        ),
        "shared_weight_storage": {
            "default_share_storage": True,
            "verified_on_multi_input": shared_ok,
            "ok": shared_ok,
        },
        "multi_input_comparison": multi,
        "f1_f8_threshold_suite": f1f8,
        "perturbation_detection": pert,
        "upstream_scoring_verification": upstream,
        "full_benchmark_evaluation_plans": plans,
        "pretrained_protocol": protocol,
        "local_synthetic_numerical_job": {
            "status": local_job.get("status"),
            "acceptance": local_job.get("acceptance"),
            "routing_key_count": local_job.get("routing_key_count"),
            "fixture": True,
            "ok": local_job.get("status") == "ok",
        },
        "monitor_restoration": monitor,
        "monitor_heartbeat_smoke": heartbeat,
        "termination_verification": {
            "accept_stopped": termination_check,
            "reject_running": termination_reject,
            "ok": bool(termination_check.get("ok"))
            and not bool(termination_reject.get("ok")),
        },
        "modal_pipeline_local": pipeline,
        "modal_pipeline_error": pipeline_error,
        "ci": {
            "t005s2c_artifact_hashes_preserved": s2c,
            "t005s2e_artifact_hashes_preserved": s2e,
            "t005s2f_artifact_hashes_preserved": s2f,
        },
        "integration": {
            "shared_weights_no_redundant_clone": shared_ok,
            "guarded_modal_entrypoint": bool(
                pipeline and pipeline.get("guarded_lifecycle")
            ),
            "s2e_lifecycle_mirrored": bool(
                pipeline and pipeline.get("s2e_lifecycle_mirrored")
            ),
            "multi_input_natural_and_frozen": bool(multi.get("ok")),
            "f1_f8_unrelaxed": bool(f1f8.get("thresholds_unrelaxed")),
            "perturbation_detects_broken_refs": bool(pert.get("ok")),
            "upstream_fetch_and_digest": bool(upstream.get("ok")),
            "cost_plans_startup_vs_marginal": bool(
                plans.get("method", {}).get("startup_separated_from_marginal")
            ),
            "monitor_requires_heartbeats": bool(monitor.get("require_heartbeats")),
            "monitor_requires_verified_termination": bool(
                monitor.get("require_verified_termination")
            ),
            "authorization_status": auth.get("status"),
            "paid_launch": False,
            "full_benchmark_sweeps": False,
            "T006": False,
        },
        "prohibitions": [
            "no_full_benchmark_sweeps",
            "no_checkpoint_redownload",
            "no_T006",
            "no_paid_launch_before_independent_audit",
        ],
        "ok": bool(
            auth.get("status") == "proposed"
            and cost.get("within_ceiling")
            and multi.get("ok")
            and f1f8.get("ok")
            and f1f8.get("thresholds_unrelaxed")
            and pert.get("ok")
            and upstream.get("ok")
            and plans.get("ok")
            and plans.get("method", {}).get("startup_separated_from_marginal")
            and monitor.get("ok")
            and monitor.get("require_heartbeats")
            and monitor.get("require_verified_termination")
            and heartbeat.get("ok")
            and termination_check.get("ok")
            and not termination_reject.get("ok")
            and protocol.get("ok")
            and local_job.get("status") == "ok"
            and shared_ok
            and s2c.get("ok")
            and s2e.get("ok")
            and s2f.get("ok")
            and proposed_not_active
            and float(proposed_record.max_budget_usd) == NUMERICAL_CEILING_USD
            and (
                pipeline is None
                or (
                    pipeline.get("guarded_lifecycle") is True
                    and pipeline.get("status") == "proposed"
                    and pipeline.get("requires_detached_monitor_heartbeats") is True
                )
            )
        ),
    }


def write_s2f_r1_artifacts(*, out_dir: Path | None = None) -> dict[str, Any]:
    dest = out_dir or (repo_root() / "execution_records" / "t005s2f_r1")
    dest.mkdir(parents=True, exist_ok=True)
    hb_tmp = dest / "_hb_smoke"
    report = build_s2f_r1_report(monitor_tmp=hb_tmp)
    # Do not keep transient monitor smoke dirs in evidence.
    import shutil

    if hb_tmp.exists():
        shutil.rmtree(hb_tmp, ignore_errors=True)

    (dest / "SUMMARY.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    pieces = {
        "proposed_authorization.json": report["proposed_authorization"],
        "cost_plan.json": report["cost_plan"],
        "shared_weight_storage.json": report["shared_weight_storage"],
        "multi_input_comparison.json": report["multi_input_comparison"],
        "f1_f8_threshold_suite.json": report["f1_f8_threshold_suite"],
        "perturbation_detection.json": report["perturbation_detection"],
        "upstream_scoring_verification.json": report["upstream_scoring_verification"],
        "full_benchmark_evaluation_plans.json": report[
            "full_benchmark_evaluation_plans"
        ],
        "pretrained_protocol.json": report["pretrained_protocol"],
        "local_synthetic_numerical_job.json": report["local_synthetic_numerical_job"],
        "monitor_restoration.json": report["monitor_restoration"],
        "monitor_heartbeat_smoke.json": report["monitor_heartbeat_smoke"],
        "termination_verification.json": report["termination_verification"],
        "modal_pipeline_local.json": report["modal_pipeline_local"]
        or {"error": report["modal_pipeline_error"]},
        "integration.json": report["integration"],
        "t005s2c_artifact_hash_check.json": report["ci"][
            "t005s2c_artifact_hashes_preserved"
        ],
        "t005s2e_artifact_hash_check.json": report["ci"][
            "t005s2e_artifact_hashes_preserved"
        ],
        "t005s2f_artifact_hash_check.json": report["ci"][
            "t005s2f_artifact_hashes_preserved"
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
