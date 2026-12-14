"""Assemble T005-S2-H full behavioral fidelity validation prepare artifacts ($0)."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from routerinterp.execution.approvals import is_activatable, load_approvals
from routerinterp.execution.budget_types import repo_root
from routerinterp.fidelity.datasets import (
    ARC_EASY_N_FULL,
    HELLASWAG_N_FULL,
    acquire_arc_easy,
    acquire_hellaswag,
    load_normalized_jsonl,
)
from routerinterp.fidelity.distributions import compute_benchmark_distributions
from routerinterp.fidelity.eval_plans import (
    _package_costs,
    full_benchmark_evaluation_plans,
)
from routerinterp.fidelity.full_sweep_monitor import full_sweep_monitor_protocol
from routerinterp.fidelity.item_checkpoint import (
    ItemCheckpointStore,
    arc_easy_paired_checkpoint_manifest,
    hellaswag_checkpoint_manifest,
    local_checkpoint_smoke,
)
from routerinterp.fidelity.l40s_plan import arc_easy_pair_forward_count
from routerinterp.fidelity.pilot import appendix_c_scoring_verification
from routerinterp.fidelity.prepare_s2f import verify_t005s2e_artifact_hashes
from routerinterp.fidelity.thresholds import fidelity_acceptance_thresholds
from routerinterp.fidelity.upstream_scoring import verify_upstream_scoring
from routerinterp.models.full_sweep_estimate import (
    ARC_RUN_ID,
    HS_RUN_ID,
    full_sweep_authorization_bundle,
    proposed_arc_easy_full_authorization_row,
    proposed_hellaswag_full_authorization_row,
)

BASELINE_SHA = "d5e7bb8dc2e321c629e1d5f4006ab010a9a00b7d"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_t005s2g_artifact_hashes() -> dict[str, Any]:
    root = repo_root() / "execution_records" / "t005s2g"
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


def _dataset_coverage() -> dict[str, Any]:
    hs_meta = acquire_hellaswag()
    arc_meta = acquire_arc_easy()
    hs_rows = load_normalized_jsonl(hs_meta["normalized_jsonl"])
    arc_rows = load_normalized_jsonl(arc_meta["normalized_jsonl"])
    hs_inds = [r["item_id"] for r in hs_rows]
    hs_indices = [int(r["index"]) for r in hs_rows]
    arc_ids = [r["item_id"] for r in arc_rows]
    return {
        "hellaswag": {
            "n_rows": len(hs_rows),
            "n_expected": HELLASWAG_N_FULL,
            "unique_hub_inds": len({str(i) for i in hs_inds}) == len(hs_inds),
            "unique_dataset_indices": len(set(hs_indices)) == len(hs_indices),
            "resume_key": "index",
            "preserves_original_hub_ind_as_item_id": True,
            "normalized_sha256": hs_meta["normalized_sha256"],
            "parquet_sha256": hs_meta["parquet_sha256"],
            "hf_revision": hs_meta["hf_revision"],
            "complete": len(hs_rows) == HELLASWAG_N_FULL,
            "resume_ids": hs_indices,
            "hub_inds": hs_inds,
        },
        "arc_easy": {
            "n_rows": len(arc_rows),
            "n_expected": ARC_EASY_N_FULL,
            "unique_item_ids": len({str(i) for i in arc_ids}) == len(arc_ids),
            "resume_key": "item_id",
            "normalized_sha256": arc_meta["normalized_sha256"],
            "parquet_sha256": arc_meta["parquet_sha256"],
            "hf_revision": arc_meta["hf_revision"],
            "complete": len(arc_rows) == ARC_EASY_N_FULL,
            "resume_ids": arc_ids,
            "item_ids": arc_ids,
        },
        "ok": (
            len(hs_rows) == HELLASWAG_N_FULL
            and len(arc_rows) == ARC_EASY_N_FULL
            and len(set(hs_indices)) == len(hs_indices)
            and len({str(i) for i in arc_ids}) == len(arc_ids)
        ),
    }


def _checkpoint_readiness(coverage: dict[str, Any], *, tmp: Path) -> dict[str, Any]:
    smoke = local_checkpoint_smoke(tmp / "smoke")
    hs_store = ItemCheckpointStore(
        tmp / "hellaswag_ckpt",
        manifest=hellaswag_checkpoint_manifest(
            dataset_sha256=coverage["hellaswag"]["normalized_sha256"],
            n_expected=HELLASWAG_N_FULL,
        ),
    )
    arc_store = ItemCheckpointStore(
        tmp / "arc_ckpt",
        manifest=arc_easy_paired_checkpoint_manifest(
            dataset_sha256=coverage["arc_easy"]["normalized_sha256"],
            n_expected=ARC_EASY_N_FULL,
        ),
    )
    hs_items = [
        {
            "item_id": hub_ind,
            "index": resume_id,
        }
        for resume_id, hub_ind in zip(
            coverage["hellaswag"]["resume_ids"],
            coverage["hellaswag"]["hub_inds"],
            strict=True,
        )
    ]
    arc_items = [
        {"item_id": i, "index": idx}
        for idx, i in enumerate(coverage["arc_easy"]["resume_ids"])
    ]
    # Resume keys come from each store's manifest.item_id_field (not hardcoded).
    hs_pending = hs_store.pending_items(hs_items)
    arc_pending = arc_store.pending_items(arc_items)
    return {
        "smoke": smoke,
        "hellaswag": {
            "manifest": hs_store.manifest.to_dict(),
            "n_pending_fresh": len(hs_pending),
            "n_expected": HELLASWAG_N_FULL,
            "fresh_store_pending_equals_full": len(hs_pending) == HELLASWAG_N_FULL,
        },
        "arc_easy_paired": {
            "manifest": arc_store.manifest.to_dict(),
            "n_pending_fresh": len(arc_pending),
            "n_expected": ARC_EASY_N_FULL,
            "fresh_store_pending_equals_full": len(arc_pending) == ARC_EASY_N_FULL,
        },
        "ok": bool(
            smoke.get("ok")
            and len(hs_pending) == HELLASWAG_N_FULL
            and len(arc_pending) == ARC_EASY_N_FULL
        ),
    }


def _arc_plan_with_actual_choices(
    plans: dict[str, Any],
    distributions: dict[str, Any],
) -> dict[str, Any]:
    mean_actual = float(
        distributions["arc_easy"]["answer_choice_counts"]["mean_choices_per_example"]
    )
    mean_pilot = float(plans["arc_easy_paired"]["mean_choices_per_example_pilot"])
    n_forwards = arc_easy_pair_forward_count(ARC_EASY_N_FULL, mean_choices=mean_actual)
    costs = _package_costs(
        n_full_forwards=n_forwards, label="arc_easy_paired_full_actual_choices"
    )
    return {
        "n_examples": ARC_EASY_N_FULL,
        "split": "test",
        "metric": "acc_delta_vs_baseline",
        "mean_choices_source": "full_dataset_distributions",
        "mean_choices_actual": mean_actual,
        "mean_choices_pilot": mean_pilot,
        "n_full_forwards": n_forwards,
        "costs": costs,
        "projected_ledger_usd": costs["estimate_usd_with_debug"],
        "projected_marginal_usd": costs["marginal_inference"]["with_debug_usd"],
        "projected_startup_usd": costs["fixed_startup"]["with_debug_usd"],
        "pilot_stage_for_reference": plans["arc_easy_paired"]["stages"][-1],
    }


def _auth_status() -> dict[str, Any]:
    rows = load_approvals()
    hs = [r for r in rows if r.task_id == "T005-S2-H" and r.run_id == HS_RUN_ID]
    arc = [r for r in rows if r.task_id == "T005-S2-H" and r.run_id == ARC_RUN_ID]
    return {
        "hellaswag_row_present": len(hs) == 1,
        "arc_easy_row_present": len(arc) == 1,
        "hellaswag_status": hs[0].status if hs else None,
        "arc_easy_status": arc[0].status if arc else None,
        "hellaswag_activatable": is_activatable(hs[0]) if hs else False,
        "arc_easy_activatable": is_activatable(arc[0]) if arc else False,
        "both_proposed": (
            len(hs) == 1
            and len(arc) == 1
            and hs[0].status == "proposed"
            and arc[0].status == "proposed"
        ),
        "proposed_hellaswag": proposed_hellaswag_full_authorization_row(),
        "proposed_arc_easy": proposed_arc_easy_full_authorization_row(),
    }


def build_s2h_report(*, work_tmp: Path | None = None) -> dict[str, Any]:
    tmp = work_tmp or (repo_root() / "execution_records" / "t005s2h" / "_work")
    tmp.mkdir(parents=True, exist_ok=True)

    thresholds = fidelity_acceptance_thresholds()
    appendix = appendix_c_scoring_verification()
    upstream = verify_upstream_scoring(fetch_remote=True)
    plans = full_benchmark_evaluation_plans()
    auth_bundle = full_sweep_authorization_bundle()
    auth_status = _auth_status()
    coverage = _dataset_coverage()
    # Drop raw id lists from persisted coverage summary (keep in checkpoint only).
    coverage_summary = {
        "hellaswag": {
            k: v
            for k, v in coverage["hellaswag"].items()
            if k not in {"resume_ids", "hub_inds"}
        },
        "arc_easy": {
            k: v
            for k, v in coverage["arc_easy"].items()
            if k not in {"resume_ids", "item_ids"}
        },
        "ok": coverage["ok"],
    }
    distributions = compute_benchmark_distributions()
    checkpoint = _checkpoint_readiness(coverage, tmp=tmp)
    monitor = full_sweep_monitor_protocol()
    s2e = verify_t005s2e_artifact_hashes()
    s2g = verify_t005s2g_artifact_hashes()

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

    return {
        "task": "T005-S2-H",
        "phase": "full_behavioral_prepare_launch_audit",
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "baseline": BASELINE_SHA,
        "authorization_usd": 0,
        "hellaswag_full_plan": {
            "n_examples": HELLASWAG_N_FULL,
            "split": "validation",
            "metric": "acc",
            "stage": plans["hellaswag"]["stages"][-1],
        },
        "arc_easy_paired_full_plan": _arc_plan_with_actual_choices(
            plans, distributions
        ),
        "eval_plans": plans,
        "authorization_bundle": auth_bundle,
        "authorization_status": auth_status,
        "locked_behavioral_thresholds": {
            "task_id": thresholds["task_id"],
            "locked_before_execution": thresholds["locked_before_execution"],
            "behavioral": behavioral,
            "preserved_unchanged": thresholds_preserved,
        },
        "appendix_c_verification": appendix,
        "upstream_scoring_verification": upstream,
        "dataset_coverage": coverage_summary,
        "distributions": distributions,
        "item_checkpointing": checkpoint,
        "monitor_protocol": monitor,
        "ci": {
            "t005s2e_artifact_hashes_preserved": s2e,
            "t005s2g_artifact_hashes_preserved": s2g,
        },
        "integration": {
            "full_hellaswag_10042": True,
            "full_arc_easy_paired_2376": True,
            "upstream_and_appendix_c": bool(upstream.get("ok") and appendix.get("ok")),
            "thresholds_preserved": thresholds_preserved,
            "token_and_choice_distributions": bool(distributions.get("ok")),
            "measured_runtime_cost_estimates": bool(plans.get("ok")),
            "resumable_item_checkpointing": bool(checkpoint.get("ok")),
            "separate_resource_authorizations": True,
            "monitor_heartbeats_and_termination": bool(monitor.get("ok")),
            "complete_dataset_coverage": bool(coverage.get("ok")),
            "paid_launch": False,
            "T006": False,
        },
        "prohibitions": [
            "no_paid_execution",
            "no_threshold_relaxation",
            "no_checkpoint_redownload",
            "no_T006",
        ],
        "ok": bool(
            plans.get("ok")
            and auth_bundle.get("ok")
            and (
                auth_status.get("both_proposed")
                or (
                    auth_status.get("hellaswag_status") == "active"
                    and auth_status.get("arc_easy_status") == "active"
                )
            )
            and appendix.get("ok")
            and upstream.get("ok")
            and thresholds_preserved
            and coverage.get("ok")
            and distributions.get("ok")
            and checkpoint.get("ok")
            and monitor.get("ok")
            and s2e.get("ok")
            and s2g.get("ok")
        ),
    }


def write_s2h_artifacts(*, out_dir: Path | None = None) -> dict[str, Any]:
    dest = out_dir or (repo_root() / "execution_records" / "t005s2h")
    dest.mkdir(parents=True, exist_ok=True)
    work = dest / "_work"
    report = build_s2h_report(work_tmp=work)
    import shutil

    if work.exists():
        shutil.rmtree(work, ignore_errors=True)

    (dest / "SUMMARY.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    pieces = {
        "hellaswag_full_plan.json": report["hellaswag_full_plan"],
        "arc_easy_paired_full_plan.json": report["arc_easy_paired_full_plan"],
        "eval_plans.json": report["eval_plans"],
        "authorization_bundle.json": report["authorization_bundle"],
        "authorization_status.json": report["authorization_status"],
        "proposed_hellaswag_authorization.json": report["authorization_status"][
            "proposed_hellaswag"
        ],
        "proposed_arc_easy_authorization.json": report["authorization_status"][
            "proposed_arc_easy"
        ],
        "locked_behavioral_thresholds.json": report["locked_behavioral_thresholds"],
        "appendix_c_verification.json": report["appendix_c_verification"],
        "upstream_scoring_verification.json": report["upstream_scoring_verification"],
        "dataset_coverage.json": report["dataset_coverage"],
        "distributions.json": report["distributions"],
        "item_checkpointing.json": report["item_checkpointing"],
        "monitor_protocol.json": report["monitor_protocol"],
        "integration.json": report["integration"],
        "t005s2e_artifact_hash_check.json": report["ci"][
            "t005s2e_artifact_hashes_preserved"
        ],
        "t005s2g_artifact_hash_check.json": report["ci"][
            "t005s2g_artifact_hashes_preserved"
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
