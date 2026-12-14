"""Assemble T005-S2-I preflight artifacts before unattended full-benchmark launch."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from routerinterp.execution.approvals import is_activatable, load_approvals
from routerinterp.execution.budget_types import repo_root
from routerinterp.execution.provenance import require_verified_git_sha
from routerinterp.fidelity.arc_scoring_ambiguity import (
    arc_easy_scoring_ambiguity_resolution,
)
from routerinterp.fidelity.behavioral_acceptance import (
    arc_easy_delta_acceptance_range_pp,
    hellaswag_acceptance_range_pp,
)
from routerinterp.fidelity.dataset_hash_verify import verify_datasets_against_archive
from routerinterp.fidelity.prepare_s2h import verify_t005s2g_artifact_hashes
from routerinterp.fidelity.prepare_s2h_r1 import verify_t005s2h_artifact_hashes
from routerinterp.fidelity.thresholds import fidelity_acceptance_thresholds
from routerinterp.models.full_sweep_estimate import (
    ARC_RUN_ID,
    HS_RUN_ID,
    ORCHESTRATOR_MAX_RUNTIME_SECONDS,
    full_sweep_authorization_bundle,
)

BASELINE_SHA = "39811be1c1694c96e9cab7258a478bad938292dc"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_s2i_preflight_report() -> dict[str, Any]:
    sha, _tree = require_verified_git_sha(allow_dirty=True)
    datasets = verify_datasets_against_archive()
    ambiguity = arc_easy_scoring_ambiguity_resolution()
    thresholds = fidelity_acceptance_thresholds()
    hs_lo, hs_hi, hs_t = hellaswag_acceptance_range_pp()
    arc_lo, arc_hi, arc_t = arc_easy_delta_acceptance_range_pp()
    auth = full_sweep_authorization_bundle()
    rows = [
        r
        for r in load_approvals()
        if r.task_id == "T005-S2-H" and r.run_id in {HS_RUN_ID, ARC_RUN_ID}
    ]
    both_active = (
        len(rows) == 2
        and all(r.status == "active" for r in rows)
        and all(is_activatable(r) is True for r in rows)
    )
    try:
        from modal_jobs.full_sweep_s2i import construct_s2i_pipeline_locally

        pipeline = construct_s2i_pipeline_locally()
        pipeline_error = None
    except Exception as exc:  # noqa: BLE001
        pipeline = None
        pipeline_error = f"{type(exc).__name__}: {exc}"

    s2g = verify_t005s2g_artifact_hashes()
    s2h = verify_t005s2h_artifact_hashes()
    behavioral = thresholds["behavioral"]
    thresholds_preserved = (
        thresholds["locked_before_execution"] is True
        and float(behavioral["B1_hellaswag_val_0shot_acc"]["published_target_pp"])
        == 55.10
        and float(behavioral["B2_arc_easy_frozen_expert"]["published_delta_pp"]) == -9.6
    )

    return {
        "task": "T005-S2-I",
        "phase": "full_behavioral_execution_preflight",
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "baseline": BASELINE_SHA,
        "git_commit_sha_local": sha,
        "git_sha_transmit_required": True,
        "authorization_bundle": auth,
        "authorizations_active": both_active,
        "dataset_hash_verification": datasets,
        "arc_scoring_ambiguity": ambiguity,
        "behavioral_acceptance_ranges": {
            "hellaswag_acc_pp": {
                "lo": hs_lo,
                "hi": hs_hi,
                "target": hs_t,
                "range": [54.10, 56.10],
            },
            "arc_easy_delta_pp": {
                "lo": arc_lo,
                "hi": arc_hi,
                "target": arc_t,
                "range": [-11.1, -8.1],
            },
            "thresholds_relaxed": False,
            "preserve_raw_on_threshold_fail": True,
        },
        "checkpoint_commit_overhead_included": True,
        "orchestrator_timeout_seconds": ORCHESTRATOR_MAX_RUNTIME_SECONDS,
        "pipeline": pipeline,
        "pipeline_error": pipeline_error,
        "ci": {
            "t005s2g_artifact_hashes_preserved": s2g,
            "t005s2h_r1_or_s2h_preserved": s2h,
            "require_green_github_ci_before_launch": True,
        },
        "unattended": {
            "modal_detach": True,
            "cloud_timeout_enforcement": True,
            "volume_progress_persistence": True,
            "reconnectable_status_commands": True,
            "disconnect_resilience_required_before_full": True,
        },
        "thresholds_preserved": thresholds_preserved,
        "no_automatic_retries": True,
        "no_T006": True,
        "ok": bool(
            both_active
            and auth.get("ok")
            and datasets.get("ok")
            and ambiguity.get("ok")
            and thresholds_preserved
            and pipeline
            and pipeline_error is None
            and s2g.get("ok")
            and s2h.get("ok")
        ),
    }


def write_s2i_preflight_artifacts(*, out_dir: Path | None = None) -> dict[str, Any]:
    dest = out_dir or (repo_root() / "execution_records" / "t005s2i")
    dest.mkdir(parents=True, exist_ok=True)
    report = build_s2i_preflight_report()
    (dest / "PREFLIGHT_SUMMARY.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    pieces = {
        "authorization_bundle.json": report["authorization_bundle"],
        "dataset_hash_verification.json": report["dataset_hash_verification"],
        "arc_scoring_ambiguity.json": report["arc_scoring_ambiguity"],
        "behavioral_acceptance_ranges.json": report["behavioral_acceptance_ranges"],
        "pipeline_local.json": report["pipeline"],
        "unattended_protocol.json": report["unattended"],
    }
    written = {"PREFLIGHT_SUMMARY.json": str(dest / "PREFLIGHT_SUMMARY.json")}
    for name, payload in pieces.items():
        path = dest / name
        path.write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
        written[name] = str(path)
    hashes = {name: _sha256_file(dest / name) for name in sorted(written)}
    (dest / "PREFLIGHT_ARTIFACT_HASHES.json").write_text(
        json.dumps(hashes, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {"out_dir": str(dest), "ok": report["ok"], "paths": written}
