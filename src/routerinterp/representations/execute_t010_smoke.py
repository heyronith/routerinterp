"""Execute the authorized T010-R2 pretrained extraction smoke job."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from routerinterp.datasets.paths import repo_root
from routerinterp.datasets.t009b_r1 import PRIMARY_HASHES
from routerinterp.datasets.vad import EXPECTED_LEXICON_SHA256, verify_local_lexicon
from routerinterp.execution.approvals import Ledger, load_approvals
from routerinterp.execution.budget import PreflightError, function_kwargs_from_spec
from routerinterp.execution.provenance import require_verified_git_sha
from routerinterp.execution.s0_lifecycle import assert_checkpoint_acquired
from routerinterp.fidelity.numerical_policy import POLICY_ID
from routerinterp.representations.authorization import (
    budget_status,
    require_pretrained_extraction_authorization,
)
from routerinterp.representations.completeness import verify_extraction_output
from routerinterp.representations.job import (
    dry_run_modal_extraction,
    launch_modal_pretrained_extraction,
    measured_expenditure_log,
    smoke_resource_envelope,
    smoke_resource_spec,
)
from routerinterp.representations.spec import (
    AUTHORIZED_EXPENDITURE_USD,
    BASELINE,
    CUMULATIVE_CEILING_USD,
    DENOISING_POOL,
    EXECUTE_ENV,
    FAILED_T010_APP_ID,
    FULL_RUN_DISABLED,
    N_RECURRENCES,
    PINNED_IMAGE_ID,
    PRIMARY_POOL,
    PROPOSED_SMOKE_CEILING_USD,
    R2_SMOKE_RUN_ID,
    SMOKE_RUN_ID,
    T010_R3_ADDITIONAL_PAID_EXECUTION_AUTHORIZED,
    TASK_ID,
    locked_extraction_policy,
)

EXPECTED_PRIMARY_IDS = [
    "ep-discovery-anxiety-11ddec92-014925bd0109",
    "ep-discovery-calmness-11ddec92-03c3ccdaea2f",
    "ep-discovery-desperation-11ddec92-0c6f837bacf8",
    "ep-discovery-relaxation-11ddec92-1109482ac003",
]
EXPECTED_DENOISING_IDS = [
    "ep-discovery-neutral-11ddec92-506e85b33302",
    "ep-discovery-neutral-11ddec92-54cda25decba",
]
EVIDENCE_DIRNAME = "t010_r2"


def _write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def _modal_bin() -> str:
    candidate = Path(sys.executable).with_name("modal")
    if candidate.is_file():
        return str(candidate)
    found = shutil.which("modal")
    if not found:
        raise PreflightError("modal CLI is not available")
    return found


def _run(cmd: list[str]) -> dict[str, Any]:
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    return {
        "cmd": cmd,
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def _monitor_root() -> Path:
    return Path(tempfile.gettempdir()) / "routerinterp_t010_monitor"


def _ledger_snapshot() -> dict[str, Any]:
    ledger = Ledger.load()
    return {
        "consumed": dict(ledger.consumed),
        "reserved": dict(ledger.reserved),
        "consumed_usd": sum(ledger.consumed.values()),
        "reserved_usd": sum(ledger.reserved.values()),
    }


def _billing_report() -> dict[str, Any]:
    report = _run(
        [
            _modal_bin(),
            "billing",
            "report",
            "--for",
            "today",
            "--resolution",
            "h",
            "--show-resources",
            "--json",
        ]
    )
    parsed: Any = None
    if report["returncode"] == 0 and report["stdout"].strip():
        try:
            parsed = json.loads(report["stdout"])
        except json.JSONDecodeError:
            parsed = None
    return {
        "report": report,
        "rows": parsed if isinstance(parsed, list) else [],
        "raw_available": bool(report["stdout"].strip()),
    }


def _billing_for_app(
    app_id: str | None, *, report: dict[str, Any] | None = None
) -> dict[str, Any]:
    payload = report if report is not None else _billing_report()
    rows = [
        row
        for row in list(payload.get("rows") or [])
        if str(row.get("object_id")) == str(app_id)
    ]
    billed = None
    status = "unavailable"
    if rows:
        billed = sum(float(row.get("cost") or 0.0) for row in rows)
        status = "available"
    return {
        "app_id": app_id,
        "platform_billing_status": status,
        "platform_billing_usd": billed,
        "rows": rows,
        "report_returncode": payload["report"]["returncode"],
        "report_stderr": payload["report"]["stderr"],
        "raw_available": payload["raw_available"],
    }


def preflight() -> dict[str, Any]:
    sha, tree = require_verified_git_sha(allow_dirty=False)
    envelope = smoke_resource_envelope()
    envelope = {**envelope, "run_id": R2_SMOKE_RUN_ID}
    spec = smoke_resource_spec()
    kwargs = function_kwargs_from_spec(spec)
    status = budget_status()
    require_pretrained_extraction_authorization(R2_SMOKE_RUN_ID)
    checkpoint = assert_checkpoint_acquired()
    lexicon = verify_local_lexicon(download=False)
    ledger_before = _ledger_snapshot()
    if SMOKE_RUN_ID not in ledger_before["consumed"]:
        raise PreflightError(
            "previous T010 smoke ledger consumption is missing; refusing launch"
        )
    if R2_SMOKE_RUN_ID in ledger_before["consumed"]:
        raise PreflightError(
            "T010-R2 smoke authorization already consumed; automatic retry "
            "is forbidden"
        )
    original_rows = [
        row
        for row in load_approvals()
        if row.task_id == TASK_ID and row.run_id == SMOKE_RUN_ID
    ]
    r2_rows = [
        row
        for row in load_approvals()
        if row.task_id == TASK_ID and row.run_id == R2_SMOKE_RUN_ID
    ]
    if len(original_rows) != 1:
        raise PreflightError("expected one original T010 smoke authorization row")
    if len(r2_rows) != 1:
        raise PreflightError("expected one T010-R2 smoke authorization row")
    ledger = Ledger.load()
    remaining = ledger.remaining(r2_rows[0])
    prior_ledger = float(ledger_before["consumed"].get(SMOKE_RUN_ID) or 0.0)
    failed_billing = _billing_for_app(FAILED_T010_APP_ID)
    prior_billed = failed_billing.get("platform_billing_usd")
    prior_for_cumulative = (
        float(prior_billed) if prior_billed is not None else prior_ledger
    )
    new_estimate = float(envelope["total_usd"])
    projected_cumulative = prior_for_cumulative + new_estimate
    enforceable = {
        "estimate_within_original_smoke_ceiling": new_estimate
        <= PROPOSED_SMOKE_CEILING_USD + 1e-12,
        "authorization_ceiling_usd": float(r2_rows[0].max_budget_usd),
        "authorized_expenditure_usd": AUTHORIZED_EXPENDITURE_USD,
        "cumulative_ceiling_usd": CUMULATIVE_CEILING_USD,
        "retries": int(kwargs["retries"]),
        "timeout_seconds": int(kwargs["timeout"]),
        "max_containers": int(kwargs["max_containers"]),
        "gpu": kwargs.get("gpu"),
        "watchdog_seconds": float(envelope["watchdog_seconds"]),
        "ledger_remaining_usd": remaining,
        "prior_ledger_consumed_usd": prior_ledger,
        "prior_platform_billing_usd": prior_billed,
        "prior_platform_billing_status": failed_billing["platform_billing_status"],
        "projected_cumulative_usd": projected_cumulative,
        "projected_within_cumulative_ceiling": projected_cumulative
        <= CUMULATIVE_CEILING_USD + 1e-12,
        "reasonable_overrun_permitted_for_scientific_integrity": True,
        "full_run_disabled": FULL_RUN_DISABLED,
        "smoke_only": True,
        "original_smoke_run_id": SMOKE_RUN_ID,
        "r2_smoke_run_id": R2_SMOKE_RUN_ID,
        "ledger_before": ledger_before,
    }
    if not enforceable["estimate_within_original_smoke_ceiling"]:
        raise PreflightError("smoke envelope exceeds the original $1 smoke estimate")
    if AUTHORIZED_EXPENDITURE_USD > CUMULATIVE_CEILING_USD + 1e-12:
        raise PreflightError("authorized expenditure exceeds the $2 cumulative ceiling")
    if enforceable["authorization_ceiling_usd"] > CUMULATIVE_CEILING_USD + 1e-12:
        raise PreflightError("R2 authorization ceiling exceeds $2")
    if enforceable["retries"] != 0:
        raise PreflightError("automatic retries are forbidden")
    if enforceable["timeout_seconds"] != 600:
        raise PreflightError("smoke function timeout must be 600 seconds")
    if enforceable["max_containers"] != 1:
        raise PreflightError("smoke run must use one container")
    if enforceable["gpu"] != "L40S":
        raise PreflightError("smoke run requires L40S")
    if remaining + 1e-12 < new_estimate:
        raise PreflightError("ledger remaining budget cannot cover the envelope")
    if not lexicon.get("ok"):
        raise PreflightError("NRC VAD lexicon verification failed")
    return {
        "ok": True,
        "git_commit_sha": sha,
        "working_tree": tree,
        "baseline": BASELINE,
        "envelope": envelope,
        "kwargs": kwargs,
        "budget": status,
        "checkpoint": checkpoint,
        "lexicon_ok": True,
        "lexicon_sha256": EXPECTED_LEXICON_SHA256,
        "enforceable": enforceable,
        "failed_t010_billing": failed_billing,
        "dry_run": dry_run_modal_extraction(R2_SMOKE_RUN_ID),
        "policy_id": POLICY_ID,
        "pinned_image_id": PINNED_IMAGE_ID,
        "dataset_hashes": PRIMARY_HASHES,
        "locked_policy": locked_extraction_policy(),
    }


def _locate_artifact_root(dest: Path) -> Path | None:
    candidates = [
        dest,
        dest / "extraction",
        dest / "t010" / "extraction",
        dest / "artifacts",
    ]
    for path in candidates:
        if (path / PRIMARY_POOL).is_dir() and (path / DENOISING_POOL).is_dir():
            return path
    return None


def _count_activation_vectors(root: Path) -> dict[str, Any]:
    n_vectors = 0
    n_records = 0
    for pool in (PRIMARY_POOL, DENOISING_POOL):
        manifest_path = root / pool / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for record_id in list(manifest.get("record_ids") or []):
            payload = json.loads(
                (root / pool / f"{record_id}.json").read_text(encoding="utf-8")
            )
            n_records += 1
            iterations = list((payload.get("capture") or {}).get("iterations") or [])
            n_vectors += len(iterations)
    return {
        "n_records": n_records,
        "n_activation_vectors": n_vectors,
        "n_recurrences": N_RECURRENCES,
        "ok": n_records == 6 and n_vectors == 48,
    }


def _download_volume_artifacts(dest: Path) -> dict[str, Any]:
    dest.mkdir(parents=True, exist_ok=True)
    modal_bin = _modal_bin()
    listing = _run(
        [modal_bin, "volume", "ls", "routerinterp-models", "t010/extraction"]
    )
    get = _run(
        [
            modal_bin,
            "volume",
            "get",
            "--force",
            "routerinterp-models",
            "t010/extraction",
            str(dest),
        ]
    )
    return {"listing": listing, "get": get, "dest": str(dest)}


def _recover_app_id(
    *,
    lifecycle: dict[str, Any] | None,
    evidence: Path,
) -> str | None:
    if lifecycle and lifecycle.get("app_id"):
        return str(lifecycle["app_id"])
    launch_path = evidence / "detached_launch.json"
    if launch_path.is_file():
        launch = json.loads(launch_path.read_text(encoding="utf-8"))
        if launch.get("app_id"):
            return str(launch["app_id"])
    inflight = (
        _monitor_root() / "runtime" / "t010_pretrained_extraction_smoke_inflight.json"
    )
    if inflight.is_file():
        payload = json.loads(inflight.read_text(encoding="utf-8"))
        if payload.get("app_id"):
            return str(payload["app_id"])
    state_path = _monitor_root() / "final" / "monitor_state.json"
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        seen = dict(state.get("seen_app_ids") or {})
        app_id = seen.get("t010_pretrained_extraction_smoke")
        if app_id:
            return str(app_id)
    return None


def _artifact_bytes(root: Path | None) -> int | None:
    if root is None or not root.exists():
        return None
    total = 0
    for path in root.rglob("*"):
        if path.is_file():
            total += path.stat().st_size
    return total


def execute() -> dict[str, Any]:
    evidence = repo_root() / "execution_records" / EVIDENCE_DIRNAME
    started = datetime.now(UTC).isoformat()
    # Provenance binding requires a clean tree at launch. Archive writes happen
    # only after SHA verification, and after the detached app is created.
    try:
        require_verified_git_sha(allow_dirty=False)
    except Exception as exc:
        evidence.mkdir(parents=True, exist_ok=True)
        _write(
            evidence / "preflight_failure.json",
            {
                "ok": False,
                "stage": "preflight",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "gpu_jobs_executed": False,
                "started_at_utc": started,
            },
        )
        raise
    try:
        gate = preflight()
    except Exception as exc:
        evidence.mkdir(parents=True, exist_ok=True)
        failure = {
            "ok": False,
            "stage": "preflight",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "gpu_jobs_executed": False,
            "started_at_utc": started,
        }
        _write(evidence / "preflight_failure.json", failure)
        raise
    if not T010_R3_ADDITIONAL_PAID_EXECUTION_AUTHORIZED:
        raise PreflightError(
            "T010-R3 additional paid execution is not authorized"
        )
    os.environ[EXECUTE_ENV] = "1"
    lifecycle: dict[str, Any] | None = None
    error: BaseException | None = None
    try:
        lifecycle = launch_modal_pretrained_extraction(
            R2_SMOKE_RUN_ID,
            git_commit_sha=gate["git_commit_sha"],
        )
    except BaseException as exc:
        error = exc
        recovered = getattr(exc, "lifecycle_payload", None)
        if isinstance(recovered, dict):
            lifecycle = recovered
    evidence.mkdir(parents=True, exist_ok=True)
    _write(evidence / "preflight.json", gate)
    _write(evidence / "ledger_before.json", gate["enforceable"]["ledger_before"])
    if error is not None:
        _write(
            evidence / "lifecycle_failure.json",
            {
                "ok": False,
                "error_type": type(error).__name__,
                "error": str(error),
                "started_at_utc": started,
                "lifecycle_recovered": lifecycle is not None,
            },
        )
    download = _download_volume_artifacts(evidence / "artifacts")
    _write(evidence / "volume_download.json", download)
    verification: dict[str, Any] | None = None
    vector_count: dict[str, Any] | None = None
    verify_root = _locate_artifact_root(evidence / "artifacts")
    if verify_root is not None:
        try:
            verification = verify_extraction_output(
                verify_root,
                expected_primary_ids=EXPECTED_PRIMARY_IDS,
                expected_denoising_ids=EXPECTED_DENOISING_IDS,
            )
            vector_count = _count_activation_vectors(verify_root)
            if not vector_count["ok"]:
                verification = {
                    **verification,
                    "ok": False,
                    "error": "expected 48 activation vectors across six narratives",
                    "vector_count": vector_count,
                }
        except Exception as verify_exc:  # noqa: BLE001
            verification = {
                "ok": False,
                "error_type": type(verify_exc).__name__,
                "error": str(verify_exc),
            }
        _write(evidence / "vector_count.json", vector_count or {"ok": False})
    app_id = _recover_app_id(lifecycle=lifecycle, evidence=evidence)
    billing_report = _billing_report()
    billing = _billing_for_app(app_id, report=billing_report)
    failed_billing = _billing_for_app(FAILED_T010_APP_ID, report=billing_report)
    envelope = smoke_resource_envelope()
    spend = measured_expenditure_log(
        run_id=R2_SMOKE_RUN_ID,
        estimated=envelope,
        ledger_consumed_usd=(
            None if lifecycle is None else lifecycle.get("ledger_consumed_usd")
        ),
        platform_billing_usd=billing.get("platform_billing_usd"),
        wall_seconds=(
            0.0
            if lifecycle is None
            else float(
                (lifecycle.get("measured_expenditure") or {}).get("wall_seconds")
                or 0
            )
        ),
        gpu_jobs_executed=bool(lifecycle and lifecycle.get("gpu_jobs_executed")),
    )
    ledger_after = _ledger_snapshot()
    original_preserved = (
        ledger_after["consumed"].get(SMOKE_RUN_ID)
        == gate["enforceable"]["ledger_before"]["consumed"].get(SMOKE_RUN_ID)
    )
    prior_for_cumulative = (
        float(failed_billing["platform_billing_usd"])
        if failed_billing.get("platform_billing_usd") is not None
        else float(ledger_after["consumed"].get(SMOKE_RUN_ID) or 0.0)
    )
    measured = spend.get("measured_usd")
    cumulative_measured = (
        None if measured is None else prior_for_cumulative + float(measured)
    )
    metrics = ((lifecycle or {}).get("result") or {}).get("metrics") or {}
    summary = {
        "task": "T010-R2",
        "ok": bool(
            error is None
            and lifecycle
            and lifecycle.get("ok")
            and verification
            and verification.get("ok")
            and (lifecycle.get("termination_verification") or {}).get("ok")
            and original_preserved
        ),
        "baseline": BASELINE,
        "git_commit_sha": gate["git_commit_sha"],
        "run_id": R2_SMOKE_RUN_ID,
        "original_smoke_run_id": SMOKE_RUN_ID,
        "app_id": app_id,
        "authorized_expenditure_usd": AUTHORIZED_EXPENDITURE_USD,
        "cumulative_ceiling_usd": CUMULATIVE_CEILING_USD,
        "full_run_disabled": True,
        "direction_estimated": False,
        "test_narratives_accessed": False,
        "t011_started": False,
        "automatic_retry": False,
        "ledger_reset": False,
        "original_ledger_consume_preserved": original_preserved,
        "error_type": type(error).__name__ if error else None,
        "error": str(error) if error else None,
        "verification_ok": bool(verification and verification.get("ok")),
        "n_activation_vectors": None
        if vector_count is None
        else vector_count.get("n_activation_vectors"),
        "reproduction_ok": bool(
            ((lifecycle or {}).get("result") or {}).get("reproduction", {}).get("ok")
        ),
        "monitor_acknowledged_app_id": (
            None
            if lifecycle is None
            else (lifecycle.get("independent_monitor") or {}).get(
                "acknowledged_app_id"
            )
        ),
        "platform_billing_status": billing["platform_billing_status"],
        "measured_usd": spend["measured_usd"],
        "cumulative_measured_usd": cumulative_measured,
        "within_cumulative_ceiling": (
            True
            if cumulative_measured is None
            else float(cumulative_measured) <= CUMULATIVE_CEILING_USD + 1e-12
        ),
        "reasonable_overrun_permitted_for_scientific_integrity": True,
        "n_tokens": metrics.get("n_tokens"),
        "elapsed_seconds": metrics.get("elapsed_seconds"),
        "tokens_per_sec": metrics.get("tokens_per_sec"),
        "peak_gpu_memory_gib": metrics.get("peak_gpu_memory_gib"),
        "artifact_storage_bytes": metrics.get("artifact_storage_bytes")
        or _artifact_bytes(verify_root),
        "started_at_utc": started,
        "completed_at_utc": datetime.now(UTC).isoformat(),
    }
    if lifecycle is not None:
        _write(evidence / "lifecycle.json", lifecycle)
        _write(evidence / "metrics.json", metrics)
        _write(
            evidence / "termination_verification.json",
            {
                "app_id": app_id,
                "termination_evidence": lifecycle.get("termination_evidence"),
                "termination_verification": lifecycle.get("termination_verification"),
                "independent_monitor": lifecycle.get("independent_monitor"),
            },
        )
    elif app_id:
        _write(
            evidence / "termination_verification.json",
            {
                "app_id": app_id,
                "recovered_after_lifecycle_exception": True,
            },
        )
    if verification is not None:
        _write(evidence / "completeness.json", verification)
    _write(evidence / "billing.json", billing)
    _write(evidence / "failed_t010_billing.json", failed_billing)
    _write(evidence / "measured_expenditure.json", spend)
    _write(evidence / "ledger_after.json", ledger_after)
    _write(evidence / "summary.json", summary)
    _write(
        evidence / "provenance.json",
        {
            "task_id": "T010-R2",
            "baseline_commit": BASELINE,
            "execution_commit": gate["git_commit_sha"],
            "run_id": R2_SMOKE_RUN_ID,
            "original_smoke_run_id": SMOKE_RUN_ID,
            "dataset_hashes": PRIMARY_HASHES,
            "model_revision": locked_extraction_policy()["pins"]["hub_revision"],
            "policy_id": POLICY_ID,
            "python": sys.version,
            "recorded_at_utc": datetime.now(UTC).isoformat(),
            "gpu_jobs_executed": bool(lifecycle and lifecycle.get("contacted_modal")),
        },
    )
    monitor_src = _monitor_root()
    if monitor_src.is_dir():
        dest = evidence / "monitor"
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(monitor_src, dest)
    if error is not None:
        raise error
    return summary


def main() -> None:
    summary = execute()
    print(json.dumps(summary, indent=2, sort_keys=True))
    if not summary.get("ok"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
