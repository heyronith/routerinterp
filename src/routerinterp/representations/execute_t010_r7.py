"""Execute T010-R7 CPU integration, then evaluate the GPU smoke gate."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from modal_jobs.t010_runtime import (
    CPU_KWARGS,
    CPU_SPEC,
    execute_cpu_integration_once,
)

from routerinterp.datasets.paths import repo_root
from routerinterp.datasets.t009b_r1 import PRIMARY_HASHES
from routerinterp.datasets.vad import EXPECTED_LEXICON_SHA256, verify_local_lexicon
from routerinterp.execution.approvals import load_approvals
from routerinterp.execution.budget import PreflightError, estimate_cost
from routerinterp.execution.provenance import require_verified_git_sha
from routerinterp.representations.authorization import budget_status
from routerinterp.representations.completeness import verify_extraction_output
from routerinterp.representations.cpu_integration import volume_cpu_output_subdir
from routerinterp.representations.execute_t010_smoke import (
    FIXTURE_DENOISING_IDS,
    FIXTURE_PRIMARY_IDS,
    _billing_for_app,
    _billing_report,
    _ledger_snapshot,
    _locate_artifact_root,
    _modal_bin,
    _modal_volume_get_directory,
    _run,
)
from routerinterp.representations.job import (
    _load_local_smoke_rows,
    smoke_resource_envelope,
)
from routerinterp.representations.readiness import new_attempt_id
from routerinterp.representations.remote_fs import (
    extraction_runtime_filesystem_dependencies,
    inspect_runtime_filesystem,
)
from routerinterp.representations.spec import (
    AUTHORIZED_EXPENDITURE_USD,
    BASELINE,
    CPU_EXECUTE_ENV,
    CUMULATIVE_CEILING_USD,
    DENOISING_POOL,
    FULL_RUN_DISABLED,
    PINNED_IMAGE_ID,
    PRIMARY_POOL,
    R6_SMOKE_RUN_ID,
    R7_CPU_RUN_ID,
    T010_R6_ARCHIVE_COMMIT,
    T010_R7_CPU_INTEGRATION_AUTHORIZED,
    T010_R7_GPU_PAID_EXECUTION_AUTHORIZED,
    TASK_ID,
    locked_extraction_policy,
)

CPU_EVIDENCE = Path("execution_records") / "t010_r7" / "cpu"
GPU_EVIDENCE = Path("execution_records") / "t010_r7" / "gpu"


def _write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def require_explicit_cpu_execute() -> None:
    if os.environ.get(CPU_EXECUTE_ENV) != "1":
        raise PreflightError(
            "T010-R7 CPU integration requires ROUTERINTERP_T010_R7_CPU_EXECUTE=1"
        )


def local_filesystem_inventory() -> dict[str, Any]:
    layout = inspect_runtime_filesystem(root=repo_root())
    attached = extraction_runtime_filesystem_dependencies()
    return {
        "ok": bool(layout.get("ok")),
        "layout": layout,
        "dependencies": attached,
        "sealed_test_in_image": False,
        "default_config_substitution": False,
        "authorizations_attached": False,
        "discovery_catalogs_local_only": True,
    }


def cpu_resource_envelope() -> dict[str, Any]:
    estimate = estimate_cost(CPU_SPEC)
    return {
        "resource_spec": CPU_SPEC.__dict__,
        "kwargs": dict(CPU_KWARGS),
        "billable_seconds": estimate.billable_seconds,
        "cpu_usd": estimate.cpu_usd,
        "memory_usd": estimate.memory_usd,
        "gpu_usd": estimate.gpu_usd,
        "storage_usd": estimate.storage_usd,
        "network_usd": estimate.network_usd,
        "total_usd": estimate.total_usd,
        "retries": int(CPU_KWARGS["retries"]),
        "gpu": CPU_KWARGS.get("gpu"),
    }


def retrieve_cpu_artifacts(*, attempt_id: str, dest: Path) -> dict[str, Any]:
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    remote = volume_cpu_output_subdir(attempt_id)
    modal_bin = _modal_bin()
    listing = _run([modal_bin, "volume", "ls", "routerinterp-models", remote])
    get = _modal_volume_get_directory(modal_bin, remote, dest)
    located = _locate_artifact_root(dest)
    verification = None
    if located is not None:
        verification = verify_extraction_output(
            located,
            expected_primary_ids=FIXTURE_PRIMARY_IDS,
            expected_denoising_ids=FIXTURE_DENOISING_IDS,
        )
    return {
        "ok": bool(
            get.get("returncode") == 0
            and located is not None
            and verification
            and verification.get("ok")
        ),
        "remote": remote,
        "listing": listing,
        "get": get,
        "dest": str(dest),
        "located": None if located is None else str(located),
        "verification": verification,
        "gpu_jobs_executed": False,
    }


def evaluate_gpu_smoke_gate(*, cpu_ok: bool) -> dict[str, Any]:
    """Refuse GPU smoke unless CPU passed and a current GPU grant exists."""
    ledger = _ledger_snapshot()
    envelope = smoke_resource_envelope()
    remaining_headroom = CUMULATIVE_CEILING_USD - float(ledger["consumed_usd"])
    rows = [
        {
            "run_id": row.run_id,
            "max_budget_usd": row.max_budget_usd,
            "status": row.status,
            "disabled": row.disabled,
        }
        for row in load_approvals()
        if row.task_id == TASK_ID
    ]
    r7_rows = [row for row in rows if str(row["run_id"]).startswith("T010-R7")]
    reasons: list[str] = []
    if not cpu_ok:
        reasons.append("CPU integration did not pass")
    if not T010_R7_GPU_PAID_EXECUTION_AUTHORIZED:
        reasons.append("T010-R7 GPU paid execution is not authorized")
    if not r7_rows:
        reasons.append("no T010-R7 GPU authorization row is registered")
    if R6_SMOKE_RUN_ID in ledger["consumed"]:
        reasons.append(
            "T010-R6 smoke authorization is already consumed; automatic retry "
            "is forbidden"
        )
    if remaining_headroom + 1e-12 < float(envelope["total_usd"]):
        reasons.append(
            "remaining $4 cumulative headroom cannot cover the smoke envelope"
        )
    launch_allowed = not reasons
    return {
        "ok": True,
        "cpu_ok": cpu_ok,
        "gpu_launch_allowed": launch_allowed,
        "gpu_jobs_executed": False,
        "reasons": reasons,
        "authorized_expenditure_usd": AUTHORIZED_EXPENDITURE_USD,
        "cumulative_ceiling_usd": CUMULATIVE_CEILING_USD,
        "ledger": ledger,
        "remaining_headroom_usd": remaining_headroom,
        "smoke_envelope_usd": envelope["total_usd"],
        "r7_authorization_rows": r7_rows,
        "r6_run_id": R6_SMOKE_RUN_ID,
        "full_run_disabled": FULL_RUN_DISABLED,
        "automatic_retry": False,
        "t011_started": False,
        "budget": budget_status(),
    }


def execute_cpu() -> dict[str, Any]:
    require_explicit_cpu_execute()
    if not T010_R7_CPU_INTEGRATION_AUTHORIZED:
        raise PreflightError("T010-R7 CPU integration is not authorized")
    evidence = repo_root() / CPU_EVIDENCE
    started = datetime.now(UTC).isoformat()
    sha, tree = require_verified_git_sha(allow_dirty=False)
    inventory = local_filesystem_inventory()
    if not inventory.get("ok"):
        raise PreflightError(f"local filesystem inventory failed: {inventory}")
    lexicon = verify_local_lexicon(download=False)
    if not lexicon.get("ok"):
        raise PreflightError("NRC VAD lexicon verification failed")
    smoke = _load_local_smoke_rows()
    envelope = cpu_resource_envelope()
    if envelope["retries"] != 0:
        raise PreflightError("automatic retries are forbidden")
    if envelope["gpu"] is not None:
        raise PreflightError("CPU integration must not request a GPU")
    ledger_before = _ledger_snapshot()
    attempt_id = new_attempt_id()
    payload = {
        "run_id": R7_CPU_RUN_ID,
        "attempt_id": attempt_id,
        "git_commit_sha": sha,
        "artifact_dir": "/models/moe_huginn/500b",
        "primary_rows": smoke[PRIMARY_POOL],
        "denoising_rows": smoke[DENOISING_POOL],
    }
    staging = Path(tempfile.mkdtemp(prefix="routerinterp_t010_r7_cpu_"))
    launch = execute_cpu_integration_once(payload)
    retrieval = retrieve_cpu_artifacts(
        attempt_id=attempt_id, dest=staging / "retrieved"
    )
    billing_report = _billing_report()
    billing = _billing_for_app(launch.get("app_id"), report=billing_report)
    ledger_after = _ledger_snapshot()
    ledger_preserved = ledger_after == ledger_before
    summary = {
        "task": "T010-R7",
        "ok": bool(
            launch.get("ok")
            and retrieval.get("ok")
            and ledger_preserved
            and (launch.get("result") or {}).get("ok")
        ),
        "baseline": BASELINE,
        "t010_r6_archive_commit": T010_R6_ARCHIVE_COMMIT,
        "git_commit_sha": sha,
        "working_tree": tree,
        "run_id": R7_CPU_RUN_ID,
        "attempt_id": attempt_id,
        "app_id": launch.get("app_id"),
        "gpu_jobs_executed": False,
        "cuda_required": False,
        "pretrained_weights_loaded": False,
        "sealed_test_accessed": False,
        "default_config_substituted": False,
        "ledger_preserved": ledger_preserved,
        "ledger_consumed_usd": ledger_after["consumed_usd"],
        "estimated_usd": envelope["total_usd"],
        "platform_billing_status": billing["platform_billing_status"],
        "platform_billing_usd": billing.get("platform_billing_usd"),
        "retrieval_ok": retrieval.get("ok"),
        "reproduction_ok": bool(
            ((launch.get("result") or {}).get("fixture") or {})
            .get("reproduction", {})
            .get("ok")
        ),
        "pinned_image_id": PINNED_IMAGE_ID,
        "dataset_hashes": PRIMARY_HASHES,
        "lexicon_sha256": EXPECTED_LEXICON_SHA256,
        "started_at_utc": started,
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "automatic_retry": False,
        "full_run_disabled": True,
        "t011_started": False,
    }
    evidence.mkdir(parents=True, exist_ok=True)
    _write(evidence / "inventory.json", inventory)
    _write(evidence / "envelope.json", envelope)
    _write(evidence / "ledger_before.json", ledger_before)
    _write(evidence / "launch.json", launch)
    _write(evidence / "retrieval.json", retrieval)
    _write(evidence / "billing.json", billing)
    _write(evidence / "ledger_after.json", ledger_after)
    _write(evidence / "summary.json", summary)
    _write(
        evidence / "provenance.json",
        {
            "task_id": "T010-R7",
            "baseline_commit": BASELINE,
            "execution_commit": sha,
            "run_id": R7_CPU_RUN_ID,
            "attempt_id": attempt_id,
            "dataset_hashes": PRIMARY_HASHES,
            "model_revision": locked_extraction_policy()["pins"]["hub_revision"],
            "python": sys.version,
            "recorded_at_utc": datetime.now(UTC).isoformat(),
            "gpu_jobs_executed": False,
        },
    )
    if (staging / "retrieved").is_dir():
        dest = evidence / "retrieved"
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(staging / "retrieved", dest)
    if not summary["ok"]:
        raise PreflightError(f"CPU integration failed: {summary}")
    return summary


def execute_gpu_gate(*, cpu_summary: dict[str, Any]) -> dict[str, Any]:
    evidence = repo_root() / GPU_EVIDENCE
    gate = evaluate_gpu_smoke_gate(cpu_ok=bool(cpu_summary.get("ok")))
    started = datetime.now(UTC).isoformat()
    if gate["gpu_launch_allowed"]:
        raise PreflightError(
            "GPU launch was evaluated as allowed, but this execution path "
            "refuses to start GPU work without a registered R7 grant"
        )
    summary = {
        "task": "T010-R7",
        "ok": True,
        "gpu_jobs_executed": False,
        "gpu_launch_refused": True,
        "cpu_ok": bool(cpu_summary.get("ok")),
        "reasons": gate["reasons"],
        "baseline": BASELINE,
        "scientific_acceptance_met": False,
        "n_activation_vectors": 0,
        "automatic_retry": False,
        "full_run_disabled": True,
        "t011_started": False,
        "ledger_reset": False,
        "started_at_utc": started,
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "gate": gate,
    }
    evidence.mkdir(parents=True, exist_ok=True)
    _write(evidence / "gate.json", gate)
    _write(evidence / "summary.json", summary)
    _write(
        evidence / "provenance.json",
        {
            "task_id": "T010-R7",
            "baseline_commit": BASELINE,
            "gpu_jobs_executed": False,
            "gpu_launch_refused": True,
            "reasons": gate["reasons"],
            "recorded_at_utc": datetime.now(UTC).isoformat(),
        },
    )
    return summary


def execute() -> dict[str, Any]:
    cpu_summary: dict[str, Any]
    try:
        cpu_summary = execute_cpu()
    except Exception as exc:
        cpu_summary = {
            "ok": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "gpu_jobs_executed": False,
        }
        gpu_summary = execute_gpu_gate(cpu_summary=cpu_summary)
        raise PreflightError(
            f"CPU integration failed; GPU smoke was not launched: {exc}"
        ) from exc
    gpu_summary = execute_gpu_gate(cpu_summary=cpu_summary)
    return {
        "ok": bool(cpu_summary.get("ok") and gpu_summary.get("ok")),
        "cpu": cpu_summary,
        "gpu": gpu_summary,
        "gpu_jobs_executed": False,
    }


def main() -> None:
    summary = execute()
    print(json.dumps(summary, indent=2, sort_keys=True))
    if not summary.get("ok"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
