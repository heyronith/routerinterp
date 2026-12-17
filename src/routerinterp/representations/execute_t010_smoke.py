"""Execute the authorized T010-R8 pretrained extraction smoke job."""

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
from routerinterp.representations.extract import extract_discovery_partitions
from routerinterp.representations.job import (
    dry_run_modal_extraction,
    launch_modal_pretrained_extraction,
    measured_expenditure_log,
    smoke_resource_envelope,
    smoke_resource_spec,
)
from routerinterp.representations.readiness import (
    evidence_dir_for_attempt,
    monitor_root_for_attempt,
    new_attempt_id,
    production_noncompute_preflight,
    volume_output_subdir_for_attempt,
    volume_retrieval_subdir_for_attempt,
)
from routerinterp.representations.spec import (
    AUTHORIZED_EXPENDITURE_USD,
    BASELINE,
    CUMULATIVE_CEILING_USD,
    DENOISING_POOL,
    EXECUTE_ENV,
    FAILED_R4_APP_ID,
    FAILED_R6_APP_ID,
    FAILED_T010_APP_ID,
    FULL_RUN_DISABLED,
    MODEL_DIM,
    N_RECURRENCES,
    PINNED_IMAGE_ID,
    PRIMARY_POOL,
    PROPOSED_SMOKE_CEILING_USD,
    R2_SMOKE_RUN_ID,
    R4_SMOKE_RUN_ID,
    R6_SMOKE_RUN_ID,
    R8_SMOKE_RUN_ID,
    SMOKE_RUN_ID,
    T010_R8_PAID_EXECUTION_AUTHORIZED,
    TASK_ID,
    locked_extraction_policy,
)
from routerinterp.representations.tokenize import FixtureCharTokenizer
from routerinterp.representations.verify import fixture_rows
from routerinterp.runtime.config import tiny_fixture_config
from routerinterp.runtime.fixtures import build_tiny_huginn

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
EVIDENCE_DIRNAME = "t010_r8"
FIXTURE_PRIMARY_IDS = ["p-001", "p-002"]
FIXTURE_DENOISING_IDS = ["d-001"]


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


def _modal_volume_get_directory(
    modal_bin: str, remote: str, dest: Path
) -> dict[str, Any]:
    """Download a Modal volume directory. Modal 1.7 requires dest to exist."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    return _run(
        [
            modal_bin,
            "volume",
            "get",
            "--force",
            "routerinterp-models",
            remote,
            str(dest),
        ]
    )


def _locate_artifact_root(dest: Path) -> Path | None:
    candidates = [
        dest,
        dest / "extraction",
        dest / "retrieval_fixture",
        dest / "t010" / "extraction",
        dest / "artifacts",
    ]
    for path in candidates:
        if (path / PRIMARY_POOL).is_dir() and (path / DENOISING_POOL).is_dir():
            return path
    for path in dest.rglob(PRIMARY_POOL):
        parent = path.parent
        if path.is_dir() and (parent / DENOISING_POOL).is_dir():
            return parent
    return None


def write_cpu_fixture_artifacts(dest: Path) -> dict[str, Any]:
    """Write existing CPU-fixture extraction artifacts for retrieval checks."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    model = build_tiny_huginn(seed=0, cfg=tiny_fixture_config(loop_times=4))
    tokenizer = FixtureCharTokenizer(vocab_size=model.cfg.vocab_size)
    rows = fixture_rows()
    extract_discovery_partitions(
        model,
        tokenizer,
        output_root=dest,
        tokenizer_id="cpu_fixture_char",
        primary_rows=rows[PRIMARY_POOL],
        denoising_rows=rows[DENOISING_POOL],
        lexicon={},
        allow_cpu_fixture=True,
    )
    verification = verify_extraction_output(
        dest,
        expected_primary_ids=FIXTURE_PRIMARY_IDS,
        expected_denoising_ids=FIXTURE_DENOISING_IDS,
    )
    return {
        "ok": bool(verification.get("ok")),
        "root": str(dest),
        "verification": verification,
        "primary_record_ids": FIXTURE_PRIMARY_IDS,
        "denoising_record_ids": FIXTURE_DENOISING_IDS,
    }


def verify_fixture_artifact_retrieval(
    *,
    attempt_id: str,
    dest: Path,
    contact_modal: bool,
) -> dict[str, Any]:
    """Round-trip existing fixture artifacts through the attempt-specific path."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    local_root = dest / "local_fixture"
    local = write_cpu_fixture_artifacts(local_root)
    retrieved_root = dest / "retrieved"
    remote = volume_retrieval_subdir_for_attempt(attempt_id)
    put: dict[str, Any] | None = None
    listing: dict[str, Any] | None = None
    get: dict[str, Any] | None = None
    if contact_modal:
        modal_bin = _modal_bin()
        put = _run(
            [
                modal_bin,
                "volume",
                "put",
                "routerinterp-models",
                str(local_root),
                remote,
            ]
        )
        if put["returncode"] != 0:
            raise PreflightError(
                f"fixture artifact upload failed: {put['stderr'] or put['stdout']}"
            )
        listing = _run(
            [modal_bin, "volume", "ls", "routerinterp-models", remote]
        )
        get = _modal_volume_get_directory(modal_bin, remote, retrieved_root)
        if get["returncode"] != 0:
            raise PreflightError(
                f"fixture artifact retrieval failed: {get['stderr'] or get['stdout']}"
            )
    else:
        if retrieved_root.exists():
            shutil.rmtree(retrieved_root)
        shutil.copytree(local_root, retrieved_root)
    located = _locate_artifact_root(retrieved_root)
    if located is None:
        raise PreflightError("retrieved fixture artifacts were not located")
    retrieved = verify_extraction_output(
        located,
        expected_primary_ids=FIXTURE_PRIMARY_IDS,
        expected_denoising_ids=FIXTURE_DENOISING_IDS,
    )
    local_hashes = {
        PRIMARY_POOL: local["verification"][PRIMARY_POOL]["artifact_sha256"],
        DENOISING_POOL: local["verification"][DENOISING_POOL]["artifact_sha256"],
    }
    retrieved_hashes = {
        PRIMARY_POOL: retrieved[PRIMARY_POOL]["artifact_sha256"],
        DENOISING_POOL: retrieved[DENOISING_POOL]["artifact_sha256"],
    }
    if local_hashes != retrieved_hashes:
        raise PreflightError("retrieved fixture artifact checksums do not match")
    return {
        "ok": True,
        "attempt_id": attempt_id,
        "contact_modal": contact_modal,
        "gpu_jobs_executed": False,
        "remote_path": remote,
        "local": local,
        "put": put,
        "listing": listing,
        "get": get,
        "retrieved_root": str(located),
        "retrieved": retrieved,
        "checksums_matched": True,
        "volume_output_subdir": volume_output_subdir_for_attempt(attempt_id),
        "monitor_root": str(monitor_root_for_attempt(attempt_id)),
        "evidence_dir": str(evidence_dir_for_attempt(attempt_id, root=repo_root())),
    }


def preflight(*, attempt_id: str | None = None) -> dict[str, Any]:
    sha, tree = require_verified_git_sha(allow_dirty=False)
    envelope = smoke_resource_envelope()
    envelope = {**envelope, "run_id": R8_SMOKE_RUN_ID}
    spec = smoke_resource_spec()
    kwargs = function_kwargs_from_spec(spec)
    status = budget_status()
    require_pretrained_extraction_authorization(R8_SMOKE_RUN_ID)
    checkpoint = assert_checkpoint_acquired()
    lexicon = verify_local_lexicon(download=False)
    ledger_before = _ledger_snapshot()
    if SMOKE_RUN_ID not in ledger_before["consumed"]:
        raise PreflightError(
            "previous T010 smoke ledger consumption is missing; refusing launch"
        )
    if R2_SMOKE_RUN_ID not in ledger_before["consumed"]:
        raise PreflightError(
            "previous T010-R2 smoke ledger consumption is missing; refusing launch"
        )
    if R4_SMOKE_RUN_ID not in ledger_before["consumed"]:
        raise PreflightError(
            "previous T010-R4 smoke ledger consumption is missing; refusing launch"
        )
    if R6_SMOKE_RUN_ID not in ledger_before["consumed"]:
        raise PreflightError(
            "previous T010-R6 smoke ledger consumption is missing; refusing launch"
        )
    if R8_SMOKE_RUN_ID in ledger_before["consumed"]:
        raise PreflightError(
            "T010-R8 smoke authorization already consumed; automatic retry "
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
    r4_rows = [
        row
        for row in load_approvals()
        if row.task_id == TASK_ID and row.run_id == R4_SMOKE_RUN_ID
    ]
    r6_rows = [
        row
        for row in load_approvals()
        if row.task_id == TASK_ID and row.run_id == R6_SMOKE_RUN_ID
    ]
    r8_rows = [
        row
        for row in load_approvals()
        if row.task_id == TASK_ID and row.run_id == R8_SMOKE_RUN_ID
    ]
    if len(original_rows) != 1:
        raise PreflightError("expected one original T010 smoke authorization row")
    if len(r2_rows) != 1:
        raise PreflightError("expected one T010-R2 smoke authorization row")
    if len(r4_rows) != 1:
        raise PreflightError("expected one T010-R4 smoke authorization row")
    if len(r6_rows) != 1:
        raise PreflightError("expected one T010-R6 smoke authorization row")
    if len(r8_rows) != 1:
        raise PreflightError("expected one T010-R8 smoke authorization row")
    ledger = Ledger.load()
    remaining = ledger.remaining(r8_rows[0])
    prior_ledger = (
        float(ledger_before["consumed"].get(SMOKE_RUN_ID) or 0.0)
        + float(ledger_before["consumed"].get(R2_SMOKE_RUN_ID) or 0.0)
        + float(ledger_before["consumed"].get(R4_SMOKE_RUN_ID) or 0.0)
        + float(ledger_before["consumed"].get(R6_SMOKE_RUN_ID) or 0.0)
    )
    failed_billing = _billing_for_app(FAILED_T010_APP_ID)
    r4_billing = _billing_for_app(FAILED_R4_APP_ID)
    r6_billing = _billing_for_app(FAILED_R6_APP_ID)
    prior_billed = failed_billing.get("platform_billing_usd")
    r4_billed = r4_billing.get("platform_billing_usd")
    r6_billed = r6_billing.get("platform_billing_usd")
    if prior_billed is not None:
        prior_for_cumulative = (
            float(prior_billed)
            + float(ledger_before["consumed"].get(R2_SMOKE_RUN_ID) or 0.0)
            + float(ledger_before["consumed"].get(R4_SMOKE_RUN_ID) or 0.0)
            + float(ledger_before["consumed"].get(R6_SMOKE_RUN_ID) or 0.0)
        )
    else:
        prior_for_cumulative = prior_ledger
    new_estimate = float(envelope["total_usd"])
    projected_cumulative = prior_for_cumulative + new_estimate
    enforceable = {
        "estimate_within_original_smoke_ceiling": new_estimate
        <= PROPOSED_SMOKE_CEILING_USD + 1e-12,
        "authorization_ceiling_usd": float(r8_rows[0].max_budget_usd),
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
        "r4_platform_billing_usd": r4_billed,
        "r4_platform_billing_status": r4_billing["platform_billing_status"],
        "r6_platform_billing_usd": r6_billed,
        "r6_platform_billing_status": r6_billing["platform_billing_status"],
        "projected_cumulative_usd": projected_cumulative,
        "projected_within_cumulative_ceiling": projected_cumulative
        <= CUMULATIVE_CEILING_USD + 1e-12,
        "full_run_disabled": FULL_RUN_DISABLED,
        "smoke_only": True,
        "original_smoke_run_id": SMOKE_RUN_ID,
        "r2_smoke_run_id": R2_SMOKE_RUN_ID,
        "r4_smoke_run_id": R4_SMOKE_RUN_ID,
        "r6_smoke_run_id": R6_SMOKE_RUN_ID,
        "r8_smoke_run_id": R8_SMOKE_RUN_ID,
        "ledger_before": ledger_before,
    }
    if not enforceable["estimate_within_original_smoke_ceiling"]:
        raise PreflightError("smoke envelope exceeds the original $1 smoke estimate")
    if AUTHORIZED_EXPENDITURE_USD > CUMULATIVE_CEILING_USD + 1e-12:
        raise PreflightError("authorized expenditure exceeds the $5 cumulative ceiling")
    if enforceable["authorization_ceiling_usd"] > CUMULATIVE_CEILING_USD + 1e-12:
        raise PreflightError("R8 authorization ceiling exceeds $5")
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
    if not enforceable["projected_within_cumulative_ceiling"]:
        raise PreflightError("projected cumulative expenditure exceeds $5")
    if not lexicon.get("ok"):
        raise PreflightError("NRC VAD lexicon verification failed")
    if not T010_R8_PAID_EXECUTION_AUTHORIZED:
        raise PreflightError("T010-R8 paid execution is not authorized")
    attempt = attempt_id or new_attempt_id()
    readiness = production_noncompute_preflight(
        contact_modal=True,
        attempt_id=attempt,
    )
    return {
        "ok": True,
        "git_commit_sha": sha,
        "working_tree": tree,
        "baseline": BASELINE,
        "attempt_id": attempt,
        "envelope": envelope,
        "kwargs": kwargs,
        "budget": status,
        "checkpoint": checkpoint,
        "lexicon_ok": True,
        "lexicon_sha256": EXPECTED_LEXICON_SHA256,
        "enforceable": enforceable,
        "failed_t010_billing": failed_billing,
        "readiness": readiness,
        "dry_run": dry_run_modal_extraction(R8_SMOKE_RUN_ID),
        "failed_r4_billing": r4_billing,
        "failed_r6_billing": r6_billing,
        "policy_id": POLICY_ID,
        "pinned_image_id": PINNED_IMAGE_ID,
        "dataset_hashes": PRIMARY_HASHES,
        "locked_policy": locked_extraction_policy(),
        "volume_output_subdir": volume_output_subdir_for_attempt(attempt),
        "monitor_root": str(monitor_root_for_attempt(attempt)),
        "evidence_dir": str(evidence_dir_for_attempt(attempt, root=repo_root())),
    }


def _count_activation_vectors(root: Path) -> dict[str, Any]:
    n_vectors = 0
    n_records = 0
    dims: list[int] = []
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
            for item in iterations:
                dims.append(int(item.get("model_dim") or 0))
    dim_ok = bool(dims) and all(dim == MODEL_DIM for dim in dims)
    return {
        "n_records": n_records,
        "n_activation_vectors": n_vectors,
        "n_recurrences": N_RECURRENCES,
        "model_dim": MODEL_DIM,
        "all_vectors_1536": dim_ok,
        "ok": n_records == 6 and n_vectors == 48 and dim_ok,
    }


def _download_volume_artifacts(dest: Path, *, attempt_id: str) -> dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    modal_bin = _modal_bin()
    remote = volume_output_subdir_for_attempt(attempt_id)
    listing = _run([modal_bin, "volume", "ls", "routerinterp-models", remote])
    get = _modal_volume_get_directory(modal_bin, remote, dest)
    return {
        "listing": listing,
        "get": get,
        "dest": str(dest),
        "remote": remote,
        "attempt_id": attempt_id,
    }


def _recover_app_id(
    *,
    lifecycle: dict[str, Any] | None,
    evidence: Path,
    attempt_id: str,
) -> str | None:
    if lifecycle and lifecycle.get("app_id"):
        return str(lifecycle["app_id"])
    launch_path = evidence / attempt_id / "detached_launch.json"
    if not launch_path.is_file():
        launch_path = evidence / "detached_launch.json"
    if launch_path.is_file():
        launch = json.loads(launch_path.read_text(encoding="utf-8"))
        if launch.get("app_id"):
            return str(launch["app_id"])
    monitor_root = monitor_root_for_attempt(attempt_id)
    inflight = (
        monitor_root / "runtime" / "t010_pretrained_extraction_smoke_inflight.json"
    )
    if inflight.is_file():
        payload = json.loads(inflight.read_text(encoding="utf-8"))
        if payload.get("app_id"):
            return str(payload["app_id"])
    state_path = monitor_root / "final" / "monitor_state.json"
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
    staging = Path(tempfile.mkdtemp(prefix="routerinterp_t010_r8_"))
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
    attempt_id = new_attempt_id()
    try:
        gate = preflight(attempt_id=attempt_id)
        retrieval = verify_fixture_artifact_retrieval(
            attempt_id=attempt_id,
            dest=staging / "retrieval",
            contact_modal=True,
        )
        require_verified_git_sha(allow_dirty=False)
    except Exception as exc:
        evidence.mkdir(parents=True, exist_ok=True)
        failure = {
            "ok": False,
            "stage": "preflight",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "gpu_jobs_executed": False,
            "started_at_utc": started,
            "attempt_id": attempt_id,
        }
        _write(evidence / "preflight_failure.json", failure)
        raise
    os.environ[EXECUTE_ENV] = "1"
    lifecycle: dict[str, Any] | None = None
    error: BaseException | None = None
    try:
        lifecycle = launch_modal_pretrained_extraction(
            R8_SMOKE_RUN_ID,
            git_commit_sha=gate["git_commit_sha"],
            attempt_id=attempt_id,
        )
    except BaseException as exc:
        error = exc
        recovered = getattr(exc, "lifecycle_payload", None)
        if isinstance(recovered, dict):
            lifecycle = recovered
    evidence.mkdir(parents=True, exist_ok=True)
    _write(evidence / "preflight.json", gate)
    _write(evidence / "retrieval.json", retrieval)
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
                "attempt_id": attempt_id,
            },
        )
    download = _download_volume_artifacts(
        evidence / "artifacts", attempt_id=attempt_id
    )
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
                    "error": (
                        "expected 48 activation vectors of dimension 1536 "
                        "across six narratives"
                    ),
                    "vector_count": vector_count,
                }
        except Exception as verify_exc:  # noqa: BLE001
            verification = {
                "ok": False,
                "error_type": type(verify_exc).__name__,
                "error": str(verify_exc),
            }
        _write(evidence / "vector_count.json", vector_count or {"ok": False})
    app_id = _recover_app_id(
        lifecycle=lifecycle, evidence=evidence, attempt_id=attempt_id
    )
    billing_report = _billing_report()
    billing = _billing_for_app(app_id, report=billing_report)
    failed_billing = _billing_for_app(FAILED_T010_APP_ID, report=billing_report)
    r4_billing = _billing_for_app(FAILED_R4_APP_ID, report=billing_report)
    r6_billing = _billing_for_app(FAILED_R6_APP_ID, report=billing_report)
    envelope = smoke_resource_envelope()
    spend = measured_expenditure_log(
        run_id=R8_SMOKE_RUN_ID,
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
    r2_preserved = (
        ledger_after["consumed"].get(R2_SMOKE_RUN_ID)
        == gate["enforceable"]["ledger_before"]["consumed"].get(R2_SMOKE_RUN_ID)
    )
    r4_preserved = (
        ledger_after["consumed"].get(R4_SMOKE_RUN_ID)
        == gate["enforceable"]["ledger_before"]["consumed"].get(R4_SMOKE_RUN_ID)
    )
    r6_preserved = (
        ledger_after["consumed"].get(R6_SMOKE_RUN_ID)
        == gate["enforceable"]["ledger_before"]["consumed"].get(R6_SMOKE_RUN_ID)
    )
    if failed_billing.get("platform_billing_usd") is not None:
        prior_for_cumulative = (
            float(failed_billing["platform_billing_usd"])
            + float(ledger_after["consumed"].get(R2_SMOKE_RUN_ID) or 0.0)
            + float(ledger_after["consumed"].get(R4_SMOKE_RUN_ID) or 0.0)
            + float(ledger_after["consumed"].get(R6_SMOKE_RUN_ID) or 0.0)
        )
    else:
        prior_for_cumulative = (
            float(ledger_after["consumed"].get(SMOKE_RUN_ID) or 0.0)
            + float(ledger_after["consumed"].get(R2_SMOKE_RUN_ID) or 0.0)
            + float(ledger_after["consumed"].get(R4_SMOKE_RUN_ID) or 0.0)
            + float(ledger_after["consumed"].get(R6_SMOKE_RUN_ID) or 0.0)
        )
    measured = spend.get("measured_usd")
    r8_ledger = ledger_after["consumed"].get(R8_SMOKE_RUN_ID)
    cumulative_measured = (
        None if measured is None else prior_for_cumulative + float(measured)
    )
    metrics = ((lifecycle or {}).get("result") or {}).get("metrics") or {}
    summary = {
        "task": "T010-R8",
        "ok": bool(
            error is None
            and lifecycle
            and lifecycle.get("ok")
            and verification
            and verification.get("ok")
            and (lifecycle.get("termination_verification") or {}).get("ok")
            and original_preserved
            and r2_preserved
            and r4_preserved
            and r6_preserved
            and retrieval.get("ok")
        ),
        "baseline": BASELINE,
        "git_commit_sha": gate["git_commit_sha"],
        "run_id": R8_SMOKE_RUN_ID,
        "attempt_id": attempt_id,
        "original_smoke_run_id": SMOKE_RUN_ID,
        "r2_smoke_run_id": R2_SMOKE_RUN_ID,
        "r4_smoke_run_id": R4_SMOKE_RUN_ID,
        "r6_smoke_run_id": R6_SMOKE_RUN_ID,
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
        "r2_ledger_consume_preserved": r2_preserved,
        "r4_ledger_consume_preserved": r4_preserved,
        "r6_ledger_consume_preserved": r6_preserved,
        "error_type": type(error).__name__ if error else None,
        "error": str(error) if error else None,
        "verification_ok": bool(verification and verification.get("ok")),
        "n_activation_vectors": None
        if vector_count is None
        else vector_count.get("n_activation_vectors"),
        "all_vectors_1536": None
        if vector_count is None
        else vector_count.get("all_vectors_1536"),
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
        "ledger_consumed_usd": r8_ledger,
        "cumulative_ledger_usd": ledger_after["consumed_usd"],
        "cumulative_measured_usd": cumulative_measured,
        "within_cumulative_ceiling": (
            float(ledger_after["consumed_usd"]) <= CUMULATIVE_CEILING_USD + 1e-12
            if cumulative_measured is None
            else float(cumulative_measured) <= CUMULATIVE_CEILING_USD + 1e-12
        ),
        "n_tokens": metrics.get("n_tokens"),
        "elapsed_seconds": metrics.get("elapsed_seconds"),
        "tokens_per_sec": metrics.get("tokens_per_sec"),
        "peak_gpu_memory_gib": metrics.get("peak_gpu_memory_gib"),
        "artifact_storage_bytes": metrics.get("artifact_storage_bytes")
        or _artifact_bytes(verify_root),
        "started_at_utc": started,
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "scientific_acceptance_met": bool(
            verification
            and verification.get("ok")
            and vector_count
            and vector_count.get("ok")
            and ((lifecycle or {}).get("result") or {})
            .get("reproduction", {})
            .get("ok")
        ),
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
    _write(evidence / "failed_r4_billing.json", r4_billing)
    _write(evidence / "failed_r6_billing.json", r6_billing)
    _write(evidence / "measured_expenditure.json", spend)
    _write(evidence / "ledger_after.json", ledger_after)
    _write(evidence / "summary.json", summary)
    _write(
        evidence / "provenance.json",
        {
            "task_id": "T010-R8",
            "baseline_commit": BASELINE,
            "execution_commit": gate["git_commit_sha"],
            "run_id": R8_SMOKE_RUN_ID,
            "attempt_id": attempt_id,
            "original_smoke_run_id": SMOKE_RUN_ID,
            "r2_smoke_run_id": R2_SMOKE_RUN_ID,
            "r4_smoke_run_id": R4_SMOKE_RUN_ID,
            "r6_smoke_run_id": R6_SMOKE_RUN_ID,
            "dataset_hashes": PRIMARY_HASHES,
            "model_revision": locked_extraction_policy()["pins"]["hub_revision"],
            "policy_id": POLICY_ID,
            "python": sys.version,
            "recorded_at_utc": datetime.now(UTC).isoformat(),
            "gpu_jobs_executed": bool(lifecycle and lifecycle.get("contacted_modal")),
        },
    )
    monitor_src = monitor_root_for_attempt(attempt_id)
    if monitor_src.is_dir():
        dest = evidence / "monitor"
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(monitor_src, dest)
    retrieval_src = staging / "retrieval"
    if retrieval_src.is_dir():
        dest = evidence / "retrieval"
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(retrieval_src, dest)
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
