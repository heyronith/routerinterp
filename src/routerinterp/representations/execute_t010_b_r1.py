"""Execute the authorized T010-B-R1 resume of full discovery extraction."""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from routerinterp.datasets.paths import repo_root
from routerinterp.datasets.t009b_r1 import PRIMARY_HASHES
from routerinterp.datasets.vad import EXPECTED_LEXICON_SHA256, verify_local_lexicon
from routerinterp.execution.approvals import Ledger, load_approvals
from routerinterp.execution.budget import PreflightError, function_kwargs_from_spec
from routerinterp.execution.campaign_monitor import (
    default_operation_limits,
    start_detached,
)
from routerinterp.execution.provenance import require_verified_git_sha
from routerinterp.execution.s0_lifecycle import assert_checkpoint_acquired
from routerinterp.fidelity.monitored_launch import stop_numerical_monitor
from routerinterp.fidelity.numerical_policy import POLICY_ID
from routerinterp.representations.artifacts import (
    load_checkpoint,
    resume_completed_ids,
    sha256_file,
)
from routerinterp.representations.authorization import (
    budget_status,
    require_pretrained_extraction_authorization,
)
from routerinterp.representations.capture import _tensor_sha256
from routerinterp.representations.catalog import load_extraction_catalogs
from routerinterp.representations.completeness import (
    _assert_capture_geometry,
    _assert_pretrained_geometry,
    verify_extraction_output,
)
from routerinterp.representations.execute_t010_b import (
    compare_r8_smoke_hashes,
    verify_frozen_discovery_hashes,
)
from routerinterp.representations.execute_t010_smoke import (
    EXPECTED_DENOISING_IDS,
    EXPECTED_PRIMARY_IDS,
    _artifact_bytes,
    _billing_for_app,
    _billing_report,
    _ledger_snapshot,
    _locate_artifact_root,
    _modal_bin,
    _modal_volume_get_directory,
    _run,
    _write,
    verify_fixture_artifact_retrieval,
)
from routerinterp.representations.identity import (
    attach_execution_binding,
    bind_identity,
    execution_config_record,
    pretrained_identity,
    vad_provenance,
)
from routerinterp.representations.job import (
    dry_run_modal_extraction,
    finite_activation_report,
    full_resource_envelope,
    full_resource_spec,
    launch_modal_pretrained_extraction,
    measured_expenditure_log,
    vad_missingness_report,
)
from routerinterp.representations.readiness import (
    evidence_dir_for_attempt,
    monitor_root_for_attempt,
    new_attempt_id,
    production_noncompute_preflight,
    volume_output_subdir_for_attempt,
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
    FULL_AGGREGATE_WATCHDOG_SECONDS,
    FULL_MAX_RUNTIME_SECONDS,
    FULL_RUN_DISABLED,
    FULL_RUN_ID,
    MODEL_DIM,
    MONITOR_OPERATION,
    N_ACTIVATION_VALUES_FULL,
    N_ACTIVATION_VECTORS_FULL,
    N_DENOISING_NEUTRALS,
    N_EXTRACT_TOTAL,
    N_PRIMARY_DISCOVERY,
    N_RECURRENCES,
    PINNED_IMAGE_ID,
    PRIMARY_POOL,
    R1_RECOVERY_RUN_ID,
    R2_SMOKE_RUN_ID,
    R4_SMOKE_RUN_ID,
    R6_SMOKE_RUN_ID,
    R8_MEASURED_TOKENS_PER_SEC,
    R8_SMOKE_RUN_ID,
    SMOKE_RUN_ID,
    T010_B_ARCHIVE_COMMIT,
    T010_B_R1_PAID_EXECUTION_AUTHORIZED,
    TASK_ID,
    locked_extraction_policy,
)

EVIDENCE_DIRNAME = "t010_b_r1"
RECOVERED_PRIMARY_DIR = (
    Path("execution_records") / "t010_b" / "artifacts" / "extraction" / PRIMARY_POOL
)
R8_APP_ID = "ap-bIb9FmZq3y5MKWjlzVe02J"
T010_B_APP_ID = "ap-0wtdQdqS22N2UB7ufSj9fu"
N_RECOVERED_PRIMARY = 590


def recovered_primary_dir(*, root: Path | None = None) -> Path:
    return (root or repo_root()) / RECOVERED_PRIMARY_DIR


def intended_full_run_monitor_limits() -> dict[str, float]:
    limits = dict(default_operation_limits())
    limits[MONITOR_OPERATION] = float(FULL_AGGREGATE_WATCHDOG_SECONDS)
    limits["pretrained_extraction_smoke"] = float(FULL_AGGREGATE_WATCHDOG_SECONDS)
    limits["pretrained_extraction_full"] = float(FULL_AGGREGATE_WATCHDOG_SECONDS)
    return limits


def verify_live_monitor_subprocess(
    *,
    timeout_seconds: float = 15.0,
) -> dict[str, Any]:
    """Start a real detached monitor and require the live 7510-second deadline."""
    tmp = Path(tempfile.mkdtemp(prefix="routerinterp_t010_b_r1_monitor_"))
    runtime = tmp / "runtime"
    final = tmp / "final"
    runtime.mkdir()
    final.mkdir()
    limits = intended_full_run_monitor_limits()
    meta = start_detached(
        runtime_dir=runtime,
        final_dir=final,
        poll_seconds=0.2,
        heartbeat_seconds=0.4,
        limits=limits,
    )
    state_path = final / "monitor_state.json"
    deadline = time.time() + timeout_seconds
    state: dict[str, Any] = {}
    try:
        while time.time() < deadline:
            if state_path.is_file():
                state = json.loads(state_path.read_text(encoding="utf-8"))
                observed = dict(state.get("limits") or {}).get(MONITOR_OPERATION)
                if observed is not None:
                    break
            time.sleep(0.1)
        observed_limits = dict(state.get("limits") or {})
        observed = observed_limits.get(MONITOR_OPERATION)
        ok = (
            bool(meta.get("limits_passed_to_subprocess"))
            and observed is not None
            and abs(float(observed) - FULL_AGGREGATE_WATCHDOG_SECONDS) < 1e-9
            and abs(
                float(observed_limits.get("pretrained_extraction_smoke") or 0.0)
                - FULL_AGGREGATE_WATCHDOG_SECONDS
            )
            < 1e-9
        )
        return {
            "ok": ok,
            "pid": meta.get("pid"),
            "limits_passed_to_subprocess": bool(
                meta.get("limits_passed_to_subprocess")
            ),
            "expected_seconds": FULL_AGGREGATE_WATCHDOG_SECONDS,
            "observed_seconds": None if observed is None else float(observed),
            "limits": observed_limits,
            "state_path": str(state_path),
            "mocked": False,
        }
    finally:
        stop_numerical_monitor(final)
        time.sleep(0.5)


def verify_recovered_primary_artifacts(
    *,
    root: Path | None = None,
) -> dict[str, Any]:
    """Verify recovered T010-B primary artifacts before resume reuse."""
    directory = recovered_primary_dir(root=root)
    if not directory.is_dir():
        raise PreflightError(f"recovered primary artifacts missing: {directory}")
    catalogs = load_extraction_catalogs(require_full_count=True)
    primary_rows = catalogs[PRIMARY_POOL]
    primary_ids = [str(row["record_id"]) for row in primary_rows]
    files = sorted(path for path in directory.glob("ep-*.json"))
    artifact_ids = [path.stem for path in files]
    if len(artifact_ids) != N_RECOVERED_PRIMARY:
        raise PreflightError(
            f"expected {N_RECOVERED_PRIMARY} recovered primary artifacts, "
            f"got {len(artifact_ids)}"
        )
    if artifact_ids != primary_ids[:N_RECOVERED_PRIMARY]:
        raise PreflightError(
            "recovered primary IDs are not the sorted catalog prefix"
        )
    checkpoint = load_checkpoint(directory, pool=PRIMARY_POOL)
    if checkpoint.get("terminated"):
        raise PreflightError("recovered checkpoint is terminated")
    identity = pretrained_identity(pool=PRIMARY_POOL)
    identity = attach_execution_binding(
        identity,
        vad=vad_provenance(
            allow_cpu_fixture=False,
            caller_lexicon=None,
            loaded_lexicon={},
        ),
        execution_config=execution_config_record(allow_cpu_fixture=False),
    )
    bound = bind_identity(identity, primary_rows)
    completed = resume_completed_ids(
        directory, pool=PRIMARY_POOL, identity=bound
    )
    if len(completed) != N_RECOVERED_PRIMARY:
        raise PreflightError("recovered checkpoint completed count mismatch")
    n_vectors = 0
    n_values = 0
    n_nonfinite = 0
    n_tokens = 0
    hashes: dict[str, str] = {}
    for record_id in artifact_ids:
        path = directory / f"{record_id}.json"
        digest = sha256_file(path)
        if completed.get(record_id) != digest:
            raise PreflightError(f"checkpoint checksum mismatch for {record_id}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("record_id") != record_id:
            raise PreflightError("recovered artifact record_id mismatch")
        if payload.get("pool") != PRIMARY_POOL:
            raise PreflightError("recovered artifact pool is not primary")
        if payload.get("partition") != "discovery":
            raise PreflightError("recovered artifact partition is not discovery")
        if payload.get("direction_estimated") is not False:
            raise PreflightError("recovered artifacts must not estimate directions")
        _assert_capture_geometry(
            payload, n_iterations=N_RECURRENCES, model_dim=MODEL_DIM
        )
        _assert_pretrained_geometry(payload)
        n_tokens += int(payload.get("n_tokens") or 0)
        for item in payload["capture"]["iterations"]:
            values = list(item.get("last_token_values") or [])
            tensor = torch.tensor(values, dtype=torch.float32)
            if _tensor_sha256(tensor) != item.get("last_token_sha256"):
                raise PreflightError(
                    f"last-token hash mismatch for {record_id} "
                    f"iteration {item.get('recurrent_iteration')}"
                )
            n_vectors += 1
            for value in values:
                n_values += 1
                if not math.isfinite(float(value)):
                    n_nonfinite += 1
        hashes[record_id] = digest
    if n_nonfinite:
        raise PreflightError("recovered activations contain non-finite values")
    original_checkpoint_sha = sha256_file(directory / "checkpoint.json")
    return {
        "ok": True,
        "n_recovered_primary": len(artifact_ids),
        "n_remaining_primary": N_PRIMARY_DISCOVERY - N_RECOVERED_PRIMARY,
        "n_remaining_denoising": N_DENOISING_NEUTRALS,
        "n_activation_vectors": n_vectors,
        "n_activation_values": n_values,
        "n_nonfinite_values": n_nonfinite,
        "n_tokens": n_tokens,
        "first_record_id": artifact_ids[0],
        "last_record_id": artifact_ids[-1],
        "next_unfinished_primary_record_id": primary_ids[N_RECOVERED_PRIMARY],
        "checkpoint_sha256": original_checkpoint_sha,
        "identity_bound": True,
        "artifact_sha256": hashes,
        "recovered_dir": str(directory),
        "original_artifacts_preserved": True,
    }


def remaining_work_projection(recovered: dict[str, Any]) -> dict[str, Any]:
    remaining_records = (
        int(recovered["n_remaining_primary"])
        + int(recovered["n_remaining_denoising"])
    )
    mean_tokens = float(recovered["n_tokens"]) / float(N_RECOVERED_PRIMARY)
    projected_tokens = mean_tokens * float(remaining_records)
    projected_extract_seconds = projected_tokens / float(R8_MEASURED_TOKENS_PER_SEC)
    projected_with_reproduction = (
        projected_tokens + 1012.0
    ) / float(R8_MEASURED_TOKENS_PER_SEC)
    return {
        "source": "execution_records/t010_b recovered primary artifacts",
        "tokens_per_sec": R8_MEASURED_TOKENS_PER_SEC,
        "recovered_n_tokens": recovered["n_tokens"],
        "mean_tokens_per_recovered_record": mean_tokens,
        "remaining_records": remaining_records,
        "projected_remaining_tokens": projected_tokens,
        "projected_extract_seconds": projected_extract_seconds,
        "projected_extract_plus_r8_reproduction_seconds": projected_with_reproduction,
        "function_runtime_seconds": FULL_MAX_RUNTIME_SECONDS,
        "aggregate_watchdog_seconds": FULL_AGGREGATE_WATCHDOG_SECONDS,
        "fits_function_runtime": projected_with_reproduction
        < FULL_MAX_RUNTIME_SECONDS,
    }


def _modal_volume_put_directory(
    modal_bin: str, local: Path, remote: str
) -> dict[str, Any]:
    return _run(
        [
            modal_bin,
            "volume",
            "put",
            "--force",
            "routerinterp-models",
            str(local),
            remote,
        ]
    )


def stage_recovered_primary_on_volume(*, attempt_id: str) -> dict[str, Any]:
    """Copy verified recovered artifacts onto the new attempt volume path."""
    modal_bin = _modal_bin()
    local = recovered_primary_dir()
    remote = f"{volume_output_subdir_for_attempt(attempt_id)}/{PRIMARY_POOL}"
    put = _modal_volume_put_directory(modal_bin, local, remote)
    listing = _run(
        [modal_bin, "volume", "ls", "routerinterp-models", remote]
    )
    if put["returncode"] != 0:
        raise PreflightError(f"failed to stage recovered artifacts: {put}")
    listed = listing.get("stdout") or ""
    n_listed = sum(1 for line in listed.splitlines() if line.strip())
    if n_listed < N_RECOVERED_PRIMARY:
        raise PreflightError(
            f"volume listing after staging has {n_listed} entries, "
            f"expected at least {N_RECOVERED_PRIMARY}"
        )
    return {
        "ok": True,
        "local": str(local),
        "remote": remote,
        "put": put,
        "listing": listing,
        "n_listed": n_listed,
        "gpu_jobs_executed": False,
    }


def preflight(*, attempt_id: str | None = None) -> dict[str, Any]:
    sha, tree = require_verified_git_sha(allow_dirty=False)
    envelope = full_resource_envelope()
    spec = full_resource_spec()
    kwargs = function_kwargs_from_spec(spec)
    status = budget_status()
    require_pretrained_extraction_authorization(R1_RECOVERY_RUN_ID)
    checkpoint = assert_checkpoint_acquired()
    lexicon = verify_local_lexicon(download=False)
    hashes = verify_frozen_discovery_hashes()
    recovered = verify_recovered_primary_artifacts()
    projection = remaining_work_projection(recovered)
    live_monitor = verify_live_monitor_subprocess()
    ledger_before = _ledger_snapshot()
    required_prior = (
        SMOKE_RUN_ID,
        R2_SMOKE_RUN_ID,
        R4_SMOKE_RUN_ID,
        R6_SMOKE_RUN_ID,
        R8_SMOKE_RUN_ID,
        FULL_RUN_ID,
    )
    for run_id in required_prior:
        if run_id not in ledger_before["consumed"]:
            raise PreflightError(
                f"previous ledger consumption is missing for {run_id}; refusing launch"
            )
    if R1_RECOVERY_RUN_ID in ledger_before["consumed"]:
        raise PreflightError(
            "T010-B-R1 recovery authorization already consumed; automatic retry "
            "is forbidden"
        )
    rows = {(row.task_id, row.run_id): row for row in load_approvals()}
    recovery = rows[(TASK_ID, R1_RECOVERY_RUN_ID)]
    remaining = Ledger.load().remaining(recovery)
    prior_ledger = float(ledger_before["consumed_usd"])
    new_estimate = float(envelope["total_usd"])
    projected_cumulative = prior_ledger + new_estimate
    catalogs = load_extraction_catalogs(require_full_count=True)
    enforceable = {
        "authorization_ceiling_usd": float(recovery.max_budget_usd),
        "authorized_expenditure_usd": AUTHORIZED_EXPENDITURE_USD,
        "cumulative_ceiling_usd": CUMULATIVE_CEILING_USD,
        "retries": int(kwargs["retries"]),
        "timeout_seconds": int(kwargs["timeout"]),
        "max_containers": int(kwargs["max_containers"]),
        "gpu": kwargs.get("gpu"),
        "watchdog_seconds": float(envelope["watchdog_seconds"]),
        "startup_timeout_seconds": int(kwargs["startup_timeout"]),
        "startup_overhead_seconds": float(spec.startup_overhead_seconds),
        "ledger_remaining_usd": remaining,
        "prior_ledger_consumed_usd": prior_ledger,
        "projected_cumulative_usd": projected_cumulative,
        "projected_within_cumulative_ceiling": projected_cumulative
        <= CUMULATIVE_CEILING_USD + 1e-12,
        "full_run_disabled": FULL_RUN_DISABLED,
        "n_primary": len(catalogs[PRIMARY_POOL]),
        "n_denoising": len(catalogs[DENOISING_POOL]),
        "ledger_before": ledger_before,
        "projection_fits_runtime": bool(projection["fits_function_runtime"]),
        "live_monitor_ok": bool(live_monitor.get("ok")),
        "live_monitor_seconds": live_monitor.get("observed_seconds"),
    }
    if FULL_RUN_DISABLED:
        raise PreflightError("T010-B-R1 full extraction remains disabled")
    if enforceable["retries"] != 0:
        raise PreflightError("automatic retries are forbidden")
    if enforceable["timeout_seconds"] != 7200:
        raise PreflightError("recovery function timeout must be 7200 seconds")
    if abs(enforceable["watchdog_seconds"] - 7510.0) > 1e-9:
        raise PreflightError("recovery aggregate watchdog must be 7510 seconds")
    if enforceable["max_containers"] != 1:
        raise PreflightError("recovery run must use one container")
    if enforceable["gpu"] != "L40S":
        raise PreflightError("recovery run requires L40S")
    if remaining + 1e-12 < new_estimate:
        raise PreflightError("ledger remaining budget cannot cover the envelope")
    if not enforceable["projected_within_cumulative_ceiling"]:
        raise PreflightError("projected cumulative expenditure exceeds $16")
    if not lexicon.get("ok"):
        raise PreflightError("NRC VAD lexicon verification failed")
    if not T010_B_R1_PAID_EXECUTION_AUTHORIZED:
        raise PreflightError("T010-B-R1 paid execution is not authorized")
    if not recovered.get("ok"):
        raise PreflightError("recovered artifact verification failed")
    if not live_monitor.get("ok"):
        raise PreflightError(
            "live monitor subprocess did not report the 7510-second deadline"
        )
    if not projection["fits_function_runtime"]:
        raise PreflightError(
            "remaining-work throughput projection exceeds the 7200-second envelope"
        )
    attempt = attempt_id or new_attempt_id()
    readiness = production_noncompute_preflight(
        contact_modal=True,
        attempt_id=attempt,
    )
    if int(readiness.get("timeout_seconds") or 0) != 7200:
        raise PreflightError("launcher readiness used smoke timeout instead of 7200")
    return {
        "ok": True,
        "git_commit_sha": sha,
        "working_tree": tree,
        "baseline": BASELINE,
        "archive_commit": T010_B_ARCHIVE_COMMIT,
        "attempt_id": attempt,
        "envelope": envelope,
        "kwargs": kwargs,
        "budget": status,
        "checkpoint": checkpoint,
        "lexicon_ok": True,
        "lexicon_sha256": EXPECTED_LEXICON_SHA256,
        "enforceable": enforceable,
        "hashes": hashes,
        "recovered": {
            key: value
            for key, value in recovered.items()
            if key != "artifact_sha256"
        },
        "projection": projection,
        "live_monitor": live_monitor,
        "readiness": readiness,
        "dry_run": dry_run_modal_extraction(R1_RECOVERY_RUN_ID),
        "policy_id": POLICY_ID,
        "pinned_image_id": PINNED_IMAGE_ID,
        "dataset_hashes": PRIMARY_HASHES,
        "locked_policy": locked_extraction_policy(),
        "primary_rows": catalogs[PRIMARY_POOL],
        "denoising_rows": catalogs[DENOISING_POOL],
        "volume_output_subdir": volume_output_subdir_for_attempt(attempt),
        "monitor_root": str(monitor_root_for_attempt(attempt)),
        "evidence_dir": str(evidence_dir_for_attempt(attempt, root=repo_root())),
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


def execute() -> dict[str, Any]:
    evidence = repo_root() / "execution_records" / EVIDENCE_DIRNAME
    started = datetime.now(UTC).isoformat()
    staging = Path(tempfile.mkdtemp(prefix="routerinterp_t010_b_r1_"))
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
        staged = stage_recovered_primary_on_volume(attempt_id=attempt_id)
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
                "attempt_id": attempt_id,
            },
        )
        raise
    os.environ[EXECUTE_ENV] = "1"
    lifecycle: dict[str, Any] | None = None
    error: BaseException | None = None
    try:
        lifecycle = launch_modal_pretrained_extraction(
            R1_RECOVERY_RUN_ID,
            primary_rows=gate["primary_rows"],
            denoising_rows=gate["denoising_rows"],
            git_commit_sha=gate["git_commit_sha"],
            attempt_id=attempt_id,
        )
    except BaseException as exc:
        error = exc
        recovered_lifecycle = getattr(exc, "lifecycle_payload", None)
        if isinstance(recovered_lifecycle, dict):
            lifecycle = recovered_lifecycle
    evidence.mkdir(parents=True, exist_ok=True)
    preflight_public = {
        key: value
        for key, value in gate.items()
        if key not in {"primary_rows", "denoising_rows"}
    }
    _write(evidence / "preflight.json", preflight_public)
    _write(evidence / "retrieval.json", retrieval)
    _write(evidence / "staged_recovered.json", staged)
    _write(evidence / "recovered_verification.json", gate["recovered"])
    _write(evidence / "live_monitor.json", gate["live_monitor"])
    _write(evidence / "ledger_before.json", gate["enforceable"]["ledger_before"])
    _write(evidence / "dataset_hashes.json", gate["hashes"])
    _write(evidence / "throughput_projection.json", gate["projection"])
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
    finite: dict[str, Any] | None = None
    vad: dict[str, Any] | None = None
    r8_hashes: dict[str, Any] | None = None
    catalogs = load_extraction_catalogs(require_full_count=True)
    verify_root = _locate_artifact_root(evidence / "artifacts")
    if verify_root is not None:
        try:
            verification = verify_extraction_output(
                verify_root,
                expected_primary_ids=[
                    str(row["record_id"]) for row in catalogs[PRIMARY_POOL]
                ],
                expected_denoising_ids=[
                    str(row["record_id"]) for row in catalogs[DENOISING_POOL]
                ],
            )
            finite = finite_activation_report(verify_root)
            vad = vad_missingness_report(verify_root)
            r8_hashes = compare_r8_smoke_hashes(verify_root)
            if not finite["ok"]:
                verification = {
                    **verification,
                    "ok": False,
                    "error": (
                        "expected 7680 activation vectors of dimension 1536 "
                        "and 11796480 finite values"
                    ),
                    "finite": finite,
                }
        except Exception as verify_exc:  # noqa: BLE001
            verification = {
                "ok": False,
                "error_type": type(verify_exc).__name__,
                "error": str(verify_exc),
            }
        _write(evidence / "finite_activations.json", finite or {"ok": False})
        _write(evidence / "vad_missingness.json", vad or {"ok": False})
        _write(evidence / "r8_hash_comparison.json", r8_hashes or {"ok": False})
    app_id = _recover_app_id(
        lifecycle=lifecycle, evidence=evidence, attempt_id=attempt_id
    )
    billing_report = _billing_report()
    billing = _billing_for_app(app_id, report=billing_report)
    failed_billing = _billing_for_app(FAILED_T010_APP_ID, report=billing_report)
    r4_billing = _billing_for_app(FAILED_R4_APP_ID, report=billing_report)
    r6_billing = _billing_for_app(FAILED_R6_APP_ID, report=billing_report)
    r8_billing = _billing_for_app(R8_APP_ID, report=billing_report)
    b_billing = _billing_for_app(T010_B_APP_ID, report=billing_report)
    envelope = full_resource_envelope()
    spend = measured_expenditure_log(
        run_id=R1_RECOVERY_RUN_ID,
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
    preserved = {
        run_id: ledger_after["consumed"].get(run_id)
        == gate["enforceable"]["ledger_before"]["consumed"].get(run_id)
        for run_id in (
            SMOKE_RUN_ID,
            R2_SMOKE_RUN_ID,
            R4_SMOKE_RUN_ID,
            R6_SMOKE_RUN_ID,
            R8_SMOKE_RUN_ID,
            FULL_RUN_ID,
        )
    }
    original_checkpoint = recovered_primary_dir() / "checkpoint.json"
    original_preserved = (
        original_checkpoint.is_file()
        and sha256_file(original_checkpoint)
        == gate["recovered"]["checkpoint_sha256"]
    )
    metrics = ((lifecycle or {}).get("result") or {}).get("metrics") or {}
    reproduction = ((lifecycle or {}).get("result") or {}).get("reproduction") or {}
    watchdog = None if lifecycle is None else lifecycle.get("watchdog_seconds")
    monitor_watchdog = (
        None
        if lifecycle is None
        else (lifecycle.get("independent_monitor") or {}).get(
            "monitor_watchdog_seconds"
        )
    )
    live_limits = (
        None
        if lifecycle is None
        else (lifecycle.get("independent_monitor") or {}).get("live_limits")
    )
    summary = {
        "task": "T010-B-R1",
        "ok": bool(
            error is None
            and lifecycle
            and lifecycle.get("ok")
            and verification
            and verification.get("ok")
            and finite
            and finite.get("ok")
            and vad
            and vad.get("ok")
            and r8_hashes
            and r8_hashes.get("ok")
            and (lifecycle.get("termination_verification") or {}).get("ok")
            and all(preserved.values())
            and retrieval.get("ok")
            and staged.get("ok")
            and original_preserved
            and float(watchdog or 0) == 7510.0
            and float(monitor_watchdog or 0) == 7510.0
            and bool(live_limits and live_limits.get("ok"))
        ),
        "baseline": BASELINE,
        "git_commit_sha": gate["git_commit_sha"],
        "run_id": R1_RECOVERY_RUN_ID,
        "attempt_id": attempt_id,
        "app_id": app_id,
        "authorized_expenditure_usd": AUTHORIZED_EXPENDITURE_USD,
        "cumulative_ceiling_usd": CUMULATIVE_CEILING_USD,
        "full_run_disabled": FULL_RUN_DISABLED,
        "direction_estimated": False,
        "test_narratives_accessed": False,
        "validation_narratives_extracted": False,
        "t011_started": False,
        "automatic_retry": False,
        "ledger_reset": False,
        "historical_ledger_consumes_preserved": preserved,
        "original_t010_b_artifacts_preserved": original_preserved,
        "n_resumed_primary": (
            None
            if lifecycle is None
            else (
                ((lifecycle.get("result") or {}).get("extraction") or {})
                .get(PRIMARY_POOL, {})
                .get("n_resumed")
            )
        ),
        "error_type": type(error).__name__ if error else None,
        "error": str(error) if error else None,
        "verification_ok": bool(verification and verification.get("ok")),
        "n_activation_vectors": (
            None if finite is None else finite.get("n_activation_vectors")
        ),
        "n_activation_values": (
            None if finite is None else finite.get("n_activation_values")
        ),
        "all_vectors_1536": None if finite is None else finite.get("all_vectors_1536"),
        "all_values_finite": (
            None if finite is None else finite.get("all_values_finite")
        ),
        "n_vad_missing": None if vad is None else vad.get("n_vad_missing"),
        "reproduction_ok": bool(reproduction.get("ok")),
        "r8_hash_comparison_ok": bool(r8_hashes and r8_hashes.get("ok")),
        "monitor_acknowledged_app_id": (
            None
            if lifecycle is None
            else (lifecycle.get("independent_monitor") or {}).get(
                "acknowledged_app_id"
            )
        ),
        "watchdog_seconds": watchdog,
        "monitor_watchdog_seconds": monitor_watchdog,
        "live_monitor_ok": bool(live_limits and live_limits.get("ok")),
        "platform_billing_status": billing["platform_billing_status"],
        "measured_usd": spend["measured_usd"],
        "ledger_consumed_usd": ledger_after["consumed"].get(R1_RECOVERY_RUN_ID),
        "cumulative_ledger_usd": ledger_after["consumed_usd"],
        "within_cumulative_ceiling": float(ledger_after["consumed_usd"])
        <= CUMULATIVE_CEILING_USD + 1e-12,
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
            and finite
            and finite.get("ok")
            and vad
            and vad.get("ok")
            and r8_hashes
            and r8_hashes.get("ok")
            and reproduction.get("ok")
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
    _write(evidence / "failed_r8_billing.json", r8_billing)
    _write(evidence / "failed_t010_b_billing.json", b_billing)
    _write(evidence / "measured_expenditure.json", spend)
    _write(evidence / "ledger_after.json", ledger_after)
    _write(evidence / "summary.json", summary)
    _write(
        evidence / "provenance.json",
        {
            "task_id": "T010-B-R1",
            "baseline_commit": BASELINE,
            "execution_commit": gate["git_commit_sha"],
            "run_id": R1_RECOVERY_RUN_ID,
            "attempt_id": attempt_id,
            "dataset_hashes": PRIMARY_HASHES,
            "model_revision": locked_extraction_policy()["pins"]["hub_revision"],
            "policy_id": POLICY_ID,
            "python": sys.version,
            "recorded_at_utc": datetime.now(UTC).isoformat(),
            "gpu_jobs_executed": bool(lifecycle and lifecycle.get("contacted_modal")),
            "n_expected_records": N_EXTRACT_TOTAL,
            "n_expected_vectors": N_ACTIVATION_VECTORS_FULL,
            "n_expected_values": N_ACTIVATION_VALUES_FULL,
            "n_recurrences": N_RECURRENCES,
            "model_dim": MODEL_DIM,
            "n_recovered_primary": N_RECOVERED_PRIMARY,
            "expected_smoke_primary_ids": EXPECTED_PRIMARY_IDS,
            "expected_smoke_denoising_ids": EXPECTED_DENOISING_IDS,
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
    attempt_src = evidence / attempt_id
    if attempt_src.is_dir() and (attempt_src / "detached_launch.json").is_file():
        shutil.copy2(
            attempt_src / "detached_launch.json",
            evidence / "detached_launch.json",
        )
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
