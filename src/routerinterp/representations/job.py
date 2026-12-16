"""Executable Modal pretrained extraction runner. Production $0 fail-closed."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import torch

from routerinterp.datasets.isolation import denoising_path, development_path
from routerinterp.execution.approvals import Ledger
from routerinterp.execution.budget import (
    Authorization,
    PreflightError,
    ResourceSpec,
    dry_run,
    estimate_cost,
    validate_preflight,
)
from routerinterp.execution.modal_cancel import stop_and_verify_by_app_id
from routerinterp.execution.watchdog import AggregateWatchdog
from routerinterp.fidelity.differential_job import load_pretrained_shared_model
from routerinterp.fidelity.numerical_policy import apply_locked_path_c
from routerinterp.models.checkpoint import DEFAULT_ARTIFACT_SUBDIR
from routerinterp.models.s0_estimate import watchdog_seconds_for_spec
from routerinterp.representations.artifacts import sha256_file
from routerinterp.representations.authorization import (
    ExtractionGate,
    production_extraction_gate,
    require_pretrained_extraction_authorization,
)
from routerinterp.representations.catalog import (
    load_extraction_catalogs,
    sort_records,
)
from routerinterp.representations.completeness import verify_extraction_output
from routerinterp.representations.errors import ExtractionError
from routerinterp.representations.extract import extract_discovery_partitions
from routerinterp.representations.identity import TOKENIZER_JSON_SHA256
from routerinterp.representations.runtime import verify_pretrained_checkpoint
from routerinterp.representations.spec import (
    AUTHORIZED_EXPENDITURE_USD,
    DENOISING_POOL,
    FULL_MAX_RUNTIME_SECONDS,
    FULL_RUN_DISABLED,
    FULL_RUN_ID,
    FULL_STORAGE_GIB_MONTHS,
    PINNED_IMAGE_ID,
    PINNED_TORCH_CUDA,
    PRIMARY_POOL,
    PROPOSED_SMOKE_CEILING_USD,
    SMOKE_MAX_RUNTIME_SECONDS,
    SMOKE_RUN_ID,
    SMOKE_STORAGE_GIB_MONTHS,
    TASK_ID,
    TASK_LABEL,
)
from routerinterp.runtime.huginn import HuginnMinimal
from routerinterp.runtime.tokenizer import CheckpointTokenizer

WORKSPACE_ID = "ronithworks"
VOLUME_MOUNT = "/models"
STATUS_VOLUME_SUBDIR = "t010/extraction"


class ModalExtractionBackend(Protocol):
    contacted_modal: bool

    def submit(self, payload: dict[str, Any]) -> dict[str, Any]: ...

    def wait(
        self,
        function_call_id: str,
        *,
        timeout_seconds: float | None = None,
    ) -> Any: ...

    def stop(self, app_id: str | None) -> dict[str, Any]: ...


def _spec(
    *,
    max_runtime_seconds: float,
    storage_gib_months: float,
) -> ResourceSpec:
    return ResourceSpec(
        cpu_cores=8.0,
        memory_gib=48.0,
        gpu="L40S",
        max_runtime_seconds=float(max_runtime_seconds),
        startup_overhead_seconds=300.0,
        scaledown_window_seconds=10.0,
        startup_timeout_seconds=300.0,
        storage_gib_months=float(storage_gib_months),
        network_egress_gib=0.5,
        max_containers=1,
        min_containers=0,
        retries=0,
    )


def smoke_resource_spec() -> ResourceSpec:
    return _spec(
        max_runtime_seconds=SMOKE_MAX_RUNTIME_SECONDS,
        storage_gib_months=SMOKE_STORAGE_GIB_MONTHS,
    )


def full_resource_spec() -> ResourceSpec:
    return _spec(
        max_runtime_seconds=FULL_MAX_RUNTIME_SECONDS,
        storage_gib_months=FULL_STORAGE_GIB_MONTHS,
    )


def resource_envelope(spec: ResourceSpec) -> dict[str, Any]:
    estimate = estimate_cost(spec)
    watchdog = watchdog_seconds_for_spec(spec)
    return {
        "resource_spec": spec.__dict__,
        "billable_seconds": estimate.billable_seconds,
        "watchdog_seconds": watchdog,
        "startup_included": True,
        "cpu_usd": estimate.cpu_usd,
        "memory_usd": estimate.memory_usd,
        "gpu_usd": estimate.gpu_usd,
        "storage_usd": estimate.storage_usd,
        "network_usd": estimate.network_usd,
        "total_usd": estimate.total_usd,
        "pricing_retrieved_date": estimate.pricing_retrieved_date,
        "pricing_source_url": estimate.pricing_source_url,
        "gpu": spec.gpu,
        "cpu_cores": spec.cpu_cores,
        "memory_gib": spec.memory_gib,
        "storage_gib_months": spec.storage_gib_months,
        "startup_overhead_seconds": spec.startup_overhead_seconds,
        "startup_timeout_seconds": spec.startup_timeout_seconds,
        "scaledown_window_seconds": spec.scaledown_window_seconds,
        "pinned_image_id": PINNED_IMAGE_ID,
        "pinned_torch_cuda": PINNED_TORCH_CUDA,
        "retries": spec.retries,
    }


def smoke_resource_envelope() -> dict[str, Any]:
    envelope = resource_envelope(smoke_resource_spec())
    envelope.update(
        {
            "run_id": SMOKE_RUN_ID,
            "scope": "pretrained_extraction_smoke",
            "executed": False,
            "gpu_jobs_executed": False,
            "full_run_disabled": FULL_RUN_DISABLED,
            "proposed_ceiling_usd": PROPOSED_SMOKE_CEILING_USD,
            "within_proposed_ceiling": float(envelope["total_usd"])
            <= PROPOSED_SMOKE_CEILING_USD + 1e-12,
        }
    )
    return envelope


def full_resource_envelope() -> dict[str, Any]:
    envelope = resource_envelope(full_resource_spec())
    envelope.update(
        {
            "run_id": FULL_RUN_ID,
            "scope": "pretrained_extraction_full",
            "executed": False,
            "gpu_jobs_executed": False,
            "full_run_disabled": True,
            "disabled_reason": "T010-A-R2 keeps the full extraction run disabled",
        }
    )
    return envelope


def spec_for_run(run_id: str) -> ResourceSpec:
    if run_id == SMOKE_RUN_ID:
        return smoke_resource_spec()
    if run_id == FULL_RUN_ID:
        return full_resource_spec()
    raise PreflightError(f"Unapproved T010 run identifier: {run_id}")


def dry_run_modal_extraction(run_id: str) -> dict[str, Any]:
    spec = spec_for_run(run_id)
    authorization = Authorization(
        task_id=TASK_ID,
        run_id=run_id,
        authorized_budget_usd=AUTHORIZED_EXPENDITURE_USD,
        gpu_authorized=False,
    )
    report = dry_run(authorization, spec)
    envelope = resource_envelope(spec)
    return {
        "task": TASK_LABEL,
        "run_id": run_id,
        "dry_run": report,
        "envelope": envelope,
        "would_contact_modal": False,
        "submission_allowed": False,
        "gpu_jobs_executed": False,
        "authorized_expenditure_usd": AUTHORIZED_EXPENDITURE_USD,
        "full_run_disabled": FULL_RUN_DISABLED if run_id == FULL_RUN_ID else False,
    }


def measured_expenditure_log(
    *,
    run_id: str,
    estimated: dict[str, Any],
    measured_usd: float = 0.0,
    wall_seconds: float = 0.0,
    gpu_jobs_executed: bool = False,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "estimated_total_usd": estimated.get("total_usd"),
        "measured_usd": float(measured_usd),
        "wall_seconds": float(wall_seconds),
        "gpu_jobs_executed": bool(gpu_jobs_executed),
        "authorized_expenditure_usd": AUTHORIZED_EXPENDITURE_USD,
        "cpu_usd_estimated": estimated.get("cpu_usd"),
        "memory_usd_estimated": estimated.get("memory_usd"),
        "gpu_usd_estimated": estimated.get("gpu_usd"),
        "storage_usd_estimated": estimated.get("storage_usd"),
        "startup_included": True,
    }


def cancel_extraction_run(
    *,
    app_id: str | None,
    stop_fn: Callable[[], Any] | None = None,
    reason: str,
) -> dict[str, Any]:
    if stop_fn is not None:
        result = stop_fn()
        verified = bool(result.get("verified")) if isinstance(result, dict) else False
        return {
            "cancelled": True,
            "reason": reason,
            "verified": verified,
            "result": result,
            "gpu_jobs_executed": False,
        }
    if not app_id:
        return {
            "cancelled": False,
            "reason": reason,
            "verified": True,
            "note": "no remote app was launched",
            "gpu_jobs_executed": False,
        }
    evidence = stop_and_verify_by_app_id(app_id)
    return {
        "cancelled": True,
        "reason": reason,
        "verified": bool(evidence.get("verified") or evidence.get("ok")),
        "result": evidence,
        "gpu_jobs_executed": False,
    }


def extraction_watchdog(
    spec: ResourceSpec,
    *,
    stop_fn: Callable[[], Any],
) -> AggregateWatchdog:
    return AggregateWatchdog(
        limit_seconds=watchdog_seconds_for_spec(spec),
        stop_fn=stop_fn,
    )


def load_pinned_checkpoint_tokenizer(artifact_dir: Path) -> CheckpointTokenizer:
    artifact = Path(artifact_dir)
    candidates = [artifact / "tokenizer", artifact]
    last_error: Exception | None = None
    tokenizer: CheckpointTokenizer | None = None
    for path in candidates:
        try:
            tokenizer = CheckpointTokenizer(path)
            break
        except Exception as exc:  # noqa: BLE001
            last_error = exc
    if tokenizer is None:
        raise ExtractionError(
            f"pinned tokenizer missing under {artifact}: {last_error}"
        )
    digest = sha256_file(tokenizer.tokenizer_dir / "tokenizer.json")
    if digest != TOKENIZER_JSON_SHA256:
        raise ExtractionError("pinned tokenizer.json SHA-256 mismatch")
    tokenizer.assert_pinned_specials()
    return tokenizer


def _sorted_smoke_rows(
    primary_rows: list[dict[str, Any]],
    denoising_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    from routerinterp.representations.estimate import select_smoke_sample

    catalogs = load_extraction_catalogs(
        primary_rows=primary_rows,
        denoising_rows=denoising_rows,
        require_full_count=False,
    )
    sample = select_smoke_sample(
        catalogs[PRIMARY_POOL],
        catalogs[DENOISING_POOL],
    )
    primary = sort_records(list(sample["primary"]))
    denoising = sort_records(list(sample["denoising"]))
    return {
        PRIMARY_POOL: primary,
        DENOISING_POOL: denoising,
        "sample": sample,
        "primary_record_ids": [str(row["record_id"]) for row in primary],
        "denoising_record_ids": [str(row["record_id"]) for row in denoising],
    }


def _load_local_smoke_rows() -> dict[str, Any]:
    if not development_path().is_file() or not denoising_path().is_file():
        raise ExtractionError(
            "discovery catalogs are required for smoke extraction; "
            "sealed test narratives are not opened"
        )
    catalogs = load_extraction_catalogs(require_full_count=True)
    return _sorted_smoke_rows(catalogs[PRIMARY_POOL], catalogs[DENOISING_POOL])


def run_pretrained_extraction_body(
    *,
    run_id: str,
    artifact_dir: Path,
    output_dir: Path,
    git_commit_sha: str,
    paid_execution_authorized: bool = False,
    allow_cpu_fixture: bool = False,
    model: HuginnMinimal | None = None,
    tokenizer: Any | None = None,
    primary_rows: list[dict[str, Any]] | None = None,
    denoising_rows: list[dict[str, Any]] | None = None,
    load_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Remote extraction body. Executes only after paid authorization."""
    if not git_commit_sha or git_commit_sha in {"None", "unknown"}:
        raise RuntimeError("execution_git_sha must be passed explicitly")
    if not paid_execution_authorized:
        raise PreflightError(
            "pretrained extraction body is fail-closed without paid authorization"
        )
    if run_id == FULL_RUN_ID and FULL_RUN_DISABLED:
        raise PreflightError("full extraction run is disabled")
    if run_id != SMOKE_RUN_ID:
        raise PreflightError(f"T010-A-R2 executes only the smoke run, got {run_id}")
    started = time.monotonic()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir = Path(artifact_dir)

    if allow_cpu_fixture:
        if model is None or tokenizer is None:
            raise ExtractionError(
                "CPU-fixture execution requires an injected model and tokenizer"
            )
        fixture_lexicon: dict[str, tuple[float, float, float]] | None = {}
        tokenizer_id = "cpu_fixture_char"
        checkpoint_verified = {"ok": True, "runtime_mode": "cpu_fixture"}
        path_switch = {"path_id": "cpu_fixture"}
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type != "cuda":
            raise ExtractionError("pretrained extraction requires CUDA")
        loaded, meta = load_pretrained_shared_model(
            artifact_dir,
            device=device,
            dtype=torch.bfloat16,
        )
        path_switch = apply_locked_path_c(loaded)
        merged = dict(meta)
        merged.update(load_meta or {})
        checkpoint_verified = verify_pretrained_checkpoint(loaded, merged)
        model = loaded
        tokenizer = load_pinned_checkpoint_tokenizer(artifact_dir)
        load_meta = merged
        fixture_lexicon = None
        tokenizer_id = "pinned_huginn"

    if primary_rows is None or denoising_rows is None:
        smoke = _load_local_smoke_rows()
    else:
        smoke = _sorted_smoke_rows(primary_rows, denoising_rows)

    extracted = extract_discovery_partitions(
        model,
        tokenizer,
        output_root=output_dir,
        tokenizer_id=tokenizer_id,
        primary_rows=smoke[PRIMARY_POOL],
        denoising_rows=smoke[DENOISING_POOL],
        require_full_count=False,
        resume=True,
        allow_cpu_fixture=allow_cpu_fixture,
        load_meta=load_meta,
        lexicon=fixture_lexicon,
    )
    verification = verify_extraction_output(
        output_dir,
        expected_primary_ids=smoke["primary_record_ids"],
        expected_denoising_ids=smoke["denoising_record_ids"],
    )
    return {
        "ok": bool(verification["ok"]),
        "status": "ok" if verification["ok"] else "failed",
        "run_id": run_id,
        "git_commit_sha": git_commit_sha,
        "paid_execution_authorized": True,
        "allow_cpu_fixture": allow_cpu_fixture,
        "gpu_jobs_executed": False if allow_cpu_fixture else True,
        "full_run_disabled": True,
        "direction_estimated": False,
        "test_narratives_accessed": False,
        "smoke_sample": smoke["sample"],
        "primary_record_ids": smoke["primary_record_ids"],
        "denoising_record_ids": smoke["denoising_record_ids"],
        "checkpoint_verified": checkpoint_verified,
        "path_switch": path_switch,
        "extraction": {
            PRIMARY_POOL: {
                "n_records": extracted[PRIMARY_POOL]["n_records"],
                "record_ids": extracted[PRIMARY_POOL]["record_ids"],
            },
            DENOISING_POOL: {
                "n_records": extracted[DENOISING_POOL]["n_records"],
                "record_ids": extracted[DENOISING_POOL]["record_ids"],
            },
        },
        "verification": verification,
        "output_dir": str(output_dir),
        "elapsed_seconds": time.monotonic() - started,
        "artifact_dir": str(artifact_dir),
    }


class MockModalExtractionBackend:
    """In-process Modal stand-in. Never contacts the Modal API."""

    contacted_modal = False

    def __init__(
        self,
        *,
        model: HuginnMinimal,
        tokenizer: Any,
        fail: bool = False,
        app_id: str = "ap-t010r2mock01",
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.fail = fail
        self.app_id = app_id
        self.submitted: list[dict[str, Any]] = []
        self.stopped: list[dict[str, Any]] = []
        self._result: dict[str, Any] | None = None

    def submit(self, payload: dict[str, Any]) -> dict[str, Any]:
        recorded = {
            key: value
            for key, value in payload.items()
            if key not in {"model", "tokenizer"}
        }
        self.submitted.append(recorded)
        if self.fail:
            raise RuntimeError("mocked Modal submission failed")
        result = run_pretrained_extraction_body(
            run_id=str(payload["run_id"]),
            artifact_dir=Path(payload["artifact_dir"]),
            output_dir=Path(payload["output_dir"]),
            git_commit_sha=str(payload["git_commit_sha"]),
            paid_execution_authorized=True,
            allow_cpu_fixture=True,
            model=self.model,
            tokenizer=self.tokenizer,
            primary_rows=list(payload["primary_rows"]),
            denoising_rows=list(payload["denoising_rows"]),
        )
        self._result = result
        return {
            "app_id": self.app_id,
            "function_call_id": "fc-t010r2mock01",
            "detached": True,
            "genuinely_detached": False,
            "mocked": True,
            "contacted_modal": False,
            "result": result,
        }

    def wait(
        self,
        function_call_id: str,
        *,
        timeout_seconds: float | None = None,
    ) -> Any:
        del function_call_id, timeout_seconds
        if self._result is None:
            raise RuntimeError("mocked function call has no result")
        return self._result

    def stop(self, app_id: str | None) -> dict[str, Any]:
        evidence = {
            "ok": True,
            "verified": True,
            "app_id": app_id or self.app_id,
            "state": "STOPPED",
            "mocked": True,
        }
        self.stopped.append(evidence)
        return evidence


class ProductionT010ModalBackend:
    """T008 detached Modal backend. Constructed only after authorization."""

    contacted_modal = False

    def submit(self, payload: dict[str, Any]) -> dict[str, Any]:
        from modal_jobs.t010_runtime import submit_detached_extraction

        launched = submit_detached_extraction(payload)
        self.contacted_modal = True
        return launched

    def wait(
        self,
        function_call_id: str,
        *,
        timeout_seconds: float | None = None,
    ) -> Any:
        from modal_jobs.t010_runtime import poll_function_call

        return poll_function_call(
            function_call_id, timeout_seconds=timeout_seconds
        )

    def stop(self, app_id: str | None) -> dict[str, Any]:
        if not app_id:
            return {
                "ok": True,
                "verified": True,
                "app_id": None,
                "state": "STOPPED",
                "note": "no remote app was launched",
            }
        return stop_and_verify_by_app_id(app_id)


def _ledger_for_gate(gate: ExtractionGate) -> Ledger:
    if gate.ledger_path is not None:
        return Ledger.load(gate.ledger_path)
    return Ledger.load()


def _consume_gate_authorization(
    *,
    gate: ExtractionGate,
    run_id: str,
    spec: ResourceSpec,
    authorization: Authorization,
) -> float:
    records = (
        list(gate.approvals) if gate.approvals is not None else None
    )
    ledger = _ledger_for_gate(gate)
    estimate = validate_preflight(
        authorization,
        spec,
        application_spec=spec,
        approvals=records,
        ledger=ledger,
    )
    if gate.consume_ledger:
        record = next(
            row
            for row in (
                list(gate.approvals)
                if gate.approvals is not None
                else []
            )
            if row.run_id == run_id
        ) if gate.approvals is not None else None
        if record is None:
            from routerinterp.execution.approvals import lookup_approval

            record = lookup_approval(TASK_ID, run_id)
        amount = float(estimate.total_usd)
        if amount > float(record.max_budget_usd) + 1e-9:
            raise PreflightError(
                f"estimated ${amount:.6f} exceeds ceiling "
                f"${record.max_budget_usd:.6f}"
            )
        if gate.ledger_path is not None:
            ledger.consume(record, amount)
        else:
            from routerinterp.execution.approvals import exclusive_ledger, ledger_path

            path = ledger_path()
            with exclusive_ledger(path):
                live = Ledger.load(path)
                live.consume(record, amount)
    return float(estimate.total_usd)


def execute_extraction_lifecycle(
    run_id: str,
    *,
    gate: ExtractionGate | None = None,
    backend: ModalExtractionBackend | None = None,
    primary_rows: list[dict[str, Any]] | None = None,
    denoising_rows: list[dict[str, Any]] | None = None,
    output_dir: Path | None = None,
    artifact_dir: Path | None = None,
    git_commit_sha: str | None = None,
) -> dict[str, Any]:
    """Authorized extraction lifecycle: auth, watchdog, submit, cancel, spend."""
    active = gate or production_extraction_gate()
    if run_id == FULL_RUN_ID and FULL_RUN_DISABLED:
        raise PreflightError("T010 full pretrained extraction remains disabled")
    require_pretrained_extraction_authorization(run_id, gate=active)
    if not git_commit_sha or git_commit_sha in {"None", "unknown"}:
        raise PreflightError("execution Git SHA required")
    spec = spec_for_run(run_id)
    envelope = resource_envelope(spec)
    authorization = Authorization(
        task_id=TASK_ID,
        run_id=run_id,
        authorized_budget_usd=active.authorized_usd,
        gpu_authorized=active.gpu_authorized,
    )
    estimated = _consume_gate_authorization(
        gate=active,
        run_id=run_id,
        spec=spec,
        authorization=authorization,
    )
    if primary_rows is None or denoising_rows is None:
        smoke = _load_local_smoke_rows()
        primary_rows = smoke[PRIMARY_POOL]
        denoising_rows = smoke[DENOISING_POOL]
    else:
        smoke = _sorted_smoke_rows(primary_rows, denoising_rows)
        primary_rows = smoke[PRIMARY_POOL]
        denoising_rows = smoke[DENOISING_POOL]

    selected = backend
    if selected is None:
        if not active.allow_modal_contact:
            raise PreflightError(
                "Modal contact is not authorized for this extraction gate"
            )
        selected = ProductionT010ModalBackend()

    started = time.monotonic()
    app_id: str | None = None
    call_id: str | None = None
    stop_evidence: dict[str, Any] | None = None
    result: Any = None
    error: BaseException | None = None
    watchdog = extraction_watchdog(
        spec,
        stop_fn=lambda: selected.stop(app_id),
    )
    watchdog.start()
    poller = watchdog.start_background_poller(interval_seconds=5.0)
    try:
        watchdog.mark_stage("authorization_consumed")
        launch = selected.submit(
            {
                "run_id": run_id,
                "git_commit_sha": git_commit_sha or "",
                "artifact_dir": str(
                    artifact_dir
                    or Path(VOLUME_MOUNT) / DEFAULT_ARTIFACT_SUBDIR
                ),
                "output_dir": str(
                    output_dir or Path(VOLUME_MOUNT) / STATUS_VOLUME_SUBDIR
                ),
                "primary_rows": primary_rows,
                "denoising_rows": denoising_rows,
                "paid_execution_authorized": True,
            }
        )
        app_id = str(launch.get("app_id") or "") or None
        call_id = str(launch.get("function_call_id") or "") or None
        watchdog.mark_stage("submitted")
        if launch.get("result") is not None and not call_id:
            result = launch["result"]
        elif call_id:
            result = selected.wait(
                call_id, timeout_seconds=watchdog.remaining()
            )
        else:
            result = launch.get("result")
        watchdog.mark_stage("completed")
    except BaseException as exc:
        error = exc
        cancel_extraction_run(
            app_id=app_id,
            stop_fn=lambda: selected.stop(app_id),
            reason=f"lifecycle_error:{type(exc).__name__}",
        )
    finally:
        try:
            watchdog.stop_background_poller(poller)
        except Exception:  # noqa: BLE001
            pass
        watchdog.stopped = True
        try:
            stop_evidence = selected.stop(app_id)
        except Exception as stop_exc:  # noqa: BLE001
            stop_evidence = {
                "ok": False,
                "verified": False,
                "error": str(stop_exc),
                "app_id": app_id,
            }
    wall = time.monotonic() - started
    measured = measured_expenditure_log(
        run_id=run_id,
        estimated=envelope,
        measured_usd=0.0,
        wall_seconds=wall,
        gpu_jobs_executed=bool(getattr(selected, "contacted_modal", False)),
    )
    payload = {
        "ok": error is None and bool((result or {}).get("ok")),
        "status": (
            "ok"
            if error is None and bool((result or {}).get("ok"))
            else "failed"
        ),
        "run_id": run_id,
        "git_commit_sha": git_commit_sha,
        "estimated_cost_usd": estimated,
        "envelope": envelope,
        "measured_expenditure": measured,
        "watchdog_seconds": watchdog.limit_seconds,
        "watchdog_stages": list(watchdog.stages),
        "termination_evidence": stop_evidence,
        "app_id": app_id,
        "function_call_id": call_id,
        "result": result,
        "error_type": type(error).__name__ if error else None,
        "error": str(error) if error else None,
        "contacted_modal": bool(getattr(selected, "contacted_modal", False)),
        "gpu_jobs_executed": bool(getattr(selected, "contacted_modal", False)),
        "full_run_disabled": True,
        "authorized_expenditure_usd": AUTHORIZED_EXPENDITURE_USD,
        "gate_authorized_usd": active.authorized_usd,
        "mocked_backend": isinstance(selected, MockModalExtractionBackend),
    }
    if error is not None:
        raise error
    if not payload["ok"]:
        raise PreflightError(f"extraction lifecycle failed: {payload}")
    return payload


def launch_modal_pretrained_extraction(
    run_id: str,
    *,
    gate: ExtractionGate | None = None,
    backend: ModalExtractionBackend | None = None,
    primary_rows: list[dict[str, Any]] | None = None,
    denoising_rows: list[dict[str, Any]] | None = None,
    output_dir: Path | None = None,
    git_commit_sha: str | None = None,
) -> dict[str, Any]:
    """Launch extraction. Production $0 refuses before Modal contact."""
    if run_id == FULL_RUN_ID and FULL_RUN_DISABLED:
        raise PreflightError(
            "T010 full pretrained extraction remains disabled"
        )
    require_pretrained_extraction_authorization(run_id, gate=gate)
    return execute_extraction_lifecycle(
        run_id,
        gate=gate,
        backend=backend,
        primary_rows=primary_rows,
        denoising_rows=denoising_rows,
        output_dir=output_dir,
        git_commit_sha=git_commit_sha,
    )


def write_runner_plan(path: Path) -> dict[str, Any]:
    payload = {
        "task": TASK_LABEL,
        "smoke": dry_run_modal_extraction(SMOKE_RUN_ID),
        "full": dry_run_modal_extraction(FULL_RUN_ID),
        "smoke_envelope": smoke_resource_envelope(),
        "full_envelope": full_resource_envelope(),
        "measured_expenditure": measured_expenditure_log(
            run_id=SMOKE_RUN_ID,
            estimated=smoke_resource_envelope(),
            measured_usd=0.0,
            gpu_jobs_executed=False,
        ),
        "gpu_jobs_executed": False,
        "full_run_disabled": True,
        "authorized_expenditure_usd": AUTHORIZED_EXPENDITURE_USD,
        "executable_runner": True,
        "production_launch_fail_closed": True,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return payload
