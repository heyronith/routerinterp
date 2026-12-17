"""Executable Modal pretrained extraction runner for T010-B full discovery."""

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
from routerinterp.fidelity.monitored_launch import (
    start_numerical_monitor,
    stop_numerical_monitor,
    verify_termination_evidence,
    wait_for_monitor_heartbeats,
)
from routerinterp.fidelity.numerical_policy import apply_locked_path_c
from routerinterp.models.checkpoint import DEFAULT_ARTIFACT_SUBDIR
from routerinterp.models.s0_estimate import watchdog_seconds_for_spec
from routerinterp.representations.artifacts import sha256_file
from routerinterp.representations.authorization import (
    ExtractionGate,
    production_extraction_gate,
    require_explicit_t010_execute,
    require_pretrained_extraction_authorization,
)
from routerinterp.representations.catalog import (
    load_extraction_catalogs,
    sort_records,
)
from routerinterp.representations.completeness import verify_extraction_output
from routerinterp.representations.errors import ExtractionError
from routerinterp.representations.extract import (
    extract_discovery_partitions,
    extract_one,
)
from routerinterp.representations.identity import TOKENIZER_JSON_SHA256
from routerinterp.representations.readiness import (
    monitor_root_for_attempt,
    new_attempt_id,
    production_noncompute_preflight,
    volume_output_subdir_for_attempt,
)
from routerinterp.representations.runtime import (
    bind_verified_checkpoint_provenance,
    verify_pretrained_checkpoint,
)
from routerinterp.representations.spec import (
    AUTHORIZED_EXPENDITURE_USD,
    DENOISING_POOL,
    FULL_AGGREGATE_WATCHDOG_SECONDS,
    FULL_EXTRACTION_RUN_IDS,
    FULL_MAX_RUNTIME_SECONDS,
    FULL_RUN_DISABLED,
    FULL_RUN_ID,
    FULL_SCALEDOWN_WINDOW_SECONDS,
    FULL_STARTUP_OVERHEAD_SECONDS,
    FULL_STARTUP_TIMEOUT_SECONDS,
    FULL_STORAGE_GIB_MONTHS,
    MODEL_DIM,
    MONITOR_OPERATION,
    N_ACTIVATION_VALUES_FULL,
    N_ACTIVATION_VECTORS_FULL,
    N_EXTRACT_TOTAL,
    N_RECURRENCES,
    PINNED_IMAGE_ID,
    PINNED_TORCH_CUDA,
    PRIMARY_POOL,
    PROPOSED_SMOKE_CEILING_USD,
    R8_SMOKE_DENOISING_IDS,
    R8_SMOKE_PRIMARY_IDS,
    SMOKE_AGGREGATE_WATCHDOG_SECONDS,
    SMOKE_MAX_RUNTIME_SECONDS,
    SMOKE_RUN_ID,
    SMOKE_RUN_IDS,
    SMOKE_STORAGE_GIB_MONTHS,
    T010_B_R1_PAID_EXECUTION_AUTHORIZED,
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
    app_id: str | None

    def create_app(self, payload: dict[str, Any]) -> dict[str, Any]: ...

    def spawn(self, payload: dict[str, Any]) -> dict[str, Any]: ...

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
    return ResourceSpec(
        cpu_cores=8.0,
        memory_gib=48.0,
        gpu="L40S",
        max_runtime_seconds=float(FULL_MAX_RUNTIME_SECONDS),
        startup_overhead_seconds=float(FULL_STARTUP_OVERHEAD_SECONDS),
        scaledown_window_seconds=float(FULL_SCALEDOWN_WINDOW_SECONDS),
        startup_timeout_seconds=float(FULL_STARTUP_TIMEOUT_SECONDS),
        storage_gib_months=float(FULL_STORAGE_GIB_MONTHS),
        network_egress_gib=0.5,
        max_containers=1,
        min_containers=0,
        retries=0,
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
            "full_run_disabled": FULL_RUN_DISABLED,
            "proposed_ceiling_usd": AUTHORIZED_EXPENDITURE_USD,
            "within_proposed_ceiling": float(envelope["total_usd"])
            <= AUTHORIZED_EXPENDITURE_USD + 1e-12,
            "startup_timeout_seconds": envelope["startup_timeout_seconds"],
            "function_runtime_seconds": FULL_MAX_RUNTIME_SECONDS,
        }
    )
    return envelope


def spec_for_run(run_id: str) -> ResourceSpec:
    if run_id in SMOKE_RUN_IDS:
        return smoke_resource_spec()
    if run_id in FULL_EXTRACTION_RUN_IDS:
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
    measured_usd: float | None = None,
    wall_seconds: float = 0.0,
    gpu_jobs_executed: bool = False,
    ledger_consumed_usd: float | None = None,
    platform_billing_usd: float | None = None,
) -> dict[str, Any]:
    billing_available = platform_billing_usd is not None
    measured_status = (
        "platform_billing" if billing_available else "unavailable"
    )
    # Unavailable platform billing cannot be reported as a measured dollar
    # amount. Caller-supplied measured_usd, including a hardcoded 0.0, is
    # ignored unless platform billing is present.
    del measured_usd
    measured_value: float | None = (
        float(platform_billing_usd) if billing_available else None
    )
    return {
        "run_id": run_id,
        "estimated_total_usd": estimated.get("total_usd"),
        "ledger_consumed_usd": (
            None if ledger_consumed_usd is None else float(ledger_consumed_usd)
        ),
        "platform_billing_usd": (
            None if platform_billing_usd is None else float(platform_billing_usd)
        ),
        "platform_billing_status": (
            "available" if billing_available else "unavailable"
        ),
        "measured_usd": measured_value,
        "measured_cost_status": measured_status,
        "wall_seconds": float(wall_seconds),
        "gpu_jobs_executed": bool(gpu_jobs_executed),
        "authorized_expenditure_usd": AUTHORIZED_EXPENDITURE_USD,
        "cpu_usd_estimated": estimated.get("cpu_usd"),
        "memory_usd_estimated": estimated.get("memory_usd"),
        "gpu_usd_estimated": estimated.get("gpu_usd"),
        "storage_usd_estimated": estimated.get("storage_usd"),
        "startup_included": True,
        "ledger_is_not_platform_billing": True,
    }


def bind_termination_evidence(
    stop_evidence: dict[str, Any] | None,
    *,
    original_app_id: str | None,
) -> dict[str, Any]:
    """Keep the original Modal app ID distinct from reported evidence IDs."""
    evidence = dict(stop_evidence or {})
    reported = evidence.get("evidence_app_id")
    if reported in (None, ""):
        reported = evidence.get("app_id")
    return {
        **evidence,
        "app_id": original_app_id,
        "evidence_app_id": reported,
        "original_app_id": original_app_id,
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
    limit_seconds: float | None = None,
) -> AggregateWatchdog:
    computed = float(watchdog_seconds_for_spec(spec))
    if (
        spec.max_runtime_seconds == SMOKE_MAX_RUNTIME_SECONDS
        and abs(computed - SMOKE_AGGREGATE_WATCHDOG_SECONDS) > 1e-9
    ):
        raise PreflightError(
            "smoke aggregate watchdog must equal "
            f"{SMOKE_AGGREGATE_WATCHDOG_SECONDS} seconds"
        )
    if (
        spec.max_runtime_seconds == FULL_MAX_RUNTIME_SECONDS
        and abs(computed - FULL_AGGREGATE_WATCHDOG_SECONDS) > 1e-9
    ):
        raise PreflightError(
            "full-run aggregate watchdog must equal "
            f"{FULL_AGGREGATE_WATCHDOG_SECONDS} seconds"
        )
    return AggregateWatchdog(
        limit_seconds=(
            computed if limit_seconds is None else float(limit_seconds)
        ),
        stop_fn=stop_fn,
    )


class IndependentExtractionMonitor:
    """Independent detached monitor plus app-id registration."""

    def __init__(
        self,
        *,
        runtime_dir: Path,
        final_dir: Path,
        mocked: bool = False,
        watchdog_seconds: float | None = None,
    ) -> None:
        self.runtime_dir = Path(runtime_dir)
        self.final_dir = Path(final_dir)
        self.mocked = mocked
        self.watchdog_seconds = float(
            SMOKE_AGGREGATE_WATCHDOG_SECONDS
            if watchdog_seconds is None
            else watchdog_seconds
        )
        self.started = False
        self.stopped = False
        self.registered_app_id: str | None = None
        self.acknowledged_app_id: str | None = None
        self.launch_meta: dict[str, Any] | None = None
        self.inflight_path = (
            self.runtime_dir / f"{MONITOR_OPERATION}_inflight.json"
        )

    def start(self) -> dict[str, Any]:
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.final_dir.mkdir(parents=True, exist_ok=True)
        if self.mocked:
            self.launch_meta = {
                "ok": True,
                "mocked": True,
                "independent_watchdog": True,
                "aggregate_watchdog_seconds": self.watchdog_seconds,
            }
        else:
            from routerinterp.execution.campaign_monitor import (
                default_operation_limits,
            )

            limits = dict(default_operation_limits())
            limits[MONITOR_OPERATION] = self.watchdog_seconds
            limits["pretrained_extraction_smoke"] = self.watchdog_seconds
            limits["pretrained_extraction_full"] = self.watchdog_seconds
            limits_path = self.final_dir / "monitor_limits.json"
            limits_path.write_text(
                json.dumps(limits, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            self.launch_meta = start_numerical_monitor(
                runtime_dir=self.runtime_dir,
                final_dir=self.final_dir,
                poll_seconds=5.0,
                heartbeat_seconds=15.0,
                limits=limits,
            )
        self.started = True
        return dict(self.launch_meta or {})

    def register_app_id(self, app_id: str, *, run_id: str) -> dict[str, Any]:
        if not self.started:
            raise PreflightError("independent monitor is not started")
        if not isinstance(app_id, str) or not app_id.startswith("ap-"):
            raise PreflightError(f"invalid Modal app_id {app_id!r}")
        payload = {
            "status": "inflight",
            "operation": MONITOR_OPERATION,
            "run_id": run_id,
            "app_id": app_id,
            "aggregate_watchdog_seconds": self.watchdog_seconds,
        }
        self.inflight_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        self.registered_app_id = app_id
        return payload

    def wait_for_heartbeats(self) -> dict[str, Any]:
        if self.mocked:
            return {"ok": True, "heartbeats": 1, "mocked": True}
        return wait_for_monitor_heartbeats(
            self.final_dir, min_heartbeats=1, timeout_seconds=60.0
        )

    def require_live_watchdog_limit(self) -> dict[str, Any]:
        """Refuse GPU work unless the live monitor state reports this limit."""
        expected = float(self.watchdog_seconds)
        if self.mocked:
            return {
                "ok": True,
                "mocked": True,
                "expected_seconds": expected,
                "observed_seconds": expected,
            }
        state_path = self.final_dir / "monitor_state.json"
        if not state_path.is_file():
            return {
                "ok": False,
                "error": "monitor_state_missing",
                "expected_seconds": expected,
            }
        state = json.loads(state_path.read_text(encoding="utf-8"))
        limits = dict(state.get("limits") or {})
        observed = limits.get(MONITOR_OPERATION)
        ok = observed is not None and abs(float(observed) - expected) < 1e-9
        smoke_default = limits.get("pretrained_extraction_smoke")
        return {
            "ok": ok,
            "expected_seconds": expected,
            "observed_seconds": None if observed is None else float(observed),
            "pretrained_extraction_smoke_seconds": (
                None if smoke_default is None else float(smoke_default)
            ),
            "limits": limits,
            "state_path": str(state_path),
        }

    def wait_for_app_id_acknowledgment(
        self, *, timeout_seconds: float = 60.0
    ) -> dict[str, Any]:
        expected = self.registered_app_id
        if not expected:
            return {
                "ok": False,
                "error": "app_id_not_registered",
                "acknowledged_app_id": None,
            }
        if self.mocked:
            self.acknowledged_app_id = expected
            state_path = self.final_dir / "monitor_state.json"
            state_path.write_text(
                json.dumps(
                    {
                        "seen_app_ids": {MONITOR_OPERATION: expected},
                        "events": [
                            {
                                "type": "app_id_captured",
                                "operation": MONITOR_OPERATION,
                                "app_id": expected,
                            }
                        ],
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            return {
                "ok": True,
                "mocked": True,
                "registered_app_id": expected,
                "acknowledged_app_id": expected,
            }
        state_path = self.final_dir / "monitor_state.json"
        deadline = time.time() + float(timeout_seconds)
        last: dict[str, Any] = {}
        while time.time() < deadline:
            if state_path.is_file():
                last = json.loads(state_path.read_text(encoding="utf-8"))
                seen = dict(last.get("seen_app_ids") or {})
                observed = seen.get(MONITOR_OPERATION)
                events = [
                    event
                    for event in list(last.get("events") or [])
                    if event.get("type") == "app_id_captured"
                    and event.get("app_id") == expected
                ]
                if observed == expected and events:
                    self.acknowledged_app_id = expected
                    return {
                        "ok": True,
                        "registered_app_id": expected,
                        "acknowledged_app_id": observed,
                        "state_path": str(state_path),
                    }
            time.sleep(0.2)
        return {
            "ok": False,
            "error": "monitor_app_id_ack_timeout",
            "registered_app_id": expected,
            "acknowledged_app_id": (last.get("seen_app_ids") or {}).get(
                MONITOR_OPERATION
            ),
            "state_path": str(state_path),
        }

    def stop_after_verified_termination(
        self, termination: dict[str, Any]
    ) -> dict[str, Any]:
        if not termination.get("ok"):
            return {
                "stopped": False,
                "reason": "termination_not_verified",
                "monitor_left_armed": True,
            }
        if not self.mocked:
            stop_numerical_monitor(self.final_dir)
        self.stopped = True
        return {"stopped": True, "monitor_left_armed": False}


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


def _full_discovery_rows(
    primary_rows: list[dict[str, Any]] | None = None,
    denoising_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if primary_rows is None or denoising_rows is None:
        if not development_path().is_file() or not denoising_path().is_file():
            raise ExtractionError(
                "discovery catalogs are required for full extraction; "
                "sealed test narratives are not opened"
            )
        catalogs = load_extraction_catalogs(require_full_count=True)
    else:
        catalogs = load_extraction_catalogs(
            primary_rows=primary_rows,
            denoising_rows=denoising_rows,
            require_full_count=True,
        )
    primary = sort_records(list(catalogs[PRIMARY_POOL]))
    denoising = sort_records(list(catalogs[DENOISING_POOL]))
    return {
        PRIMARY_POOL: primary,
        DENOISING_POOL: denoising,
        "primary_record_ids": [str(row["record_id"]) for row in primary],
        "denoising_record_ids": [str(row["record_id"]) for row in denoising],
        "n_primary": len(primary),
        "n_denoising": len(denoising),
    }


def vad_missingness_report(output_dir: Path) -> dict[str, Any]:
    """Count NRC VAD covariates and explicit missingness. Never impute."""
    n_records = 0
    n_missing = 0
    reasons: dict[str, int] = {}
    imputed = 0
    lexicon_verified = 0
    for pool in (PRIMARY_POOL, DENOISING_POOL):
        directory = Path(output_dir) / pool
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        identity = manifest.get("identity") or {}
        if identity.get("vad_lexicon_status") == "verified":
            lexicon_verified += 1
        for record_id in list(manifest.get("record_ids") or []):
            payload = json.loads(
                (directory / f"{record_id}.json").read_text(encoding="utf-8")
            )
            n_records += 1
            covariates = payload.get("covariates") or {}
            vad = covariates.get("vad") or {}
            missing = covariates.get("missing") or {}
            if covariates.get("imputed") is True or vad.get("imputed") is True:
                imputed += 1
            if vad.get("vad_missing") is True or "vad" in missing:
                n_missing += 1
                reason = str(
                    vad.get("missing_reason") or missing.get("vad") or "unspecified"
                )
                reasons[reason] = reasons.get(reason, 0) + 1
            elif vad.get("mean_valence") is None:
                n_missing += 1
                reasons["vad_scores_absent"] = reasons.get("vad_scores_absent", 0) + 1
    return {
        "ok": imputed == 0 and lexicon_verified == 2 and n_records == N_EXTRACT_TOTAL,
        "n_records": n_records,
        "n_vad_missing": n_missing,
        "missing_reasons": reasons,
        "imputed": imputed,
        "lexicon_verified_pools": lexicon_verified,
        "imputation_forbidden": True,
    }


def finite_activation_report(output_dir: Path) -> dict[str, Any]:
    n_records = 0
    n_vectors = 0
    n_values = 0
    n_nonfinite = 0
    dims: set[int] = set()
    unique_ids: set[str] = set()
    for pool in (PRIMARY_POOL, DENOISING_POOL):
        directory = Path(output_dir) / pool
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        for record_id in list(manifest.get("record_ids") or []):
            payload = json.loads(
                (directory / f"{record_id}.json").read_text(encoding="utf-8")
            )
            unique_ids.add(str(record_id))
            n_records += 1
            iterations = list((payload.get("capture") or {}).get("iterations") or [])
            n_vectors += len(iterations)
            for item in iterations:
                values = list(item.get("last_token_values") or [])
                dims.add(int(item.get("model_dim") or len(values)))
                for value in values:
                    n_values += 1
                    number = float(value)
                    if number != number or number in {float("inf"), float("-inf")}:
                        n_nonfinite += 1
    dim_ok = dims == {MODEL_DIM}
    ok = (
        n_records == N_EXTRACT_TOTAL
        and len(unique_ids) == N_EXTRACT_TOTAL
        and n_vectors == N_ACTIVATION_VECTORS_FULL
        and n_values == N_ACTIVATION_VALUES_FULL
        and n_nonfinite == 0
        and dim_ok
    )
    return {
        "ok": ok,
        "n_records": n_records,
        "n_unique_records": len(unique_ids),
        "n_activation_vectors": n_vectors,
        "n_activation_values": n_values,
        "n_nonfinite_values": n_nonfinite,
        "n_recurrences": N_RECURRENCES,
        "model_dim": MODEL_DIM,
        "all_vectors_1536": dim_ok,
        "all_values_finite": n_nonfinite == 0,
    }


def _repeat_smoke_narratives(
    model: HuginnMinimal,
    tokenizer: Any,
    catalogs: dict[str, Any],
    *,
    output_dir: Path,
    tokenizer_id: str,
    allow_cpu_fixture: bool,
    load_meta: dict[str, Any] | None,
    lexicon: dict[str, tuple[float, float, float]] | None,
) -> dict[str, Any]:
    from routerinterp.datasets.qc import QCEngine
    from routerinterp.representations.artifacts import read_json

    rows_by_id = {
        str(row["record_id"]): (PRIMARY_POOL, row)
        for row in catalogs[PRIMARY_POOL]
    }
    rows_by_id.update(
        {
            str(row["record_id"]): (DENOISING_POOL, row)
            for row in catalogs[DENOISING_POOL]
        }
    )
    comparisons: list[dict[str, Any]] = []
    ok = True
    for record_id in list(R8_SMOKE_PRIMARY_IDS) + list(R8_SMOKE_DENOISING_IDS):
        pool, row = rows_by_id[record_id]
        original = read_json(Path(output_dir) / pool / f"{record_id}.json")
        repeated = extract_one(
            model,
            row,
            tokenizer,
            pool=pool,
            tokenizer_id=tokenizer_id,
            lexicon=lexicon,
            engine=QCEngine(),
            allow_cpu_fixture=allow_cpu_fixture,
            load_meta=load_meta,
        )
        original_hashes = [
            item.get("last_token_sha256")
            for item in (original.get("capture") or {}).get("iterations") or []
        ]
        repeated_hashes = [
            item.get("last_token_sha256")
            for item in (repeated.get("capture") or {}).get("iterations") or []
        ]
        original_state = [
            item.get("full_state_sha256")
            for item in (original.get("capture") or {}).get("iterations") or []
        ]
        repeated_state = [
            item.get("full_state_sha256")
            for item in (repeated.get("capture") or {}).get("iterations") or []
        ]
        matched = (
            bool(original_hashes)
            and original_hashes == repeated_hashes
            and original_state == repeated_state
        )
        ok = ok and matched
        comparisons.append(
            {
                "record_id": record_id,
                "pool": pool,
                "ok": matched,
                "original_last_token_sha256": original_hashes,
                "repeated_last_token_sha256": repeated_hashes,
                "original_full_state_sha256": original_state,
                "repeated_full_state_sha256": repeated_state,
            }
        )
    return {
        "ok": ok,
        "n_narratives": len(comparisons),
        "comparisons": comparisons,
    }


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
    persist_fn: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Remote extraction body. Executes only after paid authorization."""
    if not git_commit_sha or git_commit_sha in {"None", "unknown"}:
        raise RuntimeError("execution_git_sha must be passed explicitly")
    if not paid_execution_authorized:
        raise PreflightError(
            "pretrained extraction body is fail-closed without paid authorization"
        )
    if run_id in FULL_EXTRACTION_RUN_IDS and FULL_RUN_DISABLED:
        raise PreflightError("full extraction run is disabled")
    if run_id not in SMOKE_RUN_IDS and run_id not in FULL_EXTRACTION_RUN_IDS:
        raise PreflightError(f"T010 refuses unapproved extraction run {run_id}")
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
        bound = bind_verified_checkpoint_provenance(merged)
        loaded.load_meta = dict(bound)  # type: ignore[attr-defined]
        checkpoint_verified = verify_pretrained_checkpoint(loaded, bound)
        model = loaded
        tokenizer = load_pinned_checkpoint_tokenizer(artifact_dir)
        load_meta = bound
        fixture_lexicon = None
        tokenizer_id = "pinned_huginn"

    full_run = run_id in FULL_EXTRACTION_RUN_IDS
    if full_run:
        catalogs = _full_discovery_rows(primary_rows, denoising_rows)
    elif primary_rows is None or denoising_rows is None:
        catalogs = _load_local_smoke_rows()
    else:
        catalogs = _sorted_smoke_rows(primary_rows, denoising_rows)

    if not allow_cpu_fixture and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    extracted = extract_discovery_partitions(
        model,
        tokenizer,
        output_root=output_dir,
        tokenizer_id=tokenizer_id,
        primary_rows=catalogs[PRIMARY_POOL],
        denoising_rows=catalogs[DENOISING_POOL],
        require_full_count=full_run,
        resume=True,
        allow_cpu_fixture=allow_cpu_fixture,
        load_meta=load_meta,
        lexicon=fixture_lexicon,
        persist_fn=persist_fn,
    )
    verification = verify_extraction_output(
        output_dir,
        expected_primary_ids=catalogs["primary_record_ids"],
        expected_denoising_ids=catalogs["denoising_record_ids"],
    )
    if full_run:
        reproduction = _repeat_smoke_narratives(
            model,
            tokenizer,
            catalogs,
            output_dir=output_dir,
            tokenizer_id=tokenizer_id,
            allow_cpu_fixture=allow_cpu_fixture,
            load_meta=load_meta,
            lexicon=fixture_lexicon,
        )
        finite = (
            finite_activation_report(output_dir)
            if not allow_cpu_fixture
            else {"ok": True, "skipped_for_cpu_fixture": True}
        )
        vad = (
            vad_missingness_report(output_dir)
            if not allow_cpu_fixture
            else {"ok": True, "skipped_for_cpu_fixture": True}
        )
    else:
        reproduction = _repeat_one_narrative(
            model,
            tokenizer,
            catalogs[PRIMARY_POOL][0],
            output_dir=output_dir,
            tokenizer_id=tokenizer_id,
            allow_cpu_fixture=allow_cpu_fixture,
            load_meta=load_meta,
            lexicon=fixture_lexicon,
        )
        finite = {"ok": True, "skipped_for_smoke": True}
        vad = {"ok": True, "skipped_for_smoke": True}
    elapsed = time.monotonic() - started
    n_tokens = 0
    for pool in (PRIMARY_POOL, DENOISING_POOL):
        for record_id in extracted[pool]["record_ids"]:
            payload = json.loads(
                (output_dir / pool / f"{record_id}.json").read_text(encoding="utf-8")
            )
            n_tokens += int(payload.get("n_tokens") or 0)
    artifact_bytes = _directory_nbytes(output_dir)
    peak_mem = None
    if not allow_cpu_fixture and torch.cuda.is_available():
        peak_mem = float(torch.cuda.max_memory_allocated()) / float(1024**3)
    throughput = (float(n_tokens) / elapsed) if elapsed > 0 else None
    n_narratives = (
        N_EXTRACT_TOTAL if full_run else 6
    )
    n_vectors = (
        None
        if allow_cpu_fixture
        else (N_ACTIVATION_VECTORS_FULL if full_run else 48)
    )
    ok = bool(
        verification["ok"]
        and reproduction["ok"]
        and finite.get("ok")
        and vad.get("ok")
    )
    return {
        "ok": ok,
        "status": "ok" if ok else "failed",
        "run_id": run_id,
        "git_commit_sha": git_commit_sha,
        "paid_execution_authorized": True,
        "allow_cpu_fixture": allow_cpu_fixture,
        "gpu_jobs_executed": False if allow_cpu_fixture else True,
        "full_run_disabled": FULL_RUN_DISABLED,
        "full_run": full_run,
        "direction_estimated": False,
        "test_narratives_accessed": False,
        "validation_narratives_extracted": False,
        "smoke_sample": None if full_run else catalogs.get("sample"),
        "primary_record_ids": catalogs["primary_record_ids"],
        "denoising_record_ids": catalogs["denoising_record_ids"],
        "checkpoint_verified": checkpoint_verified,
        "load_meta": load_meta,
        "path_switch": path_switch,
        "extraction": {
            PRIMARY_POOL: {
                "n_records": extracted[PRIMARY_POOL]["n_records"],
                "n_written": extracted[PRIMARY_POOL]["n_written"],
                "n_resumed": extracted[PRIMARY_POOL]["n_resumed"],
                "record_ids": extracted[PRIMARY_POOL]["record_ids"],
            },
            DENOISING_POOL: {
                "n_records": extracted[DENOISING_POOL]["n_records"],
                "n_written": extracted[DENOISING_POOL]["n_written"],
                "n_resumed": extracted[DENOISING_POOL]["n_resumed"],
                "record_ids": extracted[DENOISING_POOL]["record_ids"],
            },
        },
        "verification": verification,
        "reproduction": reproduction,
        "finite_activations": finite,
        "vad_missingness": vad,
        "metrics": {
            "n_narratives": n_narratives,
            "n_activation_vectors": n_vectors,
            "n_tokens": n_tokens,
            "elapsed_seconds": elapsed,
            "tokens_per_sec": throughput,
            "peak_gpu_memory_gib": peak_mem,
            "artifact_storage_bytes": artifact_bytes,
        },
        "output_dir": str(output_dir),
        "elapsed_seconds": elapsed,
        "artifact_dir": str(artifact_dir),
        "identity_bound_resume": True,
        "durable_volume_persistence": persist_fn is not None,
    }


def _directory_nbytes(root: Path) -> int:
    total = 0
    for path in Path(root).rglob("*"):
        if path.is_file():
            total += path.stat().st_size
    return total


def _repeat_one_narrative(
    model: HuginnMinimal,
    tokenizer: Any,
    row: dict[str, Any],
    *,
    output_dir: Path,
    tokenizer_id: str,
    allow_cpu_fixture: bool,
    load_meta: dict[str, Any] | None,
    lexicon: dict[str, tuple[float, float, float]] | None,
) -> dict[str, Any]:
    from routerinterp.datasets.qc import QCEngine
    from routerinterp.representations.artifacts import read_json

    original = read_json(output_dir / PRIMARY_POOL / f"{row['record_id']}.json")
    repeated = extract_one(
        model,
        row,
        tokenizer,
        pool=PRIMARY_POOL,
        tokenizer_id=tokenizer_id,
        lexicon=lexicon,
        engine=QCEngine(),
        allow_cpu_fixture=allow_cpu_fixture,
        load_meta=load_meta,
    )
    original_hashes = [
        item.get("last_token_sha256")
        for item in (original.get("capture") or {}).get("iterations") or []
    ]
    repeated_hashes = [
        item.get("last_token_sha256")
        for item in (repeated.get("capture") or {}).get("iterations") or []
    ]
    matched = original_hashes == repeated_hashes and bool(original_hashes)
    return {
        "ok": matched,
        "record_id": str(row["record_id"]),
        "n_iterations": len(repeated_hashes),
        "original_last_token_sha256": original_hashes,
        "repeated_last_token_sha256": repeated_hashes,
        "matched": matched,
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
        fail_after_app_create: bool = False,
        fail_termination: bool = False,
        hang_seconds: float = 0.0,
        app_id: str = "ap-t010r3mock01",
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.fail = fail
        self.fail_after_app_create = fail_after_app_create or fail
        self.fail_termination = fail_termination
        self.hang_seconds = float(hang_seconds)
        self.app_id = app_id
        self.app_created = False
        self.submitted: list[dict[str, Any]] = []
        self.stopped: list[dict[str, Any]] = []
        self._result: dict[str, Any] | None = None
        self._payload: dict[str, Any] | None = None

    def create_app(self, payload: dict[str, Any]) -> dict[str, Any]:
        del payload
        self.app_created = True
        return {
            "app_id": self.app_id,
            "app_created": True,
            "mocked": True,
            "contacted_modal": False,
        }

    def spawn(self, payload: dict[str, Any]) -> dict[str, Any]:
        recorded = {
            key: value
            for key, value in payload.items()
            if key not in {"model", "tokenizer"}
        }
        self.submitted.append(recorded)
        self._payload = recorded
        if not self.app_created:
            raise RuntimeError("mocked spawn before app creation")
        if self.fail_after_app_create:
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
            "function_call_id": "fc-t010r3mock01",
            "detached": True,
            "genuinely_detached": False,
            "mocked": True,
            "contacted_modal": False,
            "result": result,
        }

    def submit(self, payload: dict[str, Any]) -> dict[str, Any]:
        created = self.create_app(payload)
        spawned = self.spawn(payload)
        return {**created, **spawned}

    def wait(
        self,
        function_call_id: str,
        *,
        timeout_seconds: float | None = None,
    ) -> Any:
        del function_call_id
        if self.hang_seconds > 0:
            deadline = time.monotonic() + self.hang_seconds
            while time.monotonic() < deadline:
                if (
                    timeout_seconds is not None
                    and timeout_seconds <= 0
                ):
                    break
                time.sleep(0.05)
        if self._result is None:
            raise RuntimeError("mocked function call has no result")
        return self._result

    def stop(self, app_id: str | None) -> dict[str, Any]:
        matched = app_id or self.app_id
        if self.fail_termination:
            evidence = {
                "ok": False,
                "verified": False,
                "app_id": matched,
                "state": "RUNNING",
                "mocked": True,
            }
        else:
            evidence = {
                "ok": True,
                "verified": True,
                "app_id": matched,
                "state": "STOPPED",
                "mocked": True,
            }
        self.stopped.append(evidence)
        return evidence


class ProductionT010ModalBackend:
    """T008 detached Modal backend. Constructed only after authorization."""

    contacted_modal = False
    app_id: str | None = None

    def create_app(self, payload: dict[str, Any]) -> dict[str, Any]:
        from modal_jobs.t010_runtime import create_detached_app

        created = create_detached_app(payload)
        self.app_id = str(created.get("app_id") or "") or None
        self.contacted_modal = True
        return created

    def spawn(self, payload: dict[str, Any]) -> dict[str, Any]:
        from modal_jobs.t010_runtime import (
            close_detached_app_context,
            spawn_detached_extraction,
        )

        try:
            return spawn_detached_extraction(payload)
        finally:
            close_detached_app_context()

    def submit(self, payload: dict[str, Any]) -> dict[str, Any]:
        created = self.create_app(payload)
        spawned = self.spawn(payload)
        return {**created, **spawned}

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
        from modal_jobs.t010_runtime import close_detached_app_context

        close_detached_app_context()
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
    watchdog_limit_seconds: float | None = None,
    poller_interval_seconds: float = 5.0,
    attempt_id: str | None = None,
) -> dict[str, Any]:
    """Authorized extraction lifecycle: auth, watchdog, submit, cancel, spend."""
    active = gate or production_extraction_gate()
    if run_id in FULL_EXTRACTION_RUN_IDS and FULL_RUN_DISABLED:
        raise PreflightError("T010 full pretrained extraction remains disabled")
    require_pretrained_extraction_authorization(run_id, gate=active)
    if not git_commit_sha or git_commit_sha in {"None", "unknown"}:
        raise PreflightError("execution Git SHA required")
    spec = spec_for_run(run_id)
    watchdog_seconds = float(watchdog_seconds_for_spec(spec))
    envelope = resource_envelope(spec)
    authorization = Authorization(
        task_id=TASK_ID,
        run_id=run_id,
        authorized_budget_usd=active.authorized_usd,
        gpu_authorized=active.gpu_authorized,
    )
    attempt_id = attempt_id or new_attempt_id()
    if active.approvals is None and not T010_B_R1_PAID_EXECUTION_AUTHORIZED:
        raise PreflightError(
            "T010-B-R1 paid execution is not authorized"
        )
    if active.allow_modal_contact:
        production_noncompute_preflight(
            contact_modal=True,
            attempt_id=attempt_id,
        )
    estimated = _consume_gate_authorization(
        gate=active,
        run_id=run_id,
        spec=spec,
        authorization=authorization,
    )
    if run_id in FULL_EXTRACTION_RUN_IDS:
        catalogs = _full_discovery_rows(primary_rows, denoising_rows)
        primary_rows = catalogs[PRIMARY_POOL]
        denoising_rows = catalogs[DENOISING_POOL]
    elif primary_rows is None or denoising_rows is None:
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
    termination: dict[str, Any] | None = None
    monitor_stop: dict[str, Any] | None = None
    result: Any = None
    error: BaseException | None = None
    mocked = isinstance(selected, MockModalExtractionBackend)
    if mocked:
        monitor_root = Path(
            output_dir or monitor_root_for_attempt(attempt_id)
        )
        remote_output = Path(
            output_dir
            or Path(VOLUME_MOUNT) / volume_output_subdir_for_attempt(attempt_id)
        )
    else:
        monitor_root = monitor_root_for_attempt(attempt_id)
        remote_output = Path(VOLUME_MOUNT) / volume_output_subdir_for_attempt(
            attempt_id
        )
    monitor = IndependentExtractionMonitor(
        runtime_dir=monitor_root / "runtime",
        final_dir=monitor_root / "final",
        mocked=mocked or not bool(getattr(selected, "contacted_modal", False)),
        watchdog_seconds=watchdog_seconds,
    )
    if not mocked and active.allow_modal_contact:
        monitor.mocked = False
    watchdog = extraction_watchdog(
        spec,
        stop_fn=lambda: selected.stop(app_id or getattr(selected, "app_id", None)),
        limit_seconds=watchdog_limit_seconds,
    )
    watchdog.start()
    poller = watchdog.start_background_poller(
        interval_seconds=float(poller_interval_seconds)
    )
    payload_body = {
        "run_id": run_id,
        "attempt_id": attempt_id,
        "git_commit_sha": git_commit_sha or "",
        "artifact_dir": str(
            artifact_dir or Path(VOLUME_MOUNT) / DEFAULT_ARTIFACT_SUBDIR
        ),
        "output_dir": str(remote_output),
        "primary_rows": primary_rows,
        "denoising_rows": denoising_rows,
        "paid_execution_authorized": True,
    }
    try:
        monitor.start()
        startup_heartbeat = monitor.wait_for_heartbeats()
        if not startup_heartbeat.get("ok"):
            raise PreflightError(
                "independent monitor heartbeat gate failed before GPU "
                f"execution: {startup_heartbeat!r}"
            )
        live_limits = monitor.require_live_watchdog_limit()
        if not live_limits.get("ok"):
            raise PreflightError(
                "independent monitor live subprocess did not report the "
                f"required watchdog before GPU execution: {live_limits!r}"
            )
        watchdog.mark_stage("authorization_consumed")
        created = selected.create_app(payload_body)
        app_id = str(created.get("app_id") or getattr(selected, "app_id", "") or "")
        app_id = app_id or None
        if not app_id:
            raise PreflightError("Modal app_id missing after app creation")
        if bool(getattr(selected, "contacted_modal", False)):
            from modal_jobs.t010_runtime import (
                app_run_context_is_active,
                require_running_app_context,
            )

            require_running_app_context()
            if not app_run_context_is_active():
                raise PreflightError(
                    "monitor registration requires the running application context"
                )
        monitor.register_app_id(app_id, run_id=run_id)
        heartbeat = monitor.wait_for_heartbeats()
        if not heartbeat.get("ok"):
            raise PreflightError(
                f"independent monitor heartbeat gate failed: {heartbeat!r}"
            )
        live_limits = monitor.require_live_watchdog_limit()
        if not live_limits.get("ok"):
            raise PreflightError(
                "independent monitor live subprocess did not report the "
                f"required watchdog: {live_limits!r}"
            )
        acknowledgment = monitor.wait_for_app_id_acknowledgment()
        if (
            not acknowledgment.get("ok")
            or acknowledgment.get("acknowledged_app_id") != app_id
        ):
            raise PreflightError(
                "independent monitor did not acknowledge the registered "
                f"Modal app ID: {acknowledgment!r}"
            )
        watchdog.mark_stage("app_registered")
        if bool(getattr(selected, "contacted_modal", False)):
            from modal_jobs.t010_runtime import require_running_app_context

            require_running_app_context()
        launch = selected.spawn(payload_body)
        call_id = str(launch.get("function_call_id") or "") or None
        watchdog.mark_stage("submitted")
        if call_id:
            result = selected.wait(
                call_id, timeout_seconds=watchdog.remaining()
            )
        else:
            result = launch.get("result")
        watchdog.raise_if_failed()
        watchdog.mark_stage("completed")
    except BaseException as exc:
        error = exc
        app_id = app_id or getattr(selected, "app_id", None)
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
        app_id = app_id or getattr(selected, "app_id", None)
        try:
            stop_evidence = selected.stop(app_id)
        except Exception as stop_exc:  # noqa: BLE001
            stop_evidence = {
                "ok": False,
                "verified": False,
                "error": str(stop_exc),
                "app_id": app_id,
            }
        termination = verify_termination_evidence(
            bind_termination_evidence(stop_evidence, original_app_id=app_id)
        )
        monitor_stop = monitor.stop_after_verified_termination(termination)
    wall = time.monotonic() - started
    measured = measured_expenditure_log(
        run_id=run_id,
        estimated=envelope,
        ledger_consumed_usd=estimated,
        platform_billing_usd=None,
        wall_seconds=wall,
        gpu_jobs_executed=bool(getattr(selected, "contacted_modal", False)),
    )
    result_ok = bool((result or {}).get("ok")) if isinstance(result, dict) else False
    term_ok = bool((termination or {}).get("ok"))
    payload = {
        "ok": error is None and result_ok and term_ok,
        "status": (
            "ok" if error is None and result_ok and term_ok else "failed"
        ),
        "run_id": run_id,
        "attempt_id": attempt_id,
        "git_commit_sha": git_commit_sha,
        "estimated_cost_usd": estimated,
        "ledger_consumed_usd": estimated,
        "envelope": envelope,
        "measured_expenditure": measured,
        "watchdog_seconds": watchdog.limit_seconds,
        "watchdog_stages": list(watchdog.stages),
        "termination_evidence": stop_evidence,
        "termination_verification": termination,
        "independent_monitor": {
            "started": monitor.started,
            "registered_app_id": monitor.registered_app_id,
            "acknowledged_app_id": monitor.acknowledged_app_id,
            "stopped": monitor.stopped,
            "stop": monitor_stop,
            "aggregate_watchdog_seconds": watchdog.limit_seconds,
            "monitor_watchdog_seconds": monitor.watchdog_seconds,
            "live_limits": monitor.require_live_watchdog_limit()
            if monitor.mocked or (monitor.final_dir / "monitor_state.json").is_file()
            else None,
        },
        "app_id": app_id,
        "function_call_id": call_id,
        "result": result,
        "error_type": type(error).__name__ if error else None,
        "error": str(error) if error else None,
        "contacted_modal": bool(getattr(selected, "contacted_modal", False)),
        "gpu_jobs_executed": bool(getattr(selected, "contacted_modal", False)),
        "full_run_disabled": FULL_RUN_DISABLED,
        "authorized_expenditure_usd": AUTHORIZED_EXPENDITURE_USD,
        "gate_authorized_usd": active.authorized_usd,
        "mocked_backend": mocked,
    }
    if error is not None:
        error.lifecycle_payload = payload  # type: ignore[attr-defined]
        raise error
    if not term_ok:
        raise PreflightError(
            "execution success requires verified terminal Modal state "
            f"and matching app ID: {termination!r}"
        )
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
    attempt_id: str | None = None,
) -> dict[str, Any]:
    """Launch extraction. T010-B authorizes the full discovery run."""
    if run_id in FULL_EXTRACTION_RUN_IDS and FULL_RUN_DISABLED:
        raise PreflightError(
            "T010 full pretrained extraction remains disabled"
        )
    active = gate or production_extraction_gate()
    if active.approvals is None:
        require_explicit_t010_execute()
        if not T010_B_R1_PAID_EXECUTION_AUTHORIZED:
            raise PreflightError(
                "T010-B-R1 paid execution is not authorized"
            )
    require_pretrained_extraction_authorization(run_id, gate=active)
    gate = active
    return execute_extraction_lifecycle(
        run_id,
        gate=gate,
        backend=backend,
        primary_rows=primary_rows,
        denoising_rows=denoising_rows,
        output_dir=output_dir,
        git_commit_sha=git_commit_sha,
        attempt_id=attempt_id,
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
            ledger_consumed_usd=0.0,
            platform_billing_usd=None,
            gpu_jobs_executed=False,
        ),
        "gpu_jobs_executed": False,
        "full_run_disabled": FULL_RUN_DISABLED,
        "authorized_expenditure_usd": AUTHORIZED_EXPENDITURE_USD,
        "executable_runner": True,
        "production_launch_fail_closed": True,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return payload
