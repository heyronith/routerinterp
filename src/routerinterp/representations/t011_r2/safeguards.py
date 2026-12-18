"""Expenditure, cancellation, checkpoint binding, and volume persistence."""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError, estimate_cost
from routerinterp.execution.budget_types import ResourceSpec
from routerinterp.representations.t011_r2.budget import validate_budget_inputs
from routerinterp.representations.t011_r2.spec import (
    AGGREGATE_WATCHDOG_SECONDS,
    HISTORICAL_PLANNING_CEILING_USD,
    PILOT_N_RECORDS,
    PILOT_PLANNING_CEILING_USD,
    PRODUCTION_RESOURCE_SPEC,
    RUN_ID_SESSION_A,
    RUN_ID_SESSION_B,
)


def production_resource_spec() -> ResourceSpec:
    pins = PRODUCTION_RESOURCE_SPEC
    return ResourceSpec(
        cpu_cores=float(pins["cpu_cores"]),
        memory_gib=float(pins["memory_gib"]),
        gpu=str(pins["gpu"]),
        max_runtime_seconds=float(pins["max_runtime_seconds"]),
        startup_overhead_seconds=float(pins["startup_overhead_seconds"]),
        startup_timeout_seconds=float(pins["startup_timeout_seconds"]),
        scaledown_window_seconds=float(pins["scaledown_window_seconds"]),
        storage_gib_months=float(pins["storage_gib_months"]),
        network_egress_gib=float(pins["network_egress_gib"]),
        max_containers=int(pins["max_containers"]),
        min_containers=int(pins["min_containers"]),
        retries=int(pins["retries"]),
        single_use_containers=bool(pins.get("single_use_containers", False)),
    )


def estimate_pilot_expenditure() -> dict[str, Any]:
    """Verified envelope for two independent session containers (pilot)."""
    spec = production_resource_spec()
    single = estimate_cost(spec)
    n_sessions = 2
    total = float(single.total_usd) * n_sessions
    return {
        "n_records": PILOT_N_RECORDS,
        "n_sessions": n_sessions,
        "n_gpu_extractions": PILOT_N_RECORDS * n_sessions,
        "resource_spec": spec.__dict__,
        "single_session_envelope_usd": float(single.total_usd),
        "paired_sessions_envelope_usd": total,
        "pilot_planning_ceiling_usd": PILOT_PLANNING_CEILING_USD,
        "retained_pilot_ceiling_usd": PILOT_PLANNING_CEILING_USD,
        "historical_planning_ceiling_usd": HISTORICAL_PLANNING_CEILING_USD,
        "within_retained_ceiling": total <= PILOT_PLANNING_CEILING_USD + 1e-12,
        "envelope_reconciled_to_ceiling": True,
        "pricing_retrieved_date": single.pricing_retrieved_date,
        "pricing_source_url": single.pricing_source_url,
        "run_ids": [RUN_ID_SESSION_A, RUN_ID_SESSION_B],
        "aggregate_watchdog_seconds": AGGREGATE_WATCHDOG_SECONDS,
        "note": (
            "Envelope uses T010-aligned L40S ResourceSpec × 2 independent "
            "session containers (~$3.45). Owner-amended cumulative ceiling is "
            f"${PILOT_PLANNING_CEILING_USD:.2f}; historical $1.69 planning "
            "figure preserved as evidence only. Conservative allocation and "
            "expenditure/cancellation safeguards remain required."
        ),
    }


def assert_cumulative_budget(
    *,
    projected_usd: Any,
    already_spent_usd: Any = 0.0,
    ceiling_usd: Any = PILOT_PLANNING_CEILING_USD,
) -> dict[str, float]:
    parsed = validate_budget_inputs(
        projected_usd=projected_usd,
        ceiling_usd=ceiling_usd,
        already_spent_usd=already_spent_usd,
    )
    cumulative = parsed["already_spent_usd"] + parsed["projected_usd"]
    if not math.isfinite(cumulative):
        raise PreflightError(f"Non-finite cumulative spend: {cumulative!r}")
    if cumulative > parsed["ceiling_usd"] + 1e-12:
        raise PreflightError(
            f"cumulative projected spend ${cumulative:.4f} exceeds ceiling "
            f"${parsed['ceiling_usd']:.4f}"
        )
    return {**parsed, "cumulative_usd": cumulative}


class CancelToken:
    """Cooperative cancellation flag for interrupted extraction."""

    def __init__(self) -> None:
        self._cancelled = False
        self.reason: str | None = None

    def cancel(self, reason: str = "cancel_requested") -> None:
        self._cancelled = True
        self.reason = reason

    @property
    def cancelled(self) -> bool:
        return self._cancelled


class ExpenditureWatchdog:
    """Track projected spend accrual and trip cancel when ceiling is threatened."""

    def __init__(
        self,
        *,
        ceiling_usd: float,
        already_spent_usd: float = 0.0,
        projected_envelope_usd: float,
        cancel_token: CancelToken | None = None,
        on_trip: Callable[[str], None] | None = None,
    ) -> None:
        self.ceiling_usd = float(ceiling_usd)
        self.already_spent_usd = float(already_spent_usd)
        self.projected_envelope_usd = float(projected_envelope_usd)
        self.cancel_token = cancel_token or CancelToken()
        self.on_trip = on_trip
        self.accrued_usd = 0.0
        self.events: list[dict[str, Any]] = []
        assert_cumulative_budget(
            projected_usd=self.projected_envelope_usd,
            already_spent_usd=self.already_spent_usd,
            ceiling_usd=self.ceiling_usd,
        )

    def record(self, usd: float, *, stage: str) -> dict[str, Any]:
        self.accrued_usd += float(usd)
        cumulative = self.already_spent_usd + max(
            self.accrued_usd, self.projected_envelope_usd
        )
        event = {
            "stage": stage,
            "delta_usd": float(usd),
            "accrued_usd": self.accrued_usd,
            "cumulative_usd": cumulative,
            "ceiling_usd": self.ceiling_usd,
            "at_unix": time.time(),
        }
        self.events.append(event)
        if cumulative > self.ceiling_usd + 1e-12:
            reason = (
                f"expenditure watchdog trip: cumulative ${cumulative:.4f} "
                f"> ceiling ${self.ceiling_usd:.4f} at stage={stage}"
            )
            self.cancel_token.cancel(reason)
            if self.on_trip is not None:
                self.on_trip(reason)
            raise PreflightError(reason)
        return event


def activation_sha256(arr: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(arr)
    return hashlib.sha256(contiguous.tobytes()).hexdigest()


def bind_checkpoint_identity(
    *,
    run_id: str,
    session_id: str,
    execution_sha: str,
    record_ids: list[str],
    text_hashes: dict[str, str],
    activation_hashes: dict[str, str],
    completed_ids: list[str],
    pending_ids: list[str],
    extractor_kind: str | None = None,
    model_init_id: str | None = None,
    container_id: str | None = None,
    hostname: str | None = None,
    pid: int | None = None,
    boot_time_unix: float | None = None,
    cuda_device_uuid: str | None = None,
    function_call_id: str | None = None,
    launch_id: str | None = None,
    observed_runtime: dict[str, Any] | None = None,
    record_init_ids: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Bind checkpoint state to run identity, provenance, and content hashes."""
    if not execution_sha:
        raise PreflightError("checkpoint binding requires execution_sha")
    if not run_id:
        raise PreflightError("checkpoint binding requires run_id")
    if not extractor_kind:
        raise PreflightError("checkpoint binding requires extractor_kind")
    for rid in completed_ids:
        if rid not in activation_hashes:
            raise PreflightError(f"missing activation hash for completed {rid}")
        if rid not in text_hashes:
            raise PreflightError(f"missing text hash for completed {rid}")
    payload = {
        "run_id": run_id,
        "session_id": session_id,
        "execution_sha": execution_sha,
        "extractor_kind": str(extractor_kind),
        "model_init_id": model_init_id,
        "container_id": container_id,
        "hostname": hostname,
        "pid": pid,
        "boot_time_unix": boot_time_unix,
        "cuda_device_uuid": cuda_device_uuid,
        "function_call_id": function_call_id,
        "launch_id": launch_id,
        "observed_runtime": observed_runtime,
        "record_init_ids": dict(record_init_ids or {}),
        "record_ids": list(record_ids),
        "text_hashes": {k: text_hashes[k] for k in completed_ids if k in text_hashes},
        "activation_hashes": dict(activation_hashes),
        "completed_ids": list(completed_ids),
        "pending_ids": list(pending_ids),
        "n_completed": len(completed_ids),
        "n_pending": len(pending_ids),
        "binding_version": 2,
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    payload["binding_sha256"] = digest
    return payload


def assert_independent_session_bindings(
    binding_a: dict[str, Any],
    binding_b: dict[str, Any],
) -> dict[str, Any]:
    """Refuse paired analysis when sessions share a container lifecycle.

    Identical numeric PIDs across *distinct* container IDs do not imply a
    shared process (separate namespaces). Matching ``container_id`` does.
    """
    ca = binding_a.get("container_id")
    cb = binding_b.get("container_id")
    if not ca or not cb:
        raise PreflightError(
            "session independence requires container_id on both bindings"
        )
    if ca == cb:
        raise PreflightError(
            f"sessions share container_id={ca!r}; independent lifecycles required"
        )
    ia = binding_a.get("model_init_id")
    ib = binding_b.get("model_init_id")
    if not ia or not ib or ia == ib:
        raise PreflightError(
            "sessions require distinct model_init_id values"
        )
    return {
        "ok": True,
        "distinct_container_ids": True,
        "distinct_model_init_ids": True,
        "container_ids": {"a": ca, "b": cb},
        "model_init_ids": {"a": ia, "b": ib},
        "pids": {"a": binding_a.get("pid"), "b": binding_b.get("pid")},
        "note": (
            "PID equality across distinct containers is allowed; "
            "container_id equality is not."
        ),
    }


def ledger_already_spent_usd() -> float:
    """DEPRECATED for T011-R2 ceilings: sums ALL ledger authorization envelopes.

    Kept for diagnostics only. Production T011-R2 gates must use unique Modal
    billing helpers in ``expenditure.py`` (not summed envelopes).
    """
    from routerinterp.execution.approvals import Ledger

    ledger = Ledger.load()
    return float(sum(ledger.consumed.values()))


def t011_r2_already_spent_from_billing(
    billing_unique: dict[str, Any] | None = None,
) -> float:
    """T011-R2-scoped already_spent from unique attributable Modal billing."""
    from routerinterp.representations.t011_r2.expenditure import (
        t011_r2_already_spent_usd,
    )

    if billing_unique is None:
        raise PreflightError(
            "t011_r2_already_spent_from_billing requires reconciled billing_unique"
        )
    return float(
        t011_r2_already_spent_usd(billing_unique=billing_unique)[
            "already_spent_usd"
        ]
    )


def require_single_use_function_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Acceptance helper: production Modal kwargs must request single-use."""
    if not kwargs.get("single_use_containers"):
        raise PreflightError("production requires single_use_containers=True")
    if int(kwargs.get("max_inputs") or 0) != 1:
        raise PreflightError("production requires max_inputs=1 with single-use")
    return {
        "ok": True,
        "single_use_containers": True,
        "max_inputs": 1,
        "max_containers": kwargs.get("max_containers"),
    }


def write_session_checkpoint(
    directory: Path,
    *,
    session_id: str,
    completed_ids: list[str],
    pending_ids: list[str],
    status: str,
    extra: dict[str, Any] | None = None,
    binding: dict[str, Any] | None = None,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "checkpoint.json"
    payload: dict[str, Any] = {
        "session_id": session_id,
        "completed_ids": list(completed_ids),
        "pending_ids": list(pending_ids),
        "n_completed": len(completed_ids),
        "n_pending": len(pending_ids),
        "status": status,
        "updated_at_unix": time.time(),
    }
    if binding:
        payload["binding"] = binding
    if extra:
        payload.update(extra)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return path


def load_session_checkpoint(directory: Path) -> dict[str, Any] | None:
    path = directory / "checkpoint.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def verify_checkpoint_integrity(
    directory: Path,
    *,
    expected_run_id: str | None = None,
    expected_execution_sha: str | None = None,
    require_complete: bool = True,
) -> dict[str, Any]:
    """Verify checkpoint binding against on-disk activation artifacts.

    Refuses resume/analysis when binding hashes disagree with ``.npy`` files,
    when required identity fields are missing, or when the session is incomplete
    under ``require_complete``.
    """
    from routerinterp.representations.t011_r2.activations import (
        assert_activation_tensor,
    )
    from routerinterp.representations.t011_r2.spec import PILOT_N_RECORDS

    directory = Path(directory)
    ckpt = load_session_checkpoint(directory)
    if not ckpt:
        raise PreflightError(f"checkpoint.json missing under {directory}")
    binding = ckpt.get("binding")
    if not isinstance(binding, dict) or not binding:
        raise PreflightError(f"checkpoint binding missing under {directory}")
    for key in (
        "run_id",
        "session_id",
        "execution_sha",
        "extractor_kind",
        "record_ids",
        "text_hashes",
        "activation_hashes",
        "binding_sha256",
    ):
        if key not in binding:
            raise PreflightError(f"checkpoint binding missing {key}")
    if expected_run_id and binding["run_id"] != expected_run_id:
        raise PreflightError(
            f"checkpoint run_id {binding['run_id']!r} != {expected_run_id!r}"
        )
    if (
        expected_execution_sha
        and binding["execution_sha"] != expected_execution_sha
    ):
        raise PreflightError(
            f"checkpoint execution_sha {binding['execution_sha']!r} != "
            f"{expected_execution_sha!r}"
        )
    completed = list(ckpt.get("completed_ids") or [])
    pending = list(ckpt.get("pending_ids") or [])
    if require_complete:
        if ckpt.get("status") != "completed":
            raise PreflightError(
                f"checkpoint status {ckpt.get('status')!r} is not completed"
            )
        if pending:
            raise PreflightError(
                f"checkpoint still has {len(pending)} pending record(s)"
            )
        if len(completed) != PILOT_N_RECORDS:
            raise PreflightError(
                f"checkpoint completed {len(completed)} != {PILOT_N_RECORDS}"
            )
    activation_hashes = dict(binding["activation_hashes"])
    verified: dict[str, str] = {}
    for rid in completed:
        path = directory / f"{rid}.npy"
        if not path.is_file():
            raise PreflightError(f"missing activation artifact for {rid}: {path}")
        arr = assert_activation_tensor(np.load(path), record_id=rid)
        digest = activation_sha256(arr)
        expected = activation_hashes.get(rid)
        if expected is None:
            raise PreflightError(f"binding missing activation hash for {rid}")
        if digest != expected:
            raise PreflightError(
                f"activation hash mismatch for {rid}: "
                f"disk={digest} binding={expected}"
            )
        verified[rid] = digest
    # Recompute binding digest excluding binding_sha256 itself.
    rebound = {k: v for k, v in binding.items() if k != "binding_sha256"}
    digest = hashlib.sha256(
        json.dumps(rebound, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if digest != binding["binding_sha256"]:
        raise PreflightError(
            "checkpoint binding_sha256 mismatch; binding may be corrupted"
        )
    return {
        "ok": True,
        "directory": str(directory),
        "run_id": binding["run_id"],
        "session_id": binding["session_id"],
        "execution_sha": binding["execution_sha"],
        "n_verified": len(verified),
        "status": ckpt.get("status"),
        "binding_sha256": binding["binding_sha256"],
    }


class IncrementalVolumePersistence:
    """Flush activations/checkpoints to a Modal Volume (or local stand-in)."""

    def __init__(
        self,
        *,
        commit_fn: Callable[[], Any] | None = None,
        every_n: int = 1,
    ) -> None:
        self.commit_fn = commit_fn
        self.every_n = max(1, int(every_n))
        self.n_writes = 0
        self.n_commits = 0
        self.events: list[dict[str, Any]] = []

    def note_write(self, *, record_id: str, force: bool = False) -> bool:
        self.n_writes += 1
        should = force or (self.n_writes % self.every_n == 0)
        if not should:
            return False
        return self.commit(stage=f"after:{record_id}")

    def commit(self, *, stage: str) -> bool:
        if self.commit_fn is None:
            self.events.append(
                {"stage": stage, "committed": False, "reason": "no_commit_fn"}
            )
            return False
        self.commit_fn()
        self.n_commits += 1
        self.events.append({"stage": stage, "committed": True})
        return True
