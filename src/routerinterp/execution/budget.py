"""Fail-closed local preflight for any project-controlled remote execution.

Application estimates and approval records do not replace Modal billing
controls. Workspace spend limits remain the platform cap.
"""

from __future__ import annotations

import math
import tomllib
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from routerinterp.execution.approvals import (
    ApprovalRecord,
    Ledger,
    exclusive_ledger,
    is_expired,
    ledger_path,
    load_approvals,
    lookup_approval,
)
from routerinterp.execution.budget_types import (
    Authorization,
    CostEstimate,
    PreflightError,
    ResourceSpec,
    repo_root,
)

__all__ = [
    "Authorization",
    "CostEstimate",
    "PreflightError",
    "ResourceSpec",
    "clear_remote_contact_hooks",
    "default_resource_spec",
    "dry_run",
    "estimate_cost",
    "format_dry_run",
    "function_kwargs_from_spec",
    "guarded_remote",
    "load_compute_config",
    "register_remote_contact_hook",
    "repo_root",
    "validate_preflight",
]


def load_compute_config(path: Path | None = None) -> dict[str, Any]:
    config_path = path or repo_root() / "configs" / "compute.toml"
    with config_path.open("rb") as handle:
        return tomllib.load(handle)


_remote_contact_hooks: list[Callable[[], None]] = []


def register_remote_contact_hook(hook: Callable[[], None]) -> None:
    """Test seam. Production code must not use this to bypass preflight."""
    _remote_contact_hooks.append(hook)


def clear_remote_contact_hooks() -> None:
    _remote_contact_hooks.clear()


def _mark_remote_contact() -> None:
    for hook in _remote_contact_hooks:
        hook()


def _require_finite_non_negative(name: str, value: Any) -> float:
    if value is None:
        raise PreflightError(f"Missing required numeric field: {name}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise PreflightError(f"Invalid numeric field {name}: {value!r}") from exc
    if not math.isfinite(number):
        raise PreflightError(f"Non-finite value for {name}: {value!r}")
    if number < 0:
        raise PreflightError(f"Negative value for {name}: {number}")
    return number


def _require_text(name: str, value: Any) -> str:
    if value is None:
        raise PreflightError(f"Missing required field: {name}")
    text = str(value).strip()
    if not text:
        raise PreflightError(f"Missing required field: {name}")
    return text


def validate_pricing(pricing: Mapping[str, Any]) -> None:
    required = (
        "retrieved_date",
        "source_url",
        "cpu_usd_per_core_per_sec",
        "memory_usd_per_gib_per_sec",
        "volume_usd_per_gib_per_month",
        "network_egress_usd_per_gib",
        "gpu_usd_per_sec",
    )
    missing = [key for key in required if key not in pricing]
    if missing:
        raise PreflightError(f"Malformed pricing configuration; missing {missing}")
    for key in (
        "cpu_usd_per_core_per_sec",
        "memory_usd_per_gib_per_sec",
        "volume_usd_per_gib_per_month",
        "network_egress_usd_per_gib",
    ):
        _require_finite_non_negative(f"pricing.{key}", pricing[key])
    gpus = pricing["gpu_usd_per_sec"]
    if not isinstance(gpus, Mapping) or not gpus:
        raise PreflightError("Malformed pricing configuration; gpu_usd_per_sec")
    for name, rate in gpus.items():
        _require_finite_non_negative(f"pricing.gpu_usd_per_sec.{name}", rate)


def default_resource_spec(config: Mapping[str, Any] | None = None) -> ResourceSpec:
    cfg = dict(config or load_compute_config())
    limits = cfg["limits"]
    return ResourceSpec(
        cpu_cores=float(limits["cpu_cores"]),
        memory_gib=float(limits["memory_gib"]),
        gpu=None if limits.get("cpu_only_default", True) else None,
        max_runtime_seconds=float(limits["timeout_seconds"]),
        startup_overhead_seconds=float(limits["startup_overhead_seconds"]),
        startup_timeout_seconds=float(limits["startup_timeout_seconds"]),
        scaledown_window_seconds=float(limits["scaledown_window_seconds"]),
        storage_gib_months=0.0,
        network_egress_gib=0.0,
        max_containers=int(limits["max_containers"]),
        min_containers=int(limits["min_containers"]),
        retries=int(limits["retries"]),
    )


def function_kwargs_from_spec(spec: ResourceSpec) -> dict[str, Any]:
    """Single mapping from a resource spec to Modal @app.function kwargs."""
    kwargs: dict[str, Any] = {
        "cpu": spec.cpu_cores,
        "memory": int(spec.memory_gib * 1024),
        "timeout": int(spec.max_runtime_seconds),
        "startup_timeout": int(spec.startup_timeout_seconds),
        "retries": spec.retries,
        "max_containers": spec.max_containers,
        "min_containers": spec.min_containers,
        "scaledown_window": int(spec.scaledown_window_seconds),
    }
    if spec.gpu:
        kwargs["gpu"] = spec.gpu
    if bool(getattr(spec, "single_use_containers", False)):
        # Modal 1.7: single_use_containers=True (maps to max_inputs=1 server-side).
        kwargs["single_use_containers"] = True
        kwargs["max_inputs"] = 1
    return kwargs


def conservative_startup_overhead(
    spec: ResourceSpec, config: Mapping[str, Any]
) -> float:
    floor = float(config["limits"].get("min_startup_overhead_seconds", 60.0))
    return max(
        spec.startup_overhead_seconds,
        spec.startup_timeout_seconds,
        floor,
    )


def estimate_cost(
    spec: ResourceSpec,
    config: Mapping[str, Any] | None = None,
) -> CostEstimate:
    cfg = dict(config or load_compute_config())
    pricing = cfg["pricing"]
    validate_pricing(pricing)
    overhead = conservative_startup_overhead(spec, cfg)
    attempts = 1 + max(int(spec.retries), 0)
    containers = max(int(spec.max_containers), 1)
    billable = (
        spec.max_runtime_seconds + overhead + spec.scaledown_window_seconds
    ) * attempts * containers
    _require_finite_non_negative("billable_seconds", billable)
    cpu_usd = billable * spec.cpu_cores * float(pricing["cpu_usd_per_core_per_sec"])
    memory_usd = (
        billable * spec.memory_gib * float(pricing["memory_usd_per_gib_per_sec"])
    )
    gpu_usd = 0.0
    if spec.gpu:
        rates = pricing["gpu_usd_per_sec"]
        if spec.gpu not in rates:
            raise PreflightError(f"Invalid resource type: GPU {spec.gpu}")
        gpu_usd = billable * float(rates[spec.gpu])
    storage_usd = spec.storage_gib_months * float(
        pricing["volume_usd_per_gib_per_month"]
    )
    network_usd = spec.network_egress_gib * float(
        pricing["network_egress_usd_per_gib"]
    )
    parts = (cpu_usd, memory_usd, gpu_usd, storage_usd, network_usd)
    for name, value in zip(
        ("cpu", "memory", "gpu", "storage", "network"), parts, strict=True
    ):
        _require_finite_non_negative(f"estimated_{name}_usd", value)
    total = sum(parts)
    _require_finite_non_negative("estimated_total_usd", total)
    return CostEstimate(
        billable_seconds=billable,
        gpu_usd=gpu_usd,
        cpu_usd=cpu_usd,
        memory_usd=memory_usd,
        storage_usd=storage_usd,
        network_usd=network_usd,
        total_usd=total,
        pricing_retrieved_date=str(pricing["retrieved_date"]),
        pricing_source_url=str(pricing["source_url"]),
        notes=(
            "Application-side estimate only; not a Modal billing cap. "
            "Includes requested runtime, conservative startup overhead, "
            "scaledown window, max_containers, and retries. "
            "Plan credits are not authorization."
        ),
    )


def _spec_within_approval(spec: ResourceSpec, record: ApprovalRecord) -> None:
    envelope = record.resource_envelope()
    checks = [
        ("cpu_cores", spec.cpu_cores, envelope.cpu_cores),
        ("memory_gib", spec.memory_gib, envelope.memory_gib),
        ("max_runtime_seconds", spec.max_runtime_seconds, envelope.max_runtime_seconds),
        (
            "startup_timeout_seconds",
            spec.startup_timeout_seconds,
            envelope.startup_timeout_seconds,
        ),
        (
            "startup_overhead_seconds",
            spec.startup_overhead_seconds,
            envelope.startup_overhead_seconds,
        ),
        (
            "scaledown_window_seconds",
            spec.scaledown_window_seconds,
            envelope.scaledown_window_seconds,
        ),
        ("storage_gib_months", spec.storage_gib_months, envelope.storage_gib_months),
        ("network_egress_gib", spec.network_egress_gib, envelope.network_egress_gib),
        ("max_containers", float(spec.max_containers), float(envelope.max_containers)),
    ]
    for name, actual, allowed in checks:
        if actual > allowed:
            raise PreflightError(f"{name} {actual} exceeds approved limit {allowed}")
    if spec.min_containers != envelope.min_containers:
        raise PreflightError("min_containers does not match approval")
    if spec.retries != envelope.retries:
        raise PreflightError("retries does not match approval")
    if spec.gpu != envelope.gpu:
        raise PreflightError(
            f"GPU {spec.gpu!r} is not the approved resource {envelope.gpu!r}"
        )


def _validate_spec_numbers(spec: ResourceSpec, cfg: Mapping[str, Any]) -> None:
    limits = cfg["limits"]
    cpu = _require_finite_non_negative("cpu_cores", spec.cpu_cores)
    mem = _require_finite_non_negative("memory_gib", spec.memory_gib)
    runtime = _require_finite_non_negative(
        "max_runtime_seconds", spec.max_runtime_seconds
    )
    if runtime <= 0:
        raise PreflightError("max_runtime_seconds must be positive")
    _require_finite_non_negative(
        "startup_overhead_seconds", spec.startup_overhead_seconds
    )
    startup_timeout = _require_finite_non_negative(
        "startup_timeout_seconds", spec.startup_timeout_seconds
    )
    if startup_timeout <= 0:
        raise PreflightError("startup_timeout_seconds must be positive")
    scaledown = _require_finite_non_negative(
        "scaledown_window_seconds", spec.scaledown_window_seconds
    )
    if scaledown < 0:
        raise PreflightError("scaledown_window_seconds is invalid")
    _require_finite_non_negative("storage_gib_months", spec.storage_gib_months)
    _require_finite_non_negative("network_egress_gib", spec.network_egress_gib)
    if spec.max_containers < 1:
        raise PreflightError("max_containers must be at least 1 for a runnable job")
    if spec.min_containers < 0:
        raise PreflightError("min_containers is invalid")
    if spec.retries != int(limits["retries"]):
        # retries stay at the workspace policy unless an approval changes them
        # via matching envelope; still cannot be negative
        if spec.retries < 0:
            raise PreflightError("retries is invalid")
    if spec.gpu:
        rates = cfg["pricing"]["gpu_usd_per_sec"]
        if spec.gpu not in rates:
            raise PreflightError(f"Invalid resource type: GPU {spec.gpu}")
    if spec.storage_gib_months > 0 and not bool(
        cfg["budget"].get("allow_unbudgeted_storage", False)
    ):
        pass  # allowed only if the approval envelope includes storage
    if spec.network_egress_gib > 0 and not bool(
        cfg["budget"].get("allow_unbudgeted_network", False)
    ):
        pass
    if cpu <= 0:
        raise PreflightError("cpu_cores must be positive")
    if mem <= 0:
        raise PreflightError("memory_gib must be positive")


def validate_preflight(
    authorization: Authorization | None,
    spec: ResourceSpec,
    config: Mapping[str, Any] | None = None,
    *,
    application_spec: ResourceSpec | None = None,
    approvals: list[ApprovalRecord] | None = None,
    ledger: Ledger | None = None,
) -> CostEstimate:
    """Fail closed. Returns the estimate only if submission would be allowed."""
    cfg = dict(config or load_compute_config())
    validate_pricing(cfg["pricing"])
    _validate_spec_numbers(spec, cfg)

    if authorization is None:
        raise PreflightError("Missing authorization")

    task_id = _require_text("task_id", authorization.task_id)
    run_id = _require_text("run_id", authorization.run_id)
    record = lookup_approval(task_id, run_id, records=approvals)

    if is_expired(record):
        raise PreflightError(f"Expired run authorization: {run_id}")

    active_ledger = ledger if ledger is not None else Ledger.load()
    active_ledger.assert_available(record)

    if authorization.authorized_budget_usd is not None:
        caller_budget = _require_finite_non_negative(
            "authorized_budget_usd", authorization.authorized_budget_usd
        )
        if caller_budget > record.max_budget_usd:
            raise PreflightError(
                "Caller-supplied budget exceeds recorded authorization"
            )
    if authorization.remaining_budget_usd is not None:
        _require_finite_non_negative(
            "remaining_budget_usd", authorization.remaining_budget_usd
        )

    if record.max_budget_usd <= 0:
        raise PreflightError(
            "Zero authorization blocks remote submission "
            f"(authorized_budget_usd={record.max_budget_usd})"
        )

    _spec_within_approval(spec, record)

    if spec.storage_gib_months > 0 and record.storage_gib_months <= 0:
        raise PreflightError("Unbudgeted storage usage is prohibited")
    if spec.network_egress_gib > 0 and record.network_egress_gib <= 0:
        raise PreflightError("Unbudgeted network usage is prohibited")

    if application_spec is not None and application_spec != spec:
        raise PreflightError("Mismatched application resources")

    estimate = estimate_cost(spec, cfg)
    remaining = active_ledger.remaining(record)
    cap = min(record.max_budget_usd, remaining)
    if authorization.authorized_budget_usd is not None:
        cap = min(cap, float(authorization.authorized_budget_usd))
    if authorization.remaining_budget_usd is not None:
        cap = min(cap, float(authorization.remaining_budget_usd))
    if estimate.total_usd > cap:
        raise PreflightError(
            f"Estimated cost ${estimate.total_usd:.6f} exceeds "
            f"authorized remaining cap ${cap:.6f}"
        )
    return estimate


def dry_run(
    authorization: Authorization | None,
    spec: ResourceSpec | None = None,
    config: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Estimate resources locally. Never contacts Modal."""
    cfg = dict(config or load_compute_config())
    resource = spec or default_resource_spec(cfg)
    try:
        estimate = estimate_cost(resource, cfg)
        estimate_usd = estimate.total_usd
        breakdown = {
            "gpu": estimate.gpu_usd,
            "cpu": estimate.cpu_usd,
            "memory": estimate.memory_usd,
            "storage": estimate.storage_usd,
            "network": estimate.network_usd,
        }
        billable = estimate.billable_seconds
        retrieved = estimate.pricing_retrieved_date
        source = estimate.pricing_source_url
        notes = estimate.notes
    except PreflightError as exc:
        return {
            "would_contact_modal": False,
            "submission_allowed": False,
            "blocked_reason": str(exc),
            "resource": resource.__dict__,
            "estimate_usd": None,
            "notes": str(exc),
        }
    blocked: str | None
    try:
        validate_preflight(authorization, resource, cfg, **kwargs)
        blocked = None
        allowed = True
    except PreflightError as exc:
        blocked = str(exc)
        allowed = False
    return {
        "would_contact_modal": False,
        "submission_allowed": allowed,
        "blocked_reason": blocked,
        "resource": resource.__dict__,
        "estimate_usd": estimate_usd,
        "estimate_breakdown_usd": breakdown,
        "billable_seconds": billable,
        "pricing_retrieved_date": retrieved,
        "pricing_source_url": source,
        "notes": notes,
    }


def guarded_remote(
    remote_call: Callable[..., Any],
    authorization: Authorization,
    spec: ResourceSpec,
    *args: Any,
    config: Mapping[str, Any] | None = None,
    application_spec: ResourceSpec | None = None,
    approvals: list[ApprovalRecord] | None = None,
    ledger: Ledger | None = None,
    **kwargs: Any,
) -> Any:
    """Invoke a remote callable only after preflight succeeds.

    Marks the run authorization consumed before entering the remote call so
    the same approval cannot be reused.
    """
    cfg = dict(config or load_compute_config())
    records = approvals if approvals is not None else load_approvals()
    path = ledger_path()
    with exclusive_ledger(path):
        active_ledger = Ledger.load(path)
        estimate = validate_preflight(
            authorization,
            spec,
            cfg,
            application_spec=(
                application_spec if application_spec is not None else spec
            ),
            approvals=records,
            ledger=active_ledger,
        )
        record = lookup_approval(authorization.task_id, authorization.run_id, records)
        active_ledger.consume(record, estimate.total_usd)
    _mark_remote_contact()
    return remote_call(*args, **kwargs)


def format_dry_run(report: Mapping[str, Any]) -> str:
    estimate = report.get("estimate_usd")
    estimate_text = "n/a" if estimate is None else f"{estimate:.6f}"
    resource = report.get("resource") or {}
    lines = [
        "Modal dry-run (local only; no remote contact)",
        f"  submission_allowed: {report['submission_allowed']}",
        f"  blocked_reason: {report['blocked_reason']}",
        f"  gpu: {resource.get('gpu')}",
        f"  cpu_cores: {resource.get('cpu_cores')}",
        f"  memory_gib: {resource.get('memory_gib')}",
        f"  billable_seconds: {report.get('billable_seconds')}",
        f"  estimate_usd: {estimate_text}",
        (
            f"  pricing: {report.get('pricing_source_url')} "
            f"({report.get('pricing_retrieved_date')})"
        ),
        f"  would_contact_modal: {report['would_contact_modal']}",
        "  note: application safeguards do not replace platform billing controls",
    ]
    return "\n".join(lines)
