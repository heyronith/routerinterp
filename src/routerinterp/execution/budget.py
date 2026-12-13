"""Fail-closed local preflight for any project-controlled remote execution."""

from __future__ import annotations

import math
import os
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class PreflightError(ValueError):
    """Remote submission is blocked."""


def repo_root() -> Path:
    env = os.environ.get("ROUTERINTERP_ROOT")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[3]


def load_compute_config(path: Path | None = None) -> dict[str, Any]:
    config_path = path or repo_root() / "configs" / "compute.toml"
    with config_path.open("rb") as handle:
        return tomllib.load(handle)


@dataclass(frozen=True)
class ResourceSpec:
    cpu_cores: float
    memory_gib: float
    gpu: str | None
    max_runtime_seconds: float
    startup_overhead_seconds: float
    scaledown_window_seconds: float
    storage_gib_months: float = 0.0
    max_containers: int = 1
    min_containers: int = 0
    retries: int = 0


@dataclass(frozen=True)
class Authorization:
    task_id: str
    run_id: str
    authorized_budget_usd: float
    remaining_budget_usd: float
    gpu_authorized: bool = False


@dataclass(frozen=True)
class CostEstimate:
    billable_seconds: float
    gpu_usd: float
    cpu_usd: float
    memory_usd: float
    storage_usd: float
    total_usd: float
    pricing_retrieved_date: str
    pricing_source_url: str
    notes: str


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


def default_resource_spec(config: Mapping[str, Any] | None = None) -> ResourceSpec:
    cfg = dict(config or load_compute_config())
    limits = cfg["limits"]
    return ResourceSpec(
        cpu_cores=float(limits["cpu_cores"]),
        memory_gib=float(limits["memory_gib"]),
        gpu=None,
        max_runtime_seconds=float(limits["timeout_seconds"]),
        startup_overhead_seconds=float(limits["startup_overhead_seconds"]),
        scaledown_window_seconds=float(limits["scaledown_window_seconds"]),
        storage_gib_months=0.0,
        max_containers=int(limits["max_containers"]),
        min_containers=int(limits["min_containers"]),
        retries=int(limits["retries"]),
    )


def estimate_cost(
    spec: ResourceSpec,
    config: Mapping[str, Any] | None = None,
) -> CostEstimate:
    cfg = dict(config or load_compute_config())
    pricing = cfg["pricing"]
    billable = (
        spec.max_runtime_seconds
        + spec.startup_overhead_seconds
        + spec.scaledown_window_seconds
    )
    cpu_usd = billable * spec.cpu_cores * float(pricing["cpu_usd_per_core_per_sec"])
    memory_usd = (
        billable * spec.memory_gib * float(pricing["memory_usd_per_gib_per_sec"])
    )
    gpu_usd = 0.0
    if spec.gpu:
        rates = pricing["gpu_usd_per_sec"]
        if spec.gpu not in rates:
            raise PreflightError(f"Unknown GPU type for estimate: {spec.gpu}")
        gpu_usd = billable * float(rates[spec.gpu])
    storage_usd = spec.storage_gib_months * float(
        pricing["volume_usd_per_gib_per_month"]
    )
    total = cpu_usd + memory_usd + gpu_usd + storage_usd
    return CostEstimate(
        billable_seconds=billable,
        gpu_usd=gpu_usd,
        cpu_usd=cpu_usd,
        memory_usd=memory_usd,
        storage_usd=storage_usd,
        total_usd=total,
        pricing_retrieved_date=str(pricing["retrieved_date"]),
        pricing_source_url=str(pricing["source_url"]),
        notes=(
            "Application-side estimate only; not a Modal billing cap. "
            "Includes requested runtime, startup overhead, and scaledown window. "
            "Does not treat plan credits as authorization."
        ),
    )


def validate_preflight(
    authorization: Authorization | None,
    spec: ResourceSpec,
    config: Mapping[str, Any] | None = None,
) -> CostEstimate:
    """Fail closed. Returns the estimate only if submission would be allowed."""
    cfg = dict(config or load_compute_config())
    limits = cfg["limits"]
    budget_cfg = cfg["budget"]

    if authorization is None:
        raise PreflightError("Missing authorization")

    _require_text("task_id", authorization.task_id)
    _require_text("run_id", authorization.run_id)
    authorized = _require_finite_non_negative(
        "authorized_budget_usd", authorization.authorized_budget_usd
    )
    remaining = _require_finite_non_negative(
        "remaining_budget_usd", authorization.remaining_budget_usd
    )

    default_authorized = float(budget_cfg["default_authorized_usd"])
    if authorized <= 0 and default_authorized <= 0:
        raise PreflightError(
            "Zero authorization blocks remote submission "
            f"(authorized_budget_usd={authorized})"
        )
    if authorized <= 0:
        raise PreflightError("Authorized budget is zero; remote submission blocked")

    _require_finite_non_negative("cpu_cores", spec.cpu_cores)
    _require_finite_non_negative("memory_gib", spec.memory_gib)
    runtime = _require_finite_non_negative(
        "max_runtime_seconds", spec.max_runtime_seconds
    )
    if runtime <= 0:
        raise PreflightError("max_runtime_seconds must be positive")
    _require_finite_non_negative(
        "startup_overhead_seconds", spec.startup_overhead_seconds
    )
    _require_finite_non_negative(
        "scaledown_window_seconds", spec.scaledown_window_seconds
    )
    _require_finite_non_negative("storage_gib_months", spec.storage_gib_months)

    if spec.max_containers > int(limits["max_containers"]):
        raise PreflightError(
            f"max_containers {spec.max_containers} exceeds limit "
            f"{limits['max_containers']}"
        )
    if spec.max_containers < 1:
        raise PreflightError("max_containers must be at least 1 for a runnable job")
    if spec.min_containers != int(limits["min_containers"]):
        raise PreflightError(
            "min_containers must be "
            f"{limits['min_containers']}, got {spec.min_containers}"
        )
    if spec.retries != int(limits["retries"]):
        raise PreflightError(f"retries must be {limits['retries']}, got {spec.retries}")

    if spec.gpu:
        if not authorization.gpu_authorized:
            raise PreflightError("GPU execution is not explicitly authorized")
        if spec.gpu != limits["pilot_gpu_candidate"]:
            raise PreflightError(
                f"GPU {spec.gpu} is not the pilot candidate "
                f"{limits['pilot_gpu_candidate']}"
            )
    elif limits["cpu_only_default"] is False:
        pass

    estimate = estimate_cost(spec, cfg)
    cap = min(authorized, remaining)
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
) -> dict[str, Any]:
    """Estimate resources locally. Never contacts Modal."""
    cfg = dict(config or load_compute_config())
    resource = spec or default_resource_spec(cfg)
    estimate = estimate_cost(resource, cfg)
    blocked: str | None
    try:
        validate_preflight(authorization, resource, cfg)
        blocked = None
        allowed = True
    except PreflightError as exc:
        blocked = str(exc)
        allowed = False
    return {
        "would_contact_modal": False,
        "submission_allowed": allowed,
        "blocked_reason": blocked,
        "resource": {
            "cpu_cores": resource.cpu_cores,
            "memory_gib": resource.memory_gib,
            "gpu": resource.gpu,
            "max_runtime_seconds": resource.max_runtime_seconds,
            "startup_overhead_seconds": resource.startup_overhead_seconds,
            "scaledown_window_seconds": resource.scaledown_window_seconds,
            "storage_gib_months": resource.storage_gib_months,
            "max_containers": resource.max_containers,
            "min_containers": resource.min_containers,
            "retries": resource.retries,
        },
        "estimate_usd": estimate.total_usd,
        "estimate_breakdown_usd": {
            "gpu": estimate.gpu_usd,
            "cpu": estimate.cpu_usd,
            "memory": estimate.memory_usd,
            "storage": estimate.storage_usd,
        },
        "billable_seconds": estimate.billable_seconds,
        "pricing_retrieved_date": estimate.pricing_retrieved_date,
        "pricing_source_url": estimate.pricing_source_url,
        "notes": estimate.notes,
    }


def guarded_remote(
    remote_call: Callable[..., Any],
    authorization: Authorization,
    spec: ResourceSpec,
    *args: Any,
    config: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> Any:
    """Invoke a remote callable only after preflight succeeds."""
    validate_preflight(authorization, spec, config)
    _mark_remote_contact()
    return remote_call(*args, **kwargs)


def format_dry_run(report: Mapping[str, Any]) -> str:
    lines = [
        "Modal dry-run (local only; no remote contact)",
        f"  submission_allowed: {report['submission_allowed']}",
        f"  blocked_reason: {report['blocked_reason']}",
        f"  gpu: {report['resource']['gpu']}",
        f"  cpu_cores: {report['resource']['cpu_cores']}",
        f"  memory_gib: {report['resource']['memory_gib']}",
        f"  billable_seconds: {report['billable_seconds']}",
        f"  estimate_usd: {report['estimate_usd']:.6f}",
        (
            f"  pricing: {report['pricing_source_url']} "
            f"({report['pricing_retrieved_date']})"
        ),
        f"  would_contact_modal: {report['would_contact_modal']}",
    ]
    return "\n".join(lines)
