"""Separately bounded FA3 / xLLM compilation stage definitions and cost plan."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

# Proposed FA3 resource envelope (T005-B-R4-A). Do not shrink for budget fit.
FA3_COMPILE_CPU = 8.0
FA3_COMPILE_MEMORY_MIB = 32 * 1024
FA3_COMPILE_TIMEOUT_SECONDS = 3600
FA3_MAX_JOBS = 2
FA3_NVCC_THREADS = 2

# xLLM stage: independent bound (same envelope class unless overridden).
XLLM_COMPILE_CPU = 8.0
XLLM_COMPILE_MEMORY_MIB = 32 * 1024
XLLM_COMPILE_TIMEOUT_SECONDS = 3600
XLLM_MAX_JOBS = 2
XLLM_NVCC_THREADS = 2

# Aggregate wall-clock covering startup + image construction + both stages + cancel.
AGGREGATE_WATCHDOG_SECONDS = 7_200

FLASH_ATTENTION_DISABLE_SM80 = "TRUE"

# DISABLE_BACKWARD investigation: not adopted by default.
FLASH_ATTENTION_DISABLE_BACKWARD_PROPOSED = False
FLASH_ATTENTION_DISABLE_BACKWARD_INVESTIGATION = (
    "FLASH_ATTENTION_DISABLE_BACKWARD=TRUE would skip backward CUDA kernels and "
    "reduce FA3 compile work. Planned operations that are forward-only "
    "(smoke inference, fa3.verify_fa3_forward) are compatible. The interventions "
    "package is currently an empty stub with no confirmed autograd requirement. "
    "Adoption is NOT proposed until intervention implementations are audited and "
    "explicitly documented as forward-only. Default compile env leaves the flag unset."
)

# User-agreed conservative recovery authorization amount (T005-B-R4-A-R1).
# Bound to ledger/authorization checks even when rate-corrected plan is lower.
AGREED_RECOVERY_AUTHORIZATION_USD = 4.25055

# R4 table figure for FA3-only 1h @ 8 CPU / 32 GiB using compute.toml rates +
# image-build overheads ($0.8202864 ≈ $0.82).
R4_FA3_ONLY_ESTIMATE_USD = 0.82

# Inflated per-stage figure from R4-A before pricing reconciliation.
R4A_INFLATED_STAGE_USD = 1.89792

MODAL_BASE_IMAGE_CPU = 4.0
MODAL_BASE_IMAGE_MEMORY_MIB = 8 * 1024
MODAL_BASE_IMAGE_SECONDS = 900.0
MODAL_OVERHEAD_SECONDS = 300.0
MODAL_OVERHEAD_CPU = 1.0
MODAL_OVERHEAD_MEMORY_MIB = 2 * 1024
MODAL_VOLUME_STORAGE_GIB = 50.0


@dataclass(frozen=True)
class CompileStageEnvelope:
    name: str
    cpu: float
    memory_mib: int
    timeout_seconds: int
    max_jobs: int
    nvcc_threads: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


FA3_ENVELOPE = CompileStageEnvelope(
    name="fa3",
    cpu=FA3_COMPILE_CPU,
    memory_mib=FA3_COMPILE_MEMORY_MIB,
    timeout_seconds=FA3_COMPILE_TIMEOUT_SECONDS,
    max_jobs=FA3_MAX_JOBS,
    nvcc_threads=FA3_NVCC_THREADS,
)

XLLM_ENVELOPE = CompileStageEnvelope(
    name="xllm",
    cpu=XLLM_COMPILE_CPU,
    memory_mib=XLLM_COMPILE_MEMORY_MIB,
    timeout_seconds=XLLM_COMPILE_TIMEOUT_SECONDS,
    max_jobs=XLLM_MAX_JOBS,
    nvcc_threads=XLLM_NVCC_THREADS,
)


def compile_env(
    envelope: CompileStageEnvelope,
    *,
    disable_sm80: bool = True,
    disable_backward: bool = False,
    extra: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Environment for a bounded compile stage (verbose + resource diagnostics)."""
    env: dict[str, str] = {
        "MAX_JOBS": str(envelope.max_jobs),
        "NVCC_THREADS": str(envelope.nvcc_threads),
        "CMAKE_BUILD_PARALLEL_LEVEL": str(envelope.max_jobs),
        "FLASH_ATTENTION_FORCE_BUILD": "TRUE",
        "TORCH_CUDA_ARCH_LIST": "9.0",
        "VERBOSE": "1",
        "CMAKE_VERBOSE_MAKEFILE": "ON",
        "NINJA_STATUS": "[%f/%t %e] ",
        "PIP_PROGRESS_BAR": "on",
        "ROUTERINTERP_COMPILE_STAGE": envelope.name,
        "ROUTERINTERP_COMPILE_CPU": str(envelope.cpu),
        "ROUTERINTERP_COMPILE_MEMORY_MIB": str(envelope.memory_mib),
        "ROUTERINTERP_COMPILE_TIMEOUT_SECONDS": str(envelope.timeout_seconds),
        "ROUTERINTERP_DIAGNOSTICS_INTERVAL_SECONDS": "30",
    }
    if disable_sm80:
        env["FLASH_ATTENTION_DISABLE_SM80"] = FLASH_ATTENTION_DISABLE_SM80
    if disable_backward:
        env["FLASH_ATTENTION_DISABLE_BACKWARD"] = "TRUE"
    if extra:
        env.update({str(k): str(v) for k, v in extra.items()})
    return env


def fa3_compile_env(
    *,
    disable_backward: bool = FLASH_ATTENTION_DISABLE_BACKWARD_PROPOSED,
) -> dict[str, str]:
    return compile_env(FA3_ENVELOPE, disable_backward=disable_backward)


def xllm_compile_env() -> dict[str, str]:
    env = compile_env(XLLM_ENVELOPE, disable_sm80=False, disable_backward=False)
    env.pop("FLASH_ATTENTION_FORCE_BUILD", None)
    env.pop("TORCH_CUDA_ARCH_LIST", None)
    return env


@dataclass(frozen=True)
class CostLine:
    label: str
    seconds: float
    cpu: float
    memory_mib: int
    usd: float
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RecoveryCostPlan:
    lines: tuple[CostLine, ...]
    total_usd: float
    authorization_usd: float
    assumptions: Mapping[str, Any] = field(default_factory=dict)
    pricing_reconciliation: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "lines": [line.to_dict() for line in self.lines],
            "total_usd": self.total_usd,
            "authorization_usd": self.authorization_usd,
            "assumptions": dict(self.assumptions),
            "pricing_reconciliation": dict(self.pricing_reconciliation),
        }


def _load_pricing_rates() -> dict[str, float]:
    """Load authoritative Modal planning rates from configs/compute.toml."""
    from routerinterp.execution.budget import load_compute_config

    pricing = load_compute_config()["pricing"]
    volume_month = float(pricing["volume_usd_per_gib_per_month"])
    return {
        "cpu_usd_per_core_per_sec": float(pricing["cpu_usd_per_core_per_sec"]),
        "memory_usd_per_gib_per_sec": float(pricing["memory_usd_per_gib_per_sec"]),
        "volume_usd_per_gib_per_month": volume_month,
        # 30-day month convention used elsewhere in planning.
        "volume_usd_per_gib_per_hour": volume_month / (30.0 * 24.0),
        "retrieved_date": str(pricing.get("retrieved_date", "")),
        "source_url": str(pricing.get("source_url", "")),
    }


def _cpu_mem_cost_usd(
    *,
    seconds: float,
    cpu: float,
    memory_mib: int,
    cpu_rate: float,
    memory_rate: float,
) -> float:
    memory_gib = memory_mib / 1024.0
    return seconds * cpu * cpu_rate + seconds * memory_gib * memory_rate


def pricing_reconciliation() -> dict[str, Any]:
    """Explain $0.82 (R4) vs $1.89792 (R4-A inflated) per-stage figures."""
    rates = _load_pricing_rates()
    cpu_rate = rates["cpu_usd_per_core_per_sec"]
    mem_rate = rates["memory_usd_per_gib_per_sec"]
    # Pure 3600s @ 8 CPU / 32 GiB with compute.toml rates (no overheads).
    pure = _cpu_mem_cost_usd(
        seconds=3600.0,
        cpu=8.0,
        memory_mib=32 * 1024,
        cpu_rate=cpu_rate,
        memory_rate=mem_rate,
    )
    # R4 table used estimate_cost with image-build overheads (~$0.8202864).
    from routerinterp.execution.budget import ResourceSpec, estimate_cost
    from routerinterp.models.estimate import (
        IMAGE_SCALEDOWN,
        IMAGE_STARTUP_OVERHEAD,
        IMAGE_STARTUP_TIMEOUT,
    )

    overhead_est = estimate_cost(
        ResourceSpec(
            cpu_cores=8.0,
            memory_gib=32.0,
            gpu=None,
            max_runtime_seconds=3600.0,
            startup_overhead_seconds=IMAGE_STARTUP_OVERHEAD,
            scaledown_window_seconds=IMAGE_SCALEDOWN,
            startup_timeout_seconds=IMAGE_STARTUP_TIMEOUT,
            storage_gib_months=0.0,
            network_egress_gib=2.0,
            max_containers=1,
            min_containers=0,
            retries=0,
        )
    )
    # R4-A incorrectly used 0.0000391 / 0.0000067 (~3× compute.toml).
    inflated_cpu = 0.0000391
    inflated_mem = 0.0000067
    inflated = _cpu_mem_cost_usd(
        seconds=3600.0,
        cpu=8.0,
        memory_mib=32 * 1024,
        cpu_rate=inflated_cpu,
        memory_rate=inflated_mem,
    )
    return {
        "r4_fa3_only_table_usd": R4_FA3_ONLY_ESTIMATE_USD,
        "r4_fa3_only_recomputed_with_image_overheads_usd": overhead_est.total_usd,
        "r4a_inflated_stage_usd": R4A_INFLATED_STAGE_USD,
        "r4a_inflated_recomputed_usd": inflated,
        "pure_3600s_compute_toml_usd": pure,
        "authoritative_cpu_usd_per_core_per_sec": cpu_rate,
        "authoritative_memory_usd_per_gib_per_sec": mem_rate,
        "inflated_cpu_usd_per_core_per_sec": inflated_cpu,
        "inflated_memory_usd_per_gib_per_sec": inflated_mem,
        "cpu_rate_inflation_factor": inflated_cpu / cpu_rate,
        "memory_rate_inflation_factor": inflated_mem / mem_rate,
        "explanation": (
            "R4 $0.82 used configs/compute.toml rates via estimate_cost with "
            "image-build overheads. R4-A $1.89792 used unverified ~3× rates "
            "(0.0000391 / 0.0000067). Recovery planning now uses compute.toml; "
            f"authorization still binds to agreed ${AGREED_RECOVERY_AUTHORIZATION_USD}."
        ),
        "pricing_retrieved_date": rates["retrieved_date"],
        "pricing_source_url": rates["source_url"],
    }


def recovery_cost_plan(
    *,
    fa3_seconds: float | None = None,
    xllm_seconds: float | None = None,
    base_image_seconds: float | None = None,
    overhead_seconds: float | None = None,
    volume_storage_gib: float = MODAL_VOLUME_STORAGE_GIB,
    volume_hold_hours: float = 24.0,
) -> RecoveryCostPlan:
    """Complete recovery-cost estimate for both compile stages + overhead.

    Uses authoritative ``configs/compute.toml`` rates. Authorization binding uses
    :data:`AGREED_RECOVERY_AUTHORIZATION_USD` (user-agreed conservative ceiling).
    """
    rates = _load_pricing_rates()
    cpu_rate = rates["cpu_usd_per_core_per_sec"]
    mem_rate = rates["memory_usd_per_gib_per_sec"]
    vol_hour = rates["volume_usd_per_gib_per_hour"]

    fa3_s = float(
        FA3_ENVELOPE.timeout_seconds if fa3_seconds is None else fa3_seconds
    )
    xllm_s = float(
        XLLM_ENVELOPE.timeout_seconds if xllm_seconds is None else xllm_seconds
    )
    base_s = float(
        MODAL_BASE_IMAGE_SECONDS if base_image_seconds is None else base_image_seconds
    )
    over_s = float(
        MODAL_OVERHEAD_SECONDS if overhead_seconds is None else overhead_seconds
    )

    storage_usd = volume_storage_gib * vol_hour * volume_hold_hours

    lines = (
        CostLine(
            label="base_image_construction",
            seconds=base_s,
            cpu=MODAL_BASE_IMAGE_CPU,
            memory_mib=MODAL_BASE_IMAGE_MEMORY_MIB,
            usd=_cpu_mem_cost_usd(
                seconds=base_s,
                cpu=MODAL_BASE_IMAGE_CPU,
                memory_mib=MODAL_BASE_IMAGE_MEMORY_MIB,
                cpu_rate=cpu_rate,
                memory_rate=mem_rate,
            ),
            notes="CPU builder for non-compile image layers",
        ),
        CostLine(
            label="fa3_compile_stage",
            seconds=fa3_s,
            cpu=FA3_ENVELOPE.cpu,
            memory_mib=FA3_ENVELOPE.memory_mib,
            usd=_cpu_mem_cost_usd(
                seconds=fa3_s,
                cpu=FA3_ENVELOPE.cpu,
                memory_mib=FA3_ENVELOPE.memory_mib,
                cpu_rate=cpu_rate,
                memory_rate=mem_rate,
            ),
            notes="bounded Image.run_function; full timeout; compute.toml rates",
        ),
        CostLine(
            label="xllm_compile_stage",
            seconds=xllm_s,
            cpu=XLLM_ENVELOPE.cpu,
            memory_mib=XLLM_ENVELOPE.memory_mib,
            usd=_cpu_mem_cost_usd(
                seconds=xllm_s,
                cpu=XLLM_ENVELOPE.cpu,
                memory_mib=XLLM_ENVELOPE.memory_mib,
                cpu_rate=cpu_rate,
                memory_rate=mem_rate,
            ),
            notes="bounded Image.run_function; full timeout; compute.toml rates",
        ),
        CostLine(
            label="startup_cancel_overhead",
            seconds=over_s,
            cpu=MODAL_OVERHEAD_CPU,
            memory_mib=MODAL_OVERHEAD_MEMORY_MIB,
            usd=_cpu_mem_cost_usd(
                seconds=over_s,
                cpu=MODAL_OVERHEAD_CPU,
                memory_mib=MODAL_OVERHEAD_MEMORY_MIB,
                cpu_rate=cpu_rate,
                memory_rate=mem_rate,
            ),
            notes="application startup, scheduling, watchdog cancellation slack",
        ),
        CostLine(
            label="volume_storage_hold",
            seconds=volume_hold_hours * 3600.0,
            cpu=0.0,
            memory_mib=0,
            usd=storage_usd,
            notes=(
                f"{volume_storage_gib} GiB for {volume_hold_hours}h at "
                f"${vol_hour}/GiB/h from compute.toml monthly rate"
            ),
        ),
    )
    total = sum(line.usd for line in lines)
    recon = pricing_reconciliation()
    return RecoveryCostPlan(
        lines=lines,
        total_usd=total,
        authorization_usd=AGREED_RECOVERY_AUTHORIZATION_USD,
        assumptions={
            "cpu_usd_per_core_per_sec": cpu_rate,
            "memory_usd_per_gib_per_sec": mem_rate,
            "volume_usd_per_gib_per_hour": vol_hour,
            "fa3_envelope": FA3_ENVELOPE.to_dict(),
            "xllm_envelope": XLLM_ENVELOPE.to_dict(),
            "aggregate_watchdog_seconds": AGGREGATE_WATCHDOG_SECONDS,
            "flash_attention_disable_sm80": FLASH_ATTENTION_DISABLE_SM80,
            "flash_attention_disable_backward_proposed": (
                FLASH_ATTENTION_DISABLE_BACKWARD_PROPOSED
            ),
            "agreed_recovery_authorization_usd": AGREED_RECOVERY_AUTHORIZATION_USD,
            "planning_only": True,
            "no_remote_execution": True,
            "pricing_source": "configs/compute.toml",
        },
        pricing_reconciliation=recon,
    )


def recovery_authorization_usd() -> float:
    """Amount bound to authorization / ledger consumption for recovery builds."""
    return float(AGREED_RECOVERY_AUTHORIZATION_USD)
