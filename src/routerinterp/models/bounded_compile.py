"""Separately bounded FA3 / xLLM compilation stage definitions and cost plan."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

# Proposed FA3 resource envelope (T005-B-R4-A).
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

# DISABLE_BACKWARD investigation: not adopted by default. Forward-only kernels are
# compatible with planned smoke/inference and FA3 verify paths, but intervention
# modules are still stubs — do not enable until those confirm forward-only use.
FLASH_ATTENTION_DISABLE_BACKWARD_PROPOSED = False
FLASH_ATTENTION_DISABLE_BACKWARD_INVESTIGATION = (
    "FLASH_ATTENTION_DISABLE_BACKWARD=TRUE would skip backward CUDA kernels and "
    "reduce FA3 compile work. Planned operations that are forward-only "
    "(smoke inference, fa3.verify_fa3_forward) are compatible. The interventions "
    "package is currently an empty stub with no confirmed autograd requirement. "
    "Adoption is NOT proposed until intervention implementations are audited and "
    "explicitly documented as forward-only. Default compile env leaves the flag unset."
)

# Modal pricing figures for local recovery-cost estimates only (not live quotes).
# CPU builders host Image.run_function compile stages.
MODAL_CPU_USD_PER_CORE_SECOND = 0.0000391
MODAL_MEMORY_USD_PER_GIB_SECOND = 0.0000067
MODAL_VOLUME_USD_PER_GIB_HOUR = 0.0002083
MODAL_VOLUME_STORAGE_GIB = 50.0  # artifacts + checkpoints planning slice
MODAL_BASE_IMAGE_CPU = 4.0
MODAL_BASE_IMAGE_MEMORY_MIB = 8 * 1024
MODAL_BASE_IMAGE_SECONDS = 900.0
MODAL_OVERHEAD_SECONDS = 300.0  # startup / scheduling / cancellation slack
MODAL_OVERHEAD_CPU = 1.0
MODAL_OVERHEAD_MEMORY_MIB = 2 * 1024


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
        "ROUTERINTERP_COMPILE_STAGE": envelope.name,
        "ROUTERINTERP_COMPILE_CPU": str(envelope.cpu),
        "ROUTERINTERP_COMPILE_MEMORY_MIB": str(envelope.memory_mib),
        "ROUTERINTERP_COMPILE_TIMEOUT_SECONDS": str(envelope.timeout_seconds),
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
    # xLLM does not consume FLASH_ATTENTION_* flags; keep parallel job caps only.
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
    assumptions: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "lines": [line.to_dict() for line in self.lines],
            "total_usd": self.total_usd,
            "assumptions": dict(self.assumptions),
        }


def _cpu_mem_cost_usd(*, seconds: float, cpu: float, memory_mib: int) -> float:
    memory_gib = memory_mib / 1024.0
    return (
        seconds * cpu * MODAL_CPU_USD_PER_CORE_SECOND
        + seconds * memory_gib * MODAL_MEMORY_USD_PER_GIB_SECOND
    )


def recovery_cost_plan(
    *,
    fa3_seconds: float | None = None,
    xllm_seconds: float | None = None,
    base_image_seconds: float | None = None,
    overhead_seconds: float | None = None,
    volume_storage_gib: float = MODAL_VOLUME_STORAGE_GIB,
    volume_hold_hours: float = 24.0,
) -> RecoveryCostPlan:
    """Complete local recovery-cost estimate for both compile stages + overhead.

    Uses conservative full-timeout utilization for compile stages unless overridden.
    Storage cost is a 24h hold of the planning volume slice at Modal volume rates.
    """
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

    storage_usd = volume_storage_gib * MODAL_VOLUME_USD_PER_GIB_HOUR * volume_hold_hours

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
            ),
            notes="bounded Image.run_function; assumes full timeout utilization",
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
            ),
            notes="bounded Image.run_function; assumes full timeout utilization",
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
                f"${MODAL_VOLUME_USD_PER_GIB_HOUR}/GiB/h"
            ),
        ),
    )
    total = sum(line.usd for line in lines)
    return RecoveryCostPlan(
        lines=lines,
        total_usd=total,
        assumptions={
            "cpu_usd_per_core_second": MODAL_CPU_USD_PER_CORE_SECOND,
            "memory_usd_per_gib_second": MODAL_MEMORY_USD_PER_GIB_SECOND,
            "volume_usd_per_gib_hour": MODAL_VOLUME_USD_PER_GIB_HOUR,
            "fa3_envelope": FA3_ENVELOPE.to_dict(),
            "xllm_envelope": XLLM_ENVELOPE.to_dict(),
            "aggregate_watchdog_seconds": AGGREGATE_WATCHDOG_SECONDS,
            "flash_attention_disable_sm80": FLASH_ATTENTION_DISABLE_SM80,
            "flash_attention_disable_backward_proposed": (
                FLASH_ATTENTION_DISABLE_BACKWARD_PROPOSED
            ),
            "planning_only": True,
            "no_remote_execution": True,
        },
    )
