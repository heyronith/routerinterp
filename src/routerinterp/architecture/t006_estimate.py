"""T006 campaign cost envelope (≤$3 combined CPU preflight + L40S)."""

from __future__ import annotations

from typing import Any

from routerinterp.execution.budget import ResourceSpec, estimate_cost
from routerinterp.models.calib_estimate import PINNED_EXISTING_IMAGE_ID
from routerinterp.models.s0_estimate import watchdog_seconds_for_spec

WORKSPACE_ID = "ronithworks"
CAMPAIGN_CEILING_USD = 3.0
TASK_ID = "T006"
GPU = "L40S"
PINNED_IMAGE_ID = PINNED_EXISTING_IMAGE_ID
PINNED_TORCH_CUDA = "2.6.0+cu124"

CPU_PREFLIGHT_RUN_ID = "T006-cpu-preflight"
# Fresh run_id after first consume when remote lacked execution_records mount.
CPU_PREFLIGHT_RUN_ID_CONT = "T006-cpu-preflight-cont"
CPU_PREFLIGHT_CEILING_USD = 0.15

GPU_RUN_ID = "T006-l40s-architecture-characterization"
# Fresh run_id after first GPU consume failed mid-job (device mismatch in
# linear retention diagnostic). Sized to remaining ≤$3 campaign headroom.
GPU_RUN_ID_CONT = "T006-l40s-architecture-characterization-cont"
GPU_CEILING_USD = 2.50
GPU_CONT_CEILING_USD = 1.20

# Architecture map + reinjection + H1/H2 cache at 32/128/256 with throughput.
GPU_MAX_RUNTIME_SECONDS = 1800.0
# Cont: shorter envelope so ledger sum stays ≤ $3 after prior consumes.
GPU_CONT_MAX_RUNTIME_SECONDS = 900.0
ORCHESTRATOR_TIMEOUT_SECONDS = GPU_MAX_RUNTIME_SECONDS

SEQUENCE_LENGTHS: tuple[int, ...] = (32, 128, 256)


def cpu_preflight_spec() -> ResourceSpec:
    return ResourceSpec(
        cpu_cores=2.0,
        memory_gib=8.0,
        gpu=None,
        max_runtime_seconds=300.0,
        startup_overhead_seconds=60.0,
        scaledown_window_seconds=10.0,
        startup_timeout_seconds=120.0,
        storage_gib_months=0.0,
        network_egress_gib=0.5,
        max_containers=1,
        min_containers=0,
        retries=0,
    )


def l40s_t006_spec() -> ResourceSpec:
    return ResourceSpec(
        cpu_cores=8.0,
        memory_gib=48.0,
        gpu=GPU,
        max_runtime_seconds=GPU_MAX_RUNTIME_SECONDS,
        startup_overhead_seconds=300.0,
        scaledown_window_seconds=10.0,
        startup_timeout_seconds=300.0,
        storage_gib_months=0.0,
        network_egress_gib=0.5,
        max_containers=1,
        min_containers=0,
        retries=0,
    )


def l40s_t006_cont_spec() -> ResourceSpec:
    return ResourceSpec(
        cpu_cores=8.0,
        memory_gib=48.0,
        gpu=GPU,
        max_runtime_seconds=GPU_CONT_MAX_RUNTIME_SECONDS,
        startup_overhead_seconds=300.0,
        scaledown_window_seconds=10.0,
        startup_timeout_seconds=300.0,
        storage_gib_months=0.0,
        network_egress_gib=0.5,
        max_containers=1,
        min_containers=0,
        retries=0,
    )


def _plan(
    *,
    run_id: str,
    ceiling: float,
    spec: ResourceSpec,
    scope: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    estimate = estimate_cost(spec)
    watchdog = watchdog_seconds_for_spec(spec)
    body: dict[str, Any] = {
        "task_id": TASK_ID,
        "run_id": run_id,
        "workspace_id": WORKSPACE_ID,
        "scope": scope,
        "ceiling_usd": ceiling,
        "estimate_usd": float(estimate.total_usd),
        "within_ceiling": float(estimate.total_usd) <= ceiling + 1e-9,
        "resource_spec": spec.__dict__,
        "watchdog_seconds": watchdog,
        "pinned_image_id": PINNED_IMAGE_ID,
        "pinned_torch_cuda": PINNED_TORCH_CUDA,
        "gpu": spec.gpu,
    }
    if extra:
        body.update(extra)
    return body


def cpu_preflight_cost_plan() -> dict[str, Any]:
    return _plan(
        run_id=CPU_PREFLIGHT_RUN_ID,
        ceiling=CPU_PREFLIGHT_CEILING_USD,
        spec=cpu_preflight_spec(),
        scope="cpu_preflight_deps_tokenizer_checkpoint_records",
    )


def gpu_t006_cost_plan() -> dict[str, Any]:
    return _plan(
        run_id=GPU_RUN_ID,
        ceiling=GPU_CEILING_USD,
        spec=l40s_t006_spec(),
        scope="path_c_architecture_reinjection_prefix_cache",
        extra={
            "sequence_lengths": list(SEQUENCE_LENGTHS),
            "intervention_batching": False,
            "prefix_cache_adoption_requires_exact": True,
            "no_sealed_dataset": True,
            "no_H1_H3_hypothesis_tests": True,
            "no_T007": True,
        },
    )


def gpu_t006_cont_cost_plan() -> dict[str, Any]:
    return _plan(
        run_id=GPU_RUN_ID_CONT,
        ceiling=GPU_CONT_CEILING_USD,
        spec=l40s_t006_cont_spec(),
        scope="path_c_architecture_reinjection_prefix_cache_cont",
        extra={
            "sequence_lengths": list(SEQUENCE_LENGTHS),
            "intervention_batching": False,
            "prefix_cache_adoption_requires_exact": True,
            "no_sealed_dataset": True,
            "no_H1_H3_hypothesis_tests": True,
            "no_T007": True,
            "continuation_after_failed_gpu_consume": True,
        },
    )


def campaign_cost_plan() -> dict[str, Any]:
    cpu = cpu_preflight_cost_plan()
    cpu_cont = _plan(
        run_id=CPU_PREFLIGHT_RUN_ID_CONT,
        ceiling=CPU_PREFLIGHT_CEILING_USD,
        spec=cpu_preflight_spec(),
        scope="cpu_preflight_continuation_after_first_consume",
    )
    gpu = gpu_t006_cost_plan()
    # Worst-case ledger if both CPU rows plus GPU are consumed (still ≤ $3).
    total = (
        float(cpu["estimate_usd"])
        + float(cpu_cont["estimate_usd"])
        + float(gpu["estimate_usd"])
    )
    return {
        "task_id": TASK_ID,
        "campaign_ceiling_usd": CAMPAIGN_CEILING_USD,
        "cpu_preflight": cpu,
        "cpu_preflight_cont": cpu_cont,
        "gpu": gpu,
        "combined_estimate_usd": total,
        "within_campaign_ceiling": total <= CAMPAIGN_CEILING_USD + 1e-9,
        "ledger_note": (
            "Authorization ledger consumption is not Modal billed expenditure."
        ),
        "ok": (
            bool(cpu["within_ceiling"])
            and bool(cpu_cont["within_ceiling"])
            and bool(gpu["within_ceiling"])
            and total <= CAMPAIGN_CEILING_USD + 1e-9
        ),
    }
