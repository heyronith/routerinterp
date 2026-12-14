"""T005-B dry-run resource envelopes and cost estimates (local only)."""

from __future__ import annotations

from typing import Any

from routerinterp.execution.budget import (
    Authorization,
    ResourceSpec,
    dry_run,
    estimate_cost,
    load_compute_config,
)
from routerinterp.models.checkpoint import build_fetch_plan, plan_as_dict
from routerinterp.models.pins import load_huginn_pins
from routerinterp.models.smoke import acceptance_criteria_dict

CHECKPOINT_GIB = 17.0

# --- Per-operation envelopes (distinct run IDs at authorization time) ---

DOWNLOAD_CPU_CORES = 8.0
DOWNLOAD_MEMORY_GIB = 16.0
DOWNLOAD_RUNTIME_SECONDS = 2400.0
DOWNLOAD_STARTUP_TIMEOUT = 300.0
DOWNLOAD_STARTUP_OVERHEAD = 120.0
DOWNLOAD_SCALEDOWN = 10.0
DOWNLOAD_NETWORK_EGRESS_GIB = 20.0
VOLUME_STORAGE_GIB_MONTHS = 20.0

SMOKE_GPU = "H100"
SMOKE_CPU_CORES = 8.0
SMOKE_MEMORY_GIB = 64.0
SMOKE_RUNTIME_SECONDS = 1800.0
SMOKE_STARTUP_TIMEOUT = 600.0
SMOKE_STARTUP_OVERHEAD = 600.0
SMOKE_SCALEDOWN = 10.0

# Image build: CPU/devel compile. Wall-clock is poorly bounded before execution.
IMAGE_CPU_CORES = 8.0
IMAGE_MEMORY_GIB = 32.0
IMAGE_RUNTIME_SECONDS = 7200.0  # 2h planning envelope; may still overrun
IMAGE_STARTUP_TIMEOUT = 600.0
IMAGE_STARTUP_OVERHEAD = 600.0
IMAGE_SCALEDOWN = 10.0

# Volume creation is nearly free; still requires an authorization row.
VOLUME_CPU_CORES = 1.0
VOLUME_MEMORY_GIB = 2.0
VOLUME_RUNTIME_SECONDS = 120.0
VOLUME_STARTUP_TIMEOUT = 60.0
VOLUME_STARTUP_OVERHEAD = 60.0
VOLUME_SCALEDOWN = 10.0

# Revised campaign ceiling prepared in T005-B-R4-A-R1 final preflight.
PROPOSED_T005B_BUDGET_USD = 18.0

IMAGE_BUILD_NOTE = (
    "Remote image build (CUDA extensions + FlashAttention 3 hopper + xLLM "
    "xllm_extension) cannot be bounded reliably before execution. Compile time "
    "depends on cold caches, FA3 hopper build, and Modal builder scheduling. "
    "The 2h CPU envelope below is a planning estimate only — not an enforceable "
    "Modal billing limit. Authorize image construction as its own run_id; "
    "escalate if overrun. Record exact installed dependency versions at build."
)


def download_resource_spec() -> ResourceSpec:
    return ResourceSpec(
        cpu_cores=DOWNLOAD_CPU_CORES,
        memory_gib=DOWNLOAD_MEMORY_GIB,
        gpu=None,
        max_runtime_seconds=DOWNLOAD_RUNTIME_SECONDS,
        startup_overhead_seconds=DOWNLOAD_STARTUP_OVERHEAD,
        scaledown_window_seconds=DOWNLOAD_SCALEDOWN,
        startup_timeout_seconds=DOWNLOAD_STARTUP_TIMEOUT,
        # Persistent storage is charged once under volume_create — do not double-count.
        storage_gib_months=0.0,
        network_egress_gib=DOWNLOAD_NETWORK_EGRESS_GIB,
        max_containers=1,
        min_containers=0,
        retries=0,
    )


def smoke_resource_spec() -> ResourceSpec:
    return ResourceSpec(
        cpu_cores=SMOKE_CPU_CORES,
        memory_gib=SMOKE_MEMORY_GIB,
        gpu=SMOKE_GPU,
        max_runtime_seconds=SMOKE_RUNTIME_SECONDS,
        startup_overhead_seconds=SMOKE_STARTUP_OVERHEAD,
        scaledown_window_seconds=SMOKE_SCALEDOWN,
        startup_timeout_seconds=SMOKE_STARTUP_TIMEOUT,
        storage_gib_months=0.0,
        network_egress_gib=0.5,
        max_containers=1,
        min_containers=0,
        retries=0,
    )


def image_build_resource_spec() -> ResourceSpec:
    return ResourceSpec(
        cpu_cores=IMAGE_CPU_CORES,
        memory_gib=IMAGE_MEMORY_GIB,
        gpu=None,
        max_runtime_seconds=IMAGE_RUNTIME_SECONDS,
        startup_overhead_seconds=IMAGE_STARTUP_OVERHEAD,
        scaledown_window_seconds=IMAGE_SCALEDOWN,
        startup_timeout_seconds=IMAGE_STARTUP_TIMEOUT,
        storage_gib_months=0.0,
        network_egress_gib=2.0,
        max_containers=1,
        min_containers=0,
        retries=0,
    )


def volume_create_resource_spec() -> ResourceSpec:
    return ResourceSpec(
        cpu_cores=VOLUME_CPU_CORES,
        memory_gib=VOLUME_MEMORY_GIB,
        gpu=None,
        max_runtime_seconds=VOLUME_RUNTIME_SECONDS,
        startup_overhead_seconds=VOLUME_STARTUP_OVERHEAD,
        scaledown_window_seconds=VOLUME_SCALEDOWN,
        startup_timeout_seconds=VOLUME_STARTUP_TIMEOUT,
        storage_gib_months=VOLUME_STORAGE_GIB_MONTHS,
        network_egress_gib=0.0,
        max_containers=1,
        min_containers=0,
        retries=0,
    )


def _estimate_dict(spec: ResourceSpec) -> dict[str, Any]:
    estimate = estimate_cost(spec)
    return {
        "resource": spec.__dict__,
        "billable_seconds": estimate.billable_seconds,
        "breakdown_usd": {
            "gpu": estimate.gpu_usd,
            "cpu": estimate.cpu_usd,
            "memory": estimate.memory_usd,
            "storage": estimate.storage_usd,
            "network": estimate.network_usd,
        },
        "total_usd": estimate.total_usd,
        "pricing_retrieved_date": estimate.pricing_retrieved_date,
        "pricing_source_url": estimate.pricing_source_url,
        "notes": estimate.notes,
    }


def t005b_cost_plan() -> dict[str, Any]:
    """Auditable dry-run plan for proposed cumulative T005-B ($15 proposal)."""
    pins = load_huginn_pins()
    plan = build_fetch_plan()
    image = _estimate_dict(image_build_resource_spec())
    volume = _estimate_dict(volume_create_resource_spec())
    download = _estimate_dict(download_resource_spec())
    smoke = _estimate_dict(smoke_resource_spec())
    sum_known = (
        float(image["total_usd"])
        + float(volume["total_usd"])
        + float(download["total_usd"])
        + float(smoke["total_usd"])
    )
    cfg = load_compute_config()
    return {
        "task": "T005-B",
        "status": "proposed_not_authorized",
        "proposed_cumulative_budget_usd": PROPOSED_T005B_BUDGET_USD,
        "proposed_budget_usd": PROPOSED_T005B_BUDGET_USD,  # alias for prior readers
        "operations": {
            "image_build": {
                **image,
                "suggested_run_id": "T005-B-image-build",
                "bound_reliable": False,
                "note": IMAGE_BUILD_NOTE,
            },
            "volume_create": {
                **volume,
                "suggested_run_id": "T005-B-volume-create",
                "bound_reliable": True,
            },
            "checkpoint_download": {
                **download,
                "suggested_run_id": "T005-B-checkpoint-download",
                "bound_reliable": True,
            },
            "gpu_smoke": {
                **smoke,
                "suggested_run_id": "T005-B-gpu-smoke",
                "bound_reliable": True,
            },
        },
        # Back-compat phase aliases used by earlier T005-A docs/tests.
        "phases": {
            "cpu_download_and_integrity": download,
            "h100_smoke_inference": smoke,
            "image_build": image,
            "volume_create": volume,
        },
        "sum_of_operation_estimates_usd": round(sum_known, 6),
        "combined_run_estimate_usd": round(sum_known, 6),
        "headroom_usd": round(PROPOSED_T005B_BUDGET_USD - sum_known, 6),
        "image_build_note": IMAGE_BUILD_NOTE,
        "checkpoint_fetch_plan": plan_as_dict(plan),
        "acceptance_criteria": acceptance_criteria_dict(pins),
        "hf_secret": {
            "modal_secret_name": plan.hf_secret_name,
            "env_var": plan.hf_token_env,
            "configurable_env": "ROUTERINTERP_HF_SECRET_NAME",
            "verify_before_execution": True,
            "never_log_token": True,
        },
        "hardware": {
            "preferred_gpu": pins.preferred_gpu,
            "require_flash_attention_3": pins.require_flash_attention_3,
            "weight_bytes": pins.weight_bytes_from_manifest,
            "checkpoint_gib_approx": CHECKPOINT_GIB,
        },
        "pricing_source": cfg["pricing"]["source_url"],
        "pricing_retrieved_date": cfg["pricing"]["retrieved_date"],
        "recommendation": (
            f"Authorize a cumulative T005-B ceiling of "
            f"${PROPOSED_T005B_BUDGET_USD:.0f} with distinct run_ids and "
            "resource envelopes for image_build, volume_create, "
            "checkpoint_download, and gpu_smoke. Image-build spend is the "
            "least reliable estimate; keep headroom and do not shrink the "
            "H100 64 GiB / 30 min smoke envelope."
        ),
    }


def dry_run_t005b(
    authorization: Authorization | None = None,
) -> dict[str, Any]:
    """Local dry-run for all planned envelopes. Never contacts Modal."""
    auth = authorization or Authorization(
        task_id="T005-B",
        run_id="local-dry-run",
        authorized_budget_usd=0.0,
        remaining_budget_usd=0.0,
        gpu_authorized=False,
    )
    return {
        "plan": t005b_cost_plan(),
        "image_build_dry_run": dry_run(auth, image_build_resource_spec()),
        "volume_create_dry_run": dry_run(auth, volume_create_resource_spec()),
        "download_dry_run": dry_run(auth, download_resource_spec()),
        "smoke_dry_run": dry_run(auth, smoke_resource_spec()),
    }
