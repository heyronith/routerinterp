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

# Weight footprint from approved model.toml (~16.36 GiB) plus tokenizer headroom.
CHECKPOINT_GIB = 17.0
# Prefer CPU download+verify before allocating H100.
DOWNLOAD_CPU_CORES = 8.0
DOWNLOAD_MEMORY_GIB = 16.0
DOWNLOAD_RUNTIME_SECONDS = 2400.0  # 40 min envelope for HF snapshot + hash verify
DOWNLOAD_STARTUP_TIMEOUT = 300.0
DOWNLOAD_STARTUP_OVERHEAD = 120.0
DOWNLOAD_SCALEDOWN = 10.0
# Network egress if Modal bills outbound; HF→Modal may be free but envelope budgets it.
DOWNLOAD_NETWORK_EGRESS_GIB = 20.0
# Persistent volume: charge ~1 month × footprint for first authorized window.
VOLUME_STORAGE_GIB_MONTHS = 20.0

# H100 smoke: host RAM comfort for loader + BF16 resident weights (~16 GiB) + overhead.
SMOKE_GPU = "H100"
SMOKE_CPU_CORES = 8.0
SMOKE_MEMORY_GIB = 64.0
SMOKE_RUNTIME_SECONDS = 1800.0  # 30 min: load + short forwards + provenance
SMOKE_STARTUP_TIMEOUT = 600.0
SMOKE_STARTUP_OVERHEAD = 600.0
SMOKE_SCALEDOWN = 10.0

# Image construction is separately authorized; include planning-only estimate notes.
IMAGE_BUILD_NOTE = (
    "Remote image build (CUDA extensions + FlashAttention 3) is NOT covered by the "
    "CPU/GPU run envelopes below and requires separate authorization. First-time "
    "FA3/xLLM extension compiles can dominate early spend; plan $2–5 contingency."
)

PROPOSED_T005B_BUDGET_USD = 10.0


def download_resource_spec() -> ResourceSpec:
    return ResourceSpec(
        cpu_cores=DOWNLOAD_CPU_CORES,
        memory_gib=DOWNLOAD_MEMORY_GIB,
        gpu=None,
        max_runtime_seconds=DOWNLOAD_RUNTIME_SECONDS,
        startup_overhead_seconds=DOWNLOAD_STARTUP_OVERHEAD,
        scaledown_window_seconds=DOWNLOAD_SCALEDOWN,
        startup_timeout_seconds=DOWNLOAD_STARTUP_TIMEOUT,
        storage_gib_months=VOLUME_STORAGE_GIB_MONTHS,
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
        # Volume already provisioned / charged in the download phase.
        storage_gib_months=0.0,
        network_egress_gib=0.5,  # artifact upload headroom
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
    """Auditable dry-run plan for proposed T005-B ($10 subject to user approval)."""
    pins = load_huginn_pins()
    plan = build_fetch_plan()
    download = _estimate_dict(download_resource_spec())
    smoke = _estimate_dict(smoke_resource_spec())
    combined = float(download["total_usd"]) + float(smoke["total_usd"])
    cfg = load_compute_config()
    return {
        "task": "T005-B",
        "status": "proposed_not_authorized",
        "proposed_budget_usd": PROPOSED_T005B_BUDGET_USD,
        "combined_run_estimate_usd": round(combined, 6),
        "headroom_usd": round(PROPOSED_T005B_BUDGET_USD - combined, 6),
        "phases": {
            "cpu_download_and_integrity": download,
            "h100_smoke_inference": smoke,
        },
        "covers": [
            "GPU and CPU resources",
            "Host memory",
            "Checkpoint download and integrity verification (CPU-first)",
            "Model loading",
            "Smoke-test inference",
            "Persistent cache storage (volume gib-months in download phase)",
            "Artifact storage / small egress headroom",
            "Shutdown / scaledown window",
        ],
        "separate_authorization_required": [
            "Remote Modal image construction (CUDA/xLLM/FA3)",
            "Volume creation if routerinterp-models does not yet exist",
        ],
        "image_build_note": IMAGE_BUILD_NOTE,
        "checkpoint_fetch_plan": plan_as_dict(plan),
        "acceptance_criteria": acceptance_criteria_dict(pins),
        "hf_secret": {
            "modal_secret_name": plan.hf_secret_name,
            "env_var": plan.hf_token_env,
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
            f"Authorize up to ${PROPOSED_T005B_BUDGET_USD:.0f} for T005-B with the "
            "download + H100 envelopes above. Do not shrink the H100 host memory "
            "below 64 GiB or the runtime below 30 minutes merely to fit a lower "
            "estimate; first-load timing is unmeasured. Image build spend is extra."
        ),
    }


def dry_run_t005b(
    authorization: Authorization | None = None,
) -> dict[str, Any]:
    """Local dry-run for both planned envelopes. Never contacts Modal."""
    auth = authorization or Authorization(
        task_id="T005-B",
        run_id="local-dry-run",
        authorized_budget_usd=0.0,
        remaining_budget_usd=0.0,
        gpu_authorized=False,
    )
    return {
        "plan": t005b_cost_plan(),
        "download_dry_run": dry_run(auth, download_resource_spec()),
        "smoke_dry_run": dry_run(auth, smoke_resource_spec()),
    }
