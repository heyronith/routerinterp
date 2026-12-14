"""Minimal PyTorch Modal execution plan (T005-M-R3) — planning only.

Checkpoint acquisition + bounded L40S smoke. **Does not launch** jobs.
"""

from __future__ import annotations

from typing import Any

from routerinterp.models.compute_cost import CostInputs, estimate_package_cost
from routerinterp.models.pins import load_huginn_pins

# Enforceable ceilings for a future authorized run (not authorization itself).
SMOKE_GPU = "L40S"
SMOKE_TIMEOUT_SECONDS = 900.0  # hard function timeout
SMOKE_STARTUP_TIMEOUT_SECONDS = 300.0
CHECKPOINT_TIMEOUT_SECONDS = 2400.0
# Cost envelope: download on CPU + short L40S forward smoke.
MAX_ESTIMATED_USD = 3.50


def build_minimal_pytorch_modal_plan() -> dict[str, Any]:
    """Return an auditable plan for future authorized execution."""
    pins = load_huginn_pins()
    # Checkpoint acquisition: CPU + egress for ~16.4 GiB weights (planning).
    download = estimate_package_cost(
        CostInputs(
            n_full_forwards=0,
            gpu=SMOKE_GPU,
            sec_per_full_forward_b1=0.5,
            startup_seconds=0.0,  # CPU acquisition — no GPU startup
            cpu_core_seconds=8.0 * 1800.0,
            memory_gib_seconds=16.0 * 1800.0,
            network_egress_gib=20.0,
            storage_gib_months=20.0,
            debug_multiplier=1.0,
        )
    )
    # Bounded L40S smoke: few full forwards + startup.
    smoke = estimate_package_cost(
        CostInputs(
            n_full_forwards=8,
            gpu=SMOKE_GPU,
            sec_per_full_forward_b1=1.0,
            startup_seconds=180.0,
            storage_gib_months=0.0,
            network_egress_gib=0.5,
            debug_multiplier=1.35,
        )
    )
    combined = download.with_debug_usd + smoke.with_debug_usd
    return {
        "status": "plan_only_not_launched",
        "runtime": "minimal_pytorch_safetensors_tokenizers",
        "gpu": SMOKE_GPU,
        "hub_id": pins.hub_id,
        "hub_revision": pins.hub_revision,
        "manifest_sha256": pins.manifest_sha256,
        "stages": [
            {
                "name": "checkpoint_acquisition",
                "description": (
                    "CPU job: snapshot_download restricted to manifest files; "
                    "verify hashes; write to volume (volume create requires "
                    "separate authorization — not in this plan execution)."
                ),
                "timeout_seconds": CHECKPOINT_TIMEOUT_SECONDS,
                "gpu": None,
                "estimated_usd_with_debug": download.with_debug_usd,
            },
            {
                "name": "l40s_bounded_smoke",
                "description": (
                    "L40S: load BF16 via meta-assign loader; B=1 short prompt "
                    "forward; record logits hash + routing sample; exit."
                ),
                "timeout_seconds": SMOKE_TIMEOUT_SECONDS,
                "startup_timeout_seconds": SMOKE_STARTUP_TIMEOUT_SECONDS,
                "gpu": SMOKE_GPU,
                "estimated_usd_with_debug": smoke.with_debug_usd,
                "enforceable_limits": {
                    "timeout_seconds": SMOKE_TIMEOUT_SECONDS,
                    "max_containers": 1,
                    "retries": 0,
                    "scaledown_window_seconds": 10,
                },
            },
        ],
        "estimated_maximum_usd": max(combined, MAX_ESTIMATED_USD),
        "planning_cap_usd": MAX_ESTIMATED_USD,
        "within_planning_cap": combined <= MAX_ESTIMATED_USD,
        "combined_estimate_usd": combined,
        "pricing_gpu_usd_per_sec_l40s": 0.000553,
        "launched": False,
        "authorization_required": True,
        "notes": [
            "T005-M-R3 prepares this plan only — smoke must not be launched here.",
            "Credits are not authorization (treat_credits_as_authorization=false).",
            "Fail closed without a valid run authorization.",
        ],
    }
