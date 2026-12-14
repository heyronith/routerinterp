"""Local Modal billing / storage reconciliation for T005-B recovery preflight.

Uses authoritative ``configs/compute.toml`` rates. Does not contact Modal.
"""

from __future__ import annotations

from typing import Any

from routerinterp.execution.budget import load_compute_config
from routerinterp.models.bounded_compile import (
    AGREED_RECOVERY_AUTHORIZATION_USD,
    recovery_cost_plan,
)
from routerinterp.models.estimate import CHECKPOINT_GIB, VOLUME_STORAGE_GIB_MONTHS

# Ledger snapshots (application authorization envelopes — not Modal billed spend).
# Post-R3 (before R4 consume): used by historical R4-A preflight helpers/tests.
LEDGER_CONSUMED_USD_POST_R3 = 8.7968414
# Post-R4: includes T005-B-image-build-R4 authorization $4.25055 at launch.
# Platform metered for that app was ≈ $0.00001152 — do not equate to ledger.
LEDGER_CONSUMED_USD_POST_R4 = 13.0473914
LEDGER_CONSUMED_USD = LEDGER_CONSUMED_USD_POST_R4
R3_HOLDBACK_USD = 0.4766896
SMOKE_RESERVE_USD = 4.0
# $15 is historical/outdated for remaining-budget math; ceiling is $18.
PRIOR_CAMPAIGN_CAP_USD = 15.0
PREPARED_CAMPAIGN_CAP_USD = 18.0
PROPOSED_CAMPAIGN_CAP_USD = PREPARED_CAMPAIGN_CAP_USD
R4_AUTHORIZATION_CONSUMED_USD = 4.25055
R4_PLATFORM_METERED_USD = 0.00001152

# Planning slice for artifacts volume alongside the checkpoint models volume.
ARTIFACTS_STORAGE_GIB_PLANNING = 5.0


def billing_reconciliation() -> dict[str, Any]:
    """Reconcile compute.toml Modal rates and ongoing checkpoint storage costs."""
    pricing = load_compute_config()["pricing"]
    cpu = float(pricing["cpu_usd_per_core_per_sec"])
    mem = float(pricing["memory_usd_per_gib_per_sec"])
    vol_month = float(pricing["volume_usd_per_gib_per_month"])
    egress = float(pricing["network_egress_usd_per_gib"])
    h100 = float(pricing["gpu_usd_per_sec"]["H100"])

    checkpoint_monthly = CHECKPOINT_GIB * vol_month
    # Volume-create authorization used storage_gib_months=20 as the planning
    # envelope (not necessarily instantaneous footprint).
    authorized_volume_monthly = VOLUME_STORAGE_GIB_MONTHS * vol_month
    artifacts_monthly = ARTIFACTS_STORAGE_GIB_PLANNING * vol_month
    ongoing_monthly = checkpoint_monthly + artifacts_monthly
    ongoing_daily = ongoing_monthly / 30.0

    plan = recovery_cost_plan()
    remaining_15 = PRIOR_CAMPAIGN_CAP_USD - LEDGER_CONSUMED_USD
    available_15 = remaining_15 - R3_HOLDBACK_USD - SMOKE_RESERVE_USD
    remaining_18 = PREPARED_CAMPAIGN_CAP_USD - LEDGER_CONSUMED_USD
    available_18 = remaining_18 - R3_HOLDBACK_USD - SMOKE_RESERVE_USD

    return {
        "pricing": {
            "retrieved_date": pricing.get("retrieved_date"),
            "source_url": pricing.get("source_url"),
            "cpu_usd_per_core_per_sec": cpu,
            "memory_usd_per_gib_per_sec": mem,
            "volume_usd_per_gib_per_month": vol_month,
            "network_egress_usd_per_gib": egress,
            "gpu_h100_usd_per_sec": h100,
            "note": (
                "Application-side rates from configs/compute.toml "
                "(re-verified 2026-12-13 against https://modal.com/pricing). "
                "Not Modal billing caps."
            ),
        },
        "ledger": {
            "consumed_usd": LEDGER_CONSUMED_USD,
            "consumed_usd_post_r3": LEDGER_CONSUMED_USD_POST_R3,
            "consumed_usd_post_r4": LEDGER_CONSUMED_USD_POST_R4,
            "r4_authorization_consumed_usd": R4_AUTHORIZATION_CONSUMED_USD,
            "r4_platform_metered_usd": R4_PLATFORM_METERED_USD,
            "r3_holdback_usd": R3_HOLDBACK_USD,
            "smoke_reserve_usd": SMOKE_RESERVE_USD,
            "smoke_untouched": True,
            "note": (
                "consumed_usd is the live application ledger total. "
                "R4 authorization ($4.25055) ≠ R4 platform metered (~$1.15e-5). "
                "Campaign ceiling is $18 (not $15)."
            ),
        },
        "campaign_ceiling_usd": PREPARED_CAMPAIGN_CAP_USD,
        "ongoing_storage": {
            "checkpoint_gib_approx": CHECKPOINT_GIB,
            "artifacts_gib_planning": ARTIFACTS_STORAGE_GIB_PLANNING,
            "volume_usd_per_gib_per_month": vol_month,
            "checkpoint_usd_per_month": checkpoint_monthly,
            "artifacts_usd_per_month": artifacts_monthly,
            "combined_usd_per_month": ongoing_monthly,
            "combined_usd_per_day": ongoing_daily,
            "authorized_volume_create_storage_gib_months": VOLUME_STORAGE_GIB_MONTHS,
            "authorized_volume_create_usd_per_month_envelope": (
                authorized_volume_monthly
            ),
            "note": (
                "Checkpoint (~17 GiB) and artifacts remain on Modal volumes and "
                "accrue storage charges continuously until deleted. Recovery "
                "authorization does not include deleting volumes."
            ),
        },
        "recovery": {
            "agreed_authorization_usd": AGREED_RECOVERY_AUTHORIZATION_USD,
            "rate_corrected_plan_total_usd": plan.total_usd,
            "authorization_binds_to_agreed": True,
        },
        "campaign": {
            "prior_cap_usd": PRIOR_CAMPAIGN_CAP_USD,
            "prepared_revised_cap_usd": PREPARED_CAMPAIGN_CAP_USD,
            "available_under_15_after_holdback_smoke_usd": available_15,
            "available_under_18_after_holdback_smoke_usd": available_18,
            "recovery_fits_under_15": available_15 + 1e-12
            >= AGREED_RECOVERY_AUTHORIZATION_USD,
            "recovery_fits_under_18": available_18 + 1e-12
            >= AGREED_RECOVERY_AUTHORIZATION_USD,
        },
        # Independent dual-workspace roll-up (append-only; do not rewrite history).
        "workspaces": {
            "historical": {
                "workspace_id": "historical",
                "account_role": "historical",
                "campaign": "T005-B",
                "ledger_consumed_usd": LEDGER_CONSUMED_USD,
                "campaign_ceiling_usd": PREPARED_CAMPAIGN_CAP_USD,
                "execution_records_root": "execution_records/t005b",
                "note": (
                    "T005-B FA3 path discontinued; ledger and records preserved"
                ),
            },
            "ronithworks": {
                "workspace_id": "ronithworks",
                "account_role": "primary",
                "campaign": "T005-S0 / T005-S1",
                "ledger_consumed_usd": 4.0593282,
                "campaign_ceiling_usd": 5.0,
                "execution_records_root": "execution_records/t005s1",
                "authorizations_status": "active",
                "note": (
                    "Primary workspace for PyTorch/L40S path; T005-S1 executed "
                    "under user-approved $5 campaign (application ledger)"
                ),
            },
        },
        "no_remote_contact": True,
    }
