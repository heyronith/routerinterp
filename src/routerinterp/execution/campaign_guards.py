"""Campaign budget guards: R3 holdback, smoke reserve, recovery binding."""

from __future__ import annotations

from dataclasses import dataclass

from routerinterp.execution.lifecycle import PreflightError

# Conservative holdback for the R3 platform-vs-ledger discrepancy observed in
# T005-B-R3 (platform ~$1.93 vs ledger $1.4533104 → delta $0.4766896).
R3_PLATFORM_OVERAGE_HOLDBACK_USD = 0.4766896

# Untouched smoke reserve required by the campaign ledger policy.
SMOKE_RESERVE_USD = 4.0

# Historical authorized campaign ceiling (preserved ledger / prior auths).
DEFAULT_CAMPAIGN_CAP_USD = 15.0

# Proposed revised campaign ceiling for recovery planning (user-agreed).
# Does not authorize spend; production authorizations remain explicit.
PROPOSED_REVISED_CAMPAIGN_CAP_USD = 18.0


@dataclass(frozen=True)
class BudgetDecision:
    campaign_cap_usd: float
    campaign_consumed_usd: float
    holdback_usd: float
    smoke_reserve_usd: float
    requested_usd: float
    available_for_recovery_usd: float
    remaining_after_request_usd: float

    @property
    def allowed(self) -> bool:
        return self.requested_usd <= self.available_for_recovery_usd + 1e-12


def evaluate_recovery_budget(
    *,
    campaign_consumed_usd: float,
    requested_usd: float,
    campaign_cap_usd: float = DEFAULT_CAMPAIGN_CAP_USD,
    holdback_usd: float = R3_PLATFORM_OVERAGE_HOLDBACK_USD,
    smoke_reserve_usd: float = SMOKE_RESERVE_USD,
) -> BudgetDecision:
    """Compute whether ``requested_usd`` fits under cap after holdback + smoke."""
    if requested_usd < 0:
        raise PreflightError("requested budget must be non-negative")
    remaining = campaign_cap_usd - campaign_consumed_usd
    available = remaining - holdback_usd - smoke_reserve_usd
    return BudgetDecision(
        campaign_cap_usd=campaign_cap_usd,
        campaign_consumed_usd=campaign_consumed_usd,
        holdback_usd=holdback_usd,
        smoke_reserve_usd=smoke_reserve_usd,
        requested_usd=requested_usd,
        available_for_recovery_usd=available,
        remaining_after_request_usd=available - requested_usd,
    )


def assert_recovery_budget(
    *,
    campaign_consumed_usd: float,
    requested_usd: float,
    campaign_cap_usd: float = DEFAULT_CAMPAIGN_CAP_USD,
    holdback_usd: float = R3_PLATFORM_OVERAGE_HOLDBACK_USD,
    smoke_reserve_usd: float = SMOKE_RESERVE_USD,
    label: str = "recovery",
) -> BudgetDecision:
    decision = evaluate_recovery_budget(
        campaign_consumed_usd=campaign_consumed_usd,
        requested_usd=requested_usd,
        campaign_cap_usd=campaign_cap_usd,
        holdback_usd=holdback_usd,
        smoke_reserve_usd=smoke_reserve_usd,
    )
    if not decision.allowed:
        raise PreflightError(
            f"{label} budget ${requested_usd:.6f} rejected: available for recovery "
            f"${decision.available_for_recovery_usd:.6f} after campaign consumed "
            f"${campaign_consumed_usd:.6f}, holdback ${holdback_usd:.6f}, and "
            f"smoke reserve ${smoke_reserve_usd:.6f} under cap "
            f"${campaign_cap_usd:.6f}"
        )
    return decision


def assert_smoke_reserve_intact(
    *,
    campaign_consumed_usd: float,
    pending_usd: float = 0.0,
    campaign_cap_usd: float = DEFAULT_CAMPAIGN_CAP_USD,
    holdback_usd: float = R3_PLATFORM_OVERAGE_HOLDBACK_USD,
    smoke_reserve_usd: float = SMOKE_RESERVE_USD,
) -> None:
    """Reject spends that would invade the protected smoke reserve."""
    remaining_after = (
        campaign_cap_usd - campaign_consumed_usd - pending_usd - holdback_usd
    )
    if remaining_after + 1e-12 < smoke_reserve_usd:
        raise PreflightError(
            f"smoke reserve ${smoke_reserve_usd:.6f} would be invaded "
            f"(remaining after spend/holdback ${remaining_after:.6f})"
        )


def assert_recovery_authorization_bound(
    *,
    campaign_consumed_usd: float,
    recovery_usd: float,
    campaign_cap_usd: float,
    holdback_usd: float = R3_PLATFORM_OVERAGE_HOLDBACK_USD,
    smoke_reserve_usd: float = SMOKE_RESERVE_USD,
) -> BudgetDecision:
    """Bind the recovery cost plan to the campaign ledger boundary (pre-remote)."""
    return assert_recovery_budget(
        campaign_consumed_usd=campaign_consumed_usd,
        requested_usd=recovery_usd,
        campaign_cap_usd=campaign_cap_usd,
        holdback_usd=holdback_usd,
        smoke_reserve_usd=smoke_reserve_usd,
        label="environment recovery",
    )
