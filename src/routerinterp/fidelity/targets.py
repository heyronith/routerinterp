"""Published behavioral targets locked from primary sources (T005-S2-B).

Primary citation: arXiv 2610.23036 ("Towards Looped Models Done Right"),
Table 5 (HellaSwag) and Appendix C (frozen-identity ARC-Easy delta).
"""

from __future__ import annotations

from typing import Any

PAPER_ARXIV_ID = "2610.23036"
PAPER_TITLE = "Towards Looped Models Done Right"
XLLM_COMMIT = "755c7b3a91081fe0f83500eabd53bd2490b8b745"

# Table 5 — Huginn P8 R12^8 C8 MoE after 500B tokens; reported metric Acc.
HELLASWAG_PUBLISHED_ACC_PP = 55.10
HELLASWAG_SOURCE = (
    f"arXiv {PAPER_ARXIV_ID} Table 5 — Huginn MoE HSwag = 55.10 "
    "(Part I native protocol: val, 0-shot, metric=acc, max_text_len=256, N=10042)"
)

# Appendix C — frozen identities at iterations 2–8; ARC-Easy accuracy drop.
ARC_EASY_FROZEN_DELTA_PP = -9.6
ARC_EASY_FROZEN_SOURCE = (
    f"arXiv {PAPER_ARXIV_ID} Appendix C — freezing route identities lowers "
    "ARC-Easy by 9.6 percentage points (original minus frozen-route)"
)


def locked_behavioral_targets() -> dict[str, Any]:
    """Return verified, locked behavioral acceptance targets."""
    return {
        "task_id": "T005-S2-B-TARGETS",
        "locked": True,
        "paper": {
            "arxiv_id": PAPER_ARXIV_ID,
            "title": PAPER_TITLE,
            "xllm_commit_pin": XLLM_COMMIT,
        },
        "B1_hellaswag_val_0shot_acc": {
            "metric": "acc",
            "unit": "percentage_points",
            "published_target_pp": HELLASWAG_PUBLISHED_ACC_PP,
            "absolute_tolerance_pp": 1.0,
            "pass_rule": (
                f"abs(measured_acc_pp - {HELLASWAG_PUBLISHED_ACC_PP}) <= 1.0"
            ),
            "source": HELLASWAG_SOURCE,
            "value_status": "locked_from_primary_source",
        },
        "B2_arc_easy_frozen_expert": {
            "metric": "accuracy_delta_vs_baseline_pp",
            "unit": "percentage_points",
            "published_delta_pp": ARC_EASY_FROZEN_DELTA_PP,
            "absolute_tolerance_pp": 1.5,
            "sign_must_match_published": True,
            "pass_rule": (
                f"abs(measured_delta_pp - ({ARC_EASY_FROZEN_DELTA_PP})) <= 1.5 "
                "and sign(measured_delta_pp) == sign(published)"
            ),
            "source": ARC_EASY_FROZEN_SOURCE,
            "value_status": "locked_from_primary_source",
            "note": (
                "Delta is frozen_acc_pp - baseline_acc_pp "
                "(negative = accuracy drop under frozen identities)"
            ),
        },
    }


def check_hellaswag_target(measured_acc_pp: float) -> dict[str, Any]:
    """Evaluate a measured HellaSwag Acc against the locked target."""
    tol = 1.0
    delta = float(measured_acc_pp) - HELLASWAG_PUBLISHED_ACC_PP
    return {
        "measured_acc_pp": float(measured_acc_pp),
        "target_pp": HELLASWAG_PUBLISHED_ACC_PP,
        "abs_delta_pp": abs(delta),
        "tolerance_pp": tol,
        "pass": abs(delta) <= tol,
    }


def check_arc_easy_frozen_delta(measured_delta_pp: float) -> dict[str, Any]:
    """Evaluate a measured ARC-Easy frozen delta against the locked target."""
    tol = 1.5
    target = ARC_EASY_FROZEN_DELTA_PP
    measured = float(measured_delta_pp)
    sign_ok = (
        (measured < 0 and target < 0)
        or (measured > 0 and target > 0)
        or (measured == 0 and target == 0)
    )
    return {
        "measured_delta_pp": measured,
        "target_delta_pp": target,
        "abs_delta_pp": abs(measured - target),
        "tolerance_pp": tol,
        "sign_matches": sign_ok,
        "pass": abs(measured - target) <= tol and sign_ok,
    }
