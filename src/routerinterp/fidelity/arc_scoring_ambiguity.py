"""ARC-Easy scoring ambiguity resolution (T005-S2-I).

The Hub ARC-Easy shard mixes letter keys (A–E) and numeric keys (1..N) and
variable choice counts. This document locks the executable resolution used for
full paired evaluation — identical to the S2-E pilot corrections.
"""

from __future__ import annotations

from typing import Any

from routerinterp.fidelity.frozen_expert import (
    ARC_EASY_LABEL_MAP,
    order_arc_choice_keys,
)
from routerinterp.fidelity.targets import ARC_EASY_FROZEN_DELTA_PP


def arc_easy_scoring_ambiguity_resolution() -> dict[str, Any]:
    """Explicit resolution record for auditors (no silent reinterpretation)."""
    return {
        "task_id": "T005-S2-I-ARC-AMBIGUITY",
        "paper_reference": "Appendix C (arXiv 2610.23036)",
        "ambiguities": [
            {
                "id": "choice_key_alphabet",
                "detail": (
                    "Some items use letter keys A–E; others use numeric keys 1..N"
                ),
                "resolution": (
                    "order_arc_choice_keys: prefer A–E letter order when present; "
                    "else numeric 1..N; else sorted string keys"
                ),
                "api": "routerinterp.fidelity.frozen_expert.order_arc_choice_keys",
            },
            {
                "id": "variable_choice_count",
                "detail": "Choice cardinality is not fixed at 4",
                "resolution": (
                    "Score every present choice; n_full_forwards sums actual "
                    "choice counts for baseline and frozen passes"
                ),
            },
            {
                "id": "label_to_index",
                "detail": "Answer key may be letter or 1-indexed numeric",
                "resolution": (
                    "Map via ordered keys; letter via ARC_EASY_LABEL_MAP; "
                    "numeric label uses int(label)-1"
                ),
                "label_map": dict(ARC_EASY_LABEL_MAP),
            },
            {
                "id": "delta_definition",
                "detail": "Published Appendix C effect is a signed accuracy delta",
                "resolution": (
                    "delta_pp = frozen_acc_pp - baseline_acc_pp "
                    f"(published {ARC_EASY_FROZEN_DELTA_PP} pp)"
                ),
            },
            {
                "id": "paired_alignment",
                "detail": "Baseline and frozen must evaluate identical item order",
                "resolution": (
                    "Per-item paired scoring under resume key item_id; "
                    "verify_paired_item_alignment required"
                ),
            },
        ],
        "pilot_precedent": {
            "s2e_corrections_flag": "arc_numeric_and_variable_choices",
            "value": True,
        },
        "order_arc_choice_keys_smoke": order_arc_choice_keys(["C", "A", "B"]),
        "ok": True,
        "silent_reinterpretation": False,
    }
