"""Launch-preparation findings matrix. Scientific execution remains unexecuted."""

from __future__ import annotations

from typing import Any

from routerinterp.representations.ipr03_a.identity import canonical_invocations
from routerinterp.representations.ipr03_a.records import historical_record_corrections
from routerinterp.representations.ipr03_a.spec import (
    EXECUTION_COMMAND,
    PAID_EXECUTION_AUTHORIZED,
    SPECIAL_TOKEN_POLICY_LOCK,
)


def launch_prep_findings_matrix() -> dict[str, Any]:
    records = historical_record_corrections()
    rows = [
        {
            "id": "L1",
            "finding": (
                "Fix GPU token placement and enforce the original BOS/no-EOS "
                "tokenization policy. Reuse validated Path-C input handling "
                "and inference-mode execution."
            ),
            "implementation": "complete_pending_audit",
            "special_token_policy": SPECIAL_TOKEN_POLICY_LOCK,
            "token_policy": "last_story_token",
        },
        {
            "id": "L2",
            "finding": (
                "Verify actual GPU-realized norm matching and identical "
                "treatment perturbations in B and C."
            ),
            "implementation": "complete_pending_audit",
            "matching_source": "gpu_realized_pre_post_tensors",
        },
        {
            "id": "L3",
            "finding": (
                "Complete H1 topic-level TVD comparisons and natural "
                "correspondence against matched control families."
            ),
            "implementation": "complete_pending_audit",
        },
        {
            "id": "L4",
            "finding": (
                "Preserve raw scientific measurements incrementally, including "
                "partial results from interrupted invocations."
            ),
            "implementation": "complete_pending_audit",
        },
        {
            "id": "L5",
            "finding": (
                "Enforce clean committed provenance, authenticated directions, "
                "six unique sequential invocation identities and a shared "
                "cumulative ledger."
            ),
            "implementation": "complete_pending_audit",
            "invocation_ids": [
                row["invocation_id"] for row in canonical_invocations()
            ],
        },
        {
            "id": "L6",
            "finding": (
                "Correct the historical record: the independent reviewer "
                "approved a conditional recovery; research leadership "
                "subsequently suspended it."
            ),
            "implementation": "complete_pending_audit",
            "recovery": records["conditional_recovery_history"]["adjudication"],
        },
        {
            "id": "L7",
            "finding": (
                "Verify the complete production call path using existing "
                "infrastructure and CPU tests."
            ),
            "implementation": "complete_pending_audit",
            "execution_command": EXECUTION_COMMAND,
        },
    ]
    return {
        "ok": True,
        "task": "T013-T016-final-launch-preparation",
        "paid_execution_authorized": PAID_EXECUTION_AUTHORIZED,
        "scientific_execution": "unexecuted",
        "sealed_test_accessed": False,
        "rows": rows,
        "stop": (
            "Launch preparation remains archived. Authorized exploratory "
            "execution proceeds only after green CI at the launch SHA."
        ),
    }
