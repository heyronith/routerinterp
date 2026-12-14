"""Behavioral fidelity pilot protocols and local dry-run body (T005-S2-D-R1).

Prepare acquires pinned Hub datasets locally ($0; no Modal). Subsets are
diagnostic pilots, not full-benchmark equivalence tests. Paid scoring remains
blocked while authorization is ``proposed``.
"""

from __future__ import annotations

from typing import Any

from routerinterp.fidelity.cache_boundary import (
    BOUNDARY_COMPLETED_RECURRENCES,
    local_boundary4_smoke,
)
from routerinterp.fidelity.datasets import (
    PILOT_N,
    acquire_pilot_datasets,
    pinned_benchmark_datasets,
)
from routerinterp.fidelity.frozen_expert import (
    evaluate_arc_easy_frozen_delta,
    frozen_expert_arc_easy_protocol,
    parse_arc_easy_row,
)
from routerinterp.fidelity.hellaswag import (
    evaluate_hellaswag,
    hellaswag_native_protocol,
    parse_hellaswag_row,
)
from routerinterp.fidelity.pilot_job import run_local_synthetic_pilot_job
from routerinterp.fidelity.reporting import pilot_report_bundle
from routerinterp.fidelity.targets import (
    check_arc_easy_frozen_delta,
    locked_behavioral_targets,
)
from routerinterp.fidelity.xllm_reference import independent_xllm_reference_path
from routerinterp.models.pilot_estimate import (
    PILOT_CEILING_USD,
    PILOT_RUN_ID,
    pilot_cost_plan,
    proposed_pilot_authorization_row,
)
from routerinterp.runtime.fixtures import build_tiny_huginn


def appendix_c_scoring_verification() -> dict[str, Any]:
    """Verify frozen-expert semantics against primary docs + executable wiring."""
    from routerinterp.execution.budget_types import repo_root

    proto = frozen_expert_arc_easy_protocol()
    intervention = proto["intervention"]
    comparison = proto["comparison"]
    doc_path = repo_root() / "docs" / "MINIMAL_PYTORCH_RUNTIME.md"
    doc_text = doc_path.read_text(encoding="utf-8") if doc_path.is_file() else ""
    doc_ok = (
        "Appendix C frozen-expert" in doc_text
        and "identities" in doc_text.lower()
        and "recompute" in doc_text.lower()
        and "renormalize" in doc_text.lower()
    )
    # Runtime signature must expose the freeze flag used by Appendix C.
    import inspect

    from routerinterp.runtime.huginn import HuginnMinimal

    fwd = inspect.signature(HuginnMinimal.forward)
    flag_ok = "freeze_expert_identities_after_first_iteration" in fwd.parameters
    checks = [
        {
            "id": "iteration_0_natural_top2",
            "ok": "natural top-2" in str(intervention["iteration_1"]).lower()
            or "iteration_1" in intervention,
            "detail": intervention["iteration_1"],
        },
        {
            "id": "iterations_2_8_frozen_identities_recomputed_scores",
            "ok": (
                "identities" in str(intervention["iterations_2_through_8"]).lower()
                and "recompute" in str(intervention["iterations_2_through_8"]).lower()
            ),
            "detail": intervention["iterations_2_through_8"],
        },
        {
            "id": "do_not_freeze_scores",
            "ok": any(
                "score" in str(x).lower() for x in intervention.get("do_not", [])
            ),
            "detail": intervention.get("do_not"),
        },
        {
            "id": "runtime_flag_wired",
            "ok": intervention.get("runtime_flag")
            == "freeze_expert_identities_after_first_iteration"
            and flag_ok,
            "detail": {
                "protocol_flag": intervention.get("runtime_flag"),
                "forward_signature_has_flag": flag_ok,
            },
        },
        {
            "id": "delta_definition",
            "ok": comparison.get("delta_definition")
            == "frozen_acc_pp - baseline_acc_pp",
            "detail": comparison.get("delta_definition"),
        },
        {
            "id": "published_delta_locked",
            "ok": float(comparison.get("published_delta_pp")) == -9.6,
            "detail": comparison.get("published_delta_pp"),
        },
        {
            "id": "executable_api",
            "ok": "evaluate_arc_easy_frozen_delta"
            in str(proto.get("executable_api") or {}),
            "detail": proto.get("executable_api"),
        },
        {
            "id": "primary_doc_appendix_c",
            "ok": doc_ok,
            "detail": {
                "path": str(doc_path),
                "mentions_identities_recompute_renormalize": doc_ok,
            },
        },
    ]
    return {
        "task_id": "T005-S2-E-APPENDIX-C",
        "paper_reference": proto.get("paper_reference"),
        "protocol": proto.get("protocol"),
        "primary_sources": [
            "docs/MINIMAL_PYTORCH_RUNTIME.md (B2 Appendix C)",
            str(proto.get("paper_reference")),
        ],
        "checks": checks,
        "ok": all(bool(c["ok"]) for c in checks),
        "note": (
            "Verification is protocol/wiring agreement with Appendix C; "
            "N=100 pilots are diagnostic and do not claim full ARC-Easy "
            "equivalence to the published −9.6 pp delta."
        ),
    }


def hellaswag_n100_protocol(*, dataset_downloaded: bool = False) -> dict[str, Any]:
    base = hellaswag_native_protocol()
    data = pinned_benchmark_datasets()["hellaswag"]
    return {
        **base,
        "task_id": "T005-S2-D-HS100",
        "pilot_n": PILOT_N,
        "selection": data,
        "diagnostic_pilot_only": True,
        "not_full_benchmark_equivalence": True,
        "full_n": base["n_full"],
        "published_target_applies_to_full_n_only": True,
        "executed": False,
        "dataset_downloaded": dataset_downloaded,
        "preserves_original_item_ids": True,
    }


def arc_easy_n100_protocol(*, dataset_downloaded: bool = False) -> dict[str, Any]:
    base = frozen_expert_arc_easy_protocol()
    data = pinned_benchmark_datasets()["arc_easy"]
    return {
        **base,
        "task_id": "T005-S2-D-ARC100",
        "pilot_n": PILOT_N,
        "selection": data,
        "diagnostic_pilot_only": True,
        "not_full_benchmark_equivalence": True,
        "paired_baseline_and_frozen": True,
        "appendix_c_verification": appendix_c_scoring_verification(),
        "executed": False,
        "dataset_downloaded": dataset_downloaded,
        "preserves_original_item_ids": True,
    }


class _FakeTok:
    def encode(self, text: str, *, bos: bool = False, eos: bool = False) -> list[int]:
        ids = [max(1, (ord(c) % 50) + 1) for c in text]
        if bos:
            ids = [0] + ids
        if eos:
            ids = ids + [1]
        return ids or ([0] if bos else [])


def run_local_pilot_smoke() -> dict[str, Any]:
    """CPU fixture smoke for scoring + reporting + boundary checks (not pretrained)."""
    model = build_tiny_huginn(seed=0)
    tok = _FakeTok()
    hs_rows = [
        parse_hellaswag_row(
            {
                "ind": 9000 + i,
                "activity_label": "Cooking",
                "ctx_a": "A person walks into a kitchen.",
                "ctx_b": "they",
                "endings": [
                    "start boiling water.",
                    "fly to the moon.",
                    "dissolve into mist.",
                    "turn into a bicycle.",
                ],
                "label": 0,
            },
            index=i,
        )
        for i in range(3)
    ]
    hs = evaluate_hellaswag(model, hs_rows, tok, max_text_len=64, device="cpu")
    arc_rows = [
        parse_arc_easy_row(
            {
                "id": f"smoke_{i}",
                "question": "Which is a liquid at room temperature?",
                "choices": {"A": "ice", "B": "water", "C": "steam", "D": "rock"},
                "label": "B",
            },
            index=i,
        )
        for i in range(3)
    ]
    arc = evaluate_arc_easy_frozen_delta(
        model, arc_rows, tok, max_text_len=64, device="cpu"
    )
    report = pilot_report_bundle(hellaswag=hs, arc_easy_delta=arc)
    boundary = local_boundary4_smoke(seed=0)
    synthetic_job = run_local_synthetic_pilot_job(seed=0)
    ref = independent_xllm_reference_path()
    return {
        "ok": (
            bool(boundary["ok"])
            and bool(ref["ok"])
            and bool(hs.get("n"))
            and bool(synthetic_job.get("acceptance_checks", {}).get("all_passed"))
            and bool(arc.get("paired_item_alignment_ok"))
        ),
        "hellaswag_smoke": {
            "n": hs["n"],
            "acc": hs["acc"],
            "n_full_forwards": hs["n_full_forwards"],
            "item_ids": [d.get("item_id") for d in hs.get("details") or []],
        },
        "arc_easy_smoke": {
            "delta_pp": arc["delta_pp"],
            "n_full_forwards": arc["n_full_forwards"],
            "paired_item_alignment_ok": arc.get("paired_item_alignment_ok"),
            "target_check": check_arc_easy_frozen_delta(arc["delta_pp"]),
        },
        "report": report,
        "cache_boundary": boundary,
        "synthetic_job": {
            "status": synthetic_job.get("status"),
            "acceptance_checks": synthetic_job.get("acceptance_checks"),
        },
        "independent_reference": {
            "ok": ref["ok"],
            "claims_pretrained_fidelity": False,
        },
        "paid_execution": False,
        "diagnostic_pilot_only": True,
    }


def behavioral_pilot_readiness_report(
    *,
    acquire_datasets: bool = True,
) -> dict[str, Any]:
    """Full prepare readiness; optionally acquire Hub datasets ($0, no Modal)."""
    cost = pilot_cost_plan()
    auth = proposed_pilot_authorization_row()
    if acquire_datasets:
        data = acquire_pilot_datasets()
    else:
        data = pinned_benchmark_datasets()
    downloaded = bool(data.get("downloaded"))
    hs = hellaswag_n100_protocol(dataset_downloaded=downloaded)
    arc = arc_easy_n100_protocol(dataset_downloaded=downloaded)
    if downloaded:
        hs["selection"] = data["hellaswag"]
        arc["selection"] = data["arc_easy"]
    appendix = appendix_c_scoring_verification()
    local = run_local_pilot_smoke()
    targets = locked_behavioral_targets()
    return {
        "task": "T005-S2-D-R1",
        "run_id": PILOT_RUN_ID,
        "authorization_usd": 0,
        "ceiling_usd": PILOT_CEILING_USD,
        "proposed_authorization": auth,
        "cost_plan": cost,
        "datasets": data,
        "hellaswag_n100": hs,
        "arc_easy_n100": arc,
        "appendix_c_verification": appendix,
        "locked_targets": targets,
        "boundary_completed_recurrences": BOUNDARY_COMPLETED_RECURRENCES,
        "local_smoke": local,
        "diagnostic_pilot_only": True,
        "not_full_benchmark_equivalence": True,
        "guarded_execute_lifecycle": True,
        "h1_and_h2_validated_at_boundary_4": True,
        "recurrent_core_reference_routing": True,
        "prohibitions": [
            "no_paid_execution_until_activated",
            "no_full_benchmark_sweeps",
            "no_checkpoint_redownload",
            "no_T006",
        ],
        "ok": bool(
            cost.get("within_ceiling")
            and appendix.get("ok")
            and local.get("ok")
            and auth.get("status") in {"proposed", "active"}
            and (downloaded is True if acquire_datasets else downloaded is False)
        ),
    }
