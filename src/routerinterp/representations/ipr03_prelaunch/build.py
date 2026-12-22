"""Build the IPR-03 pre-launch evidence package from committed inputs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from routerinterp.datasets.sample import canonical_jsonl_hash
from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_prelaunch.campaign import (
    campaign_plan,
    run_campaign_dry_run,
)
from routerinterp.representations.ipr03_prelaunch.claims import claim_report
from routerinterp.representations.ipr03_prelaunch.controls import (
    build_control_ensembles,
    write_control_artifacts,
)
from routerinterp.representations.ipr03_prelaunch.locks import (
    build_artifact_lock_amendment,
    build_methodology_amendment,
)
from routerinterp.representations.ipr03_prelaunch.natural import (
    discovery_records_for_matching,
    last_token_category_table,
    length_sensitivity_for_pairs,
    load_validation_rows,
    natural_contrast_tables,
    validation_evaluation_plan,
)
from routerinterp.representations.ipr03_prelaunch.provenance import (
    extraction_session_audit,
)
from routerinterp.representations.ipr03_prelaunch.runtime import (
    proposed_ceiling,
    runtime_assessment,
)
from routerinterp.representations.ipr03_prelaunch.spec import (
    BASELINE,
    CANONICAL_MANIFEST_SHA256,
    ENGINEERING_DOSE_GRID,
    ENGINEERING_FORWARDS,
    ENGINEERING_PACKS,
    F9_LEXICAL_SPECIFICITY,
    MINIMUM_ENGINEERING_DOSE,
    REALIZED_COSINE_MIN,
    REALIZED_NORM_RATIO_MIN,
)
from routerinterp.representations.ipr03_r2.fn2_ops import natural_contrast_matching
from routerinterp.representations.ipr03_r4.natural_contrasts import NATURAL_PAIRS
from routerinterp.representations.ipr03_r5.canonical_directions import (
    verify_canonical_directions,
)

OUT = Path("execution_records/ipr_03_prelaunch")
TOKENIZER = Path(
    "/Users/ronny/.cache/huggingface/hub/"
    "models--IFM--LoopedLM-P1-moe-huginn-500b/snapshots/"
    "f1321d5272a11348d5093ad7ab1d310eb9de2e11/tokenizer/tokenizer.json"
)
DEVELOPMENT_HASH = "61d0e0e0a40914ef4faa18cfa042866ea05880344739c35dcdb5e4d9067f22a1"


def _write(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(payload, str):
        path.write_text(payload, encoding="utf-8")
    else:
        path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _validation_last_tokens(development_path: Path) -> dict[str, Any]:
    rows_for_hash = []
    with Path(development_path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if row.get("partition") == "test":
                    raise PreflightError("sealed test partition refused")
                rows_for_hash.append(row)
    if canonical_jsonl_hash(rows_for_hash) != DEVELOPMENT_HASH:
        raise PreflightError("development records hash differs from the pinned hash")
    from tokenizers import Tokenizer

    if not TOKENIZER.is_file():
        raise PreflightError("pinned tokenizer is not available locally")
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    rows = []
    topics = set()
    for record in load_validation_rows(development_path):
        text = str(record.get("raw_text") or record.get("text") or "")
        encoded = tokenizer.encode(text, add_special_tokens=False).ids
        token_ids = [0, *[int(x) for x in encoded]]
        rows.append(
            {
                "category": str(record.get("research_category") or "").lower(),
                "last_token_identity": f"id:{token_ids[-1]}",
            }
        )
        topics.add(str(record.get("topic_or_scenario_family") or ""))
    if len(rows) != 280:
        raise PreflightError(f"validation row count {len(rows)} != 280")
    return {
        "n_records": len(rows),
        "topics": sorted(topics),
        "table": last_token_category_table(rows),
        "tokenizer_revision": "f1321d5272a11348d5093ad7ab1d310eb9de2e11",
        "token_policy": "bos_no_eos",
        "sealed_test_accessed": False,
    }


def build_package(
    *,
    development_records: Path,
    root: Path | None = None,
) -> dict[str, Any]:
    root = Path(root or repo_root())
    out = root / OUT
    out.mkdir(parents=True, exist_ok=True)

    canonical = verify_canonical_directions(root)
    acceptance = {
        "accepted": True,
        "accepted_by": "principal_scientist",
        "artifact_set": "canonical R5.9 direction artifacts",
        "baseline": BASELINE,
        "canonical_manifest_sha256": CANONICAL_MANIFEST_SHA256,
        "canonical_verification": canonical,
        "historical_r5_9_seal_rewritten": False,
        "canonical_manifest_rewritten": False,
        "directions_regenerated": False,
        "load_requires_exact_hash": True,
    }
    _write(out / "canonical_acceptance.json", acceptance)

    claims = claim_report(root)
    _write(out / "claim_report.json", claims)
    provenance = extraction_session_audit(root)
    _write(out / "extraction_session_provenance.json", provenance)

    built = build_control_ensembles()
    control_manifest = write_control_artifacts(out / "controls", built)
    _write(out / "control_ensembles.json", built["ensembles"])

    natural = natural_contrast_tables()
    records, token_ids = discovery_records_for_matching()
    length_reports = {}
    discovery_token_rows = []
    ordered_tokens = [token_ids[record["record_id"]] for record in records]
    for record, tokens in zip(records, ordered_tokens, strict=True):
        discovery_token_rows.append(
            {
                "category": str(record["research_category"]).lower(),
                "last_token_identity": f"id:{int(tokens[-1])}",
            }
        )
    for positive, negative in NATURAL_PAIRS:
        matching = natural_contrast_matching(
            records,
            positive_category=positive,
            negative_category=negative,
            tokenizer_ids_by_record=token_ids,
        )
        length_reports[f"{positive}_versus_{negative}"] = length_sensitivity_for_pairs(
            matching["pairs"], records
        )
    natural["length_sensitivity"] = length_reports
    natural["last_token_by_category"] = {
        "discovery": last_token_category_table(discovery_token_rows),
        "validation": _validation_last_tokens(development_records),
    }
    _write(out / "natural_contrast_matching.json", natural)

    discovery_topics = sorted({str(record["topic"]) for record in records})
    validation = validation_evaluation_plan(
        natural["last_token_by_category"]["validation"]["topics"],
        discovery_topics=discovery_topics,
    )
    _write(out / "validation_evaluation_plan.json", validation)

    methodology = build_methodology_amendment(control_manifest=control_manifest)
    _write(out / "methodology_lock_amendment.json", methodology)
    artifact_lock = build_artifact_lock_amendment(
        methodology_lock_sha256=methodology["lock_sha256"],
        control_manifest_sha256=control_manifest["manifest_sha256"],
    )
    _write(out / "artifact_lock_amendment.json", artifact_lock)

    runtime = runtime_assessment()
    _write(out / "runtime_assessment.json", runtime)
    plan = campaign_plan()
    dry = run_campaign_dry_run(out / "campaign")
    _write(out / "campaign_plan.json", plan)

    re_usd = float(runtime["reextraction"]["projected_usd"])
    gpu_usd = float(runtime["gpu_engineering"]["projected_usd"])
    re_ceiling = proposed_ceiling(re_usd)
    gpu_ceiling = proposed_ceiling(gpu_usd)
    budget = {
        "paid_execution_authorized": False,
        "preparation_expenditure_usd": 0.0,
        "stages": {
            "routing_reextraction": {
                "projected_usd": re_usd,
                "proposed_ceiling_usd": re_ceiling,
            },
            "integrated_routing_and_natural_contrasts": {
                "projected_usd": 0.0,
                "proposed_ceiling_usd": 0.0,
            },
            "pretrained_p2_engineering_validation": {
                "projected_usd": gpu_usd,
                "proposed_ceiling_usd": gpu_ceiling,
            },
            "f1_f4_evidence_assembly": {
                "projected_usd": 0.0,
                "proposed_ceiling_usd": 0.0,
            },
        },
        "cumulative_proposed_ceiling_usd": round(re_ceiling + gpu_ceiling, 2),
        "outstanding_benchmark_usd": 0.0,
        "note": "Ceilings are proposals and do not authorize expenditure.",
    }
    _write(out / "budget.json", budget)

    f4 = {
        "dose_grid": list(ENGINEERING_DOSE_GRID),
        "minimum_engineering_dose": MINIMUM_ENGINEERING_DOSE,
        "realized_norm_ratio_min": REALIZED_NORM_RATIO_MIN,
        "realized_cosine_min": REALIZED_COSINE_MIN,
        "n_prompts": 8,
        "n_isotropic_controls": 32,
        "n_packs": ENGINEERING_PACKS,
        "n_condition_forwards": ENGINEERING_FORWARDS,
        "prompt_independence": "evaluation prompts disjoint from direction estimation",
        "realized_norm_matching": True,
        "reinjection_survival_required": True,
        "clamp_and_replay_fidelity_required": True,
        "prompt_clustered_inference": "paired prompt Student-t; lower bound > 0",
        "preserve_rejected_realizations": True,
        "retrospective_dose_increase": False,
        "pretrained_gates_evaluated": False,
        "status": "prepared_pending_authorized_execution",
    }
    _write(out / "f4_execution_preparation.json", f4)

    matrix = {
        "ipr03_cleared": False,
        "t013_started": False,
        "f1": {
            "status": "representation_evidence_assembled",
            "lexical_specificity": F9_LEXICAL_SPECIFICITY,
            "joint_ac12_applied": True,
            "units_recomputed": False,
        },
        "f2": {
            "status": "discriminant_units_retained",
            "units_recomputed": False,
            "source_labelled_claims": True,
        },
        "f3": {
            "status": "methodology_and_controls_implemented",
            "empirical_intervention_results": "not_executed",
            "natural_routing_differences": "pending_remaining_600_traces",
            "validation_generalization": "prepared_for_t013",
        },
        "f4": {
            "status": "execution_prepared",
            "pretrained_gates": "not_evaluated",
        },
    }
    _write(out / "acceptance_matrix.json", matrix)

    deadlines = {
        "before_any_phase4_paid_run": ["F8"],
        "before_t013": ["F1", "F2", "F3", "F6", "F7(i)", "F7(ii)", "F7(iii)", "F9"],
        "before_t013_execution": ["F4"],
        "later": {
            "F5(a)": "T014/T015",
            "F5(b)": "T016 lock",
            "F5(c)": "T017 lock",
            "F5(d)": "T014",
            "F7(iv)": "T017 lock",
            "F10": "advisory",
            "F11": "advisory",
            "F12": "advisory",
            "F13": "advisory",
        },
        "f6_labels": {
            "adjusted_association": "not evaluated (computational failure)",
            "discriminant_pattern_distinctness": "not evaluated (uninformative metric)",
        },
        "f7_iii": "execution_records/ipr_03_r1/qualitative_findings_archive.json",
        "f9": "execution_records/ipr_03_r1/audit_dispositions.json",
    }
    _write(out / "deadline_register.json", deadlines)

    report = f"""# IPR-03 final integrated pre-execution preparation

Baseline: `{BASELINE}`

The principal scientist accepted the canonical R5.9 direction artifacts.
Manifest SHA-256: `{CANONICAL_MANIFEST_SHA256}`.
The sealed canonical files and the historical R5.9 evidence were not rewritten.
Later stages load those files by exact hash and do not regenerate directions.

## Representation claims

The joint AC1.2 rule is residualized-direction CI lower bound > 0.5 and
permutation p ≤ 0.05. The stored `meets_ac12_ci_rule` flag is CI-only.
At selected iteration 0, `relaxation_versus_fear` meets the CI flag and does
not meet the joint rule (p = 0.0547). No statistical unit was recomputed.

{F9_LEXICAL_SPECIFICITY} for desperation versus other affect, relaxation
versus other affect, and relaxation versus calmness. Claims use source-labelled
construct terminology. Established affect specificity is not claimed.

Cached residualizer permutation inference is accepted because the nuisance fit
is label-independent and training-fold-only, and each permutation re-estimates
the label-dependent direction. The conditional exchangeability assumption is
recorded in the methodology amendment.

## Session provenance

T011-R2 independently re-extracted calmness, desperation, frustration and
relaxation. Anxiety, fear and neutral have no independent re-extraction evidence.

## F3

Isotropic, covariance-shaped, non-affective semantic and frozen lexical
ensembles are archived with at least 32 directions each. Semantic topic pairs
were selected before routing inspection. Magnitude inference aggregates prompts
within topics, uses paired topic-clustered intervals and Holm adjustment, and
treats equivalence as an interval contained in the registered bounds. Pattern
inference uses baseline-centered signed shifts and signed cosine correspondence
without the unregistered 0.9 and 0.05 thresholds.

Discovery natural contrasts are matched on topic and last-token identity.
Routing differences for the remaining contrasts await the 600-record extraction.
Held-out validation evaluation is prepared for T013 and was not executed.

## F4

The engineering dose grid remains 0.25, 1.125 and 2.0. The minimum engineering
dose is pre-registered as 0.25. Realization thresholds remain 0.95. Pretrained
P2-F1 and P2-F2 gates were not executed.

## Execution

Paid execution remains unauthorized. T013 was not started. The sealed test
partition was not accessed. The reviewed lock can be tagged after independent
audit and before any T013 forward pass. This task does not create that tag.

Proposed cumulative ceiling: ${budget["cumulative_proposed_ceiling_usd"]:.2f}.
"""
    _write(out / "REPORT.md", report)
    _write(
        out / "RECOVERY.md",
        """# Campaign recovery

1. Do not launch a stage unless the owner has authorized that stage's expenditure.
2. On any exception, write a failure artifact and stop the transition.
3. Resume re-extraction only after verifying existing traces and activation hashes.
4. Recover a trace written before its manifest entry only after hash verification.
5. Resume GPU engineering only from chunk checkpoints whose hashes match.
6. Do not increase the engineering dose after a failed realization gate.
7. Do not regenerate canonical directions.
8. Reconcile billed cost and disable authorization at closeout.
""",
    )
    summary = {
        "ok": True,
        "baseline": BASELINE,
        "methodology_amendment_sha256": methodology["lock_sha256"],
        "artifact_lock_amendment_sha256": artifact_lock["lock_sha256"],
        "control_manifest_sha256": control_manifest["manifest_sha256"],
        "campaign_launch_refused": bool(dry.get("launch_refused")),
        "budget": budget,
        "claims_ok": claims["ok"],
        "provenance_ok": provenance["ok"],
        "controls_ok": built["ok"],
        "runtime_ok": runtime["ok"],
        "validation_ok": validation["ok"],
    }
    _write(out / "summary.json", summary)
    return summary


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--development-records", type=Path, required=True)
    args = parser.parse_args()
    summary = build_package(development_records=args.development_records)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
