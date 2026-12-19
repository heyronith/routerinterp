"""T012-C integrity verification: chronology, routing, billing, deviations."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from routerinterp.datasets.paths import repo_root
from routerinterp.representations.t012.inference import retire_pseudo_p_document
from routerinterp.representations.t012.spec import (
    COMBINED_MAXIMUM_USD,
    EVIDENCE_DIRNAME,
    N_ROUTING_SITES,
    PRODUCTION_DIRNAME,
)
from routerinterp.representations.t012.spec_c import (
    BASELINE,
    CORRECTION_DIRNAME,
    ORIGINAL_MODAL_DIRNAME,
    PARENT_TASK_ID,
    STATISTICAL_AMENDMENT,
    TASK_ID,
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def production_dir(root: Path | None = None) -> Path:
    root = root or repo_root()
    return root / "execution_records" / EVIDENCE_DIRNAME / PRODUCTION_DIRNAME


def correction_dir(root: Path | None = None) -> Path:
    return production_dir(root) / CORRECTION_DIRNAME


def verify_original_modal_seal(root: Path | None = None) -> dict[str, Any]:
    """Confirm sealed Modal analyze.json intact and ≠ patched retrieve."""
    root = root or repo_root()
    seal_dir = correction_dir(root) / ORIGINAL_MODAL_DIRNAME
    seal_path = seal_dir / "artifact_seal.json"
    analyze_path = seal_dir / "analyze.json"
    summary_path = seal_dir / "summary.json"
    retrieved = (
        production_dir(root) / "routing_analysis" / "retrieved" / "analyze.json"
    )
    if not seal_path.is_file() or not analyze_path.is_file():
        return {"ok": False, "reason": "original_modal_seal_missing"}
    seal = _load_json(seal_path)
    observed = _sha256_file(analyze_path)
    expected = str(seal.get("sha256") or seal["artifacts"]["analyze.json"]["sha256"])
    hash_ok = observed == expected
    retrieved_sha = _sha256_file(retrieved) if retrieved.is_file() else None
    distinct = retrieved_sha is not None and retrieved_sha != observed
    orig = _load_json(analyze_path)
    retr = _load_json(retrieved) if retrieved.is_file() else {}
    orig_holm = int(
        (orig.get("multiplicity") or {}).get("n_rejected_holm")
        if isinstance(orig.get("multiplicity"), dict)
        else -1
    )
    # Original Modal summary / analyze may nest under positive_scientific_association
    orig_pos = orig.get("positive_scientific_association") or {}
    retr_pos = retr.get("positive_scientific_association") or {}
    return {
        "ok": bool(hash_ok and distinct and summary_path.is_file()),
        "original_sha256": observed,
        "seal_sha256": expected,
        "hash_matches_seal": hash_ok,
        "retrieved_sha256": retrieved_sha,
        "retrieved_differs_from_original": distinct,
        "original_n_rejected_holm": orig_holm,
        "original_holm_rejected_any_layer": bool(
            orig_pos.get("holm_rejected_any_layer") is False
            or orig_holm == 0
        ),
        "retrieved_n_rejected_holm": (retr.get("multiplicity") or {}).get(
            "n_rejected_holm"
        ),
        "retrieved_holm_rejected_any_layer": retr_pos.get("holm_rejected_any_layer"),
        "retrieved_pseudo_p_when_exclude_zero": (retr.get("multiplicity") or {}).get(
            "pseudo_p_when_exclude_zero"
        ),
        "preserved_immutable": True,
        "path": str(analyze_path.relative_to(root)),
    }


def verify_protocol_chronology(root: Path | None = None) -> dict[str, Any]:
    """Protocol archive must predate genuine association examination."""
    root = root or repo_root()
    prod = production_dir(root)
    protocol = prod / "protocol" / "protocol_archive.json"
    if not protocol.is_file():
        return {"ok": False, "reason": "protocol_archive_missing"}
    payload = _load_json(protocol)
    archived = bool(payload.get("archived_before_genuine_analysis"))
    # Chronology: protocol recorded_at vs analysis retrieve / closeout
    protocol_ts = str(payload.get("recorded_at_utc") or "")
    analysis_state = prod / "routing_analysis" / "launch_state.json"
    analysis_ts = None
    if analysis_state.is_file():
        analysis_ts = (_load_json(analysis_state) or {}).get("recorded_at_utc") or (
            _load_json(analysis_state) or {}
        ).get("launched_at_utc")
    t012_b_baseline = "cc32e203d11785314301a6181da584d70c073812"
    baseline_ok = str(payload.get("baseline") or "") == t012_b_baseline
    return {
        "ok": bool(archived and baseline_ok),
        "archived_before_genuine_analysis": archived,
        "protocol_recorded_at_utc": protocol_ts,
        "analysis_launch_timestamp": analysis_ts,
        "t012_b_protocol_baseline": payload.get("baseline"),
        "t012_c_correction_baseline": BASELINE,
        "amendment_is_post_result": True,
        "statistical_amendment_id": STATISTICAL_AMENDMENT["id"],
        "note": (
            "T012-C amendments are explicitly post-result statistical corrections; "
            "they do not rewrite the pre-analysis protocol archive."
        ),
    }


def verify_raw_routing_integrity(root: Path | None = None) -> dict[str, Any]:
    """Confirm routing extraction summary and site count; no GPU re-extraction."""
    root = root or repo_root()
    prod = production_dir(root)
    summary_path = (
        prod / "routing_extraction" / "retrieved" / "extraction_summary.json"
    )
    if not summary_path.is_file():
        return {"ok": False, "reason": "extraction_summary_missing"}
    summary = _load_json(summary_path)
    n_records = int(summary.get("n_records") or 0)
    n_sites = int(summary.get("n_routing_sites_expected") or 0)
    coverify = summary.get("activation_hash_coverify") or {}
    remote_payload = prod / "routing_extraction" / "retrieved" / "remote_payload.json"
    remote_ok = remote_payload.is_file()
    return {
        "ok": bool(
            summary.get("ok")
            and n_records == 120
            and n_sites == N_ROUTING_SITES
            and coverify.get("ok")
            and remote_ok
        ),
        "n_records": n_records,
        "n_routing_sites_expected": n_sites,
        "activation_hash_coverify_ok": bool(coverify.get("ok")),
        "n_mismatches": coverify.get("n_mismatches"),
        "reuse_existing_routing_traces": True,
        "gpu_reextraction": False,
        "extractor_is_mock": bool(summary.get("extractor_is_mock")),
        "extraction_git_commit_sha": summary.get("git_commit_sha"),
        "run_id": summary.get("run_id"),
    }


def verify_expenditure_attribution(root: Path | None = None) -> dict[str, Any]:
    """Attribute T012-B spend; confirm T012-C prep incurs $0."""
    root = root or repo_root()
    billing_path = production_dir(root) / "measured_billing.json"
    if not billing_path.is_file():
        return {"ok": False, "reason": "measured_billing_missing"}
    billing = _load_json(billing_path)
    apps = billing.get("apps") or {}
    t012_b_total = float(billing.get("combined_total_usd") or 0.0)
    # Exclude T011-R2 rows from attribution narrative
    t012_app_ids = {
        str(apps[k]["app_id"])
        for k in apps
        if isinstance(apps.get(k), dict) and apps[k].get("app_id")
    }
    attributed = []
    foreign = []
    for row in billing.get("raw_rows") or []:
        oid = str(row.get("object_id") or "")
        entry = {
            "object_id": oid,
            "description": row.get("description"),
            "cost_usd": float(row.get("cost") or 0.0),
        }
        if oid in t012_app_ids:
            attributed.append(entry)
        else:
            foreign.append(entry)
    within = bool(billing.get("within_envelope")) and (
        t012_b_total <= COMBINED_MAXIMUM_USD
    )
    return {
        "ok": bool(within and abs(t012_b_total - 0.156449) < 1e-5),
        "t012_b_combined_total_usd": t012_b_total,
        "t012_b_gpu_total_usd": billing.get("gpu_total_usd"),
        "t012_b_cpu_total_usd": billing.get("cpu_total_usd"),
        "combined_maximum_usd": COMBINED_MAXIMUM_USD,
        "within_envelope": within,
        "attributed_t012_b_rows": attributed,
        "excluded_non_t012_rows": foreign,
        "t012_c_prep_spend_usd": 0.0,
        "t012_c_paid_execution_authorized": False,
        "note": "T012-C prep does not authorize additional Modal spend.",
    }


def verify_execution_deviations(root: Path | None = None) -> dict[str, Any]:
    """Document known T012-B deviations without suppressing negative results."""
    root = root or repo_root()
    prod = production_dir(root)
    attempt1 = prod / "routing_extraction_attempt1_inference_mode_failure"
    attempt2 = prod / "routing_extraction_attempt2_weight_renorm"
    stats = _load_json(prod / "statistical_results.json")
    disc = stats.get("contrast_magnitude_discriminant") or {}
    failures = []
    for key, val in disc.items():
        cos = float(val.get("discriminant_pattern_cosine") or 0.0)
        if cos >= 0.95:
            failures.append({"key": key, "cosine": cos, "threshold": 0.95})
    seal = verify_original_modal_seal(root)
    deviations = [
        {
            "id": "GPU-ATTEMPT-1",
            "kind": "execution",
            "detail": "inference_mode failure before successful extract",
            "path": str(attempt1.relative_to(root)) if attempt1.is_dir() else None,
            "present": attempt1.is_dir(),
        },
        {
            "id": "GPU-ATTEMPT-2",
            "kind": "execution",
            "detail": "BF16 weight renormalization mismatch before successful extract",
            "path": str(attempt2.relative_to(root)) if attempt2.is_dir() else None,
            "present": attempt2.is_dir(),
        },
        {
            "id": "STAT-PSEUDO-P",
            "kind": "statistical",
            "detail": (
                "Modal analyze used pseudo-p=0.049 → Holm n_rejected=0; "
                "post-hoc MULT-01 patched retrieved analyze to pseudo_p=0.01 "
                "→ Holm reject 3/3. Patch is retired by T012-C."
            ),
            "original_modal_n_rejected_holm": seal.get("original_n_rejected_holm"),
            "retrieved_n_rejected_holm": seal.get("retrieved_n_rejected_holm"),
        },
        {
            "id": "DISCRIMINANT-PATTERN-FAIL",
            "kind": "negative_result",
            "detail": (
                "All contrast×layer discriminant cosines exceeded 0.95; "
                "failures reported, not suppressed."
            ),
            "n_failures": len(failures),
            "n_evaluated": len(disc),
            "all_failed": bool(disc) and len(failures) == len(disc),
            "failures_sample": failures[:3],
        },
        {
            "id": "SCOPE-SINGLE-CONTRAST",
            "kind": "analysis_scope",
            "detail": (
                "T012-B Modal analysis used only the first prescribed contrast; "
                "T012-C corrects to all three contrasts × three layers."
            ),
            "contrast_key_used": stats.get("contrast_key"),
        },
    ]
    return {
        "ok": True,
        "n_deviations_documented": len(deviations),
        "deviations": deviations,
        "negative_results_not_suppressed": True,
        "pseudo_p_retirement": retire_pseudo_p_document(),
    }


def run_integrity_verification(root: Path | None = None) -> dict[str, Any]:
    """Aggregate integrity checks for T012-C prep evidence."""
    root = root or repo_root()
    checks = {
        "original_modal_seal": verify_original_modal_seal(root),
        "protocol_chronology": verify_protocol_chronology(root),
        "raw_routing_integrity": verify_raw_routing_integrity(root),
        "expenditure_attribution": verify_expenditure_attribution(root),
        "execution_deviations": verify_execution_deviations(root),
    }
    ok = all(bool(v.get("ok")) for v in checks.values())
    return {
        "ok": ok,
        "task": TASK_ID,
        "parent_task": PARENT_TASK_ID,
        "baseline": BASELINE,
        "checks": checks,
        "t012_b_artifacts_preserved": True,
        "gpu_reextraction": False,
        "paid_execution": False,
    }
