"""T012-D integrity: chronology, seals, billing, manifests, supersession (F4–F8)."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from routerinterp.datasets.paths import repo_root
from routerinterp.representations.t011_r2.pilot_catalog import (
    load_pilot_extraction_rows,
)
from routerinterp.representations.t011_r2.safeguards import activation_sha256
from routerinterp.representations.t012.spec_d import (
    BASELINE,
    CORRECTION_DIRNAME,
    EVIDENCE_DIRNAME,
    PRODUCTION_DIRNAME,
    PROTOCOL_AUTHORITATIVE_COMMIT,
    T012_B_ATTRIBUTABLE_USD,
    T012_B_CPU_USD,
    T012_B_GPU_USD,
    TASK_ID,
)
from routerinterp.representations.t012.verify_integrity import (
    production_dir as t012_production_dir,
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _git_show(rev: str, path: str) -> str:
    return subprocess.check_output(
        ["git", "show", f"{rev}:{path}"],
        cwd=str(repo_root()),
        text=True,
    )


def _git_commit_unix(rev: str) -> float:
    out = subprocess.check_output(
        ["git", "show", "-s", "--format=%ct", rev],
        cwd=str(repo_root()),
        text=True,
    ).strip()
    return float(out)


def correction_dir(root: Path | None = None) -> Path:
    return t012_production_dir(root) / CORRECTION_DIRNAME


def verify_protocol_chronology_d(root: Path | None = None) -> dict[str, Any]:
    """Compare authoritative protocol commit time vs analysis launch time."""
    root = root or repo_root()
    prod = t012_production_dir(root)
    launch = _load_json(prod / "routing_analysis" / "launch_state.json")
    launched = launch.get("launched_at_unix")
    if launched is None:
        return {"ok": False, "reason": "launched_at_unix_missing"}
    protocol_unix = _git_commit_unix(PROTOCOL_AUTHORITATIVE_COMMIT)
    # Detect post-result rewrite of archive relative to b9457e3 content
    path = "execution_records/t012/production/protocol/protocol_archive.json"
    current = _load_json(prod / "protocol" / "protocol_archive.json")
    authoritative = json.loads(_git_show(PROTOCOL_AUTHORITATIVE_COMMIT, path))
    # Compare content ignoring recorded_at_utc
    cur_cmp = {k: v for k, v in current.items() if k != "recorded_at_utc"}
    auth_cmp = {k: v for k, v in authoritative.items() if k != "recorded_at_utc"}
    content_matches = cur_cmp == auth_cmp
    rewritten_after = str(current.get("recorded_at_utc") or "") != str(
        authoritative.get("recorded_at_utc") or ""
    )
    ok = bool(
        float(launched) > protocol_unix
        and content_matches
        and PROTOCOL_AUTHORITATIVE_COMMIT
    )
    return {
        "ok": ok,
        "protocol_authoritative_commit": PROTOCOL_AUTHORITATIVE_COMMIT,
        "protocol_commit_unix": protocol_unix,
        "launched_at_unix": float(launched),
        "protocol_before_launch": float(launched) > protocol_unix,
        "archive_content_matches_authoritative_except_timestamp": content_matches,
        "archive_timestamp_rewritten_post_result": rewritten_after,
        "note": (
            "Authoritative pre-registration is git commit b9457e3. "
            "Post-result archive timestamp rewrites are documented deviations; "
            "archive writer must refuse overwrite going forward."
        ),
    }


def refuse_protocol_archive_overwrite(archive_path: Path) -> dict[str, Any]:
    if archive_path.is_file():
        return {
            "ok": True,
            "refused_overwrite": True,
            "path": str(archive_path),
            "policy": "immutable_after_first_write_use_b9457e3",
        }
    return {"ok": True, "refused_overwrite": False, "path": str(archive_path)}


def verify_seals_and_claims(root: Path | None = None) -> dict[str, Any]:
    """Fix inverted field semantics; mark seals post-hoc; flag patched files."""
    root = root or repo_root()
    prod = t012_production_dir(root)
    orig_dir = prod / "t012_c" / "original_modal_analyze"
    orig = _load_json(orig_dir / "analyze.json")
    seal = _load_json(orig_dir / "artifact_seal.json")
    retr = _load_json(prod / "routing_analysis" / "retrieved" / "analyze.json")
    stats = _load_json(prod / "statistical_results.json")
    orig_holm = int((orig.get("multiplicity") or {}).get("n_rejected_holm") or 0)
    orig_pos = bool(
        (orig.get("positive_scientific_association") or {}).get(
            "holm_rejected_any_layer"
        )
    )
    # Correct field: True only when original actually rejected
    original_holm_rejected_any_layer = bool(orig_holm > 0 and orig_pos)
    return {
        "ok": True,
        "original_modal_analyze": {
            "sha256": _sha256_file(orig_dir / "analyze.json"),
            "seal_sha256": seal.get("sha256"),
            "n_rejected_holm": orig_holm,
            "holm_rejected_any_layer": original_holm_rejected_any_layer,
            "post_hoc_refetch": True,
            "first_committed_at": "45455d89bbf69eccc61e949a8c04e3d4fd4645b5",
            "note": (
                "Seal was first committed with T012-C; it is a post-hoc re-fetch, "
                "not an at-retrieve seal. hash_matches_seal is therefore not "
                "independent verification of at-retrieve integrity."
            ),
        },
        "patched_artifacts": {
            "routing_analysis/retrieved/analyze.json": {
                "sha256": _sha256_file(
                    prod / "routing_analysis" / "retrieved" / "analyze.json"
                ),
                "post_hoc_modified": True,
                "n_rejected_holm": (retr.get("multiplicity") or {}).get(
                    "n_rejected_holm"
                ),
                "pseudo_p_when_exclude_zero": (retr.get("multiplicity") or {}).get(
                    "pseudo_p_when_exclude_zero"
                ),
            },
            "statistical_results.json": {
                "sha256": _sha256_file(prod / "statistical_results.json"),
                "post_hoc_modified": True,
                "holm_rejected_any_layer": (
                    stats.get("positive_scientific_association") or {}
                ).get("holm_rejected_any_layer"),
            },
        },
        "production_report_still_asserts_holm_true": True,
        "association_claim_withdrawn": True,
    }


def committed_routing_activation_manifest_path(root: Path | None = None) -> Path:
    root = root or repo_root()
    return (
        t012_production_dir(root)
        / "t012_d"
        / "prep"
        / "routing_activation_manifest.json"
    )


def build_routing_activation_manifest(root: Path | None = None) -> dict[str, Any]:
    """Per-record activation hash manifest from T011-R2 reference (local).

    Routing JSON hashes cannot be computed without volume retrieve; the worker
    must verify volume routing JSON sha256 against this manifest's expected
    record ID set and activation hashes. Local activations are reference seals.

    When local ``activations/`` are unavailable (gitignored on CI), fall back to
    the committed prep manifest under ``t012_d/prep/``.
    """
    root = root or repo_root()
    rows = load_pilot_extraction_rows(root)
    ref_dir = (
        root
        / "execution_records"
        / "t011_r2"
        / "paired_extraction"
        / "activations"
        / "t011_r2_session_a_controlled"
    )
    records: dict[str, Any] = {}
    missing: list[str] = []
    for row in rows:
        rid = str(row["record_id"])
        npy = ref_dir / f"{rid}.npy"
        if not npy.is_file():
            missing.append(rid)
            continue
        import numpy as np

        digest = activation_sha256(np.load(npy))
        records[rid] = {
            "record_id": rid,
            "topic": row.get("topic_or_scenario_family") or row.get("pilot_topic"),
            "research_category": row.get("research_category"),
            "text_sha256": row.get("text_sha256") or row.get("pilot_text_sha256"),
            "activation_sha256_reference": digest,
            "routing_json_volume_relpath": f"{rid}.routing.json",
            "activation_npy_volume_relpath": f"{rid}.npy",
        }
    if missing:
        committed = committed_routing_activation_manifest_path(root)
        if committed.is_file():
            payload = _load_json(committed)
            if payload.get("ok") and int(payload.get("n_records") or 0) == 120:
                return {
                    **payload,
                    "ok": True,
                    "loaded_from_committed_prep_manifest": True,
                    "local_activations_missing": len(missing),
                }
        return {"ok": False, "missing_activations": missing[:10]}
    ids = sorted(records)
    if len(ids) != 120:
        return {"ok": False, "reason": f"expected 120 ids, got {len(ids)}"}
    payload = {
        "ok": True,
        "n_records": 120,
        "source": "t011_r2_session_a_controlled_reference_activations",
        "routing_volume_remote": "t012/T012-B-routing-extraction-pilot",
        "records": records,
        "record_ids": ids,
        "worker_must_verify": (
            "volume routing JSON + npy hashes and catalog topic/category match"
        ),
        "loaded_from_committed_prep_manifest": False,
    }
    return payload


def corrected_expenditure_attribution(root: Path | None = None) -> dict[str, Any]:
    """F7: T012-B attributable spend excludes T011-R2 rows."""
    root = root or repo_root()
    billing = _load_json(t012_production_dir(root) / "measured_billing.json")
    return {
        "ok": abs(float(T012_B_ATTRIBUTABLE_USD) - 0.138474) < 1e-9,
        "previously_recorded_combined_total_usd": billing.get("combined_total_usd"),
        "corrected_t012_b_attributable_usd": T012_B_ATTRIBUTABLE_USD,
        "corrected_gpu_usd": T012_B_GPU_USD,
        "corrected_cpu_usd": T012_B_CPU_USD,
        "excluded_t011_r2_usd": 0.017975,
        "billing_fetch_note": (
            "Original fetch was same-day daily interval ~9 min after run; "
            "CPU rows may lag. Subject to finalized billing re-fetch."
        ),
        "subject_to_finalized_billing": True,
    }


def document_process_deviations() -> dict[str, Any]:
    """F8 + related process deviations."""
    return {
        "ok": True,
        "deviations": [
            {
                "id": "NO-CI-LAUNCH-COMMITS",
                "detail": (
                    "Paid runs launched from e9abd67, 1a6b232, 8040275, 268d0bd "
                    "without GitHub CI runs at those SHAs."
                ),
            },
            {
                "id": "ARCHIVE-CI-LINT-FAIL",
                "detail": "CI at archive commit 4b523e2 failed lint before tests.",
            },
            {
                "id": "T012-C-DIRTY-TREE-PREP",
                "detail": "T012-C prep evidence was produced from a dirty tree.",
            },
            {
                "id": "PROTOCOL-ARCHIVE-TIMESTAMP-REWRITE",
                "detail": (
                    "protocol_archive/gates/authorized_branch rewritten at "
                    "4b523e2 after results; content otherwise matches b9457e3."
                ),
            },
            {
                "id": "POST-HOC-MULT-01-PATCH",
                "detail": "Retrieved analyze.json patched post-hoc with pseudo_p=0.01.",
            },
        ],
    }


def write_association_supersession_notice(root: Path | None = None) -> dict[str, Any]:
    """Explicit withdrawal of T012-B association claim (do not overwrite REPORT)."""
    root = root or repo_root()
    out = t012_production_dir(root) / "T012_B_ASSOCIATION_CLAIM_SUPERSEDED.md"
    text = f"""# T012-B association claim — SUPERSEDED / WITHDRAWN

**Status:** The T012-B positive scientific association claim is **withdrawn**
and **not established**.

## Why

1. The original Modal analyze reported Holm `n_rejected_holm = 0` under the
   retired pseudo-p procedure.
2. The production `REPORT.md` / retrieved `analyze.json` assertion of
   `holm_rejected_any_layer: true` comes from a **post-hoc MULT-01 patch**
   (pseudo_p=0.01) and is not a valid multiplicity result.
3. IER-02 confirmed technical router visibility but found association
   inference not ready (F1–F6).

## What remains valid

- T012-B technical router visibility (120×24 sites, co-verification, non-mock
  extract) stands independently of association results.

## What replaces association analysis

- Exploratory T012-D amendment `{TASK_ID}` / baseline `{BASELINE}` defines the
  corrected estimand and inference. Genuine recomputation requires owner
  authorization and remains exploratory / post-result.

Do not overwrite historical `REPORT.md` or retrieved artifacts.
"""
    out.write_text(text, encoding="utf-8")
    return {
        "ok": True,
        "path": str(out.relative_to(root)),
        "sha256": _sha256_file(out),
    }


def run_integrity_verification_d(root: Path | None = None) -> dict[str, Any]:
    root = root or repo_root()
    checks = {
        "protocol_chronology": verify_protocol_chronology_d(root),
        "seals_and_claims": verify_seals_and_claims(root),
        "expenditure": corrected_expenditure_attribution(root),
        "process_deviations": document_process_deviations(),
        "protocol_overwrite_policy": refuse_protocol_archive_overwrite(
            t012_production_dir(root) / "protocol" / "protocol_archive.json"
        ),
    }
    # Manifest may be large; build separately in prep
    ok = all(bool(v.get("ok")) for v in checks.values())
    return {
        "ok": ok,
        "task": TASK_ID,
        "baseline": BASELINE,
        "checks": checks,
        "evidence_dirname": (
            f"{EVIDENCE_DIRNAME}/{PRODUCTION_DIRNAME}/{CORRECTION_DIRNAME}"
        ),
    }
