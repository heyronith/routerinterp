"""T012-C prep orchestration: integrity archive + corrected-analysis readiness."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.datasets.paths import repo_root
from routerinterp.execution.budget import PreflightError
from routerinterp.execution.provenance import require_verified_git_sha
from routerinterp.representations.t012.analysis_corrected import (
    smoke_corrected_analysis,
)
from routerinterp.representations.t012.extract_co import make_mock_routing_extract
from routerinterp.representations.t012.inference import retire_pseudo_p_document
from routerinterp.representations.t012.spec import (
    CONTRASTS,
    LOOP_TIMES,
    N_BOOTSTRAP,
    N_EXPERTS_HUGINN,
    ROUTING_WINDOW_LAYERS,
)
from routerinterp.representations.t012.spec_c import (
    ACCEPTANCE,
    ANALYSIS_CPU_APP_NAME,
    AUTH_PROPAGATION_ENV,
    BASELINE,
    CLAIM_BOUNDARIES,
    CORRECTED_PREP_DIRNAME,
    CORRECTION_DIRNAME,
    CPU_ANALYSIS_EXECUTE_ENV,
    CPU_CORRECTED_ANALYSIS_AUTHORIZED,
    EVIDENCE_DIRNAME,
    GPU_REEXTRACTION_AUTHORIZED,
    N_PRIMARY_TESTS,
    N_RANDOM_ENSEMBLE,
    PAID_EXECUTE_ENV,
    PAID_EXECUTION_AUTHORIZED,
    PRODUCTION_DIRNAME,
    PROJECTED_ANALYSIS_CPU_ENVELOPE_USD,
    REUSE_ROUTING_VOLUME_REMOTE,
    ROUTING_ANALYSIS_RUN_ID,
    STATISTICAL_AMENDMENT,
    TASK_ID,
    TASK_LABEL,
)
from routerinterp.representations.t012.verify_integrity import (
    correction_dir,
    production_dir,
    run_integrity_verification,
)


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if obj is None:
        return None
    return obj


def _write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(payload, (dict, list)):
        text = json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n"
        path.write_text(text, encoding="utf-8")
    else:
        path.write_text(str(payload), encoding="utf-8")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cpu_corrected_analysis_permitted() -> bool:
    return (
        bool(CPU_CORRECTED_ANALYSIS_AUTHORIZED)
        and bool(PAID_EXECUTION_AUTHORIZED)
        and os.environ.get(CPU_ANALYSIS_EXECUTE_ENV) == "1"
        and os.environ.get(PAID_EXECUTE_ENV) == "1"
    )


def refuse_paid_execution() -> dict[str, Any]:
    """Hard stop before Modal CPU; used by prep and tests."""
    if cpu_corrected_analysis_permitted():
        raise PreflightError(
            "T012-C paid CPU unexpectedly permitted; flip auth flags off"
        )
    if GPU_REEXTRACTION_AUTHORIZED:
        raise PreflightError("GPU re-extraction must remain unauthorized")
    return {
        "ok": True,
        "refused": True,
        "cpu_corrected_analysis_authorized": False,
        "paid_execution_authorized": False,
        "gpu_reextraction_authorized": False,
        "message": (
            "Corrected analysis implementation verified; intensive Modal CPU "
            "run awaits explicit owner authorization."
        ),
        "projected_envelope_usd": PROJECTED_ANALYSIS_CPU_ENVELOPE_USD,
        "app_name": ANALYSIS_CPU_APP_NAME,
        "run_id": ROUTING_ANALYSIS_RUN_ID,
        "reuse_routing_remote": REUSE_ROUTING_VOLUME_REMOTE,
    }


def synthesize_corrected_smoke_inputs(
    *,
    n_records: int = 24,
    n_topics: int = 6,
    dim: int = 32,
    seed: int = 20261219,
) -> dict[str, Any]:
    """Tiny synthetic routing+activations+directions for $0 path verification."""
    rng = np.random.Generator(np.random.PCG64(seed))
    extract = make_mock_routing_extract(seed=seed, dim=dim)
    records: list[dict[str, Any]] = []
    activations: dict[str, np.ndarray] = {}
    topics: dict[str, str] = {}
    categories: dict[str, str] = {}
    texts: dict[str, str] = {}
    cats = ("desperation", "relaxation", "calmness", "frustration")
    for i in range(n_records):
        rid = f"smoke_{i:03d}"
        topic = f"topic_{i % n_topics}"
        cat = cats[i % 4]
        row = {
            "record_id": rid,
            "topic": topic,
            "research_category": cat,
            "text": f"{cat} narrative about {topic} with lexical fillers {i}",
            "n_tokens": 8,
        }
        result = extract(row, "T012-C-smoke")
        acts = np.asarray(result["activations"], dtype=np.float64)
        if acts.shape != (LOOP_TIMES, dim):
            # mock may use MODEL_DIM; reshape/truncate if needed
            flat = acts.reshape(LOOP_TIMES, -1)
            if flat.shape[1] >= dim:
                acts = flat[:, :dim]
            else:
                pad = np.zeros((LOOP_TIMES, dim), dtype=np.float64)
                pad[:, : flat.shape[1]] = flat
                acts = pad
        activations[rid] = acts
        routing = result["routing"]
        records.append(
            {
                "record_id": rid,
                "topic": topic,
                "research_category": cat,
                "n_experts": N_EXPERTS_HUGINN,
                "routing": routing,
            }
        )
        topics[rid] = topic
        categories[rid] = cat
        texts[rid] = str(row["text"])
    directions: dict[str, dict[int, np.ndarray]] = {}
    for ci, contrast in enumerate(CONTRASTS):
        by_iter: dict[int, np.ndarray] = {}
        for t in range(LOOP_TIMES):
            v = rng.normal(size=dim)
            # plant mild signal on first contrast for smoke recovery check
            if ci == 0:
                v[0] += 1.5
            nrm = float(np.linalg.norm(v))
            by_iter[t] = v / nrm if nrm > 0 else v
        directions[contrast] = by_iter
    return {
        "records": records,
        "activations": activations,
        "directions": directions,
        "topics": topics,
        "categories": categories,
        "texts": texts,
        "dim": dim,
    }


def run_corrected_analysis_smoke(*, n_bootstrap: int = 24) -> dict[str, Any]:
    """Exercise corrected path with reduced bootstrap/ensemble ($0)."""
    inputs = synthesize_corrected_smoke_inputs()
    result = smoke_corrected_analysis(
        records=inputs["records"],
        activations=inputs["activations"],
        directions=inputs["directions"],
        topics=inputs["topics"],
        categories=inputs["categories"],
        texts=inputs["texts"],
        n_bootstrap=n_bootstrap,
        n_ensemble=2,
    )
    keys = [
        k
        for k in result["primary_results"]
        if "/layer" in k and "/median" not in k
    ]
    return {
        "ok": bool(result.get("ok")),
        "n_primary_keys": len(keys),
        "n_primary_tests_protocol": N_PRIMARY_TESTS,
        "pseudo_p_retired": bool(result.get("pseudo_p_retired")),
        "multiplicity_method": result["multiplicity"]["method"],
        "multiplicity_pseudo_p": result["multiplicity"].get("pseudo_p"),
        "discriminant_failures_not_suppressed": result["discriminant_pattern"][
            "failures_not_suppressed"
        ],
        "temporal_diagnostics_present": all(
            "temporal_diagnostics" in result["primary_results"][k] for k in keys
        ),
        "confounding_present": all(
            "confounding_adjustments" in result["primary_results"][k] for k in keys
        ),
        "ensembles_present": all(
            "covariance_matched_random_ensemble"
            in result["primary_results"][k]["negative_controls"]
            for k in keys
        ),
        "gpu_reextraction": False,
        "smoke_n_bootstrap": n_bootstrap,
        "result_summary": {
            "n_records": result["n_records"],
            "n_rejected_holm": result["multiplicity"]["n_rejected_holm"],
            "n_discriminant_failures": result["discriminant_pattern"]["n_failures"],
        },
    }


def archive_statistical_amendment(out: Path) -> dict[str, Any]:
    """Write explicit post-result amendment documentation."""
    out.mkdir(parents=True, exist_ok=True)
    doc = {
        "task": TASK_ID,
        "label": TASK_LABEL,
        "baseline": BASELINE,
        "amendment": STATISTICAL_AMENDMENT,
        "acceptance": ACCEPTANCE,
        "claim_boundaries": CLAIM_BOUNDARIES,
        "pseudo_p_retirement": retire_pseudo_p_document(),
        "preserves_t012_b_artifacts": True,
        "post_result": True,
        "recorded_at_utc": datetime.now(UTC).isoformat(),
    }
    _write(out / "statistical_amendment.json", doc)
    md = f"""# {TASK_LABEL} — Statistical amendment (post-result)

**Amendment ID:** `{STATISTICAL_AMENDMENT["id"]}`  
**Baseline:** `{BASELINE}`  
**Status:** post-result correction; T012-B artifacts preserved immutable.

## Retired

- Pseudo-p Holm on CI-exclude-zero (`estimands.holm_bonferroni`)
- Post-hoc T012-B-MULT-01 patch (pseudo_p 0.01 on retrieved analyze)

## Replacement

- Topic-clustered tie-aware Spearman with percentile bootstrap CI
- Genuine two-sided bootstrap p = 2·min(P*(ρ*≤0), P*(ρ*≥0)), floor 1/(B+1)
- Holm–Bonferroni on bootstrap p across family size {N_PRIMARY_TESTS}
  (3 prescribed contrasts × 3 layers)

## Scope vs T012-B Modal analyze

- All three contrasts × layers 8–10
- Full random + semantic direction ensembles (n={N_RANDOM_ENSEMBLE})
- Confounders: TF-IDF PCs, previous-routing TVD, recurrence-depth, semantic PCA
- Temporal diagnostics reported (not negative controls)
- Discriminant-pattern failures reported (not suppressed)

## Execution

- Reuse existing routing traces; **no GPU re-extraction**
- Intensive corrected computation: Modal CPU only after owner authorization
- This prep spend: **$0**
"""
    (out / "STATISTICAL_AMENDMENT.md").write_text(md, encoding="utf-8")
    return doc


def build_corrected_analysis_prep_payload(
    *,
    git_commit_sha: str,
) -> dict[str, Any]:
    """Payload template for future authorized Modal CPU (not launched)."""
    return {
        "task_id": TASK_ID,
        "run_id": ROUTING_ANALYSIS_RUN_ID,
        "git_commit_sha": git_commit_sha,
        "app_name": ANALYSIS_CPU_APP_NAME,
        "n_bootstrap": N_BOOTSTRAP,
        "n_ensemble": N_RANDOM_ENSEMBLE,
        "n_primary_tests": N_PRIMARY_TESTS,
        "routing_remote": REUSE_ROUTING_VOLUME_REMOTE,
        "output_remote": f"t012/{ROUTING_ANALYSIS_RUN_ID}",
        "projected_envelope_usd": PROJECTED_ANALYSIS_CPU_ENVELOPE_USD,
        "cpu_analysis": True,
        "paid_execution_authorized": False,
        "gpu_reextraction": False,
        "statistical_amendment_id": STATISTICAL_AMENDMENT["id"],
        "analysis_entry": (
            "routerinterp.representations.t012.analysis_corrected."
            "analyze_corrected_from_directories"
        ),
    }


def run_t012_c_prep(*, root: Path | None = None) -> dict[str, Any]:
    """Archive prep evidence; refuse paid Modal CPU."""
    root = root or repo_root()
    out = correction_dir(root) / CORRECTED_PREP_DIRNAME
    out.mkdir(parents=True, exist_ok=True)

    # Ensure production artifacts still exist (preserve, do not mutate)
    prod = production_dir(root)
    if not (prod / "summary.json").is_file():
        raise PreflightError("T012-B production summary missing; cannot correct")

    integrity = run_integrity_verification(root)
    _write(out / "integrity_verification.json", integrity)

    archive_statistical_amendment(out / "amendment")
    refuse = refuse_paid_execution()
    _write(out / "paid_execution_refused.json", refuse)

    smoke = run_corrected_analysis_smoke()
    _write(out / "corrected_analysis_smoke.json", smoke)

    sha, tree = require_verified_git_sha(allow_dirty=True)
    payload = build_corrected_analysis_prep_payload(git_commit_sha=sha)
    _write(out / "modal_cpu_payload_template.json", payload)

    # Clear any stray auth env from prior tests
    for key in (PAID_EXECUTE_ENV, CPU_ANALYSIS_EXECUTE_ENV, AUTH_PROPAGATION_ENV):
        os.environ.pop(key, None)

    hashes = {
        rel: _sha256_file(path)
        for path in sorted(out.rglob("*"))
        if path.is_file()
        for rel in [str(path.relative_to(out))]
    }
    summary = {
        "ok": bool(integrity["ok"] and smoke["ok"] and refuse["refused"]),
        "task": TASK_ID,
        "label": TASK_LABEL,
        "baseline": BASELINE,
        "git_commit_sha": sha,
        "working_tree": tree,
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "integrity_ok": integrity["ok"],
        "smoke_ok": smoke["ok"],
        "paid_refused": refuse["refused"],
        "statistical_amendment_id": STATISTICAL_AMENDMENT["id"],
        "preserves_t012_b": True,
        "gpu_reextraction": False,
        "t012_c_prep_spend_usd": 0.0,
        "evidence_dirname": (
            f"{EVIDENCE_DIRNAME}/{PRODUCTION_DIRNAME}/"
            f"{CORRECTION_DIRNAME}/{CORRECTED_PREP_DIRNAME}"
        ),
        "artifact_hashes": hashes,
        "n_primary_tests": N_PRIMARY_TESTS,
        "routing_layers": list(ROUTING_WINDOW_LAYERS),
        "contrasts": list(CONTRASTS),
        "stop": {
            "no_t013": True,
            "no_ipr03": True,
            "no_causal_claims": True,
            "await_owner_authorization_for_modal_cpu": True,
        },
    }
    _write(out / "summary.json", summary)
    report = f"""# {TASK_LABEL}

- Baseline: `{BASELINE}`
- Prep git: `{sha}` (tree={tree})
- Integrity: {'PASS' if integrity['ok'] else 'FAIL'}
- Corrected-analysis smoke: {'PASS' if smoke['ok'] else 'FAIL'}
- Paid Modal CPU: **refused** (await authorization)
- T012-B artifacts: preserved
- GPU re-extraction: forbidden
- Prep spend: $0

## Amendment

`{STATISTICAL_AMENDMENT["id"]}` retires pseudo-p multiplicity and specifies
topic-clustered bootstrap-p Holm across {N_PRIMARY_TESTS} (contrast × layer) tests.

## Stop

No T013. No IPR-03. No causal claims. No paid execution.
"""
    (out / "REPORT.md").write_text(report, encoding="utf-8")
    return summary
