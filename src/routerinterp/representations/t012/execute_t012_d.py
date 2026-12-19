"""T012-D prep orchestration: amendment freeze, integrity, Modal readiness."""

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
from routerinterp.representations.t011_r2.pilot_catalog import (
    load_pilot_extraction_rows,
)
from routerinterp.representations.t012.analysis_d import (
    smoke_t012_d_analysis,
)
from routerinterp.representations.t012.authorization_d import (
    calibration_permitted,
    cpu_analysis_permitted,
)
from routerinterp.representations.t012.calibration_d import (
    CALIBRATION_SPEC,
    run_calibration_modal_payload,
    run_calibration_smoke,
)
from routerinterp.representations.t012.extract_co import make_mock_routing_extract
from routerinterp.representations.t012.integrity_d import (
    build_routing_activation_manifest,
    correction_dir,
    run_integrity_verification_d,
    write_association_supersession_notice,
)
from routerinterp.representations.t012.spec_d import (
    ACCEPTANCE,
    ANALYSIS_CPU_APP_NAME,
    AUTH_PROPAGATION_ENV,
    BASELINE,
    CALIBRATION_EXECUTE_ENV,
    CLAIM_BOUNDARIES,
    CONTRASTS,
    CORRECTION_DIRNAME,
    CPU_ANALYSIS_EXECUTE_ENV,
    EXPECTED_N_RECORDS,
    N_NULL_RESAMPLES_MIN,
    N_NULL_RESAMPLES_TARGET,
    N_PRIMARY_TESTS,
    PAID_EXECUTE_ENV,
    PROJECTED_COMBINED_CPU_ENVELOPE_USD,
    PROTOCOL_AUTHORITATIVE_COMMIT,
    REUSE_ROUTING_VOLUME_REMOTE,
    ROUTING_ANALYSIS_RUN_ID,
    ROUTING_WINDOW_LAYERS,
    STATISTICAL_AMENDMENT,
    TASK_ID,
    TASK_LABEL,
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
        path.write_text(
            json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    else:
        path.write_text(str(payload), encoding="utf-8")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def refuse_paid_execution() -> dict[str, Any]:
    if cpu_analysis_permitted() or calibration_permitted():
        raise PreflightError("T012-D paid path unexpectedly permitted")
    return {
        "ok": True,
        "refused": True,
        "cpu_analysis_authorized": False,
        "calibration_authorized": False,
        "paid_execution_authorized": False,
        "gpu_reextraction_authorized": False,
        "projected_combined_cpu_envelope_usd": PROJECTED_COMBINED_CPU_ENVELOPE_USD,
        "message": (
            "Implementation and frozen amendment ready; intensive Modal "
            "calibration and genuine analysis await owner authorization."
        ),
    }


def synthesize_smoke_inputs(
    *,
    n_records: int = 48,
    n_topics: int = 8,
    dim: int = 32,
    seed: int = 20261219,
) -> dict[str, Any]:
    rng = np.random.Generator(np.random.PCG64(seed))
    extract = make_mock_routing_extract(seed=seed, dim=dim)
    cats = ("desperation", "relaxation", "calmness", "frustration")
    records = []
    activations = {}
    topics = {}
    categories = {}
    texts = {}
    for i in range(n_records):
        rid = f"d_smoke_{i:03d}"
        topic = f"topic_{i % n_topics}"
        cat = cats[i % 4]
        row = {
            "record_id": rid,
            "topic": topic,
            "research_category": cat,
            "text": f"{cat} narrative about {topic} lexical content {i}",
            "n_tokens": 8,
        }
        result = extract(row, "T012-D-smoke")
        acts = np.asarray(result["activations"], dtype=np.float64)
        flat = acts.reshape(acts.shape[0], -1)
        if flat.shape[1] >= dim:
            acts = flat[:, :dim]
        else:
            pad = np.zeros((flat.shape[0], dim))
            pad[:, : flat.shape[1]] = flat
            acts = pad
        activations[rid] = acts
        records.append(
            {
                "record_id": rid,
                "topic": topic,
                "research_category": cat,
                "n_experts": 25,
                "routing": result["routing"],
            }
        )
        topics[rid] = topic
        categories[rid] = cat
        texts[rid] = row["text"]
    directions: dict[str, dict[int, np.ndarray]] = {}
    for contrast in CONTRASTS:
        by_t = {}
        for t in range(8):
            v = rng.normal(size=dim)
            by_t[t] = v / (np.linalg.norm(v) + 1e-15)
        directions[contrast] = by_t
    return {
        "records": records,
        "activations": activations,
        "directions": directions,
        "topics": topics,
        "categories": categories,
        "texts": texts,
    }


def archive_statistical_amendment(out: Path) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    doc = {
        "task": TASK_ID,
        "label": TASK_LABEL,
        "baseline": BASELINE,
        "amendment": STATISTICAL_AMENDMENT,
        "acceptance": ACCEPTANCE,
        "claim_boundaries": CLAIM_BOUNDARIES,
        "protocol_authoritative_commit": PROTOCOL_AUTHORITATIVE_COMMIT,
        "expected_n_records": EXPECTED_N_RECORDS,
        "n_primary_tests": N_PRIMARY_TESTS,
        "n_null_resamples_min": N_NULL_RESAMPLES_MIN,
        "n_null_resamples_target": N_NULL_RESAMPLES_TARGET,
        "post_result": True,
        "exploratory": True,
        "recorded_at_utc": datetime.now(UTC).isoformat(),
    }
    _write(out / "statistical_amendment.json", doc)
    md = f"""# {TASK_LABEL} — Statistical amendment (frozen before recomputation)

**ID:** `{STATISTICAL_AMENDMENT["id"]}`
**Baseline:** `{BASELINE}`
**Authoritative protocol commit:** `{PROTOCOL_AUTHORITATIVE_COMMIT}`
**Framing:** post-result **exploratory** remediation (IER-02 F1–F11).

## Sample

- Canonical `contrast_mask_and_labels` for all primary/control/diagnostics
- Expected n: 120 / 120 / 60; 15 topics; 7 source transitions
- Discovery site-mean TVD baselines on prescribed 120-record pilot

## Primary adjusted estimand

Rank regression of next-iteration routing TVD on current projection with
within-t tie-aware ranks, topic×iteration FE, 8 TF-IDF PCs, previous-routing
TVD. Texts required (fail-closed). Rank deficiency explicit.

## Inference

- Primary: null-restricted wild cluster bootstrap-t (topic clusters)
- Sensitivity: Freedman–Lane whole-record trajectory permutation within topic
- Holm across 9 tests; descriptive topic-clustered CIs; leave-one-topic-out
- Calibration failures → inconclusive (not significant)

Method selection is not conditioned on genuine association results.
"""
    (out / "STATISTICAL_AMENDMENT.md").write_text(md, encoding="utf-8")
    return doc


def write_remediation_matrix(out: Path) -> dict[str, Any]:
    matrix = {
        "review": "IER-02",
        "task": TASK_ID,
        "findings": {
            "F1": {
                "severity": "Major",
                "status": "remediated",
                "action": "contrast_mask_and_labels + expected n asserts",
            },
            "F2": {
                "severity": "Major",
                "status": "remediated",
                "action": "adjusted rank regression in Holm path; texts fail-closed",
            },
            "F3": {
                "severity": "Major",
                "status": "remediated",
                "action": "wild cluster bootstrap-t + matched trajectory controls",
            },
            "F4": {
                "severity": "Major",
                "status": "remediated",
                "action": "b9457e3 chronology; supersession notice; exploratory labels",
            },
            "F5": {
                "severity": "Major",
                "status": "remediated",
                "action": (
                    "seal flags; inverted field fixed; "
                    "routing/activation manifest"
                ),
            },
            "F6": {
                "severity": "Major",
                "status": "remediated",
                "action": "T012-D Modal worker + launcher + mocked authorized branch",
            },
            "F7": {
                "severity": "Minor",
                "status": "remediated",
                "action": "attributable spend corrected to $0.138474",
            },
            "F8": {
                "severity": "Minor",
                "status": "remediated",
                "action": "process deviations documented",
            },
            "F9": {
                "severity": "Minor",
                "status": "implemented",
                "action": "stream_seed(key, stream) hashing",
            },
            "F10": {
                "severity": "Advisory",
                "status": "implemented",
                "action": "baseline-centered profiles; co-temporal rename",
            },
            "F11": {
                "severity": "Advisory",
                "status": "documented",
                "action": "signed vs unsigned noted exploratory-only in amendment",
            },
        },
    }
    _write(out / "F1_F11_REMEDIATION_MATRIX.json", matrix)
    lines = ["# IER-02 F1–F11 remediation matrix (T012-D)", ""]
    for fid, row in matrix["findings"].items():
        lines.append(
            f"- **{fid}** ({row['severity']}): {row['status']} — {row['action']}"
        )
    (out / "F1_F11_REMEDIATION_MATRIX.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    return matrix


def build_modal_payload_template(*, git_commit_sha: str) -> dict[str, Any]:
    root = repo_root()
    rows = load_pilot_extraction_rows(root)
    texts = {str(r["record_id"]): str(r.get("raw_text") or "") for r in rows}
    return {
        "task_id": TASK_ID,
        "run_id": ROUTING_ANALYSIS_RUN_ID,
        "git_commit_sha": git_commit_sha,
        "app_name": ANALYSIS_CPU_APP_NAME,
        "n_null_resamples": N_NULL_RESAMPLES_TARGET,
        "n_null_resamples_min": N_NULL_RESAMPLES_MIN,
        "routing_remote": REUSE_ROUTING_VOLUME_REMOTE,
        "activations_remote": REUSE_ROUTING_VOLUME_REMOTE,
        "output_remote": f"t012/{ROUTING_ANALYSIS_RUN_ID}",
        "texts_n": len(texts),
        "texts_required": True,
        "projected_envelope_usd": PROJECTED_COMBINED_CPU_ENVELOPE_USD,
        "paid_execution_authorized": False,
        "analysis_entry": (
            "routerinterp.representations.t012.analysis_d.analyze_t012_d_from_directories"
        ),
        "require_green_ci_at_launch_sha": True,
        "calibration_spec_present": True,
        "calibration_spec_keys": list(CALIBRATION_SPEC.keys()),
    }


def run_authorized_branch_isolated_mocked(tmp_output: Path) -> dict[str, Any]:
    tmp_output.mkdir(parents=True, exist_ok=True)
    refuse = refuse_paid_execution()
    inputs = synthesize_smoke_inputs()
    smoke = smoke_t012_d_analysis(
        records=inputs["records"],
        activations=inputs["activations"],
        directions=inputs["directions"],
        topics=inputs["topics"],
        categories=inputs["categories"],
        texts=inputs["texts"],
        n_null_resamples=32,
    )
    cal = run_calibration_smoke(n_sims=4, n_resamples=32)
    _write(tmp_output / "smoke.json", {"analysis": smoke, "calibration": cal})
    return {
        "ok": bool(smoke.get("ok") and cal.get("ok") and refuse["refused"]),
        "contacted_modal": False,
        "paid_refused": refuse["refused"],
        "n_primary_tests": smoke.get("n_primary_tests"),
        "exploratory": True,
    }


def run_t012_d_prep(*, root: Path | None = None) -> dict[str, Any]:
    root = root or repo_root()
    out = correction_dir(root) / "prep"
    out.mkdir(parents=True, exist_ok=True)

    for key in (
        PAID_EXECUTE_ENV,
        CPU_ANALYSIS_EXECUTE_ENV,
        CALIBRATION_EXECUTE_ENV,
        AUTH_PROPAGATION_ENV,
    ):
        os.environ.pop(key, None)

    amendment = archive_statistical_amendment(out / "amendment")
    matrix = write_remediation_matrix(out)
    supersession = write_association_supersession_notice(root)
    integrity = run_integrity_verification_d(root)
    _write(out / "integrity_verification.json", integrity)

    manifest = build_routing_activation_manifest(root)
    _write(out / "routing_activation_manifest.json", manifest)

    refuse = refuse_paid_execution()
    _write(out / "paid_execution_refused.json", refuse)

    isolated = run_authorized_branch_isolated_mocked(out / "authorized_branch_isolated")
    _write(out / "authorized_branch_isolated.json", isolated)

    cal_smoke = run_calibration_smoke()
    _write(out / "calibration_smoke.json", cal_smoke)
    _write(out / "calibration_modal_payload.json", run_calibration_modal_payload())

    sha, tree = require_verified_git_sha(allow_dirty=True)
    payload = build_modal_payload_template(git_commit_sha=sha)
    _write(out / "modal_cpu_payload_template.json", payload)

    hashes = {
        str(p.relative_to(out)): _sha256_file(p)
        for p in sorted(out.rglob("*"))
        if p.is_file()
    }
    summary = {
        "ok": bool(
            integrity["ok"]
            and isolated["ok"]
            and cal_smoke["ok"]
            and refuse["refused"]
            and manifest.get("ok")
            and supersession.get("ok")
        ),
        "task": TASK_ID,
        "label": TASK_LABEL,
        "baseline": BASELINE,
        "git_commit_sha": sha,
        "working_tree": tree,
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "statistical_amendment_id": amendment["amendment"]["id"],
        "protocol_authoritative_commit": PROTOCOL_AUTHORITATIVE_COMMIT,
        "integrity_ok": integrity["ok"],
        "manifest_ok": manifest.get("ok"),
        "paid_refused": refuse["refused"],
        "exploratory": True,
        "prep_spend_usd": 0.0,
        "gpu_reextraction": False,
        "n_primary_tests": N_PRIMARY_TESTS,
        "routing_layers": list(ROUTING_WINDOW_LAYERS),
        "contrasts": list(CONTRASTS),
        "artifact_hashes": hashes,
        "evidence_dirname": f"t012/production/{CORRECTION_DIRNAME}/prep",
        "remediation_matrix": matrix,
        "stop": {
            "no_t013": True,
            "no_ipr03": True,
            "no_causal_claims": True,
            "no_genuine_recomputation": True,
            "no_intensive_calibration": True,
            "await_owner_authorization": True,
        },
    }
    _write(out / "summary.json", summary)
    report = f"""# {TASK_LABEL}

- Baseline: `{BASELINE}`
- Prep git: `{sha}` (tree={tree})
- Amendment: `{STATISTICAL_AMENDMENT["id"]}` (exploratory, post-result)
- Authoritative protocol: `{PROTOCOL_AUTHORITATIVE_COMMIT}`
- Integrity: {'PASS' if integrity['ok'] else 'FAIL'}
- Manifest: {'PASS' if manifest.get('ok') else 'FAIL'}
- Calibration smoke: wiring only (does not declare calibration success)
- Paid Modal CPU / calibration: **refused**
- Prep spend: $0

## Stop

No genuine recomputation. No intensive calibration. No GPU re-extraction.
No T013 / IPR-03 / sealed-test / causal claims.
"""
    (out / "REPORT.md").write_text(report, encoding="utf-8")
    return summary
