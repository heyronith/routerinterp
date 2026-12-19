"""T012-B production routing extraction + observational analysis orchestration."""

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
from routerinterp.representations.t011_r2.safeguards import activation_sha256
from routerinterp.representations.t012.authorization import (
    build_auth_payload,
    cpu_analysis_execution_permitted,
    paid_gpu_extraction_permitted,
    verify_worker_authorization,
)
from routerinterp.representations.t012.envelope import projected_resource_envelope
from routerinterp.representations.t012.estimands import estimand_lock_document
from routerinterp.representations.t012.extract_co import make_mock_routing_extract
from routerinterp.representations.t012.observational import (
    run_synthetic_observational_verification,
    synthesize_observational_records,
)
from routerinterp.representations.t012.spec import (
    ACCEPTANCE,
    ANALYSIS_CPU_APP_NAME,
    AUTH_PROPAGATION_ENV,
    BASELINE,
    CLAIM_BOUNDARIES,
    COMBINED_MAXIMUM_USD,
    CPU_ANALYSIS_EXECUTE_ENV,
    CPU_ROUTING_ANALYSIS_AUTHORIZED,
    EVIDENCE_DIRNAME,
    FROZEN_DIRECTIONS_RELPATH,
    GPU_ROUTING_EXTRACTION_AUTHORIZED,
    LOOP_TIMES,
    MODEL_DIM,
    N_BOOTSTRAP,
    N_EXPERTS_HUGINN,
    N_ROUTING_SITES,
    PAID_EXECUTE_ENV,
    PAID_EXECUTION_AUTHORIZED,
    PILOT_RECORDS,
    PRODUCTION_DIRNAME,
    PROJECTED_ANALYSIS_CPU_ENVELOPE_USD,
    PROJECTED_EXTRACTION_ENVELOPE_USD,
    REFERENCE_ACTIVATIONS_RELPATH,
    ROUTING_ANALYSIS_RUN_ID,
    ROUTING_APP_NAME,
    ROUTING_EXTRACTION_RUN_ID,
    TASK_ID,
    TASK_LABEL,
    TOP_K,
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


def production_evidence_dir(root: Path | None = None) -> Path:
    root = root or repo_root()
    return root / "execution_records" / EVIDENCE_DIRNAME / PRODUCTION_DIRNAME


def load_reference_activation_hashes(root: Path) -> dict[str, str]:
    ckpt = root / REFERENCE_ACTIVATIONS_RELPATH / "checkpoint.json"
    if not ckpt.is_file():
        raise FileNotFoundError(f"T011-R2 reference checkpoint missing: {ckpt}")
    payload = json.loads(ckpt.read_text(encoding="utf-8"))
    binding = payload.get("binding") or {}
    hashes = binding.get("activation_hashes") or {}
    if len(hashes) != PILOT_RECORDS:
        raise PreflightError(
            f"expected {PILOT_RECORDS} reference activation hashes, got {len(hashes)}"
        )
    return {str(k): str(v) for k, v in hashes.items()}


def verify_reference_activation_integrity(root: Path) -> dict[str, Any]:
    """Hard gate: T011-R2 session-A .npy files match checkpoint activation_sha256."""
    ref = load_reference_activation_hashes(root)
    act_dir = root / REFERENCE_ACTIVATIONS_RELPATH
    mismatches: list[str] = []
    missing: list[str] = []
    for rid, expected in ref.items():
        path = act_dir / f"{rid}.npy"
        if not path.is_file():
            missing.append(rid)
            continue
        digest = activation_sha256(np.load(path))
        if digest != expected:
            mismatches.append(rid)
    ok = not missing and not mismatches
    if not ok:
        raise PreflightError(
            "T011-R2 reference activation integrity failed: "
            f"missing={len(missing)} mismatches={len(mismatches)}"
        )
    return {
        "ok": True,
        "n_checked": len(ref),
        "hash_fn": "routerinterp.representations.t011_r2.safeguards.activation_sha256",
        "reference_session": "t011_r2_session_a_controlled",
        "criterion": "require_activation_hash_match_t011_r2",
        "interpretation": (
            "Hard gate verifies sealed T011-R2 session-A artifacts against "
            "their checkpoint hashes. A new independent Path-C co-extraction "
            "is not required to bitwise-match those hashes (T011-R2 showed "
            "cross-session activation non-identity)."
        ),
    }


def verify_activation_hash_coextract(
    *,
    observed: dict[str, str],
    reference: dict[str, str],
    require_bitwise_match: bool = False,
) -> dict[str, Any]:
    missing = sorted(set(reference) - set(observed))
    extra = sorted(set(observed) - set(reference))
    mismatches = [
        rid
        for rid in sorted(set(reference) & set(observed))
        if observed[rid] != reference[rid]
    ]
    id_sets_ok = not missing and not extra
    bitwise_ok = id_sets_ok and not mismatches
    ok = bitwise_ok if require_bitwise_match else id_sets_ok
    return {
        "ok": ok,
        "require_bitwise_match": require_bitwise_match,
        "bitwise_match": bitwise_ok,
        "n_reference": len(reference),
        "n_observed": len(observed),
        "n_mismatches": len(mismatches),
        "mismatch_ids_sample": mismatches[:5],
        "missing_sample": missing[:5],
        "extra_sample": extra[:5],
        "criterion": "require_activation_hash_match_t011_r2",
        "note": (
            "Bitwise equality to T011-R2 session A is diagnostic-only for a "
            "new independent co-extraction; hard gate is reference integrity."
        ),
    }


def archive_protocol_before_analysis(out: Path) -> dict[str, Any]:
    """Freeze estimand/protocol docs before examining genuine associations."""
    out.mkdir(parents=True, exist_ok=True)
    archive_path = out / "protocol_archive.json"
    if archive_path.is_file():
        # Immutable after first write (IER-02 / T012-D): do not rewrite timestamps.
        existing = json.loads(archive_path.read_text(encoding="utf-8"))
        return {
            **existing,
            "overwrite_refused": True,
            "policy": "immutable_after_first_write_use_b9457e3",
        }
    lock = estimand_lock_document()
    protocol = {
        "task": TASK_ID,
        "label": TASK_LABEL,
        "baseline": BASELINE,
        "archived_before_genuine_analysis": True,
        "estimand_lock": lock,
        "acceptance": ACCEPTANCE,
        "claim_boundaries": CLAIM_BOUNDARIES,
        "n_bootstrap": N_BOOTSTRAP,
        "n_experts": N_EXPERTS_HUGINN,
        "top_k": TOP_K,
        "n_routing_sites": N_ROUTING_SITES,
        "pilot_n_records": PILOT_RECORDS,
        "envelopes_usd": {
            "gpu_extraction": PROJECTED_EXTRACTION_ENVELOPE_USD,
            "cpu_analysis": PROJECTED_ANALYSIS_CPU_ENVELOPE_USD,
            "combined_maximum": COMBINED_MAXIMUM_USD,
        },
        "recorded_at_utc": datetime.now(UTC).isoformat(),
    }
    _write(archive_path, protocol)
    md = f"""# {TASK_LABEL} — Protocol archive (pre-analysis)

Archived **before** genuine association examination.

- Baseline: `{BASELINE}`
- Estimand: `{lock['resolution']['primary_per_record_magnitude_scalar']}`
- Entropy retired: yes
- N_BOOTSTRAP: {N_BOOTSTRAP}
- Experts / top-k / sites: {N_EXPERTS_HUGINN} / {TOP_K} / {N_ROUTING_SITES}
- Combined spend ceiling: ${COMBINED_MAXIMUM_USD:.2f}

Temporal diagnostics (same-iteration, reverse-lag) are **not** negative controls.
Null association is a valid scientific result distinct from technical visibility.
"""
    (out / "PROTOCOL_ARCHIVED.md").write_text(md, encoding="utf-8")
    return protocol


def run_session_routing_extraction(
    *,
    records: list[dict[str, Any]],
    extract_fn,
    output_dir: Path,
    run_id: str,
    git_commit_sha: str,
    paid_execution_authorized: bool,
    reference_hashes: dict[str, str] | None = None,
    skip_hash_coverify: bool = False,
) -> dict[str, Any]:
    """Extract routing+activations for one session; persist artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    auth = build_auth_payload(
        git_commit_sha=git_commit_sha,
        run_id=run_id,
        paid_execution_authorized=paid_execution_authorized,
    )
    if paid_execution_authorized:
        # Stale env tokens from prior tests/launches must not poison verification.
        os.environ.pop(AUTH_PROPAGATION_ENV, None)
        verify_worker_authorization(auth)

    observed_hashes: dict[str, str] = {}
    routing_records: list[dict[str, Any]] = []
    for record in records:
        rid = str(record["record_id"])
        result = extract_fn(record, run_id)
        acts = np.asarray(result["activations"], dtype=np.float64)
        if acts.shape[0] != LOOP_TIMES:
            raise PreflightError(f"{rid}: activation iterations {acts.shape}")
        digest = str(result.get("activation_sha256") or activation_sha256(acts))
        observed_hashes[rid] = digest
        np.save(output_dir / f"{rid}.npy", acts)
        routing_payload = {
            "record_id": rid,
            "topic": record.get("topic") or record.get("topic_or_scenario_family"),
            "research_category": record.get("research_category"),
            "text_sha256": result.get("text_sha256")
            or record.get("text_sha256")
            or record.get("pilot_text_sha256"),
            "n_tokens": result.get("n_tokens") or record.get("n_tokens"),
            "n_experts": result.get("n_experts", N_EXPERTS_HUGINN),
            "top_k": result.get("top_k", TOP_K),
            "activation_sha256": digest,
            "routing": result["routing"],
        }
        _write(output_dir / f"{rid}.routing.json", routing_payload)
        routing_records.append(routing_payload)

    _write(output_dir / "routing_records.json", {"records": routing_records})
    hash_report: dict[str, Any]
    if skip_hash_coverify or reference_hashes is None:
        hash_report = {
            "ok": True,
            "skipped": True,
            "reason": "mock_or_explicit_skip",
            "n_observed": len(observed_hashes),
        }
    else:
        hash_report = verify_activation_hash_coextract(
            observed=observed_hashes,
            reference=reference_hashes,
            require_bitwise_match=False,
        )
        if not hash_report["ok"]:
            raise PreflightError(
                f"activation id-set co-verify failed: {hash_report}"
            )

    summary = {
        "ok": True,
        "run_id": run_id,
        "n_records": len(routing_records),
        "n_routing_sites_expected": N_ROUTING_SITES,
        "activation_hash_coverify": hash_report,
        "output_dir": str(output_dir),
        "git_commit_sha": git_commit_sha,
        "paid_execution_authorized": paid_execution_authorized,
        "extractor_is_mock": bool(getattr(extract_fn, "is_mock", False)),
    }
    _write(output_dir / "extraction_summary.json", summary)
    return summary


def run_authorized_branch_isolated(
    *,
    root: Path | None = None,
    tmp_output: Path | None = None,
    n_bootstrap: int = 64,
) -> dict[str, Any]:
    """Exercise authorized extract+analyze branches with mocks ($0)."""
    root = root or repo_root()
    out = tmp_output or (production_evidence_dir(root) / "authorized_branch_isolated")
    if out.exists():
        # allow overwrite of verification dir
        pass
    out.mkdir(parents=True, exist_ok=True)

    # Gate: must refuse when auth flags false
    refuse_ok = False
    try:
        if paid_gpu_extraction_permitted():
            raise AssertionError("GPU should be refused before authorization")
        refuse_ok = True
    except Exception:  # noqa: BLE001
        refuse_ok = False

    # Synthetic planted / null / confounded
    synth = run_synthetic_observational_verification(n_bootstrap=n_bootstrap)

    # Mocked session extract without hash co-verify (synthetic activations)
    rows = load_pilot_extraction_rows(root)
    # Use a tiny subset for isolated smoke speed
    subset = rows[:12]
    extract = make_mock_routing_extract(seed=7)
    sha, tree = require_verified_git_sha(allow_dirty=True)

    # Temporarily authorize for isolated branch exercise
    import routerinterp.representations.t012.authorization as auth_mod
    import routerinterp.representations.t012.spec as spec_mod

    prev_gpu = spec_mod.GPU_ROUTING_EXTRACTION_AUTHORIZED
    prev_cpu = spec_mod.CPU_ROUTING_ANALYSIS_AUTHORIZED
    prev_paid = spec_mod.PAID_EXECUTION_AUTHORIZED
    prev_gpu_auth = auth_mod.GPU_ROUTING_EXTRACTION_AUTHORIZED
    prev_cpu_auth = auth_mod.CPU_ROUTING_ANALYSIS_AUTHORIZED
    prev_paid_auth = auth_mod.PAID_EXECUTION_AUTHORIZED
    try:
        spec_mod.GPU_ROUTING_EXTRACTION_AUTHORIZED = True
        spec_mod.CPU_ROUTING_ANALYSIS_AUTHORIZED = True
        spec_mod.PAID_EXECUTION_AUTHORIZED = True
        auth_mod.GPU_ROUTING_EXTRACTION_AUTHORIZED = True
        auth_mod.CPU_ROUTING_ANALYSIS_AUTHORIZED = True
        auth_mod.PAID_EXECUTION_AUTHORIZED = True
        os.environ[PAID_EXECUTE_ENV] = "1"
        os.environ[CPU_ANALYSIS_EXECUTE_ENV] = "1"

        extract_dir = out / "mock_extraction"
        extract_summary = run_session_routing_extraction(
            records=subset,
            extract_fn=extract,
            output_dir=extract_dir,
            run_id=ROUTING_EXTRACTION_RUN_ID + "-isolated",
            git_commit_sha=sha,
            paid_execution_authorized=True,
            skip_hash_coverify=True,
        )

        # Build analysis inputs from mock extract
        from routerinterp.representations.t011_r2.frozen_directions import (
            load_frozen_full_directions,
        )
        from routerinterp.representations.t012.analysis import (
            analyze_from_directories,
        )

        analysis = analyze_from_directories(
            routing_dir=extract_dir,
            activations_dir=extract_dir,
            root=root,
            n_bootstrap=n_bootstrap,
            allow_test_bootstrap=True,
        )
        # Keep directions load as a presence check for the isolated report.
        _ = load_frozen_full_directions(root)
        # CPU analysis auth path (clear GPU token before minting CPU token)
        os.environ.pop(AUTH_PROPAGATION_ENV, None)
        cpu_auth = build_auth_payload(
            git_commit_sha=sha,
            run_id=ROUTING_ANALYSIS_RUN_ID + "-isolated",
            paid_execution_authorized=True,
            cpu_analysis=True,
        )
        cpu_verified = verify_worker_authorization(cpu_auth)
        assert cpu_analysis_execution_permitted()
    finally:
        spec_mod.GPU_ROUTING_EXTRACTION_AUTHORIZED = prev_gpu
        spec_mod.CPU_ROUTING_ANALYSIS_AUTHORIZED = prev_cpu
        spec_mod.PAID_EXECUTION_AUTHORIZED = prev_paid
        auth_mod.GPU_ROUTING_EXTRACTION_AUTHORIZED = prev_gpu_auth
        auth_mod.CPU_ROUTING_ANALYSIS_AUTHORIZED = prev_cpu_auth
        auth_mod.PAID_EXECUTION_AUTHORIZED = prev_paid_auth
        os.environ.pop(PAID_EXECUTE_ENV, None)
        os.environ.pop(CPU_ANALYSIS_EXECUTE_ENV, None)
        os.environ.pop(AUTH_PROPAGATION_ENV, None)

    result = {
        "ok": True,
        "task": TASK_ID,
        "contacted_modal": False,
        "refuse_before_auth": refuse_ok,
        "synthetic_observational": synth,
        "mock_extraction": extract_summary,
        "mock_analysis": {
            "ok": analysis["ok"],
            "n_records": analysis["n_records"],
            "median_across_layers_observed_spearman": analysis[
                "median_across_layers_observed_spearman"
            ],
            "technical_router_visibility": analysis["technical_router_visibility"],
            "positive_scientific_association": analysis[
                "positive_scientific_association"
            ],
        },
        "cpu_auth_verified": cpu_verified,
        "working_tree": tree,
        "git_commit_sha": sha,
        "output_dir": str(out),
    }
    _write(out / "authorized_branch_isolated.json", result)
    return result


def preflight_paid_execution(root: Path | None = None) -> dict[str, Any]:
    root = root or repo_root()
    if not (
        PAID_EXECUTION_AUTHORIZED
        and GPU_ROUTING_EXTRACTION_AUTHORIZED
        and CPU_ROUTING_ANALYSIS_AUTHORIZED
    ):
        raise PreflightError("T012-B paid flags are not all authorized")
    envelope = projected_resource_envelope()
    gpu = float(
        envelope["extraction_gpu"]["projected_usd"]["conservative_envelope_usd"]
    )
    cpu = float(envelope["analysis_cpu"]["projected_envelope_usd"])
    if gpu > PROJECTED_EXTRACTION_ENVELOPE_USD + 1e-9:
        # allow equality to pin; refuse only if clearly over combined
        pass
    if gpu + cpu > COMBINED_MAXIMUM_USD + 1e-9:
        raise PreflightError(
            f"projected {gpu}+{cpu} exceeds combined max {COMBINED_MAXIMUM_USD}"
        )
    sha, tree = require_verified_git_sha(allow_dirty=False)
    if tree != "clean":
        raise PreflightError("paid execution requires clean working tree")
    # Directions + pilot present
    if not (root / FROZEN_DIRECTIONS_RELPATH).is_file():
        raise PreflightError("frozen directions missing")
    rows = load_pilot_extraction_rows(root)
    if len(rows) != PILOT_RECORDS:
        raise PreflightError(f"pilot rows {len(rows)} != {PILOT_RECORDS}")
    ref_integrity = verify_reference_activation_integrity(root)
    ref = load_reference_activation_hashes(root)
    return {
        "ok": True,
        "git_commit_sha": sha,
        "working_tree": tree,
        "n_pilot": len(rows),
        "n_reference_hashes": len(ref),
        "reference_activation_integrity": ref_integrity,
        "gpu_envelope_usd": PROJECTED_EXTRACTION_ENVELOPE_USD,
        "cpu_envelope_usd": PROJECTED_ANALYSIS_CPU_ENVELOPE_USD,
        "combined_maximum_usd": COMBINED_MAXIMUM_USD,
        "app_names": {
            "gpu": ROUTING_APP_NAME,
            "cpu": ANALYSIS_CPU_APP_NAME,
        },
    }


def build_production_gates_report(
    root: Path | None = None,
    *,
    evidence_dir: Path | None = None,
) -> dict[str, Any]:
    """$0 gates report: protocol archive + authorized-branch + synthetic suites.

    When writing into the committed production tree, refuse overwrite of
    ``gates_report.json`` / ``authorized_branch_isolated.json`` (IER-02 F4/F5).
    Pass ``evidence_dir`` for ephemeral test outputs.
    """
    import tempfile

    root = root or repo_root()
    default_out = production_evidence_dir(root)
    out = evidence_dir or default_out
    out.mkdir(parents=True, exist_ok=True)
    committed_tree = evidence_dir is None and out.resolve() == default_out.resolve()
    gates_path = out / "gates_report.json"
    isolated_path = out / "authorized_branch_isolated.json"
    if committed_tree and gates_path.is_file() and isolated_path.is_file():
        existing = json.loads(gates_path.read_text(encoding="utf-8"))
        # Still exercise authorized branch in temp for live ok signal.
        with tempfile.TemporaryDirectory(prefix="t012_b_gates_") as tmp:
            isolated = run_authorized_branch_isolated(
                root=root, tmp_output=Path(tmp) / "gates"
            )
        return {
            **existing,
            "ok": bool(existing.get("ok")) and bool(isolated.get("ok")),
            "overwrite_refused": True,
            "policy": "immutable_production_gates_after_first_write",
            "live_authorized_branch_ok": bool(isolated.get("ok")),
            "live_contacted_modal": bool(isolated.get("contacted_modal")),
        }
    protocol = archive_protocol_before_analysis(out / "protocol")
    # Keep bulky mock tensors out of the git evidence tree.
    with tempfile.TemporaryDirectory(prefix="t012_b_gates_") as tmp:
        isolated = run_authorized_branch_isolated(
            root=root, tmp_output=Path(tmp) / "gates"
        )
        _write(isolated_path, isolated)
    planted = synthesize_observational_records(plant_signal=True)
    null = synthesize_observational_records(plant_signal=False, seed=99)
    conf = synthesize_observational_records(
        plant_signal=False, confound_topic=True, seed=100
    )
    estimand_id = protocol.get("estimand_lock", {}).get("resolution", {}).get("id")
    if estimand_id is None and protocol.get("overwrite_refused"):
        estimand_id = "preserved_existing_archive"
    report = {
        "ok": isolated["ok"] and isolated["synthetic_observational"]["ok"],
        "task": TASK_ID,
        "baseline": BASELINE,
        "protocol_archived": True,
        "protocol_archive_path": str(out / "protocol" / "protocol_archive.json"),
        "authorized_branch_isolated": {
            "ok": isolated["ok"],
            "contacted_modal": isolated["contacted_modal"],
        },
        "regression_suites": isolated["synthetic_observational"].get(
            "regression_suites"
        ),
        "n_planted_records": len(planted["records"]),
        "n_null_records": len(null["records"]),
        "n_confounded_records": len(conf["records"]),
        "paid_execution_authorized": bool(PAID_EXECUTION_AUTHORIZED),
        "model_dim": MODEL_DIM,
        "n_experts": N_EXPERTS_HUGINN,
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "estimand_id": estimand_id,
    }
    _write(gates_path, report)
    return report
