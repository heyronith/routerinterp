"""T012-D-R1 execution readiness: CI gate, integrity, spend, envelope."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.datasets.paths import repo_root
from routerinterp.execution.approvals import Ledger, exclusive_ledger, ledger_path
from routerinterp.execution.budget import (
    PreflightError,
    estimate_cost,
    load_compute_config,
)
from routerinterp.execution.budget_types import ResourceSpec
from routerinterp.representations.t011_r2.pilot_catalog import (
    load_pilot_extraction_rows,
)
from routerinterp.representations.t011_r2.safeguards import activation_sha256
from routerinterp.representations.t012.integrity_d import (
    build_routing_activation_manifest,
    correction_dir,
)
from routerinterp.representations.t012.spec_d import (
    ANALYSIS_CPU_CORES,
    ANALYSIS_CPU_MAX_RUNTIME_SECONDS,
    ANALYSIS_CPU_MEMORY_GIB,
    N_NULL_RESAMPLES_MIN,
    N_NULL_RESAMPLES_TARGET,
    N_PRIMARY_TESTS,
    PROJECTED_ANALYSIS_CPU_ENVELOPE_USD,
    PROJECTED_CALIBRATION_CPU_ENVELOPE_USD,
    PROJECTED_COMBINED_CPU_ENVELOPE_USD,
)

READINESS_TASK_ID = "T012-D-R1"
READINESS_BASELINE = "30e87bc588eb6f1808355e366d616e45d2813a38"


def calibration_acceptance_path(root: Path | None = None) -> Path:
    return correction_dir(root) / "modal_cpu_calibration" / "acceptance.json"


def load_calibration_acceptance(root: Path | None = None) -> dict[str, Any] | None:
    path = calibration_acceptance_path(root)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def calibration_acceptance_satisfied(root: Path | None = None) -> bool:
    rec = load_calibration_acceptance(root)
    if rec is None:
        return False
    if not (
        bool(rec.get("accepted")) and bool(rec.get("declares_calibration_success"))
    ):
        return False
    if not bool(rec.get("all_required_scenarios_enforced")):
        return False
    checks = rec.get("checks") or {}
    if not checks or not all(bool(v) for v in checks.values()):
        return False
    seal = rec.get("artifact_seal")
    if isinstance(seal, dict) and not seal.get("ok"):
        return False
    prov = rec.get("routing_provenance")
    if isinstance(prov, dict) and not prov.get("ok"):
        return False
    return True


def verify_green_ci_at_sha(
    sha: str,
    *,
    allow_mock: bool = False,
    mock_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Require a successful GitHub Actions CI run at the exact launch SHA."""
    if allow_mock and mock_result is not None:
        return {**mock_result, "mocked": True, "sha": sha}
    if os.environ.get("T012_D_MOCK_GREEN_CI") == "1":
        return {
            "ok": True,
            "sha": sha,
            "conclusion": "success",
            "mocked": True,
            "source": "T012_D_MOCK_GREEN_CI",
        }
    try:
        proc = subprocess.run(
            [
                "gh",
                "run",
                "list",
                "--commit",
                sha,
                "--workflow",
                "CI",
                "--limit",
                "5",
                "--json",
                "databaseId,url,conclusion,status,headSha",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise PreflightError(f"CI verification failed to invoke gh: {exc}") from exc
    if proc.returncode != 0:
        raise PreflightError(
            f"gh run list failed: {proc.stderr.strip() or proc.stdout.strip()}"
        )
    runs = json.loads(proc.stdout or "[]")
    success = [
        r
        for r in runs
        if str(r.get("headSha")) == sha and str(r.get("conclusion")) == "success"
    ]
    if not success:
        raise PreflightError(
            f"no successful GitHub CI run at exact SHA {sha}; refusing launch"
        )
    best = success[0]
    return {
        "ok": True,
        "sha": sha,
        "conclusion": "success",
        "run_id": best.get("databaseId"),
        "url": best.get("url"),
        "mocked": False,
    }


def reserve_t012_d_launch(*, run_id: str, amount_usd: float) -> dict[str, Any]:
    target = ledger_path()
    with exclusive_ledger(target):
        ledger = Ledger.load(target)
        if run_id in ledger.consumed:
            raise PreflightError(f"run_id already consumed: {run_id}")
        if run_id in ledger.reserved:
            raise PreflightError(f"run_id already reserved: {run_id}")
        ledger.reserved[run_id] = float(amount_usd)
        ledger.save(target)
    return {
        "ok": True,
        "run_id": run_id,
        "reserved_usd": float(amount_usd),
        "ledger_path": str(target),
    }


def release_t012_d_reservation(*, run_id: str) -> dict[str, Any]:
    target = ledger_path()
    with exclusive_ledger(target):
        ledger = Ledger.load(target)
        existed = run_id in ledger.reserved
        ledger.reserved.pop(run_id, None)
        ledger.save(target)
    return {"ok": True, "run_id": run_id, "released": existed}


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_production_inputs(
    *,
    routing_dir: Path,
    activations_dir: Path,
    root: Path | None = None,
    manifest: dict[str, Any] | None = None,
    n_null_resamples: int | None = None,
) -> dict[str, Any]:
    """Enforce committed manifests, hashes, catalog metadata, resample pins."""
    root = root or repo_root()
    if manifest is None:
        manifest = build_routing_activation_manifest(root)
    if not manifest.get("ok"):
        raise PreflightError(f"committed manifest not ok: {manifest}")
    expected_ids = set(manifest["record_ids"])
    rows = load_pilot_extraction_rows(root)
    catalog = {str(r["record_id"]): r for r in rows}
    if set(catalog) != expected_ids:
        raise PreflightError("catalog record IDs disagree with committed manifest")

    routing_dir = Path(routing_dir)
    activations_dir = Path(activations_dir)
    routing_hashes: dict[str, str] = {}
    activation_hashes: dict[str, str] = {}
    for rid in sorted(expected_ids):
        meta = manifest["records"][rid]
        cat = catalog[rid]
        # Catalog metadata
        topic = str(
            cat.get("topic_or_scenario_family") or cat.get("pilot_topic") or ""
        )
        category = str(cat.get("research_category") or "")
        if topic != str(meta.get("topic") or ""):
            raise PreflightError(f"topic mismatch for {rid}")
        if category != str(meta.get("research_category") or ""):
            raise PreflightError(f"research_category mismatch for {rid}")
        text_sha = cat.get("text_sha256") or cat.get("pilot_text_sha256")
        if text_sha and meta.get("text_sha256") and text_sha != meta["text_sha256"]:
            raise PreflightError(f"text_sha256 mismatch for {rid}")

        rpath = routing_dir / str(meta["routing_json_volume_relpath"])
        if not rpath.is_file():
            # also accept {rid}.json
            alt = routing_dir / f"{rid}.json"
            rpath = alt if alt.is_file() else rpath
        if not rpath.is_file():
            raise PreflightError(f"missing routing artifact for {rid}: {rpath}")
        routing_hashes[rid] = _file_sha256(rpath)
        payload = json.loads(rpath.read_text(encoding="utf-8"))
        rid_field = str(payload.get("record_id") or "")
        if rid_field and rid_field != rid:
            raise PreflightError(f"routing record_id mismatch for {rid}")

        apath = activations_dir / str(meta["activation_npy_volume_relpath"])
        if not apath.is_file():
            apath = activations_dir / f"{rid}.npy"
        if not apath.is_file():
            raise PreflightError(f"missing activation artifact for {rid}")
        arr = np.load(apath)
        digest = activation_sha256(arr)
        expected = meta["activation_sha256_reference"]
        if digest != expected:
            raise PreflightError(
                f"activation hash mismatch for {rid}: {digest} != {expected}"
            )
        activation_hashes[rid] = digest

    if n_null_resamples is not None:
        n_rs = int(n_null_resamples)
        if n_rs < N_NULL_RESAMPLES_MIN:
            raise PreflightError(
                f"n_null_resamples={n_rs} < min {N_NULL_RESAMPLES_MIN}"
            )
        if n_rs < N_NULL_RESAMPLES_TARGET:
            raise PreflightError(
                f"incomplete resample count {n_rs}; "
                f"require ≥ {N_NULL_RESAMPLES_TARGET} for production"
            )

    return {
        "ok": True,
        "n_records": len(expected_ids),
        "routing_sha256": routing_hashes,
        "activation_sha256": activation_hashes,
        "catalog_metadata_verified": True,
        "manifest_ok": True,
        "n_null_resamples": n_null_resamples,
        "n_null_resamples_min": N_NULL_RESAMPLES_MIN,
        "n_null_resamples_target": N_NULL_RESAMPLES_TARGET,
    }


def verify_routing_input_provenance(
    *,
    root: Path | None = None,
    manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify committed routing/activation manifest provenance for analysis."""
    from routerinterp.representations.t012.spec_d import REUSE_ROUTING_VOLUME_REMOTE

    root = root or repo_root()
    if manifest is None:
        manifest = build_routing_activation_manifest(root)
    if not manifest.get("ok"):
        return {"ok": False, "reason": "manifest_not_ok", "manifest": manifest}
    remote = str(manifest.get("routing_volume_remote") or "")
    if remote != REUSE_ROUTING_VOLUME_REMOTE:
        return {
            "ok": False,
            "reason": "routing_volume_remote_mismatch",
            "expected": REUSE_ROUTING_VOLUME_REMOTE,
            "got": remote,
        }
    n = int(manifest.get("n_records") or 0)
    ids = list(manifest.get("record_ids") or [])
    if n != 120 or len(ids) != 120:
        return {"ok": False, "reason": "record_count_mismatch", "n": n}
    return {
        "ok": True,
        "routing_volume_remote": remote,
        "n_records": n,
        "source": manifest.get("source"),
        "loaded_from_committed_prep_manifest": bool(
            manifest.get("loaded_from_committed_prep_manifest")
        ),
        "manifest_ok": True,
    }


def seal_calibration_artifacts(
    *,
    retrieved_dir: Path,
    git_commit_sha: str,
    billing: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Seal calibration.json (+ acceptance if present) after verified retrieve."""
    retrieved_dir = Path(retrieved_dir)
    cal = retrieved_dir / "calibration.json"
    if not cal.is_file():
        raise PreflightError(f"missing calibration.json under {retrieved_dir}")
    digest = hashlib.sha256(cal.read_bytes()).hexdigest()
    acc_path = retrieved_dir / "acceptance.json"
    acc_digest = (
        hashlib.sha256(acc_path.read_bytes()).hexdigest()
        if acc_path.is_file()
        else None
    )
    seal = {
        "ok": True,
        "task": "T012-D",
        "kind": "calibration",
        "git_commit_sha": git_commit_sha,
        "calibration_sha256": digest,
        "acceptance_sha256": acc_digest,
        "billing": billing,
        "sealed_at_unix": time.time(),
        "post_hoc_refetch": False,
    }
    (retrieved_dir / "artifact_seal.json").write_text(
        json.dumps(seal, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return seal


def justify_resource_envelope(
    *,
    n_bench_iters: int = 2,
    production_size: bool = True,
) -> dict[str, Any]:
    """Workload estimate + production-size local timing benchmark ($0)."""
    n_obs = 120 * 7
    n_tests = N_PRIMARY_TESTS
    n_boot = N_NULL_RESAMPLES_TARGET
    n_desc = 2000
    n_loto = 15
    k = 1 + 1 + 8 + 1
    flops_per_test = float(n_boot * n_obs * (k**2) * 4)
    flops_primary = flops_per_test * n_tests
    flops_desc = float(n_desc * n_obs * n_tests)
    flops_loto = flops_per_test * n_loto * 0.25
    n_cal_sims = 300 + 8 * 200 + 2 * 100
    flops_cal = float(n_cal_sims * N_NULL_RESAMPLES_MIN * n_obs * (k**2))

    from routerinterp.representations.t012.calibration_d import (
        _one_test,
        _simulate_panel,
    )

    if production_size:
        panel = _simulate_panel(
            n_topics=15, n_per_topic=8, n_transitions=7, seed=7
        )
        bench_resamples = 32
        scale_note = "production-size panel 15×8×7; timed then scaled to B"
    else:
        panel = _simulate_panel(
            n_topics=8, n_per_topic=4, n_transitions=4, seed=7
        )
        bench_resamples = 64
        scale_note = "reduced panel; scaled by n_obs"
    times = []
    for i in range(n_bench_iters):
        t0 = time.perf_counter()
        _one_test(panel, n_resamples=bench_resamples, seed=11 + i)
        times.append(time.perf_counter() - t0)
    sec_bench = float(np.mean(times))
    sec_per_resample = sec_bench / float(bench_resamples)
    analysis_sec = sec_per_resample * n_boot * n_tests
    cal_sec = sec_per_resample * N_NULL_RESAMPLES_MIN * n_cal_sims
    if not production_size:
        analysis_sec *= n_obs / (8 * 4 * 4)
        cal_sec *= n_obs / (8 * 4 * 4)

    cpu_spec = ResourceSpec(
        cpu_cores=ANALYSIS_CPU_CORES,
        memory_gib=ANALYSIS_CPU_MEMORY_GIB,
        gpu=None,
        max_runtime_seconds=ANALYSIS_CPU_MAX_RUNTIME_SECONDS,
        startup_overhead_seconds=300.0,
        scaledown_window_seconds=10.0,
        startup_timeout_seconds=300.0,
        max_containers=1,
        min_containers=0,
        retries=0,
        network_egress_gib=1.0,
        storage_gib_months=2.0,
        single_use_containers=True,
    )
    config = load_compute_config()
    est_analysis = estimate_cost(cpu_spec, config)
    cal_runtime = float(
        min(ANALYSIS_CPU_MAX_RUNTIME_SECONDS, max(cal_sec + 900.0, 1800.0))
    )
    cal_spec = ResourceSpec(
        cpu_cores=ANALYSIS_CPU_CORES,
        memory_gib=ANALYSIS_CPU_MEMORY_GIB,
        gpu=None,
        max_runtime_seconds=cal_runtime,
        startup_overhead_seconds=300.0,
        scaledown_window_seconds=10.0,
        startup_timeout_seconds=300.0,
        max_containers=1,
        min_containers=0,
        retries=0,
        network_egress_gib=1.0,
        storage_gib_months=2.0,
        single_use_containers=True,
    )
    est_cal = estimate_cost(cal_spec, config)
    combined_est = float(est_analysis.total_usd) + float(est_cal.total_usd)
    fits_runtime = (
        analysis_sec < ANALYSIS_CPU_MAX_RUNTIME_SECONDS
        and cal_sec < ANALYSIS_CPU_MAX_RUNTIME_SECONDS
    )
    envelope_covers = (
        float(est_cal.total_usd) <= PROJECTED_CALIBRATION_CPU_ENVELOPE_USD
        and float(est_analysis.total_usd) <= PROJECTED_ANALYSIS_CPU_ENVELOPE_USD
        and combined_est <= PROJECTED_COMBINED_CPU_ENVELOPE_USD
    )
    justified = {
        "ok": bool(fits_runtime and envelope_covers),
        "combined_envelope_usd": PROJECTED_COMBINED_CPU_ENVELOPE_USD,
        "analysis_envelope_usd": PROJECTED_ANALYSIS_CPU_ENVELOPE_USD,
        "calibration_envelope_usd": PROJECTED_CALIBRATION_CPU_ENVELOPE_USD,
        "platform_estimate_analysis_usd": float(est_analysis.total_usd),
        "platform_estimate_calibration_usd": float(est_cal.total_usd),
        "platform_estimate_combined_usd": combined_est,
        "reconciled": envelope_covers,
        "workload": {
            "n_primary_tests": n_tests,
            "n_null_resamples_target": n_boot,
            "n_descriptive_bootstrap": n_desc,
            "approx_n_obs_per_test": n_obs,
            "approx_flops_primary": flops_primary,
            "approx_flops_descriptive": flops_desc,
            "approx_flops_loto": flops_loto,
            "approx_flops_calibration": flops_cal,
            "n_calibration_sims_prespecified": n_cal_sims,
        },
        "benchmark": {
            "production_size": production_size,
            "n_iters": n_bench_iters,
            "bench_resamples": bench_resamples,
            "sec_per_bench_mean": sec_bench,
            "sec_per_resample": sec_per_resample,
            "scaled_analysis_wall_seconds_est": analysis_sec,
            "scaled_calibration_wall_seconds_est": cal_sec,
            "analysis_fits_max_runtime": analysis_sec
            < ANALYSIS_CPU_MAX_RUNTIME_SECONDS,
            "calibration_fits_max_runtime": cal_sec
            < ANALYSIS_CPU_MAX_RUNTIME_SECONDS,
            "note": (
                scale_note
                + "; Modal wall includes I/O/startup; envelopes include headroom."
            ),
        },
        "justification": (
            f"Combined ${PROJECTED_COMBINED_CPU_ENVELOPE_USD:.2f} covers Modal CPU "
            f"calibration (~${PROJECTED_CALIBRATION_CPU_ENVELOPE_USD:.2f}) plus "
            f"genuine analysis (~${PROJECTED_ANALYSIS_CPU_ENVELOPE_USD:.2f}). "
            f"Production-size timing estimates ~{cal_sec:.0f}s calibration and "
            f"~{analysis_sec:.0f}s analysis vs platform estimates "
            f"${float(est_cal.total_usd):.2f}/${float(est_analysis.total_usd):.2f}."
        ),
    }
    if not justified["ok"]:
        justified["reason"] = (
            "runtime_or_envelope_mismatch"
            if not fits_runtime
            else "platform_estimate_exceeds_envelope"
        )
    return justified
