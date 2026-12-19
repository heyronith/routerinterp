"""T011-R2-D Modal CPU analysis job preparation ($0; no paid launch).

Builds a justified resource envelope, projected expenditure, runtime limits,
watchdog, artifact persistence plan, and verified termination procedure for
analyzing preserved Path-C activations on Modal CPU. Local verification uses
lightweight synthetic fixtures only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.execution.budget import (
    PreflightError,
    estimate_cost,
    load_compute_config,
)
from routerinterp.execution.budget_types import ResourceSpec
from routerinterp.representations.t011_r2.metrics import (
    median_per_iteration_global_spearman,
    topic_clustered_bootstrap_projection_spearman,
)
from routerinterp.representations.t011_r2.spec import (
    ANALYSIS_CPU_APP_NAME,
    ANALYSIS_CPU_CORES,
    ANALYSIS_CPU_MAX_RUNTIME_SECONDS,
    ANALYSIS_CPU_MEMORY_GIB,
    ANALYSIS_CPU_PROJECTED_ENVELOPE_USD,
    ANALYSIS_CPU_RUN_ID,
    ANALYSIS_CPU_STARTUP_TIMEOUT_SECONDS,
    ANALYSIS_CPU_WATCHDOG_SECONDS,
    CPU_ANALYSIS_AUTHORIZED,
    EXECUTION_SHA_T011_R2_B,
    GPU_EXECUTION_AUTHORIZED,
    MODELS_VOLUME_NAME,
    N_BOOTSTRAP,
    N_ITERATIONS,
    PAIRED_EXTRACTION_SEAL_COMMIT,
    TASK_ID,
    VOLUME_REMOTE_PREFIX,
)


def analysis_cpu_resource_spec() -> ResourceSpec:
    return ResourceSpec(
        cpu_cores=ANALYSIS_CPU_CORES,
        memory_gib=ANALYSIS_CPU_MEMORY_GIB,
        gpu=None,
        max_runtime_seconds=ANALYSIS_CPU_MAX_RUNTIME_SECONDS,
        startup_overhead_seconds=60.0,
        scaledown_window_seconds=10.0,
        startup_timeout_seconds=ANALYSIS_CPU_STARTUP_TIMEOUT_SECONDS,
        max_containers=1,
        min_containers=0,
        retries=0,
        network_egress_gib=2.0,
        storage_gib_months=5.0,
    )


def projected_analysis_cpu_envelope() -> dict[str, Any]:
    """Justified conservative envelope for one CPU analyze container."""
    if GPU_EXECUTION_AUTHORIZED:
        raise PreflightError(
            "CPU analysis prep refuses while GPU_EXECUTION_AUTHORIZED is True"
        )
    config = load_compute_config()
    spec = analysis_cpu_resource_spec()
    estimate = estimate_cost(spec, config)
    expected = float(estimate.total_usd)
    conservative = max(expected * 1.5, float(ANALYSIS_CPU_PROJECTED_ENVELOPE_USD))
    return {
        "ok": True,
        "task": TASK_ID,
        "run_id": ANALYSIS_CPU_RUN_ID,
        "app_name": ANALYSIS_CPU_APP_NAME,
        "gpu": None,
        "paid_execution_authorized": bool(CPU_ANALYSIS_AUTHORIZED),
        "cpu_analysis_authorized": bool(CPU_ANALYSIS_AUTHORIZED),
        "preparation_budget_usd": 0.0,
        "resource_spec": {
            "cpu_cores": ANALYSIS_CPU_CORES,
            "memory_gib": ANALYSIS_CPU_MEMORY_GIB,
            "max_runtime_seconds": ANALYSIS_CPU_MAX_RUNTIME_SECONDS,
            "startup_timeout_seconds": ANALYSIS_CPU_STARTUP_TIMEOUT_SECONDS,
            "watchdog_seconds": ANALYSIS_CPU_WATCHDOG_SECONDS,
            "max_containers": 1,
            "retries": 0,
        },
        "projected_usd": {
            "expected_from_pricing": round(expected, 6),
            "conservative_envelope_usd": round(conservative, 6),
            "justification": (
                "Single 8-core / 32 GiB CPU container for N_BOOTSTRAP=2000 "
                "projection gates over 120×8×1536 activations; 1.5× pricing "
                "estimate floored at ANALYSIS_CPU_PROJECTED_ENVELOPE_USD."
            ),
        },
        "runtime_limits": {
            "max_runtime_seconds": ANALYSIS_CPU_MAX_RUNTIME_SECONDS,
            "startup_timeout_seconds": ANALYSIS_CPU_STARTUP_TIMEOUT_SECONDS,
            "aggregate_watchdog_seconds": ANALYSIS_CPU_WATCHDOG_SECONDS,
        },
        "artifact_persistence": {
            "models_volume": MODELS_VOLUME_NAME,
            "remote_prefix": f"{VOLUME_REMOTE_PREFIX}/cpu_analysis",
            "inputs": [
                "preserved Path-C session activation trees from paired extraction",
                "committed retrieve.json / artifact_hashes.json at "
                f"{PAIRED_EXTRACTION_SEAL_COMMIT[:12]}",
            ],
            "outputs": [
                "analyze.json (runtime-sealed into stage_hashes.json)",
                "activation_integrity.json",
                "billing export after run",
            ],
        },
        "verified_termination": {
            "procedure": (
                "AggregateWatchdog + stop_and_verify_by_app_id; require "
                "verified_termination and STOPPED stop_evidence before retrieve "
                "of analysis outputs"
            ),
            "reuse": "routerinterp.execution.modal_cancel.stop_and_verify_by_app_id",
        },
        "bindings": {
            "extraction_execution_sha": EXECUTION_SHA_T011_R2_B,
            "paired_extraction_seal_commit": PAIRED_EXTRACTION_SEAL_COMMIT,
            "n_bootstrap": N_BOOTSTRAP,
            "n_iterations": N_ITERATIONS,
        },
        "pricing_retrieved_date": (config.get("pricing") or {}).get("retrieved_date"),
    }


def write_synthetic_projection_fixture(dest: Path) -> dict[str, Any]:
    """Lightweight synthetic arrays for local $0 verification of the gate path."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261218)
    n_records = 24
    n_topics = 6
    topics = [f"t{i % n_topics}" for i in range(n_records)]
    base = rng.normal(size=(n_records, N_ITERATIONS))
    left = base + rng.normal(scale=0.05, size=base.shape)
    right = left + rng.normal(scale=0.1, size=base.shape)
    # JSON arrays (not .npy) so fixtures remain git-committable under *.npy ignore.
    (dest / "left.json").write_text(
        json.dumps(left.tolist()) + "\n", encoding="utf-8"
    )
    (dest / "right.json").write_text(
        json.dumps(right.tolist()) + "\n", encoding="utf-8"
    )
    (dest / "topics.json").write_text(
        json.dumps(topics, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "ok": True,
        "dest": str(dest),
        "n_records": n_records,
        "n_iterations": N_ITERATIONS,
        "n_topics": n_topics,
        "synthetic": True,
        "fixture_format": "json",
    }


def verify_synthetic_projection_fixture(
    fixture_dir: Path,
    *,
    n_bootstrap: int = 64,
) -> dict[str, Any]:
    """Local CPU verification of projection gate plumbing (not scientific)."""
    fixture_dir = Path(fixture_dir)
    left = np.asarray(
        json.loads((fixture_dir / "left.json").read_text(encoding="utf-8")),
        dtype=float,
    )
    right = np.asarray(
        json.loads((fixture_dir / "right.json").read_text(encoding="utf-8")),
        dtype=float,
    )
    topics = json.loads((fixture_dir / "topics.json").read_text(encoding="utf-8"))
    observed = median_per_iteration_global_spearman(left, right)
    boot = topic_clustered_bootstrap_projection_spearman(
        left, right, topics, seed=20261218, n_bootstrap=n_bootstrap
    )
    return {
        "ok": True,
        "synthetic": True,
        "scientific_interpretation": False,
        "observed_median": observed,
        "n_defined_iterations": boot.get("n_defined_iterations"),
        "n_valid_bootstrap_replicates": boot.get("n_valid_bootstrap_replicates"),
        "n_bootstrap_requested": n_bootstrap,
        "ci95_width": boot.get("ci95_width"),
        "paid_modal_execution": False,
    }


def build_cpu_analysis_preparation_report(
    *,
    fixture_dir: Path | None = None,
) -> dict[str, Any]:
    envelope = projected_analysis_cpu_envelope()
    fixture_report = None
    if fixture_dir is not None:
        write_synthetic_projection_fixture(fixture_dir)
        fixture_report = verify_synthetic_projection_fixture(fixture_dir)
    return {
        "ok": True,
        "task": TASK_ID,
        "preparation_budget_usd": 0.0,
        "paid_modal_execution": False,
        "genuine_analysis_executed": False,
        "envelope": envelope,
        "local_synthetic_fixture": fixture_report,
        "stop": (
            "CPU analysis job prepared only; no paid Modal execution, no genuine "
            "analyze, no scientific interpretation, no T012"
        ),
    }
