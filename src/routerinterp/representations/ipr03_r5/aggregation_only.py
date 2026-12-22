"""IPR-03-R5.9 aggregation-only recovery from verified R5.8 results.

This path aggregates the 105 completed statistical units and the logistic-probe
supplement. It has no statistical-unit computation and cannot schedule workers.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import time
import traceback
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r5.aggregation import frozen_unit_ids
from routerinterp.representations.ipr03_r5.durable_reconciliation import (
    verify_unit_artifacts,
)
from routerinterp.representations.ipr03_r5.parallel_campaign import (
    CAMPAIGN_ID,
    R54_BINDING_SHA256,
    R54_UNIT_ID,
    R54_UNIT_SHA256,
    SUPPLEMENT_ID,
    WORKER_HOURLY_USD,
    atomic_write_json,
    lifecycle_dir,
    read_json,
    scientific_dir,
    unit_dir,
)

TASK_ID = "IPR-03-R5.9"
BASELINE_SHA = "9fc814071a53d183c5c65ca193b266c007243611"
INVOCATION_ID = "IPR-03-R5_9-production-1"
REMOTE_OUTPUT = f"ipr03_r5_9/cpu_statistical_analysis/{CAMPAIGN_ID}"
SOURCE_INVOCATION = "IPR-03-R5_8-production-1"
SOURCE_EXECUTION_SHA = "3b0f3a92570fa4685facd0cfb211b56dcd23b7e2"
SOURCE_REMOTE_OUTPUT = f"ipr03_r5_8/cpu_statistical_analysis/{CAMPAIGN_ID}"
PRESERVED_MANIFEST = (
    "execution_records/ipr_03_r5_9/prelaunch/preserved_r5_8_manifest.json"
)
ARCHIVE_DIRECTORY = "preserved_r5_8"
REQUIRED_DIRECTORIES = 106
REQUIRED_STATISTICAL_UNITS = 105
PARTIAL_DIRECTION_FILES = 214

NONPREEMPTIBLE_PRICE_MULTIPLIER = 3.0
AGGREGATION_HOURLY_USD = WORKER_HOURLY_USD * NONPREEMPTIBLE_PRICE_MULTIPLIER
OBSERVED_R58_AGGREGATION_SECONDS = 75.19155192375183
PROPOSED_TIMEOUT_SECONDS = 1800
PROPOSED_CEILING_USD = 0.949536
PRIOR_CUMULATIVE_USD = 7.85532005
ORIGINAL_CUMULATIVE_CEILING_USD = 15.0

TERMINAL_STATES = {
    "completed",
    "stopped_aggregation_failure",
    "stopped_preservation_failure",
    "stopped_preflight_failure",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def repo_root() -> Path:
    from routerinterp.execution.budget_types import repo_root as root

    return Path(root())


def load_manifest(root: Path | None = None) -> dict[str, Any]:
    path = Path(root or repo_root()) / PRESERVED_MANIFEST
    if not path.is_file():
        raise PreflightError(f"preserved R5.8 manifest is missing: {path}")
    manifest = read_json(path)
    archive = Path(root or repo_root()) / manifest["archive_manifest"]
    if (
        not archive.is_file()
        or sha256_file(archive) != manifest["archive_manifest_sha256"]
    ):
        raise PreflightError("archived R5.8 hash manifest changed")
    return manifest


def verify_source_files(source_dir: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """Check every archived R5.8 file in the source directory against its hash."""
    source_dir = Path(source_dir)
    problems = []
    for item in manifest["files"]:
        path = source_dir / item["relative_path"]
        if not path.is_file():
            problems.append(f"missing {item['relative_path']}")
        elif sha256_file(path) != item["sha256"]:
            problems.append(f"hash differs: {item['relative_path']}")
    expected = {item["relative_path"] for item in manifest["files"]}
    actual = {
        str(path.relative_to(source_dir))
        for path in source_dir.rglob("*")
        if path.is_file()
    }
    unexpected = sorted(actual - expected)
    if unexpected:
        problems.append(f"unexpected source files: {unexpected[:10]}")
    if problems:
        raise PreflightError(
            "preserved R5.8 source failed verification: " + "; ".join(problems[:20])
        )
    return {
        "ok": True,
        "n_files": len(manifest["files"]),
        "n_git_ignored_files": sum(
            bool(item.get("git_ignored")) for item in manifest["files"]
        ),
        "partial_direction_files": sum(
            item["relative_path"].startswith("scientific/directions/")
            for item in manifest["files"]
        ),
    }


def verify_durable_units(
    campaign_dir: Path, manifest: dict[str, Any]
) -> list[dict[str, Any]]:
    """Verify all 106 durable result directories, their hashes and binding."""
    campaign_dir = Path(campaign_dir)
    expected: dict[str, dict[str, str]] = {}
    for item in manifest["files"]:
        rel = item["relative_path"]
        if rel.startswith("scientific/units/"):
            _, _, unit_id, name = rel.split("/", 3)
            expected.setdefault(unit_id, {})[name] = item["sha256"]
    required = set(manifest["preserved_unit_directories"])
    frozen = set(frozen_unit_ids())
    if len(required) != REQUIRED_DIRECTORIES or SUPPLEMENT_ID not in required:
        raise PreflightError("preserved manifest does not list 106 result directories")
    if (
        required - {SUPPLEMENT_ID} != frozen
        or len(frozen) != REQUIRED_STATISTICAL_UNITS
    ):
        raise PreflightError("preserved statistical units differ from the frozen set")
    units_root = scientific_dir(campaign_dir) / "units"
    present = (
        {path.name for path in units_root.iterdir() if path.is_dir()}
        if units_root.is_dir()
        else set()
    )
    if present != required:
        raise PreflightError(
            "durable result directories differ from the preserved set: "
            f"missing={sorted(required - present)} "
            f"unexpected={sorted(present - required)}"
        )
    verified = []
    for unit_id in sorted(required):
        payload, completion = verify_unit_artifacts(
            campaign_dir, unit_id, expected_files=expected.get(unit_id)
        )
        if completion.get("binding_sha256") != R54_BINDING_SHA256:
            raise PreflightError(f"unit {unit_id} has another scientific binding")
        verified.append(
            {
                "unit_id": unit_id,
                "result_sha256": completion["result_sha256"],
                "binding_sha256": completion["binding_sha256"],
                "invocation_id": completion.get("invocation_id"),
                "execution_git_sha": completion.get("execution_git_sha"),
                "completion_status": completion.get("status"),
                "probe_method": (
                    payload.get("genuine_residualized_logistic_probe") or {}
                ).get("method"),
            }
        )
    r54 = unit_dir(campaign_dir, R54_UNIT_ID) / "result.json"
    if sha256_file(r54) != R54_UNIT_SHA256:
        raise PreflightError("accepted R5.4 unit differs from its accepted hash")
    return verified


def _copy_verified(source: Path, target: Path, digest: str) -> str:
    if target.is_file():
        if sha256_file(target) != digest:
            raise PreflightError(f"existing copy differs from archived hash: {target}")
        return "already_present"
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.{time.time_ns()}.tmp")
    shutil.copyfile(source, temporary)
    if sha256_file(temporary) != digest:
        temporary.unlink(missing_ok=True)
        raise PreflightError(f"copy failed hash verification: {target}")
    os.replace(temporary, target)
    return "copied"


def preserve_source(
    source_dir: Path,
    output_dir: Path,
    *,
    root: Path | None = None,
    copy_scientific_inputs: bool = True,
) -> dict[str, Any]:
    """Archive the complete R5.8 output and copy verified units for aggregation.

    The archive under ``lifecycle/preserved_r5_8`` keeps every R5.8 file,
    including the partial direction exports and the failed preflight record.
    Only verified unit files and the campaign identity are placed in the
    scientific directory used by aggregation.
    """
    manifest = load_manifest(root)
    source_check = verify_source_files(source_dir, manifest)
    source_units = verify_durable_units(source_dir, manifest)
    output_dir = Path(output_dir)
    archive = lifecycle_dir(output_dir) / ARCHIVE_DIRECTORY
    archived = 0
    for item in manifest["files"]:
        status = _copy_verified(
            Path(source_dir) / item["relative_path"],
            archive / item["relative_path"],
            item["sha256"],
        )
        archived += status == "copied"
    verify_source_files(archive, manifest)
    if not copy_scientific_inputs:
        return {
            "source_check": source_check,
            "archived_files_copied": archived,
            "verified_source_directories": len(source_units),
        }

    copied_units = 0
    for item in manifest["files"]:
        rel = item["relative_path"]
        if (
            rel.startswith("scientific/units/")
            or rel == "scientific/campaign_identity.json"
        ):
            status = _copy_verified(
                Path(source_dir) / rel, output_dir / rel, item["sha256"]
            )
            copied_units += status == "copied"
    units = verify_durable_units(output_dir, manifest)
    identity = read_json(scientific_dir(output_dir) / "campaign_identity.json")
    if identity.get("campaign_id") != CAMPAIGN_ID or (
        identity.get("scientific_binding", {}).get("binding_sha256")
        != R54_BINDING_SHA256
    ):
        raise PreflightError("campaign identity differs from the preserved campaign")
    record = {
        "task": TASK_ID,
        "invocation_id": INVOCATION_ID,
        "source_invocation_id": SOURCE_INVOCATION,
        "source_execution_git_sha": SOURCE_EXECUTION_SHA,
        "source_check": source_check,
        "archive_directory": f"lifecycle/{ARCHIVE_DIRECTORY}",
        "archived_files_copied": archived,
        "scientific_input_files_copied": copied_units,
        "verified_source_directories": len(source_units),
        "verified_directories": len(units),
        "verified_statistical_units": sum(
            row["unit_id"] != SUPPLEMENT_ID for row in units
        ),
        "supplement_verified": any(row["unit_id"] == SUPPLEMENT_ID for row in units),
        "statistical_units_requiring_recomputation": 0,
        "statistical_units_recomputed": False,
        "units": units,
    }
    atomic_write_json(lifecycle_dir(output_dir) / "preserved_import.json", record)
    verify_source_files(source_dir, manifest)
    return record


def execution_environment(execution_git_sha: str) -> dict[str, Any]:
    """Describe the runtime that executes aggregation, including BLAS."""
    import importlib.metadata
    import platform

    import numpy as np

    configuration: dict[str, Any] = {}
    try:
        configuration = np.__config__.show(mode="dicts")
    except Exception as exc:  # configuration reporting must not hide the run
        configuration = {"error": f"{type(exc).__name__}: {exc}"}
    dependencies = configuration.get("Build Dependencies") or {}
    cpuinfo = {}
    cpuinfo_path = Path("/proc/cpuinfo")
    if cpuinfo_path.is_file():
        for line in cpuinfo_path.read_text(errors="replace").splitlines():
            if ":" not in line:
                continue
            key, value = (part.strip() for part in line.split(":", 1))
            if key in {
                "model name",
                "CPU implementer",
                "CPU architecture",
                "CPU variant",
                "CPU part",
                "CPU revision",
                "Features",
                "flags",
            }:
                cpuinfo.setdefault(key, value)
    packages = {}
    for package in ("numpy", "scipy", "scikit-learn", "torch", "scipy-openblas64"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    thread_variables = (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_CORETYPE",
        "NPY_DISABLE_CPU_FEATURES",
        "MODAL_TASK_ID",
        "MODAL_CLOUD_PROVIDER",
        "MODAL_REGION",
    )
    return {
        "task": TASK_ID,
        "invocation_id": INVOCATION_ID,
        "execution_git_sha": execution_git_sha,
        "recorded_at_unix": time.time(),
        "cpu_architecture": platform.machine(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "cpuinfo": cpuinfo,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "blas": dependencies.get("blas"),
        "lapack": dependencies.get("lapack"),
        "numpy_simd_extensions": configuration.get("SIMD Extensions"),
        "numpy_machine_information": configuration.get("Machine Information"),
        "installed_packages": packages,
        "thread_environment": {name: os.environ.get(name) for name in thread_variables},
    }


def record_execution_environment(
    output_dir: Path, execution_git_sha: str
) -> dict[str, Any]:
    record = execution_environment(execution_git_sha)
    atomic_write_json(
        lifecycle_dir(Path(output_dir)) / "execution_environment.json", record
    )
    return record


def _write_state(output_dir: Path, **fields: Any) -> dict[str, Any]:
    state = {
        "task": TASK_ID,
        "campaign_id": CAMPAIGN_ID,
        "invocation_id": INVOCATION_ID,
        "statistical_workers_launched": 0,
        "automatic_retry": False,
        "updated_at_unix": time.time(),
        **fields,
    }
    atomic_write_json(lifecycle_dir(output_dir) / "aggregation_state.json", state)
    return state


def run_aggregation_only(
    output_dir: Path,
    *,
    source_dir: Path,
    execution_git_sha: str,
    volume_root: Path = Path("/models"),
    root: Path | None = None,
) -> dict[str, Any]:
    """Preserve R5.8 results, run the preflight, and aggregate existing units."""
    from routerinterp.representations.ipr03_r4.benchmark import verify_artifact_seal
    from routerinterp.representations.ipr03_r5.aggregation_only_authorization import (
        require_aggregation_authorized,
    )
    from routerinterp.representations.ipr03_r5.parallel_aggregation import (
        final_aggregation,
        run_routing_preflight_before_outputs,
    )

    require_aggregation_authorized(
        {"campaign_id": CAMPAIGN_ID, "invocation_id": INVOCATION_ID}
    )
    if len(execution_git_sha) != 40:
        raise PreflightError("aggregation requires the exact execution git SHA")
    output_dir = Path(output_dir)
    scientific = scientific_dir(output_dir)
    if (scientific / "artifact_seal.json").is_file():
        verification = verify_artifact_seal(scientific)
        return {
            **read_json(scientific / "summary.json"),
            "artifact_seal_verified": verification["seal_verified"],
            "recognized_existing_aggregation": True,
        }
    state_path = lifecycle_dir(output_dir) / "aggregation_state.json"
    if state_path.is_file() and read_json(state_path).get("status") in (
        TERMINAL_STATES - {"completed"}
    ):
        raise PreflightError(
            "aggregation-only invocation already stopped; retry refused"
        )

    started = time.time()
    try:
        preserve_source(source_dir, output_dir, root=root, copy_scientific_inputs=False)
    except Exception as exc:
        _write_state(
            output_dir,
            status="stopped_preservation_failure",
            execution_git_sha=execution_git_sha,
            error={"type": type(exc).__name__, "message": str(exc)},
            traceback=traceback.format_exc(),
        )
        raise

    try:
        preflight = run_routing_preflight_before_outputs(
            output_dir, volume_root=volume_root
        )
    except Exception as exc:
        _write_state(
            output_dir,
            status="stopped_preflight_failure",
            execution_git_sha=execution_git_sha,
            error={"type": type(exc).__name__, "message": str(exc)},
            traceback=traceback.format_exc(),
            new_scientific_outputs_written=False,
        )
        raise

    try:
        preserved = preserve_source(source_dir, output_dir, root=root)
    except Exception as exc:
        _write_state(
            output_dir,
            status="stopped_preservation_failure",
            execution_git_sha=execution_git_sha,
            error={"type": type(exc).__name__, "message": str(exc)},
            traceback=traceback.format_exc(),
        )
        raise

    try:
        result = final_aggregation(
            output_dir,
            execution_git_sha=execution_git_sha,
            volume_root=volume_root,
            preflight_before_outputs=True,
        )
        verification = verify_artifact_seal(scientific)
        if not verification.get("seal_verified"):
            raise PreflightError("scientific artifact seal did not verify")
        summary = read_json(scientific / "summary.json")
        if (
            summary.get("n_units") != REQUIRED_STATISTICAL_UNITS
            or summary.get("n_genuine_residualized_logistic_probes")
            != REQUIRED_STATISTICAL_UNITS
            or summary.get("binding_sha256") != R54_BINDING_SHA256
        ):
            raise PreflightError("aggregation summary does not cover all 105 units")
        manifest = load_manifest(root)
        verify_durable_units(output_dir, manifest)
        verify_source_files(source_dir, manifest)
        verify_source_files(lifecycle_dir(output_dir) / ARCHIVE_DIRECTORY, manifest)
    except Exception as exc:
        _write_state(
            output_dir,
            status="stopped_aggregation_failure",
            execution_git_sha=execution_git_sha,
            error={"type": type(exc).__name__, "message": str(exc)},
            traceback=traceback.format_exc(),
        )
        raise

    state = _write_state(
        output_dir,
        status="completed",
        execution_git_sha=execution_git_sha,
        started_at_unix=started,
        finished_at_unix=time.time(),
        verified_directories=preserved["verified_directories"],
        routing_integrity_preflight_ok=bool(preflight.get("ok")),
        artifact_seal_verified=True,
        n_units=summary["n_units"],
        n_genuine_residualized_logistic_probes=summary[
            "n_genuine_residualized_logistic_probes"
        ],
    )
    return {**result, "aggregation_state": state}


def cost_estimate() -> dict[str, Any]:
    observed = OBSERVED_R58_AGGREGATION_SECONDS / 3600 * AGGREGATION_HOURLY_USD
    timeout = PROPOSED_TIMEOUT_SECONDS / 3600 * AGGREGATION_HOURLY_USD
    return {
        "resources": {
            "containers": 1,
            "cpu_cores": 8,
            "memory_gib": 32,
            "nonpreemptible": True,
            "price_multiplier": NONPREEMPTIBLE_PRICE_MULTIPLIER,
            "statistical_workers": 0,
        },
        "standard_hourly_usd": WORKER_HOURLY_USD,
        "nonpreemptible_hourly_usd": AGGREGATION_HOURLY_USD,
        "observed_r58_aggregation_seconds": OBSERVED_R58_AGGREGATION_SECONDS,
        "observed_duration_cost_usd": observed,
        "proposed_timeout_seconds": PROPOSED_TIMEOUT_SECONDS,
        "timeout_cost_usd": timeout,
        "proposed_maximum_additional_expenditure_usd": PROPOSED_CEILING_USD,
        "prior_r55_to_r58_expenditure_usd": PRIOR_CUMULATIVE_USD,
        "cumulative_at_proposed_maximum_usd": PRIOR_CUMULATIVE_USD
        + PROPOSED_CEILING_USD,
        "original_cumulative_ceiling_usd": ORIGINAL_CUMULATIVE_CEILING_USD,
    }
