"""Execution of individual parallel-campaign statistical units on Modal."""

from __future__ import annotations

import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r1.contrasts import contrast_mask
from routerinterp.representations.ipr03_r1.spec import STAT_PINS
from routerinterp.representations.ipr03_r5.aggregation import (
    frozen_unit_ids,
    input_binding,
)
from routerinterp.representations.ipr03_r5.parallel_campaign import (
    CAMPAIGN_ID,
    INVOCATION_ID,
    N_BOOTSTRAP,
    N_PERMUTATIONS,
    R54_BINDING_SHA256,
    R54_REMOTE_OUTPUT,
    R54_UNIT_ID,
    R54_UNIT_SHA256,
    SELECTED_ITERATION,
    SUPPLEMENT_ID,
    atomic_write_json,
    file_digest,
    import_r54_unit,
    lifecycle_dir,
    load_completed_unit,
    r54_identity_compatible,
    read_json,
    unit_dir,
    valid_sha,
    write_unit_result,
)

LOCK_RELATIVE = "execution_records/ipr_03_r4_1/methodology_lock.json"


def lock_path() -> Path:
    from routerinterp.execution.budget_types import repo_root

    return Path(repo_root()) / LOCK_RELATIVE


def load_inputs() -> dict[str, Any]:
    from routerinterp.representations.ipr03_r2.cpu_worker import (
        _packaged_production_inputs,
    )
    from routerinterp.representations.ipr03_r4.integrity import verify_input_integrity
    from routerinterp.representations.ipr03_r4.locks import enforce_methodology_lock

    payload = _packaged_production_inputs()
    integrity = verify_input_integrity(payload, fixture_inputs=False)
    lock = enforce_methodology_lock(lock_path())
    features = {
        int(k): np.asarray(v, dtype=np.float64)
        for k, v in payload["features_by_iter"].items()
    }
    binding = input_binding(
        records=list(payload["records"]),
        texts=list(payload["texts"]),
        features_by_iter=features,
        n_bootstrap=N_BOOTSTRAP,
        n_permutations=N_PERMUTATIONS,
        selected_iteration=SELECTED_ITERATION,
    )
    if binding["binding_sha256"] != R54_BINDING_SHA256:
        raise PreflightError(
            "production input binding differs from the accepted R5.4 binding "
            f"{R54_BINDING_SHA256}: {binding['binding_sha256']}"
        )
    return {
        **payload,
        "features_by_iter": features,
        "integrity": integrity,
        "methodology_lock_sha256": lock["lock_sha256"],
        "binding": binding,
    }


def split_unit(unit_id: str) -> tuple[str, int]:
    if unit_id not in frozen_unit_ids():
        raise PreflightError(f"unit {unit_id!r} is outside the frozen workload")
    contrast, iteration = unit_id.rsplit("__iter_", 1)
    return contrast, int(iteration)


def compute_unit(inputs: dict[str, Any], unit_id: str) -> dict[str, Any]:
    from routerinterp.representations.ipr03_r2.nine_contrast import (
        run_single_contrast,
    )
    from routerinterp.representations.ipr03_r5.optimization import (
        lexical_matrix_cache,
    )

    contrast, iteration = split_unit(unit_id)
    lengths = inputs.get("lengths")
    with lexical_matrix_cache():
        result = run_single_contrast(
            contrast=contrast,
            features=inputs["features_by_iter"][iteration],
            records=list(inputs["records"]),
            texts=list(inputs["texts"]),
            topics=list(inputs["topics"]),
            lengths=(
                np.asarray(lengths, dtype=np.float64) if lengths is not None else None
            ),
            n_bootstrap=N_BOOTSTRAP,
            n_permutations=N_PERMUTATIONS,
            permutation_seed=STAT_PINS["permutation_seed"] + 1000 * iteration,
            compute_genuine_residualized_logistic_probe=True,
        )
    result["unit_id"] = unit_id
    result["iteration"] = iteration
    result["binding_sha256"] = inputs["binding"]["binding_sha256"]
    return result


def compute_supplement(
    inputs: dict[str, Any], source_checkpoint: Path
) -> dict[str, Any]:
    from routerinterp.representations.ipr03_r5.optimization import (
        lexical_matrix_cache,
    )
    from routerinterp.representations.ipr03_r5.residualized_logistic_probe import (
        nested_residualized_logistic_probe,
    )

    source_checkpoint = Path(source_checkpoint)
    digest = file_digest(source_checkpoint)
    if digest != R54_UNIT_SHA256:
        raise PreflightError("R5.4 source checkpoint differs from the accepted hash")
    contrast, iteration = split_unit(R54_UNIT_ID)
    include, labels = contrast_mask(list(inputs["records"]), contrast)
    idx = np.where(include)[0]
    with lexical_matrix_cache():
        probe = nested_residualized_logistic_probe(
            features=inputs["features_by_iter"][iteration][idx],
            labels=labels[idx],
            topics=[inputs["topics"][i] for i in idx],
            texts=[inputs["texts"][i] for i in idx],
            n_bootstrap=N_BOOTSTRAP,
            bootstrap_seed=STAT_PINS["bootstrap_seed"],
        )
    if file_digest(source_checkpoint) != R54_UNIT_SHA256:
        raise PreflightError("R5.4 source checkpoint changed during supplementation")
    return {
        "ok": bool(probe.get("ok")),
        "kind": "r54_genuine_residualized_logistic_probe_supplement",
        "unit_id": R54_UNIT_ID,
        "contrast": contrast,
        "iteration": iteration,
        "source_checkpoint_sha256": R54_UNIT_SHA256,
        "source_execution_git_sha": "7c106a3ded7f9139695082fa11e8bedf85e1c280",
        "accepted_statistics_recomputed": False,
        "binding_sha256": inputs["binding"]["binding_sha256"],
        "n_bootstrap": N_BOOTSTRAP,
        "genuine_residualized_logistic_probe": probe,
    }


def execute_assignment(
    payload: dict[str, Any],
    *,
    output_dir: Path,
    volume_root: Path = Path("/models"),
) -> dict[str, Any]:
    from routerinterp.representations.ipr03_r5.parallel_authorization import (
        require_parallel_campaign_authorized,
    )

    require_parallel_campaign_authorized(payload)
    execution_git_sha = str(payload.get("execution_git_sha") or "")
    if not valid_sha(execution_git_sha):
        raise PreflightError("parallel worker requires the exact execution git SHA")
    unit_id = str(payload.get("unit_id") or "")
    worker_id = str(payload.get("worker_id") or "")
    output_dir = Path(output_dir)
    started = time.perf_counter()
    started_unix = time.time()
    directory = unit_dir(output_dir, unit_id)
    try:
        assignment_path = lifecycle_dir(output_dir) / "assignments" / f"{unit_id}.json"
        if not assignment_path.is_file():
            raise PreflightError(f"unit {unit_id} has no persisted assignment")
        assignment = read_json(assignment_path)
        if assignment.get("worker_id") != worker_id:
            raise PreflightError(f"unit {unit_id} is assigned to another worker")
        if (directory / "completion.json").is_file():
            raise PreflightError(
                f"unit {unit_id} is already complete; duplicate refused"
            )
        inputs = load_inputs()
        binding_sha256 = inputs["binding"]["binding_sha256"]
        if unit_id == SUPPLEMENT_ID:
            source = (
                Path(volume_root)
                / R54_REMOTE_OUTPUT
                / "checkpoints"
                / f"chunk_{R54_UNIT_ID}.json"
            )
            result = compute_supplement(inputs, source)
            kind = "r54_supplement"
        else:
            result = compute_unit(inputs, unit_id)
            kind = "statistical_unit"
        result["execution_git_sha"] = execution_git_sha
        result["invocation_id"] = INVOCATION_ID
        result["campaign_id"] = CAMPAIGN_ID
        result["worker_id"] = worker_id
        seconds = time.perf_counter() - started
        if not result.get("ok"):
            raise PreflightError(
                f"unit {unit_id} did not complete successfully: {result.get('reason')}"
            )
        completion = write_unit_result(
            output_dir,
            unit_id=unit_id,
            payload=result,
            binding_sha256=binding_sha256,
            seconds=seconds,
            execution_git_sha=execution_git_sha,
            invocation_id=INVOCATION_ID,
            worker_id=worker_id,
            kind=kind,
        )
        atomic_write_json(
            directory / "runtime.json",
            {
                "unit_id": unit_id,
                "worker_id": worker_id,
                "started_at_unix": started_unix,
                "finished_at_unix": time.time(),
                "seconds_including_input_load": seconds,
                "execution_git_sha": execution_git_sha,
                "modal_task_id": __import__("os").environ.get("MODAL_TASK_ID"),
            },
        )
        return {
            "ok": True,
            "unit_id": unit_id,
            "worker_id": worker_id,
            "seconds": seconds,
            "result_sha256": completion["result_sha256"],
        }
    except Exception as exc:  # noqa: BLE001
        atomic_write_json(
            lifecycle_dir(output_dir) / "failures" / f"{unit_id or 'unknown'}.json",
            {
                "ok": False,
                "unit_id": unit_id,
                "worker_id": worker_id,
                "execution_git_sha": execution_git_sha,
                "error": {"type": type(exc).__name__, "message": str(exc)},
                "traceback": traceback.format_exc(),
                "automatic_retry": False,
                "failed_at_unix": time.time(),
            },
        )
        raise


def prepare_campaign(
    output_dir: Path, *, volume_root: Path = Path("/models")
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    r54_root = Path(volume_root) / R54_REMOTE_OUTPUT
    identity_path = r54_root / "campaign_identity.json"
    if not identity_path.is_file():
        raise PreflightError("R5.4 campaign identity is missing on the volume")
    compatibility = r54_identity_compatible(read_json(identity_path))
    source = r54_root / "checkpoints" / f"chunk_{R54_UNIT_ID}.json"
    imported = import_r54_unit(source, output_dir)
    if file_digest(source) != R54_UNIT_SHA256:
        raise PreflightError("R5.4 source checkpoint changed during import")
    loaded = load_completed_unit(
        output_dir, R54_UNIT_ID, binding_sha256=R54_BINDING_SHA256
    )
    if loaded is None:
        raise PreflightError("imported R5.4 unit is unavailable")
    record = {
        "r54_identity_compatibility": compatibility,
        "imported_unit": imported,
        "source_checkpoint": str(source),
        "source_checkpoint_sha256": file_digest(source),
    }
    atomic_write_json(lifecycle_dir(output_dir) / "r54_compatibility.json", record)
    return record
