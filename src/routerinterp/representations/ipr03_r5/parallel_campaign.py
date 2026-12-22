"""Parallel CPU campaign: identities, isolated checkpoints and aggregation."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r5.aggregation import (
    canonical_digest,
    file_digest,
    frozen_unit_ids,
)

TASK_ID = "IPR-03-R5.6"
CAMPAIGN_ID = "IPR-03-R5_6-production"
INVOCATION_ID = "IPR-03-R5_6-production-1"
REMOTE_OUTPUT = f"ipr03_r5_6/cpu_statistical_analysis/{CAMPAIGN_ID}"
FAILED_R55_CAMPAIGN_ID = "IPR-03-R5_5-production"
FAILED_R55_INVOCATION_ID = "IPR-03-R5_5-production-1"
FAILED_R55_APP_ID = "ap-xdFaYrErPcIcuI0mUzFxYu"
FAILED_R55_COST_USD = 0.00042182
ORIGINAL_CAMPAIGN_CEILING_USD = 15.0
RECOVERY_CEILING_USD = 14.99957818
SCIENTIFIC_DIR = "scientific"
LIFECYCLE_DIR = "lifecycle"
PILOT_CONCURRENCY = 2
R54_REMOTE_OUTPUT = "ipr03_r5_1/cpu_statistical_analysis/IPR-03-R5_3-production"
R54_UNIT_ID = "fear_versus_other_affect__iter_0"
R54_UNIT_SHA256 = "a142f1fd6d67258b95cafc836b6c3b5a0da88f1282cc70445ff74e008a9e6a1a"
R54_BINDING_SHA256 = "c1b8d49925077d322a493011fd3ec882942ceae8946135c956278722ecf580f0"
R54_EXECUTION_SHA = "7c106a3ded7f9139695082fa11e8bedf85e1c280"
R54_UNIT_SECONDS = 650.0746792340001

N_WORKERS = 8
WORKER_CPU = 8.0
WORKER_MEMORY_MIB = 32 * 1024
WORKER_TIMEOUT_SECONDS = 7200
ORCHESTRATOR_TIMEOUT_SECONDS = 7200
CAMPAIGN_CEILING_USD = RECOVERY_CEILING_USD
N_BOOTSTRAP = 2000
N_PERMUTATIONS = 200
SELECTED_ITERATION = 0

WORKER_HOURLY_USD = (WORKER_CPU * 0.0000131 + 32.0 * 0.00000222) * 3600.0
ORCHESTRATOR_CPU = 1.0
ORCHESTRATOR_MEMORY_GIB = 2.0
ORCHESTRATOR_HOURLY_USD = (
    ORCHESTRATOR_CPU * 0.0000131 + ORCHESTRATOR_MEMORY_GIB * 0.00000222
) * 3600.0

SUPPLEMENT_ID = f"supplement__{R54_UNIT_ID}"


def atomic_write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PreflightError(f"corrupted JSON artifact: {path}") from exc
    if not isinstance(data, dict):
        raise PreflightError(f"JSON artifact is not an object: {path}")
    return data


def valid_sha(value: Any) -> bool:
    text = str(value or "")
    return len(text) == 40 and all(ch in "0123456789abcdef" for ch in text)


def scientific_campaign_identity(
    *,
    campaign_id: str,
    binding_sha256: str,
    n_bootstrap: int = N_BOOTSTRAP,
    n_permutations: int = N_PERMUTATIONS,
    selected_iteration: int = SELECTED_ITERATION,
) -> dict[str, Any]:
    """Immutable scientific identity. Invocation execution SHAs are excluded."""
    body = {
        "stage": "cpu_statistical_analysis",
        "campaign_id": campaign_id,
        "scientific_binding": {
            "binding_sha256": binding_sha256,
            "n_bootstrap": int(n_bootstrap),
            "n_permutations": int(n_permutations),
            "selected_iteration": int(selected_iteration),
            "unit_ids": frozen_unit_ids(),
            "genuine_residualized_logistic_probe": (
                "nested_tfidf_pc_activation_residualized_logistic_probe"
            ),
        },
    }
    return {**body, "identity_sha256": canonical_digest(body)}


def r54_identity_compatible(previous: dict[str, Any]) -> dict[str, Any]:
    """Check the R5.4 identity on its scientific fields, ignoring its execution SHA."""
    binding = dict(previous.get("scientific_binding") or {})
    recorded_sha = binding.pop("execution_git_sha", None)
    expected = {
        "n_bootstrap": N_BOOTSTRAP,
        "n_permutations": N_PERMUTATIONS,
        "selected_iteration": SELECTED_ITERATION,
    }
    mismatches = {
        key: binding.get(key)
        for key, value in expected.items()
        if binding.get(key) != value
    }
    if previous.get("campaign_id") != "IPR-03-R5_3-production":
        mismatches["campaign_id"] = previous.get("campaign_id")
    if previous.get("stage") != "cpu_statistical_analysis":
        mismatches["stage"] = previous.get("stage")
    if mismatches:
        raise PreflightError(
            "R5.4 campaign identity is incompatible with the scientific "
            f"binding: {mismatches}"
        )
    return {
        "compatible": True,
        "r54_execution_git_sha": recorded_sha,
        "execution_sha_excluded_from_scientific_comparison": True,
        "scientific_binding": binding,
    }


def bind_campaign(
    output_dir: Path,
    *,
    identity: dict[str, Any],
    invocation_id: str,
    execution_git_sha: str,
    generation: int = 0,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    if not valid_sha(execution_git_sha):
        raise PreflightError("campaign invocation requires the exact execution git SHA")
    path = scientific_dir(output_dir) / "campaign_identity.json"
    if path.is_file():
        previous = read_json(path)
        if previous.get("identity_sha256") != identity["identity_sha256"]:
            raise PreflightError(
                "checkpoint resume identity differs from the campaign "
                "scientific binding"
            )
    else:
        atomic_write_json(path, identity)
    record = {
        "campaign_id": identity["campaign_id"],
        "invocation_id": invocation_id,
        "orchestrator_generation": int(generation),
        "execution_git_sha": execution_git_sha,
        "checkpoint_identity_sha256": identity["identity_sha256"],
        "stage": "cpu_statistical_analysis",
    }
    atomic_write_json(
        lifecycle_dir(output_dir)
        / "invocations"
        / f"{invocation_id}__generation_{int(generation):03d}.json",
        record,
    )
    return record


def scientific_dir(output_dir: Path) -> Path:
    return Path(output_dir) / SCIENTIFIC_DIR


def lifecycle_dir(output_dir: Path) -> Path:
    return Path(output_dir) / LIFECYCLE_DIR


def unit_dir(output_dir: Path, unit_id: str) -> Path:
    if "/" in unit_id or ".." in unit_id or not unit_id:
        raise PreflightError(f"invalid unit identity: {unit_id!r}")
    return Path(output_dir) / SCIENTIFIC_DIR / "units" / unit_id


def write_unit_result(
    output_dir: Path,
    *,
    unit_id: str,
    payload: dict[str, Any],
    binding_sha256: str,
    seconds: float,
    execution_git_sha: str,
    invocation_id: str,
    worker_id: str,
    kind: str = "statistical_unit",
) -> dict[str, Any]:
    directory = unit_dir(output_dir, unit_id)
    result_path = directory / "result.json"
    completion_path = directory / "completion.json"
    if completion_path.is_file():
        existing = read_json(completion_path)
        if result_path.is_file() and file_digest(result_path) == existing.get(
            "result_sha256"
        ):
            raise PreflightError(
                f"unit {unit_id} already has a completed result; duplicate work refused"
            )
        raise PreflightError(f"unit {unit_id} completion record is inconsistent")
    atomic_write_json(result_path, payload)
    completion = {
        "unit_id": unit_id,
        "kind": kind,
        "status": "completed",
        "result_path": f"{SCIENTIFIC_DIR}/units/{unit_id}/result.json",
        "result_sha256": file_digest(result_path),
        "binding_sha256": binding_sha256,
        "seconds": float(seconds),
        "execution_git_sha": execution_git_sha,
        "invocation_id": invocation_id,
        "worker_id": worker_id,
        "n_bootstrap": N_BOOTSTRAP,
        "n_permutations": N_PERMUTATIONS,
        "completed_at_unix": time.time(),
        "ok": bool(payload.get("ok")),
    }
    atomic_write_json(completion_path, completion)
    return completion


def load_completed_unit(
    output_dir: Path,
    unit_id: str,
    *,
    binding_sha256: str,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    directory = unit_dir(output_dir, unit_id)
    completion_path = directory / "completion.json"
    result_path = directory / "result.json"
    if not completion_path.is_file():
        if result_path.is_file():
            raise PreflightError(
                f"unit {unit_id} has a result without a completion record"
            )
        return None
    completion = read_json(completion_path)
    if completion.get("unit_id") != unit_id:
        raise PreflightError(f"completion record identity differs for {unit_id}")
    if completion.get("binding_sha256") != binding_sha256:
        raise PreflightError(f"unit {unit_id} is bound to another workload")
    if not result_path.is_file():
        raise PreflightError(f"completed unit result missing: {unit_id}")
    if file_digest(result_path) != completion.get("result_sha256"):
        raise PreflightError(f"unit {unit_id} failed content-hash verification")
    return read_json(result_path), completion


def import_r54_unit(source_checkpoint: Path, output_dir: Path) -> dict[str, Any]:
    """Copy the accepted R5.4 unit byte-for-byte and bind it to its accepted hash."""
    source_checkpoint = Path(source_checkpoint)
    if not source_checkpoint.is_file():
        raise PreflightError(f"accepted R5.4 checkpoint missing: {source_checkpoint}")
    digest = file_digest(source_checkpoint)
    if digest != R54_UNIT_SHA256:
        raise PreflightError(
            "R5.4 unit checkpoint differs from the accepted hash "
            f"{R54_UNIT_SHA256}: {digest}"
        )
    directory = unit_dir(output_dir, R54_UNIT_ID)
    target = directory / "result.json"
    directory.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        if file_digest(target) != R54_UNIT_SHA256:
            raise PreflightError("imported R5.4 unit differs from the accepted result")
    else:
        temporary = directory / f".result.{os.getpid()}.tmp"
        temporary.write_bytes(source_checkpoint.read_bytes())
        os.replace(temporary, target)
    if file_digest(target) != R54_UNIT_SHA256:
        raise PreflightError("imported R5.4 unit failed hash verification")
    completion = {
        "unit_id": R54_UNIT_ID,
        "kind": "accepted_r54_statistical_unit",
        "status": "completed",
        "result_path": f"{SCIENTIFIC_DIR}/units/{R54_UNIT_ID}/result.json",
        "result_sha256": R54_UNIT_SHA256,
        "accepted_source_sha256": R54_UNIT_SHA256,
        "binding_sha256": R54_BINDING_SHA256,
        "seconds": R54_UNIT_SECONDS,
        "execution_git_sha": R54_EXECUTION_SHA,
        "invocation_id": "IPR-03-R5_3-production-1",
        "imported_without_recomputation": True,
        "n_bootstrap": N_BOOTSTRAP,
        "n_permutations": N_PERMUTATIONS,
        "ok": True,
    }
    completion_path = directory / "completion.json"
    if completion_path.is_file():
        previous = read_json(completion_path)
        if previous.get("result_sha256") != R54_UNIT_SHA256:
            raise PreflightError("imported R5.4 completion record differs")
    else:
        atomic_write_json(completion_path, completion)
    return completion


def _finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def genuine_probe_problems(
    record: dict[str, Any] | None,
    *,
    n_bootstrap: int = N_BOOTSTRAP,
    n_outer_folds: int = 5,
) -> list[str]:
    """List reasons a genuine residualized logistic-probe result is invalid."""
    if not isinstance(record, dict):
        return ["probe result is missing"]
    problems: list[str] = []
    if record.get("ok") is not True:
        problems.append("probe did not report success")
    if record.get("computed") is not True or record.get("status") != "computed":
        problems.append("probe was not computed")
    if (
        record.get("genuine_residualized_logistic_probe") is not True
        or record.get("result_kind") != "genuine_residualized_logistic_probe"
        or record.get("uses_residualized_direction_projection") is not False
        or record.get("estimator") != "l2_logistic_regression"
        or record.get("method")
        != "nested_tfidf_pc_activation_residualized_logistic_probe"
    ):
        problems.append("result is not a genuine residualized logistic probe")
    for flag in (
        "topic_grouped_cross_validation",
        "fold_local_nuisance_fitting",
        "fold_local_preprocessing",
        "nuisance_fit_train_only",
    ):
        if record.get(flag) is not True:
            problems.append(f"{flag} is not confirmed")

    auroc = record.get("auroc")
    if not _finite_number(auroc) or not 0.0 <= float(auroc) <= 1.0:
        problems.append("AUROC is missing or not finite within [0, 1]")
    low = record.get("ci95_low")
    high = record.get("ci95_high")
    if (
        not _finite_number(low)
        or not _finite_number(high)
        or not 0.0 <= float(low) <= float(high) <= 1.0
    ):
        problems.append("bootstrap interval is missing, non-finite or unordered")
    if record.get("n_bootstrap") != n_bootstrap:
        problems.append(f"bootstrap replicate count differs from {n_bootstrap}")

    scores = record.get("oof_scores")
    if not isinstance(scores, list) or not scores:
        problems.append("out-of-fold scores are missing")
        scores = []
    elif not all(_finite_number(score) for score in scores):
        problems.append("out-of-fold scores contain non-finite values")
    if record.get("n_finite_scores") != len(scores):
        problems.append("out-of-fold score coverage is incomplete")
    if scores:
        digest = hashlib.sha256(
            np.ascontiguousarray(np.asarray(scores, dtype=np.float64)).tobytes()
        ).hexdigest()
        if digest != record.get("oof_scores_sha256"):
            problems.append("out-of-fold score hash differs from the scores")

    folds = record.get("fold_models")
    if not isinstance(folds, list) or len(folds) != n_outer_folds:
        problems.append(f"outer fold records do not cover {n_outer_folds} folds")
        folds = folds if isinstance(folds, list) else []
    if record.get("n_outer_folds") != n_outer_folds:
        problems.append("recorded outer fold count differs from the required count")
    if sorted(fold.get("fold") for fold in folds if isinstance(fold, dict)) != list(
        range(len(folds))
    ):
        problems.append("outer fold indices are incomplete or duplicated")
    held_out = 0
    for fold in folds:
        if not isinstance(fold, dict):
            problems.append("outer fold record is malformed")
            continue
        if fold.get("estimator") != "l2_logistic_regression":
            problems.append(f"outer fold {fold.get('fold')} is not logistic regression")
        if int(fold.get("n_train") or 0) <= 0 or int(fold.get("n_test") or 0) <= 0:
            problems.append(f"outer fold {fold.get('fold')} has an empty partition")
        held_out += int(fold.get("n_test") or 0)
        if fold.get("outer_train_test_index_overlap") != 0 or fold.get(
            "outer_train_test_topic_overlap"
        ):
            problems.append(f"outer fold {fold.get('fold')} has train/test overlap")
        if fold.get("nuisance_fit_scope") != "outer_training_rows":
            problems.append(f"outer fold {fold.get('fold')} nuisance fit is not local")
        inner = fold.get("inner_folds")
        if not isinstance(inner, list) or not inner:
            problems.append(f"outer fold {fold.get('fold')} has no inner folds")
            continue
        for item in inner:
            if (
                item.get("overlap_with_inner_validation") != 0
                or item.get("nuisance_fit_scope") != "inner_training_rows"
            ):
                problems.append(
                    f"outer fold {fold.get('fold')} inner nuisance fit is not local"
                )
    if scores and held_out != len(scores):
        problems.append("held-out fold rows do not cover every out-of-fold score")
    selected = record.get("selected_c")
    if not isinstance(selected, list) or len(selected) != len(folds):
        problems.append("selected regularization values do not match the outer folds")
    return problems


def genuine_probe_available(record: dict[str, Any] | None) -> bool:
    return not genuine_probe_problems(record)


def work_items() -> list[str]:
    """Supplement for the accepted unit first, then the remaining frozen units."""
    remaining = [uid for uid in frozen_unit_ids() if uid != R54_UNIT_ID]
    return [SUPPLEMENT_ID, *remaining]


def pilot_work_items() -> list[str]:
    """The R5.4 logistic-probe supplement and one full production unit."""
    return work_items()[:2]


def next_assignments(
    *,
    pending: list[str],
    active_count: int,
    concurrency: int,
) -> list[str]:
    slots = max(0, int(concurrency) - int(active_count))
    return list(pending[:slots])


def observed_concurrency_limit(
    *,
    configured: int,
    remaining_budget_usd: float,
    seconds_per_unit: float,
    worker_hourly_usd: float = WORKER_HOURLY_USD,
) -> int:
    """Limit concurrent assignments to work the remaining budget can pay for."""
    unit_cost = float(seconds_per_unit) / 3600.0 * float(worker_hourly_usd)
    if unit_cost <= 0:
        return 0
    affordable = int(float(remaining_budget_usd) // unit_cost)
    return max(0, min(int(configured), affordable))


def project_campaign_cost(
    *,
    outstanding_units: int,
    seconds_per_unit: float,
    concurrency: int,
    elapsed_cost_usd: float,
    final_aggregation_seconds: float = 900.0,
) -> dict[str, Any]:
    worker_seconds = int(outstanding_units) * float(seconds_per_unit)
    wall = worker_seconds / max(1, int(concurrency)) + float(final_aggregation_seconds)
    worker_cost = worker_seconds / 3600.0 * WORKER_HOURLY_USD
    orchestration_cost = (
        wall / 3600.0 * ORCHESTRATOR_HOURLY_USD
        + float(final_aggregation_seconds) / 3600.0 * WORKER_HOURLY_USD
    )
    projected_total = float(elapsed_cost_usd) + worker_cost + orchestration_cost
    return {
        "outstanding_units": int(outstanding_units),
        "seconds_per_unit": float(seconds_per_unit),
        "concurrency": int(concurrency),
        "projected_remaining_wall_seconds": wall,
        "projected_remaining_worker_cost_usd": worker_cost,
        "projected_remaining_orchestration_cost_usd": orchestration_cost,
        "elapsed_cost_usd": float(elapsed_cost_usd),
        "projected_campaign_cost_usd": projected_total,
        "ceiling_usd": CAMPAIGN_CEILING_USD,
        "within_ceiling": projected_total <= CAMPAIGN_CEILING_USD,
    }


def aggregate_units(
    output_dir: Path,
    *,
    binding_sha256: str,
    require_complete: bool = True,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    expected = frozen_unit_ids()
    units_root = output_dir / SCIENTIFIC_DIR / "units"
    present = (
        sorted(path.name for path in units_root.iterdir() if path.is_dir())
        if units_root.is_dir()
        else []
    )
    allowed = set(expected) | {SUPPLEMENT_ID}
    unexpected = sorted(set(present) - allowed)
    if unexpected:
        raise PreflightError(f"unexpected unit directories: {unexpected}")

    units: dict[str, dict[str, Any]] = {}
    completions: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    for unit_id in expected:
        expected_binding = (
            R54_BINDING_SHA256 if unit_id == R54_UNIT_ID else binding_sha256
        )
        loaded = load_completed_unit(
            output_dir, unit_id, binding_sha256=expected_binding
        )
        if loaded is None:
            missing.append(unit_id)
            continue
        payload, completion = loaded
        if not payload.get("ok"):
            raise PreflightError(f"unit {unit_id} did not complete successfully")
        units[unit_id] = payload
        completions[unit_id] = completion

    if R54_UNIT_ID in completions and (
        completions[R54_UNIT_ID].get("result_sha256") != R54_UNIT_SHA256
    ):
        raise PreflightError("accepted R5.4 result changed")

    supplement = load_completed_unit(
        output_dir, SUPPLEMENT_ID, binding_sha256=binding_sha256
    )
    probe_missing: list[str] = []
    probes: dict[str, dict[str, Any]] = {}
    supplement_record = None
    probe_problems: dict[str, list[str]] = {}
    if supplement is None:
        probe_missing.append(R54_UNIT_ID)
    else:
        supplement_payload, supplement_completion = supplement
        if supplement_payload.get("source_checkpoint_sha256") != R54_UNIT_SHA256:
            raise PreflightError(
                "R5.4 supplement is not bound to the accepted checkpoint hash"
            )
        if supplement_payload.get("unit_id") != R54_UNIT_ID:
            raise PreflightError("R5.4 supplement names a different unit")
        probe = supplement_payload.get("genuine_residualized_logistic_probe")
        if supplement_payload.get("accepted_statistics_recomputed") is not False:
            raise PreflightError(
                "R5.4 supplement does not preserve accepted statistics"
            )
        if not genuine_probe_available(probe):
            probe_missing.append(R54_UNIT_ID)
            probe_problems[R54_UNIT_ID] = genuine_probe_problems(probe)
        else:
            probes[R54_UNIT_ID] = probe
        supplement_record = supplement_completion
    for unit_id, payload in units.items():
        if unit_id == R54_UNIT_ID:
            continue
        probe = payload.get("genuine_residualized_logistic_probe")
        if genuine_probe_available(probe):
            probes[unit_id] = probe
        else:
            probe_missing.append(unit_id)
            probe_problems[unit_id] = genuine_probe_problems(probe)

    complete = not missing and not probe_missing and len(units) == len(expected)
    status = {
        "complete": complete,
        "n_expected_units": len(expected),
        "n_completed_units": len(units),
        "completed_unit_ids": [uid for uid in expected if uid in units],
        "missing_unit_ids": missing,
        "n_genuine_residualized_logistic_probes": len(probes),
        "missing_genuine_residualized_logistic_probe_unit_ids": probe_missing,
        "invalid_genuine_residualized_logistic_probe_problems": probe_problems,
        "duplicate_unit_ids": [],
        "unexpected_unit_ids": unexpected,
        "r54_unit_sha256": (completions.get(R54_UNIT_ID, {}).get("result_sha256")),
        "r54_unit_unchanged": (
            completions.get(R54_UNIT_ID, {}).get("result_sha256") == R54_UNIT_SHA256
        ),
        "supplement_sha256": (
            supplement_record.get("result_sha256") if supplement_record else None
        ),
        "unit_sha256": {uid: completions[uid]["result_sha256"] for uid in completions},
    }
    if not complete:
        if require_complete:
            raise PreflightError(
                "incomplete parallel workload: "
                f"missing units {missing}, missing genuine probes {probe_missing}"
            )
        return status
    return {**status, "units": units, "genuine_probes": probes}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
