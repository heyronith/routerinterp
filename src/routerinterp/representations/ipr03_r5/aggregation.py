"""Hash-bound checkpoint aggregation for the frozen CPU workload."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r1.spec import ANALYSIS_ITERATIONS, STAT_PINS
from routerinterp.representations.ipr03_r3.spec import REQUIRED_CONTRASTS
from routerinterp.representations.ipr03_r4.spec import (
    N_BOOTSTRAP_DEFAULT,
    N_PERMUTATIONS_DEFAULT,
)

BINDING_FILE = "r5_checkpoint_bindings.json"
FROZEN_ITERATIONS = tuple(int(x) for x in ANALYSIS_ITERATIONS)


def canonical_digest(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def file_digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frozen_unit_ids(
    contrasts: tuple[str, ...] = tuple(REQUIRED_CONTRASTS),
    iterations: tuple[int, ...] = FROZEN_ITERATIONS,
) -> list[str]:
    return [
        f"{contrast}__iter_{int(iteration)}"
        for contrast in contrasts
        for iteration in iterations
    ]


def require_frozen_workload(
    *,
    contrasts: tuple[str, ...] | list[str],
    iterations: tuple[int, ...] | list[int],
    n_bootstrap: int,
    n_permutations: int,
) -> list[str]:
    if tuple(contrasts) != tuple(REQUIRED_CONTRASTS):
        raise PreflightError(
            "CPU workload contrasts differ from the frozen fifteen-contrast set"
        )
    if tuple(int(x) for x in iterations) != FROZEN_ITERATIONS:
        raise PreflightError(
            "CPU workload iterations differ from the frozen iteration set "
            f"{list(FROZEN_ITERATIONS)}"
        )
    if int(n_bootstrap) != int(N_BOOTSTRAP_DEFAULT):
        raise PreflightError(
            f"production bootstrap count {n_bootstrap} != {N_BOOTSTRAP_DEFAULT}"
        )
    if int(n_permutations) < int(N_PERMUTATIONS_DEFAULT):
        raise PreflightError(
            f"production permutation count {n_permutations} < {N_PERMUTATIONS_DEFAULT}"
        )
    return frozen_unit_ids()


def input_binding(
    *,
    records: list[dict[str, Any]],
    texts: list[str],
    features_by_iter: dict[int, np.ndarray],
    n_bootstrap: int,
    n_permutations: int,
    selected_iteration: int,
) -> dict[str, Any]:
    feature_hashes = {
        str(int(iteration)): hashlib.sha256(
            np.ascontiguousarray(np.asarray(values, dtype=np.float64)).tobytes()
        ).hexdigest()
        for iteration, values in sorted(features_by_iter.items())
    }
    body = {
        "record_ids": [str(record.get("record_id")) for record in records],
        "categories": [
            str(record.get("research_category") or "") for record in records
        ],
        "text_sha256": [
            hashlib.sha256(str(text).encode("utf-8")).hexdigest() for text in texts
        ],
        "feature_sha256": feature_hashes,
        "n_bootstrap": int(n_bootstrap),
        "n_permutations": int(n_permutations),
        "selected_iteration": int(selected_iteration),
        "seeds": {
            "bootstrap_seed": int(STAT_PINS["bootstrap_seed"]),
            "permutation_seed": int(STAT_PINS["permutation_seed"]),
            "permutation_seed_rule": "permutation_seed + 1000 * iteration",
        },
        "unit_ids": frozen_unit_ids(),
    }
    return {**body, "binding_sha256": canonical_digest(body)}


def _binding_path(root: Path) -> Path:
    return Path(root) / BINDING_FILE


def load_bindings(root: Path) -> dict[str, Any]:
    path = _binding_path(root)
    if not path.is_file():
        return {"units": {}, "chunks": {}, "binding": None}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PreflightError("checkpoint binding manifest is corrupted") from exc
    if not isinstance(data, dict):
        raise PreflightError("checkpoint binding manifest is corrupted")
    data.setdefault("units", {})
    data.setdefault("chunks", {})
    return data


def _write_bindings(root: Path, data: dict[str, Any]) -> None:
    path = _binding_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def initialize_binding(root: Path, binding: dict[str, Any]) -> dict[str, Any]:
    root = Path(root)
    data = load_bindings(root)
    previous = data.get("binding")
    if previous is not None and previous.get("binding_sha256") != binding.get(
        "binding_sha256"
    ):
        raise PreflightError(
            "checkpoint binding differs from the workload that wrote "
            "existing checkpoints"
        )
    data["binding"] = binding
    _write_bindings(root, data)
    return data


def unit_checkpoint_path(root: Path, unit_id: str) -> Path:
    return Path(root) / f"chunk_{unit_id}.json"


def chunk_checkpoint_path(root: Path, chunk_id: str) -> Path:
    return Path(root) / f"execution_{chunk_id}.json"


def bind_unit_checkpoint(
    root: Path,
    *,
    unit_id: str,
    binding: dict[str, Any],
) -> dict[str, Any]:
    path = unit_checkpoint_path(root, unit_id)
    if not path.is_file():
        raise PreflightError(f"unit checkpoint missing after execution: {unit_id}")
    data = load_bindings(root)
    units = data["units"]
    digest = file_digest(path)
    previous = units.get(unit_id)
    if previous is not None and previous.get("sha256") != digest:
        raise PreflightError(f"duplicate unit checkpoint differs for {unit_id}")
    units[unit_id] = {
        "sha256": digest,
        "path": path.name,
        "binding_sha256": binding["binding_sha256"],
    }
    data["binding"] = binding
    _write_bindings(root, data)
    return units[unit_id]


def bind_chunk_checkpoint(
    root: Path,
    *,
    chunk_id: str,
    unit_ids: list[str],
    binding: dict[str, Any],
) -> dict[str, Any]:
    if len(unit_ids) != len(set(unit_ids)):
        raise PreflightError(f"chunk {chunk_id} contains duplicate unit ids")
    path = chunk_checkpoint_path(root, chunk_id)
    payload = {
        "chunk_id": chunk_id,
        "unit_ids": list(unit_ids),
        "completed": True,
        "binding_sha256": binding["binding_sha256"],
    }
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    data = load_bindings(root)
    chunks = data["chunks"]
    digest = file_digest(path)
    previous = chunks.get(chunk_id)
    if previous is not None:
        if previous.get("sha256") != digest or list(
            previous.get("unit_ids") or []
        ) != list(unit_ids):
            raise PreflightError(f"duplicate chunk checkpoint differs for {chunk_id}")
    for other_id, other in chunks.items():
        if other_id == chunk_id:
            continue
        overlap = set(other.get("unit_ids") or []) & set(unit_ids)
        if overlap:
            raise PreflightError(
                f"duplicate unit ids across chunks {other_id} and {chunk_id}: "
                f"{sorted(overlap)}"
            )
    chunks[chunk_id] = {
        "sha256": digest,
        "path": path.name,
        "unit_ids": list(unit_ids),
        "binding_sha256": binding["binding_sha256"],
    }
    _write_bindings(root, data)
    return chunks[chunk_id]


def verify_unit_checkpoint(
    root: Path,
    unit_id: str,
    *,
    binding: dict[str, Any],
) -> dict[str, Any]:
    data = load_bindings(root)
    recorded = (data.get("units") or {}).get(unit_id)
    if recorded is None:
        raise PreflightError(f"unit checkpoint {unit_id} has no content-hash binding")
    if recorded.get("binding_sha256") != binding["binding_sha256"]:
        raise PreflightError(f"unit checkpoint {unit_id} is bound to another workload")
    path = unit_checkpoint_path(root, unit_id)
    if not path.is_file():
        raise PreflightError(f"bound unit checkpoint missing: {unit_id}")
    if file_digest(path) != recorded.get("sha256"):
        raise PreflightError(
            f"unit checkpoint {unit_id} failed content-hash verification"
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PreflightError(f"unit checkpoint {unit_id} is corrupted") from exc
    if not isinstance(payload, dict):
        raise PreflightError(f"unit checkpoint {unit_id} is corrupted")
    return payload


def aggregate_complete_workload(
    root: Path,
    *,
    binding: dict[str, Any],
    expected_unit_ids: list[str] | None = None,
    expected_chunk_ids: list[str] | None = None,
    require_complete: bool = True,
) -> dict[str, Any]:
    """Load authenticated unit checkpoints only when the frozen workload is complete."""
    root = Path(root)
    expected = list(expected_unit_ids or frozen_unit_ids())
    if len(expected) != len(set(expected)):
        raise PreflightError("expected workload contains duplicate unit ids")
    data = load_bindings(root)
    stored = data.get("binding")
    if stored is None or stored.get("binding_sha256") != binding["binding_sha256"]:
        raise PreflightError(
            "checkpoint binding is missing or belongs to another workload"
        )

    chunks = data.get("chunks") or {}
    seen_units: list[str] = []
    for chunk_id, recorded in sorted(chunks.items()):
        path = chunk_checkpoint_path(root, chunk_id)
        if not path.is_file():
            raise PreflightError(f"bound chunk checkpoint missing: {chunk_id}")
        if file_digest(path) != recorded.get("sha256"):
            raise PreflightError(
                f"chunk checkpoint {chunk_id} failed content-hash verification"
            )
        if recorded.get("binding_sha256") != binding["binding_sha256"]:
            raise PreflightError(
                f"chunk checkpoint {chunk_id} is bound to another workload"
            )
        ids = list(recorded.get("unit_ids") or [])
        if len(ids) != len(set(ids)):
            raise PreflightError(f"chunk {chunk_id} contains duplicate unit ids")
        seen_units.extend(ids)
    if len(seen_units) != len(set(seen_units)):
        duplicates = sorted({uid for uid in seen_units if seen_units.count(uid) > 1})
        raise PreflightError(f"duplicate unit checkpoints across chunks: {duplicates}")

    unexpected_units = sorted(set(seen_units) - set(expected))
    unexpected_bound = sorted(set(data.get("units") or {}) - set(expected))
    if unexpected_units or unexpected_bound:
        raise PreflightError(
            "checkpoint set contains units outside the frozen workload: "
            f"{sorted(set(unexpected_units) | set(unexpected_bound))}"
        )
    if expected_chunk_ids is not None:
        unexpected_chunks = sorted(set(chunks) - set(expected_chunk_ids))
        if unexpected_chunks:
            raise PreflightError(
                f"checkpoint set contains unexpected chunks: {unexpected_chunks}"
            )

    # Completed units bound individually remain available for aggregation even
    # when their chunk stopped before its chunk checkpoint was written.
    covered_units = set(seen_units) | set(data.get("units") or {})
    missing_units = [uid for uid in expected if uid not in covered_units]
    missing_chunks: list[str] = []
    if expected_chunk_ids is not None:
        missing_chunks = [cid for cid in expected_chunk_ids if cid not in chunks]
    complete = not missing_units and not missing_chunks
    if not complete:
        status = {
            "complete": False,
            "missing_unit_ids": missing_units,
            "missing_chunk_ids": missing_chunks,
            "completed_unit_ids": sorted(covered_units),
            "direction_export": False,
            "artifact_lock": False,
        }
        if require_complete:
            raise PreflightError(
                "incomplete CPU workload refused before direction export and "
                f"artifact locking: missing units {missing_units}, "
                f"missing chunks {missing_chunks}"
            )
        return status

    units: dict[str, dict[str, Any]] = {}
    for unit_id in expected:
        payload = verify_unit_checkpoint(root, unit_id, binding=binding)
        if not payload.get("ok"):
            raise PreflightError(
                f"unit checkpoint {unit_id} did not complete successfully: "
                f"{payload.get('reason')}"
            )
        units[unit_id] = payload
    return {
        "complete": True,
        "n_units": len(units),
        "unit_ids": expected,
        "units": units,
        "binding_sha256": binding["binding_sha256"],
        "n_chunks": len(chunks),
    }
