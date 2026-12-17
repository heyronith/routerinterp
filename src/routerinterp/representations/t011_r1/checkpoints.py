"""Atomic T011-R1 checkpoint helpers. Discovery analysis only."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from routerinterp.representations.t011_r1.spec import N_PERMUTATIONS

REQUIRED_ITERATION_KEYS = (
    "probe",
    "direction",
    "lexical_bow",
    "lexical_tfidf",
    "paired_auroc_difference",
    "residualized",
)


class CheckpointIntegrityError(RuntimeError):
    """Raised when a checkpoint fails integrity checks."""


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_write_json(path: Path, payload: Any, *, compact: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if compact:
        encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n"
    else:
        encoded = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(encoded, encoding="utf-8")
    tmp.replace(path)
    try:
        from routerinterp.representations.t011_r1.volume_store import (
            run_commit_hooks,
        )

        run_commit_hooks()
    except Exception:
        # Commit hooks are best-effort durability aids; write already succeeded.
        pass


def iteration_checkpoint_path(root: Path, name: str, iteration: int) -> Path:
    return root / "checkpoints" / name / f"iteration_{iteration}.json"


def permutation_dir(root: Path, name: str, iteration: int) -> Path:
    return root / "checkpoints" / name / f"iteration_{iteration}" / "permutations"


def permutation_checkpoint_path(
    root: Path, name: str, iteration: int, index: int
) -> Path:
    return permutation_dir(root, name, iteration) / f"perm_{index:03d}.json"


def progress_path(root: Path, name: str, iteration: int) -> Path:
    return root / "checkpoints" / name / f"iteration_{iteration}" / "progress.json"


def stop_flag_path(root: Path) -> Path:
    return root / "STOP_AT_CHECKPOINT"


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_iteration_checkpoint(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise CheckpointIntegrityError(f"missing iteration checkpoint: {path}")
    payload = load_json(path)
    if not isinstance(payload, dict):
        raise CheckpointIntegrityError("iteration checkpoint is not an object")
    missing = [key for key in REQUIRED_ITERATION_KEYS if key not in payload]
    if missing:
        raise CheckpointIntegrityError(f"iteration checkpoint missing {missing}")
    for block in ("probe", "direction"):
        perm = payload[block].get("permutation") or {}
        if int(perm.get("n_permutations") or 0) != N_PERMUTATIONS:
            raise CheckpointIntegrityError(
                f"{block} permutation count is not {N_PERMUTATIONS}"
            )
        if perm.get("outer_fold_seed") != 20261216:
            raise CheckpointIntegrityError(f"{block} outer fold seed mismatch")
    return {
        "path": path.as_posix(),
        "sha256": sha256_file(path),
        "n_bytes": path.stat().st_size,
        "n_permutations": N_PERMUTATIONS,
        "complete": True,
    }


def verify_permutation_row(payload: dict[str, Any], *, index: int) -> None:
    if int(payload.get("index", -1)) != index:
        raise CheckpointIntegrityError("permutation index mismatch")
    for key in ("probe_auroc", "direction_auroc", "selected_c", "outer_fold_seed"):
        if key not in payload:
            raise CheckpointIntegrityError(f"permutation row missing {key}")
    if payload.get("outer_fold_seed") != 20261216:
        raise CheckpointIntegrityError("permutation outer fold seed mismatch")


def load_completed_permutations(
    root: Path, name: str, iteration: int
) -> dict[int, dict[str, Any]]:
    directory = permutation_dir(root, name, iteration)
    rows: dict[int, dict[str, Any]] = {}
    if not directory.is_dir():
        return rows
    for path in sorted(directory.glob("perm_*.json")):
        payload = load_json(path)
        index = int(payload["index"])
        verify_permutation_row(payload, index=index)
        rows[index] = payload
    return rows
