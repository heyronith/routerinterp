"""Modal Volume paths and commit hooks for durable T011-R1 checkpoints."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from routerinterp.representations.t011_r1.checkpoints import (
    sha256_file,
    verify_iteration_checkpoint,
)
from routerinterp.representations.t011_r1.spec import EVIDENCE_DIRNAME

VOLUME_NAME = "routerinterp-t011-r1"
VOLUME_MOUNT = "/vol/t011_r1"
VOLUME_VERSION = 2

_COMMIT_HOOKS: list[Callable[[], None]] = []


def register_commit_hook(hook: Callable[[], None]) -> None:
    _COMMIT_HOOKS.append(hook)


def clear_commit_hooks() -> None:
    _COMMIT_HOOKS.clear()


def run_commit_hooks() -> None:
    for hook in list(_COMMIT_HOOKS):
        hook()


def volume_checkpoint_root(mount: str | Path = VOLUME_MOUNT) -> Path:
    return Path(mount)


def volume_controls_dir(mount: str | Path = VOLUME_MOUNT) -> Path:
    return Path(mount) / "controls"


def volume_artifacts_dir(mount: str | Path = VOLUME_MOUNT) -> Path:
    return Path(mount) / "artifacts"


def local_seed_dir(repo: Path) -> Path:
    return repo / "execution_records" / EVIDENCE_DIRNAME / "volume_seed"


def inventory_iteration_checkpoints(root: Path) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    ckpt_root = root / "checkpoints"
    if not ckpt_root.is_dir():
        return found
    for path in sorted(ckpt_root.glob("*/iteration_*.json")):
        report = verify_iteration_checkpoint(path)
        found[path.relative_to(root).as_posix()] = report
    return found


def inventory_permutation_progress(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    ckpt_root = root / "checkpoints"
    if not ckpt_root.is_dir():
        return rows
    for contrast_dir in sorted(ckpt_root.iterdir()):
        if not contrast_dir.is_dir():
            continue
        for iter_dir in sorted(contrast_dir.glob("iteration_*")):
            if not iter_dir.is_dir():
                continue
            perm_dir = iter_dir / "permutations"
            n = (
                len(list(perm_dir.glob("perm_*.json")))
                if perm_dir.is_dir()
                else 0
            )
            if n == 0 and not (iter_dir / "progress.json").is_file():
                continue
            rows.append(
                {
                    "contrast": contrast_dir.name,
                    "path": iter_dir.relative_to(root).as_posix(),
                    "n_permutations": n,
                    "progress": (iter_dir / "progress.json").is_file(),
                }
            )
    return rows


def stage_local_seed(
    repo: Path,
    *,
    desperation_dir: Path,
    relaxation_dir: Path | None = None,
    relaxation_perm_dir: Path | None = None,
) -> dict[str, Any]:
    """Build a local directory tree to upload into the Modal Volume."""
    seed = local_seed_dir(repo)
    if seed.exists():
        shutil.rmtree(seed)
    ckpt = seed / "checkpoints"
    dest_desperation = ckpt / "desperation_versus_other_affect"
    dest_desperation.mkdir(parents=True, exist_ok=True)
    copied: list[dict[str, Any]] = []
    for path in sorted(desperation_dir.glob("iteration_*.json")):
        target = dest_desperation / path.name
        shutil.copy2(path, target)
        report = verify_iteration_checkpoint(target)
        copied.append(
            {
                "rel": target.relative_to(seed).as_posix(),
                "sha256": report["sha256"],
                "n_bytes": report["n_bytes"],
            }
        )
    relax_note = None
    if relaxation_dir is not None and relaxation_dir.is_dir():
        dest_relax = ckpt / "relaxation_versus_other_affect"
        dest_relax.mkdir(parents=True, exist_ok=True)
        for path in sorted(relaxation_dir.glob("iteration_*.json")):
            target = dest_relax / path.name
            shutil.copy2(path, target)
            report = verify_iteration_checkpoint(target)
            copied.append(
                {
                    "rel": target.relative_to(seed).as_posix(),
                    "sha256": report["sha256"],
                    "n_bytes": report["n_bytes"],
                }
            )
            relax_note = {
                "contrast": "relaxation_versus_other_affect",
                "iteration": int(path.stem.split("_")[1]),
                "sha256": report["sha256"],
                "complete_iteration_json": True,
            }
    if (
        relax_note is None
        and relaxation_perm_dir is not None
        and relaxation_perm_dir.is_dir()
    ):
        dest = (
            ckpt
            / "relaxation_versus_other_affect"
            / "iteration_0"
            / "permutations"
        )
        dest.mkdir(parents=True, exist_ok=True)
        n = 0
        for path in sorted(relaxation_perm_dir.glob("perm_*.json")):
            shutil.copy2(path, dest / path.name)
            n += 1
        progress_src = relaxation_perm_dir.parent / "progress.json"
        if progress_src.is_file():
            shutil.copy2(progress_src, dest.parent / "progress.json")
        relax_note = {
            "contrast": "relaxation_versus_other_affect",
            "iteration": 0,
            "n_permutations": n,
            "complete_iteration_json": False,
        }
    controls = seed / "controls"
    controls.mkdir(parents=True, exist_ok=True)
    manifest = {
        "volume_name": VOLUME_NAME,
        "volume_mount": VOLUME_MOUNT,
        "iteration_checkpoints": copied,
        "relaxation_permutation_seed": relax_note,
        "permutation_inventory": inventory_permutation_progress(seed),
    }
    (controls / "seed_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def write_status(root: Path, payload: dict[str, Any]) -> None:
    path = root / "status.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    run_commit_hooks()


def sha256_tree(root: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    if not root.is_dir():
        return hashes
    for path in sorted(root.rglob("*")):
        if path.is_file():
            hashes[path.relative_to(root).as_posix()] = sha256_file(path)
    return hashes
