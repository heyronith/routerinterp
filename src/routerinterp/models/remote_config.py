"""Remote configuration discovery without requiring a Git checkout."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from routerinterp.execution.budget_types import repo_root

REQUIRED_REMOTE_CONFIGS = (
    "configs/model.toml",
    "configs/compute.toml",
    "configs/xllm_dependencies.toml",
    "configs/gpu_constraints.txt",
)


def resolve_routerinterp_root(explicit: str | Path | None = None) -> Path:
    if explicit is not None:
        return Path(explicit)
    env = os.environ.get("ROUTERINTERP_ROOT")
    if env:
        return Path(env)
    return repo_root()


def discover_remote_configs(
    root: str | Path | None = None,
) -> dict[str, Any]:
    """Locate approved config files under ROUTERINTERP_ROOT / repo root."""
    base = resolve_routerinterp_root(root)
    found: dict[str, str] = {}
    missing: list[str] = []
    for rel in REQUIRED_REMOTE_CONFIGS:
        path = base / rel
        if path.is_file():
            found[rel] = str(path)
        else:
            missing.append(rel)
    return {
        "routerinterp_root": str(base),
        "found": found,
        "missing": missing,
        "ok": not missing,
        "excludes": [
            "configs/authorizations.toml",
            ".env",
            "credentials",
        ],
    }


def assert_remote_configs_present(root: str | Path | None = None) -> Path:
    report = discover_remote_configs(root)
    if not report["ok"]:
        raise FileNotFoundError(
            "missing approved remote configs under "
            f"{report['routerinterp_root']}: {report['missing']}"
        )
    return Path(report["routerinterp_root"])
