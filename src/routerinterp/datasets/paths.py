"""Repository paths for T009 dataset preparation."""

from __future__ import annotations

from pathlib import Path

from routerinterp.execution.budget_types import repo_root as _resolve_repo_root


def repo_root() -> Path:
    return _resolve_repo_root()


def raw_root() -> Path:
    return repo_root() / "data" / "raw" / "emotion-probes"


def prepared_root() -> Path:
    return repo_root() / "data" / "prepared"


def evidence_root() -> Path:
    return repo_root() / "execution_records" / "t009_a"
