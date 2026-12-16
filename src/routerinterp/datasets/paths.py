"""Repository paths for T009 dataset preparation."""

from __future__ import annotations

from pathlib import Path


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def raw_root() -> Path:
    return repo_root() / "data" / "raw" / "emotion-probes"


def prepared_root() -> Path:
    return repo_root() / "data" / "prepared"


def evidence_root() -> Path:
    return repo_root() / "execution_records" / "t009_a"
