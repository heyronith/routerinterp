"""Test-partition isolation for T009-A.

Discovery and calibration code must load development records only.
Test narratives stay sealed until the T017/IPR-04 lock and T020 access.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from routerinterp.datasets.paths import prepared_root


class PartitionSealedError(RuntimeError):
    """Raised when sealed test narratives are requested during development."""


# Backward-compatible alias used by callers.
TestPartitionSealedError = PartitionSealedError


def development_path() -> Path:
    return prepared_root() / "development" / "records.jsonl"


def denoising_path() -> Path:
    return prepared_root() / "development" / "denoising_neutrals.jsonl"


def test_path() -> Path:
    return prepared_root() / "test_sealed" / "records.jsonl"


def supplementary_development_path() -> Path:
    return prepared_root() / "supplementary" / "development.jsonl"


def supplementary_test_path() -> Path:
    return prepared_root() / "supplementary" / "test_sealed.jsonl"


def supplementary_test_keys_path() -> Path:
    return prepared_root() / "supplementary" / "test_sealed_keys.json"


def engineering_fixture_development_path() -> Path:
    return prepared_root() / "supplementary_engineering_fixture" / "development.jsonl"


def engineering_fixture_test_path() -> Path:
    return prepared_root() / "supplementary_engineering_fixture" / "test_sealed.jsonl"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_development_records(
    *, include_validation: bool = False
) -> list[dict[str, Any]]:
    """Load discovery narratives by default. Never test.

    Validation rows are returned only when ``include_validation=True``.
    Isolation is procedural: sealed files remain on disk and are gated by
    loader policy, not by cryptography.
    """
    rows = _read_jsonl(development_path())
    allowed = {"discovery", "validation"} if include_validation else {"discovery"}
    out = []
    for row in rows:
        if row.get("partition") == "test":
            raise TestPartitionSealedError(
                "development file contained a test-partition record"
            )
        if row.get("partition") in allowed:
            out.append(row)
    return out


def load_denoising_neutrals(
    *, discovery_topics: set[str] | None = None
) -> list[dict[str, Any]]:
    rows = _read_jsonl(denoising_path())
    for row in rows:
        if row.get("partition") != "discovery":
            raise PartitionSealedError(
                "denoising neutrals must remain discovery-partition only"
            )
        if row.get("pool") != "denoising_neutral":
            raise ValueError("denoising file contained a non-denoising pool row")
        if discovery_topics is not None:
            topic = str(row.get("topic_or_scenario_family"))
            if topic not in discovery_topics:
                raise ValueError(
                    "denoising neutral topic is outside discovery topics"
                )
    return rows


def load_supplementary_development(
    *, include_validation: bool = False
) -> list[dict[str, Any]]:
    """Load discovery supplementary scenarios by default. Never test."""
    rows = _read_jsonl(supplementary_development_path())
    allowed = {"discovery", "validation"} if include_validation else {"discovery"}
    out = []
    family_partition: dict[str, str] = {}
    for row in rows:
        if row.get("pool") != "supplementary":
            raise ValueError(
                "supplementary development file has a non-supplementary row"
            )
        part = row.get("partition")
        if part == "test":
            raise TestPartitionSealedError(
                "supplementary development file contained a test-partition record"
            )
        family = str(row.get("topic_or_scenario_family"))
        previous = family_partition.get(family)
        if previous is not None and previous != part:
            raise ValueError("supplementary family crossed partitions")
        family_partition[family] = str(part)
        if part in allowed:
            out.append(row)
    return out


def load_supplementary_test(*, allow_test: bool = False) -> list[dict[str, Any]]:
    env_ok = os.environ.get("ROUTERINTERP_ALLOW_TEST_PARTITION") == "1"
    if not (allow_test and env_ok):
        raise TestPartitionSealedError(
            "supplementary test partition is sealed until T017/IPR-04 lock "
            "and T020 access"
        )
    rows = _read_jsonl(supplementary_test_path())
    for row in rows:
        if row.get("partition") != "test":
            raise PartitionSealedError(
                "supplementary test file contained a non-test record"
            )
        if row.get("pool") != "supplementary":
            raise ValueError("supplementary test file has a non-supplementary row")
        if "answer_key" in row:
            raise PartitionSealedError(
                "supplementary test instances must not carry answer keys"
            )
    return rows


def load_supplementary_test_keys(*, allow_test: bool = False) -> dict[str, Any]:
    env_ok = os.environ.get("ROUTERINTERP_ALLOW_TEST_PARTITION") == "1"
    if not (allow_test and env_ok):
        raise TestPartitionSealedError(
            "supplementary test answer keys are sealed until T017/IPR-04 lock "
            "and T020 access"
        )
    path = supplementary_test_keys_path()
    return json.loads(path.read_text(encoding="utf-8"))


def load_test_records(*, allow_test: bool = False) -> list[dict[str, Any]]:
    env_ok = os.environ.get("ROUTERINTERP_ALLOW_TEST_PARTITION") == "1"
    if not (allow_test and env_ok):
        raise TestPartitionSealedError(
            "test partition is sealed until T017/IPR-04 lock and T020 access"
        )
    return _read_jsonl(test_path())
