"""Deterministic, duration-balanced pytest sharding for GitHub Actions.

The plugin assigns every collected test to exactly one of ``--ci-shards``
shards. Assignment uses longest-processing-time-first placement with
historical durations from ``.github/ci/test_durations.json``. Tests without a
recorded duration receive the median recorded duration of their file, or the
median of all recorded durations when the file has no history.

Tests from one file stay together, in their original collection order, so
tests that depend on earlier tests in the same file keep that order. A file
whose recorded duration exceeds ``SPLIT_FILE_SECONDS`` is divided by test,
because keeping it together would prevent the full suite from finishing
within the runtime target.

Selected tests keep their original collection order inside each shard.
"""

from __future__ import annotations

import json
import os
import statistics
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DURATIONS = ROOT / ".github" / "ci" / "test_durations.json"
SPLIT_FILE_SECONDS = 480.0


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("ci-shards")
    group.addoption(
        "--ci-shard",
        type=int,
        default=None,
        help="1-based shard index to execute.",
    )
    group.addoption(
        "--ci-shards",
        type=int,
        default=8,
        help="Total number of shards.",
    )
    group.addoption(
        "--ci-durations",
        default=str(DEFAULT_DURATIONS),
        help="JSON file containing historical test durations.",
    )
    group.addoption(
        "--ci-shard-manifest",
        default=None,
        help="Write the shard assignment for this run to this JSON path.",
    )


def load_durations(path: Path) -> dict[str, float]:
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    durations = payload.get("durations", payload)
    return {str(key): float(value) for key, value in durations.items()}


def estimated_durations(
    node_ids: list[str], durations: dict[str, float]
) -> dict[str, float]:
    by_file: dict[str, list[float]] = {}
    for node_id, seconds in durations.items():
        by_file.setdefault(node_id.split("::", 1)[0], []).append(seconds)
    known = list(durations.values())
    global_median = statistics.median(known) if known else 1.0
    estimates: dict[str, float] = {}
    for node_id in node_ids:
        if node_id in durations:
            estimates[node_id] = durations[node_id]
            continue
        file_values = by_file.get(node_id.split("::", 1)[0])
        estimates[node_id] = (
            statistics.median(file_values) if file_values else global_median
        )
    return estimates


def assign_shards(
    node_ids: list[str], durations: dict[str, float], shard_count: int
) -> dict[str, int]:
    """Return a 1-based shard index for every node ID."""
    if shard_count < 1:
        raise ValueError("shard count must be at least 1")
    if len(set(node_ids)) != len(node_ids):
        raise ValueError("collected node IDs are not unique")
    estimates = estimated_durations(node_ids, durations)
    by_file: dict[str, list[str]] = {}
    for node_id in node_ids:
        by_file.setdefault(node_id.split("::", 1)[0], []).append(node_id)

    groups: list[tuple[str, list[str]]] = []
    for file_name, members in by_file.items():
        file_seconds = sum(estimates[node_id] for node_id in members)
        if file_seconds > SPLIT_FILE_SECONDS and len(members) > 1:
            groups.extend((node_id, [node_id]) for node_id in members)
        else:
            groups.append((file_name, members))

    loads = [0.0] * shard_count
    counts = [0] * shard_count
    assignment: dict[str, int] = {}
    ordered = sorted(
        groups,
        key=lambda group: (
            -sum(estimates[node_id] for node_id in group[1]),
            group[0],
        ),
    )
    for _, members in ordered:
        target = min(
            range(shard_count),
            key=lambda index: (loads[index], counts[index], index),
        )
        for node_id in members:
            assignment[node_id] = target + 1
        loads[target] += sum(estimates[node_id] for node_id in members)
        counts[target] += len(members)
    return assignment


def shard_summary(
    node_ids: list[str],
    assignment: dict[str, int],
    durations: dict[str, float],
    shard_count: int,
) -> dict[str, Any]:
    estimates = estimated_durations(node_ids, durations)
    shards = []
    for index in range(1, shard_count + 1):
        members = [node_id for node_id in node_ids if assignment[node_id] == index]
        shards.append(
            {
                "shard": index,
                "test_count": len(members),
                "estimated_seconds": round(sum(estimates[n] for n in members), 3),
                "tests": members,
            }
        )
    return {
        "shard_count": shard_count,
        "collected_test_count": len(node_ids),
        "assigned_test_count": sum(shard["test_count"] for shard in shards),
        "historical_duration_count": sum(1 for n in node_ids if n in durations),
        "shards": shards,
    }


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    shard = config.getoption("--ci-shard")
    shard_count = int(config.getoption("--ci-shards"))
    manifest_path = config.getoption("--ci-shard-manifest")
    if shard is None and not manifest_path:
        return
    if shard is not None and not 1 <= shard <= shard_count:
        raise pytest.UsageError(
            f"--ci-shard must be between 1 and {shard_count}, got {shard}"
        )

    node_ids = [item.nodeid for item in items]
    durations = load_durations(Path(config.getoption("--ci-durations")))
    assignment = assign_shards(node_ids, durations, shard_count)

    if manifest_path:
        summary = shard_summary(node_ids, assignment, durations, shard_count)
        summary["commit_sha"] = os.environ.get("GITHUB_SHA")
        path = Path(manifest_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if shard is None:
        return
    selected: list[pytest.Item] = []
    deselected: list[pytest.Item] = []
    for item in items:
        if assignment[item.nodeid] == shard:
            selected.append(item)
        else:
            deselected.append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
    items[:] = selected
