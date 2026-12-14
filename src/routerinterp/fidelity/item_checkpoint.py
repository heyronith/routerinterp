"""Resumable deterministic item-level evaluation checkpointing (T005-S2-H).

Stores one JSONL line per completed item plus a manifest with dataset hash,
protocol identity, and coverage gates. Does not score models or spend compute.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class CheckpointManifest:
    benchmark: str
    split: str
    n_expected: int
    dataset_sha256: str
    protocol_id: str
    item_id_field: str
    deterministic_order: str
    freeze_expert_identities: bool | None
    seed: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "benchmark": self.benchmark,
            "split": self.split,
            "n_expected": self.n_expected,
            "dataset_sha256": self.dataset_sha256,
            "protocol_id": self.protocol_id,
            "item_id_field": self.item_id_field,
            "deterministic_order": self.deterministic_order,
            "freeze_expert_identities": self.freeze_expert_identities,
            "seed": self.seed,
        }


class ItemCheckpointStore:
    """Append-only JSONL results with resumable pending-item selection."""

    def __init__(self, root: Path, *, manifest: CheckpointManifest) -> None:
        self.root = root.expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest = manifest
        self.manifest_path = self.root / "manifest.json"
        self.results_path = self.root / "item_results.jsonl"
        self.coverage_path = self.root / "coverage.json"
        if self.manifest_path.is_file():
            existing = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if existing != manifest.to_dict():
                raise RuntimeError(
                    f"checkpoint manifest mismatch at {self.manifest_path}: "
                    f"{existing} != {manifest.to_dict()}"
                )
        else:
            self.manifest_path.write_text(
                json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        if not self.results_path.is_file():
            self.results_path.write_text("", encoding="utf-8")

    def load_completed(self) -> dict[str, dict[str, Any]]:
        completed: dict[str, dict[str, Any]] = {}
        if not self.results_path.is_file():
            return completed
        with self.results_path.open(encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                item_id = row.get("item_id")
                if item_id is None:
                    raise RuntimeError(
                        f"{self.results_path}:{line_no} missing item_id"
                    )
                key = str(item_id)
                if key in completed:
                    raise RuntimeError(
                        f"duplicate item_id {key!r} in {self.results_path}"
                    )
                completed[key] = row
        return completed

    def append_result(self, result: dict[str, Any]) -> None:
        if "item_id" not in result:
            raise ValueError("result must include item_id")
        completed = self.load_completed()
        key = str(result["item_id"])
        if key in completed:
            raise RuntimeError(f"item_id {key!r} already checkpointed")
        with self.results_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(result, sort_keys=True, default=str) + "\n")

    def pending_items(
        self,
        items: list[dict[str, Any]],
        *,
        item_id_field: str = "item_id",
    ) -> list[dict[str, Any]]:
        """Return items not yet completed, preserving deterministic input order."""
        completed = self.load_completed()
        pending: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in items:
            key = str(item[item_id_field])
            if key in seen:
                raise RuntimeError(f"duplicate item_id in input list: {key!r}")
            seen.add(key)
            if key not in completed:
                pending.append(item)
        return pending

    def coverage_report(
        self,
        expected_item_ids: list[Any],
    ) -> dict[str, Any]:
        expected = [str(x) for x in expected_item_ids]
        expected_set = set(expected)
        if len(expected_set) != len(expected):
            raise RuntimeError("expected_item_ids contain duplicates")
        completed = self.load_completed()
        done_ids = set(completed)
        missing = sorted(expected_set - done_ids)
        unexpected = sorted(done_ids - expected_set)
        complete = not missing and not unexpected
        report = {
            "benchmark": self.manifest.benchmark,
            "n_expected": len(expected),
            "n_completed": len(completed),
            "n_missing": len(missing),
            "n_unexpected": len(unexpected),
            "missing_item_ids_sample": missing[:20],
            "unexpected_item_ids_sample": unexpected[:20],
            "complete_dataset_coverage": complete,
            "results_sha256": (
                _sha256_file(self.results_path) if self.results_path.is_file() else None
            ),
            "manifest": self.manifest.to_dict(),
            "ok": complete and len(completed) == self.manifest.n_expected,
        }
        self.coverage_path.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return report


def hellaswag_checkpoint_manifest(
    *,
    dataset_sha256: str,
    n_expected: int = 10042,
    seed: int = 0,
) -> CheckpointManifest:
    # Hub ``ind`` values are not unique on validation; resume key is dataset index.
    return CheckpointManifest(
        benchmark="hellaswag",
        split="validation",
        n_expected=n_expected,
        dataset_sha256=dataset_sha256,
        protocol_id="hellaswag_native_acc_max_text_len_256",
        item_id_field="index",
        deterministic_order="dataset_index_ascending",
        freeze_expert_identities=None,
        seed=seed,
    )


def arc_easy_paired_checkpoint_manifest(
    *,
    dataset_sha256: str,
    n_expected: int = 2376,
    seed: int = 0,
) -> CheckpointManifest:
    return CheckpointManifest(
        benchmark="arc_easy_paired_frozen",
        split="test",
        n_expected=n_expected,
        dataset_sha256=dataset_sha256,
        protocol_id="appendix_c_paired_baseline_vs_frozen",
        item_id_field="item_id",
        deterministic_order="dataset_index_ascending",
        freeze_expert_identities=True,
        seed=seed,
    )


def local_checkpoint_smoke(tmp_dir: Path) -> dict[str, Any]:
    """Exercise resume semantics without model scoring."""
    items = [
        {"item_id": f"id_{i}", "index": i, "payload": i * 10} for i in range(5)
    ]
    manifest = CheckpointManifest(
        benchmark="smoke",
        split="test",
        n_expected=5,
        dataset_sha256=_sha256_text("smoke"),
        protocol_id="smoke",
        item_id_field="item_id",
        deterministic_order="dataset_index_ascending",
        freeze_expert_identities=False,
        seed=0,
    )
    store = ItemCheckpointStore(tmp_dir / "ckpt", manifest=manifest)
    # Score first two.
    for item in items[:2]:
        store.append_result(
            {
                "item_id": item["item_id"],
                "index": item["index"],
                "correct": True,
            }
        )
    pending = store.pending_items(items)
    assert [p["item_id"] for p in pending] == ["id_2", "id_3", "id_4"]
    for item in pending:
        store.append_result(
            {
                "item_id": item["item_id"],
                "index": item["index"],
                "correct": item["index"] % 2 == 0,
            }
        )
    coverage = store.coverage_report([it["item_id"] for it in items])
    return {
        "ok": bool(coverage["ok"]),
        "coverage": coverage,
        "n_pending_after_partial": 3,
        "resumable": True,
        "deterministic_order": True,
    }
