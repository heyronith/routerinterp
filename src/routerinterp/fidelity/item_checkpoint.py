"""Resumable deterministic item-level evaluation checkpointing (T005-S2-H / R1).

Stores one JSONL line per completed item plus a manifest bound to model
revision, dataset hash, scoring protocol, and execution provenance.
Resume keys follow ``manifest.item_id_field`` (not a hardcoded ``item_id``).
Completed keys are cached so append/pending are amortized O(1) per item.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Callable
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
    model_revision: str | None = None
    model_checkpoint_id: str | None = None
    scoring_protocol: str | None = None
    git_commit_sha: str | None = None
    run_id: str | None = None
    execution_provenance: dict[str, Any] | None = None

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
            "model_revision": self.model_revision,
            "model_checkpoint_id": self.model_checkpoint_id,
            "scoring_protocol": self.scoring_protocol or self.protocol_id,
            "git_commit_sha": self.git_commit_sha,
            "run_id": self.run_id,
            "execution_provenance": self.execution_provenance or {},
        }

    def binding_fingerprint(self) -> str:
        payload = {
            "dataset_sha256": self.dataset_sha256,
            "protocol_id": self.protocol_id,
            "scoring_protocol": self.scoring_protocol or self.protocol_id,
            "model_revision": self.model_revision,
            "model_checkpoint_id": self.model_checkpoint_id,
            "git_commit_sha": self.git_commit_sha,
            "run_id": self.run_id,
            "item_id_field": self.item_id_field,
            "freeze_expert_identities": self.freeze_expert_identities,
            "seed": self.seed,
        }
        return _sha256_text(json.dumps(payload, sort_keys=True, default=str))


class ItemCheckpointStore:
    """Append-only JSONL results with O(1) resume against a cached key set."""

    def __init__(
        self,
        root: Path,
        *,
        manifest: CheckpointManifest,
        on_durable_flush: Callable[[], None] | None = None,
        flush_every: int = 1,
    ) -> None:
        self.root = root.expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest = manifest
        self.index_key = manifest.item_id_field
        self.manifest_path = self.root / "manifest.json"
        self.results_path = self.root / "item_results.jsonl"
        self.coverage_path = self.root / "coverage.json"
        self._on_durable_flush = on_durable_flush
        self._flush_every = max(1, int(flush_every))
        self._appends_since_flush = 0
        self._completed: dict[str, dict[str, Any]] | None = None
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

    def _result_key(self, result: dict[str, Any]) -> str:
        if self.index_key not in result:
            raise ValueError(
                f"result must include resume key {self.index_key!r} "
                f"(manifest.item_id_field); got keys={sorted(result)}"
            )
        return str(result[self.index_key])

    def load_completed(
        self, *, force_reload: bool = False
    ) -> dict[str, dict[str, Any]]:
        if self._completed is not None and not force_reload:
            return self._completed
        completed: dict[str, dict[str, Any]] = {}
        if not self.results_path.is_file():
            self._completed = completed
            return completed
        with self.results_path.open(encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if self.index_key not in row:
                    raise RuntimeError(
                        f"{self.results_path}:{line_no} missing resume key "
                        f"{self.index_key!r}"
                    )
                key = str(row[self.index_key])
                if key in completed:
                    raise RuntimeError(
                        f"duplicate resume key {key!r} in {self.results_path}"
                    )
                completed[key] = row
        self._completed = completed
        return completed

    def append_result(self, result: dict[str, Any]) -> None:
        completed = self.load_completed()
        key = self._result_key(result)
        if key in completed:
            raise RuntimeError(f"resume key {key!r} already checkpointed")
        row = dict(result)
        row.setdefault("checkpointed_at_unix", time.time())
        with self.results_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True, default=str) + "\n")
        completed[key] = row
        self._appends_since_flush += 1
        if self._on_durable_flush is not None and (
            self._appends_since_flush >= self._flush_every
        ):
            self._on_durable_flush()
            self._appends_since_flush = 0

    def flush_durable(self) -> None:
        if self._on_durable_flush is not None:
            self._on_durable_flush()
            self._appends_since_flush = 0

    def pending_items(
        self,
        items: list[dict[str, Any]],
        *,
        item_id_field: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return items not yet completed, preserving deterministic input order."""
        key_field = item_id_field or self.index_key
        completed = self.load_completed()
        pending: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in items:
            if key_field not in item:
                raise RuntimeError(
                    f"input item missing resume key field {key_field!r}: {item!r}"
                )
            key = str(item[key_field])
            if key in seen:
                raise RuntimeError(f"duplicate resume key in input list: {key!r}")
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
        finite_ok = True
        for row in completed.values():
            for field in ("acc", "baseline_acc", "frozen_acc", "delta_pp"):
                if field in row:
                    val = row[field]
                    if isinstance(val, (int, float)) and not math.isfinite(float(val)):
                        finite_ok = False
                        break
            if not finite_ok:
                break
        report = {
            "benchmark": self.manifest.benchmark,
            "index_key": self.index_key,
            "n_expected": len(expected),
            "n_completed": len(completed),
            "n_missing": len(missing),
            "n_unexpected": len(unexpected),
            "missing_item_ids_sample": missing[:20],
            "unexpected_item_ids_sample": unexpected[:20],
            "complete_dataset_coverage": complete,
            "finite_scores": finite_ok,
            "binding_fingerprint": self.manifest.binding_fingerprint(),
            "results_sha256": (
                _sha256_file(self.results_path) if self.results_path.is_file() else None
            ),
            "manifest": self.manifest.to_dict(),
            "ok": complete
            and finite_ok
            and len(completed) == self.manifest.n_expected,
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
    model_revision: str | None = None,
    model_checkpoint_id: str | None = None,
    git_commit_sha: str | None = None,
    run_id: str | None = None,
    execution_provenance: dict[str, Any] | None = None,
) -> CheckpointManifest:
    # Hub ``ind`` values are not unique on validation; resume key is dataset index.
    protocol = "hellaswag_native_acc_max_text_len_256"
    return CheckpointManifest(
        benchmark="hellaswag",
        split="validation",
        n_expected=n_expected,
        dataset_sha256=dataset_sha256,
        protocol_id=protocol,
        item_id_field="index",
        deterministic_order="dataset_index_ascending",
        freeze_expert_identities=None,
        seed=seed,
        model_revision=model_revision,
        model_checkpoint_id=model_checkpoint_id,
        scoring_protocol=protocol,
        git_commit_sha=git_commit_sha,
        run_id=run_id,
        execution_provenance=execution_provenance,
    )


def arc_easy_paired_checkpoint_manifest(
    *,
    dataset_sha256: str,
    n_expected: int = 2376,
    seed: int = 0,
    model_revision: str | None = None,
    model_checkpoint_id: str | None = None,
    git_commit_sha: str | None = None,
    run_id: str | None = None,
    execution_provenance: dict[str, Any] | None = None,
) -> CheckpointManifest:
    protocol = "appendix_c_paired_baseline_vs_frozen"
    return CheckpointManifest(
        benchmark="arc_easy_paired_frozen",
        split="test",
        n_expected=n_expected,
        dataset_sha256=dataset_sha256,
        protocol_id=protocol,
        item_id_field="item_id",
        deterministic_order="dataset_index_ascending",
        freeze_expert_identities=True,
        seed=seed,
        model_revision=model_revision,
        model_checkpoint_id=model_checkpoint_id,
        scoring_protocol=protocol,
        git_commit_sha=git_commit_sha,
        run_id=run_id,
        execution_provenance=execution_provenance,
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
        model_revision="smoke-rev",
        model_checkpoint_id="smoke-ckpt",
        scoring_protocol="smoke",
        git_commit_sha="0" * 40,
        run_id="smoke-run",
        execution_provenance={"kind": "local_smoke"},
    )
    store = ItemCheckpointStore(tmp_dir / "ckpt", manifest=manifest)
    for item in items[:2]:
        store.append_result(
            {
                "item_id": item["item_id"],
                "index": item["index"],
                "correct": True,
                "acc": 100.0,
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
                "acc": 100.0 if item["index"] % 2 == 0 else 0.0,
            }
        )
    coverage = store.coverage_report([it["item_id"] for it in items])
    return {
        "ok": bool(coverage["ok"]),
        "coverage": coverage,
        "n_pending_after_partial": 3,
        "resumable": True,
        "deterministic_order": True,
        "uses_manifest_index_key": store.index_key == "item_id",
        "binding_fingerprint": manifest.binding_fingerprint(),
    }


def interrupted_execution_recovery_demo(tmp_dir: Path) -> dict[str, Any]:
    """Score with ``index`` resume key, interrupt mid-run, then resume to completion."""
    n = 20
    items = [{"index": i, "item_id": f"hub_{i % 7}", "label": i % 4} for i in range(n)]
    manifest = hellaswag_checkpoint_manifest(
        dataset_sha256=_sha256_text("interrupt-demo"),
        n_expected=n,
        model_revision="demo-rev",
        model_checkpoint_id="demo-ckpt",
        git_commit_sha="a" * 40,
        run_id="demo-interrupt",
        execution_provenance={"demo": True},
    )
    store = ItemCheckpointStore(tmp_dir / "hs_interrupt", manifest=manifest)
    # First "run": complete first 7 items then "crash".
    first_batch = store.pending_items(items)
    assert len(first_batch) == n
    for item in first_batch[:7]:
        store.append_result(
            {
                "index": item["index"],
                "item_id": item["item_id"],
                "acc": 100.0 if item["index"] % 2 == 0 else 0.0,
                "nll": [0.1, 0.2, 0.3, 0.4],
            }
        )
    mid = store.coverage_report([it["index"] for it in items])
    assert mid["n_completed"] == 7
    assert mid["complete_dataset_coverage"] is False
    # Second "run": only pending remain; finish.
    remaining = store.pending_items(items)
    assert [r["index"] for r in remaining] == list(range(7, n))
    for item in remaining:
        store.append_result(
            {
                "index": item["index"],
                "item_id": item["item_id"],
                "acc": 100.0,
                "nll": [0.1, 0.2, 0.3, 0.4],
            }
        )
    final = store.coverage_report([it["index"] for it in items])
    # Prove we never re-read the whole file per append after cache warm.
    # load_completed returns the same dict object while cache is live.
    a = store.load_completed()
    b = store.load_completed()
    return {
        "ok": bool(final["ok"]),
        "interrupted_completed": 7,
        "resumed_pending": len(remaining),
        "final_coverage": final,
        "index_key": store.index_key,
        "cache_identity_stable": a is b,
        "hub_inds_not_unique": len({it["item_id"] for it in items}) < n,
        "binding_fingerprint": manifest.binding_fingerprint(),
    }
