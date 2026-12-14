"""Full-benchmark scoring bodies with item-level checkpointing (T005-S2-H-R1).

Does not launch Modal. Used by ``modal_jobs.full_sweep_runtime`` and local
recovery/acceptance tests. Scoring loops checkpoint each item under the
manifest resume key and aggregate only after complete coverage.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from torch import nn

from routerinterp.fidelity.datasets import (
    ARC_EASY_N_FULL,
    HELLASWAG_N_FULL,
    load_normalized_jsonl,
)
from routerinterp.fidelity.frozen_expert import (
    evaluate_arc_easy_example,
    parse_arc_easy_row,
)
from routerinterp.fidelity.hellaswag import (
    EncodeTokenizer,
    evaluate_hellaswag_example,
    parse_hellaswag_row,
)
from routerinterp.fidelity.item_checkpoint import (
    CheckpointManifest,
    ItemCheckpointStore,
    arc_easy_paired_checkpoint_manifest,
    hellaswag_checkpoint_manifest,
)
from routerinterp.fidelity.reporting import verify_paired_item_alignment
from routerinterp.fidelity.scoring import aggregate_accuracy
from routerinterp.models.full_sweep_estimate import ARC_RUN_ID, HS_RUN_ID
from routerinterp.models.pins import load_huginn_pins


def provenance_binding(
    *,
    git_commit_sha: str | None,
    run_id: str,
    dataset_sha256: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    pins = load_huginn_pins()
    binding = {
        "model_revision": pins.hub_revision,
        "model_checkpoint_id": pins.checkpoint_id,
        "hub_id": pins.hub_id,
        "dataset_sha256": dataset_sha256,
        "git_commit_sha": git_commit_sha,
        "run_id": run_id,
        "code_commit": pins.code_commit,
    }
    if extra:
        binding.update(extra)
    return binding


def _finite_number(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def make_hellaswag_store(
    root: Path,
    *,
    dataset_sha256: str,
    n_expected: int = HELLASWAG_N_FULL,
    git_commit_sha: str | None = None,
    run_id: str = HS_RUN_ID,
    on_durable_flush: Callable[[], None] | None = None,
    flush_every: int = 8,
) -> ItemCheckpointStore:
    pins = load_huginn_pins()
    manifest = hellaswag_checkpoint_manifest(
        dataset_sha256=dataset_sha256,
        n_expected=n_expected,
        model_revision=pins.hub_revision,
        model_checkpoint_id=pins.checkpoint_id,
        git_commit_sha=git_commit_sha,
        run_id=run_id,
        execution_provenance=provenance_binding(
            git_commit_sha=git_commit_sha,
            run_id=run_id,
            dataset_sha256=dataset_sha256,
            extra={"scoring_protocol": "hellaswag_native_acc_max_text_len_256"},
        ),
    )
    return ItemCheckpointStore(
        root,
        manifest=manifest,
        on_durable_flush=on_durable_flush,
        flush_every=flush_every,
    )


def make_arc_easy_store(
    root: Path,
    *,
    dataset_sha256: str,
    n_expected: int = ARC_EASY_N_FULL,
    git_commit_sha: str | None = None,
    run_id: str = ARC_RUN_ID,
    on_durable_flush: Callable[[], None] | None = None,
    flush_every: int = 8,
) -> ItemCheckpointStore:
    pins = load_huginn_pins()
    manifest = arc_easy_paired_checkpoint_manifest(
        dataset_sha256=dataset_sha256,
        n_expected=n_expected,
        model_revision=pins.hub_revision,
        model_checkpoint_id=pins.checkpoint_id,
        git_commit_sha=git_commit_sha,
        run_id=run_id,
        execution_provenance=provenance_binding(
            git_commit_sha=git_commit_sha,
            run_id=run_id,
            dataset_sha256=dataset_sha256,
            extra={"scoring_protocol": "appendix_c_paired_baseline_vs_frozen"},
        ),
    )
    return ItemCheckpointStore(
        root,
        manifest=manifest,
        on_durable_flush=on_durable_flush,
        flush_every=flush_every,
    )


def rows_to_hellaswag_items(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for i, row in enumerate(rows):
        ex = parse_hellaswag_row(row, index=int(row.get("index", i)))
        items.append(
            {
                "index": int(ex.index),
                "item_id": ex.item_id,
                "example": ex,
            }
        )
    return items


def rows_to_arc_items(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for i, row in enumerate(rows):
        ex = parse_arc_easy_row(row, index=int(row.get("index", i)))
        items.append(
            {
                "index": int(ex.index),
                "item_id": ex.item_id,
                "example": ex,
            }
        )
    return items


def run_hellaswag_checkpointed(
    model: nn.Module,
    *,
    tokenizer: EncodeTokenizer,
    items: list[dict[str, Any]],
    store: ItemCheckpointStore,
    device: Any = None,
    max_text_len: int = 256,
) -> dict[str, Any]:
    """Score pending HellaSwag items; resume key = dataset ``index``."""
    if store.index_key != "index":
        raise RuntimeError(f"HellaSwag store must use index key; got {store.index_key}")
    pending = store.pending_items(items)
    for item in pending:
        result = evaluate_hellaswag_example(
            model,
            item["example"],
            tokenizer,
            max_text_len=max_text_len,
            device=device,
        )
        if not _finite_number(result.get("acc")) or any(
            not _finite_number(x) for x in (result.get("nll") or [])
        ):
            raise RuntimeError(f"non-finite HellaSwag scores: {result!r}")
        store.append_result(
            {
                "index": int(result["index"]),
                "item_id": result["item_id"],
                "label": result["label"],
                "pred": result["pred"],
                "nll": result["nll"],
                "n_token": result.get("n_token"),
                "acc": float(result["acc"]),
                "n_choices": result["n_choices"],
            }
        )
    store.flush_durable()
    expected = [it["index"] for it in items]
    coverage = store.coverage_report(expected)
    completed = store.load_completed()
    ordered = [completed[str(i)] for i in expected]
    sample_acc = [float(r["acc"]) for r in ordered]
    agg = aggregate_accuracy(sample_acc)
    return {
        "metric": "acc",
        "acc": agg["acc"],
        "n": int(agg["n"]),
        "max_text_len": max_text_len,
        "n_choices_per_example": 4,
        "n_full_forwards": int(agg["n"]) * 4,
        "details": ordered,
        "coverage": coverage,
        "checkpoint_root": str(store.root),
        "index_key": store.index_key,
        "manifest": store.manifest.to_dict(),
        "binding_fingerprint": store.manifest.binding_fingerprint(),
        "status": "ok" if coverage.get("ok") else "incomplete",
    }


def run_arc_easy_paired_checkpointed(
    model: nn.Module,
    *,
    tokenizer: EncodeTokenizer,
    items: list[dict[str, Any]],
    store: ItemCheckpointStore,
    device: Any = None,
    max_text_len: int = 512,
) -> dict[str, Any]:
    """Paired natural vs frozen scoring; resume key = ``item_id``."""
    if store.index_key != "item_id":
        raise RuntimeError(
            f"ARC-Easy store must use item_id key; got {store.index_key}"
        )
    pending = store.pending_items(items)
    for item in pending:
        baseline = evaluate_arc_easy_example(
            model,
            item["example"],
            tokenizer,
            freeze_expert_identities=False,
            max_text_len=max_text_len,
            device=device,
        )
        frozen = evaluate_arc_easy_example(
            model,
            item["example"],
            tokenizer,
            freeze_expert_identities=True,
            max_text_len=max_text_len,
            device=device,
        )
        for side in (baseline, frozen):
            if not _finite_number(side.get("acc")) or any(
                not _finite_number(x) for x in (side.get("nll") or [])
            ):
                raise RuntimeError(f"non-finite ARC scores: {side!r}")
        if baseline.get("item_id") != frozen.get("item_id"):
            raise RuntimeError("paired ARC item_id mismatch within example")
        if baseline.get("index") != frozen.get("index"):
            raise RuntimeError("paired ARC index mismatch within example")
        store.append_result(
            {
                "item_id": baseline["item_id"],
                "index": int(baseline["index"]),
                "baseline_acc": float(baseline["acc"]),
                "frozen_acc": float(frozen["acc"]),
                "delta_pp": float(frozen["acc"]) - float(baseline["acc"]),
                "baseline_pred": baseline["pred"],
                "frozen_pred": frozen["pred"],
                "baseline_nll": baseline["nll"],
                "frozen_nll": frozen["nll"],
                "n_choices": baseline["n_choices"],
                "label": baseline["label"],
            }
        )
    store.flush_durable()
    expected = [it["item_id"] for it in items]
    coverage = store.coverage_report(expected)
    completed = store.load_completed()
    ordered = [completed[str(i)] for i in expected]
    b_details = [
        {
            "item_id": r["item_id"],
            "index": r["index"],
            "acc": r["baseline_acc"],
            "pred": r["baseline_pred"],
            "nll": r["baseline_nll"],
            "label": r["label"],
            "n_choices": r["n_choices"],
            "frozen": False,
        }
        for r in ordered
    ]
    f_details = [
        {
            "item_id": r["item_id"],
            "index": r["index"],
            "acc": r["frozen_acc"],
            "pred": r["frozen_pred"],
            "nll": r["frozen_nll"],
            "label": r["label"],
            "n_choices": r["n_choices"],
            "frozen": True,
        }
        for r in ordered
    ]
    alignment = verify_paired_item_alignment(b_details, f_details)
    b_agg = aggregate_accuracy([float(r["acc"]) for r in b_details])
    f_agg = aggregate_accuracy([float(r["acc"]) for r in f_details])
    delta = float(f_agg["acc"]) - float(b_agg["acc"])
    n_forwards = sum(int(r["n_choices"]) for r in ordered) * 2
    return {
        "baseline": {
            "metric": "acc",
            "acc": b_agg["acc"],
            "n": int(b_agg["n"]),
            "frozen": False,
            "details": b_details,
        },
        "frozen": {
            "metric": "acc",
            "acc": f_agg["acc"],
            "n": int(f_agg["n"]),
            "frozen": True,
            "details": f_details,
        },
        "delta_pp": delta,
        "paired_item_alignment": alignment,
        "paired_item_alignment_ok": bool(alignment.get("ok")),
        "n_full_forwards": n_forwards,
        "coverage": coverage,
        "checkpoint_root": str(store.root),
        "index_key": store.index_key,
        "manifest": store.manifest.to_dict(),
        "binding_fingerprint": store.manifest.binding_fingerprint(),
        "status": "ok"
        if coverage.get("ok") and alignment.get("ok")
        else "incomplete",
    }


def accept_hellaswag_full_result(
    result: dict[str, Any] | None,
    *,
    expected_n: int = HELLASWAG_N_FULL,
) -> None:
    if not isinstance(result, dict):
        raise RuntimeError(f"HellaSwag result non-dict: {result!r}")
    if result.get("status") != "ok":
        raise RuntimeError(f"HellaSwag status not ok: {result!r}")
    if int(result.get("n") or 0) != expected_n:
        raise RuntimeError(f"HellaSwag n != {expected_n}: {result.get('n')!r}")
    coverage = result.get("coverage") or {}
    if not coverage.get("complete_dataset_coverage"):
        raise RuntimeError(f"incomplete HellaSwag coverage: {coverage!r}")
    if coverage.get("finite_scores") is False:
        raise RuntimeError(f"non-finite HellaSwag scores: {coverage!r}")
    if not _finite_number(result.get("acc")):
        raise RuntimeError(f"non-finite HellaSwag aggregate acc: {result.get('acc')!r}")


def accept_arc_easy_full_result(
    result: dict[str, Any] | None,
    *,
    expected_n: int = ARC_EASY_N_FULL,
) -> None:
    if not isinstance(result, dict):
        raise RuntimeError(f"ARC result non-dict: {result!r}")
    if result.get("status") != "ok":
        raise RuntimeError(f"ARC status not ok: {result!r}")
    baseline = result.get("baseline") or {}
    frozen = result.get("frozen") or {}
    if int(baseline.get("n") or 0) != expected_n:
        raise RuntimeError(f"ARC baseline n != {expected_n}")
    if int(frozen.get("n") or 0) != expected_n:
        raise RuntimeError(f"ARC frozen n != {expected_n}")
    if result.get("paired_item_alignment_ok") is not True:
        raise RuntimeError(
            "paired ARC alignment failed: "
            f"{result.get('paired_item_alignment')!r}"
        )
    coverage = result.get("coverage") or {}
    if not coverage.get("complete_dataset_coverage"):
        raise RuntimeError(f"incomplete ARC coverage: {coverage!r}")
    if coverage.get("finite_scores") is False:
        raise RuntimeError(f"non-finite ARC scores: {coverage!r}")
    for key in ("delta_pp",):
        if not _finite_number(result.get(key)):
            raise RuntimeError(f"non-finite {key}: {result.get(key)!r}")
    if not _finite_number(baseline.get("acc")) or not _finite_number(frozen.get("acc")):
        raise RuntimeError("non-finite ARC aggregate accuracy")


def load_items_from_normalized_jsonl(
    path: Path | str,
    *,
    kind: str,
) -> tuple[list[dict[str, Any]], str]:
    from routerinterp.fidelity.datasets import sha256_jsonl_rows

    rows = load_normalized_jsonl(path)
    digest = sha256_jsonl_rows(rows)
    if kind == "hellaswag":
        return rows_to_hellaswag_items(rows), digest
    if kind == "arc_easy":
        return rows_to_arc_items(rows), digest
    raise ValueError(f"unknown kind: {kind}")


def checkpoint_manifest_bindings_ok(manifest: CheckpointManifest) -> dict[str, Any]:
    d = manifest.to_dict()
    required = [
        "dataset_sha256",
        "protocol_id",
        "scoring_protocol",
        "model_revision",
        "model_checkpoint_id",
        "item_id_field",
    ]
    missing = [k for k in required if not d.get(k)]
    return {
        "ok": not missing,
        "missing": missing,
        "binding_fingerprint": manifest.binding_fingerprint(),
        "manifest": d,
    }
