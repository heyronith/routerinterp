"""Token-length and answer-choice distributions for full benchmarks (T005-S2-H).

Uses the pinned Huginn ``tokenizer.json`` (Hub metadata only; not weight
redownload) and already-acquired normalized JSONL shards.
"""

from __future__ import annotations

import statistics
from pathlib import Path
from typing import Any

from routerinterp.fidelity.datasets import (
    ARC_EASY_N_FULL,
    HELLASWAG_N_FULL,
    acquire_arc_easy,
    acquire_hellaswag,
    load_normalized_jsonl,
)
from routerinterp.fidelity.frozen_expert import arc_easy_context, order_arc_choice_keys
from routerinterp.fidelity.hellaswag import hellaswag_choices, hellaswag_context
from routerinterp.models.pins import load_huginn_pins


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return float(sorted_vals[f])
    return float(sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f))


def _summary(values: list[int]) -> dict[str, Any]:
    if not values:
        return {"n": 0}
    ordered = sorted(float(v) for v in values)
    return {
        "n": len(values),
        "min": int(min(values)),
        "max": int(max(values)),
        "mean": float(statistics.fmean(values)),
        "median": float(statistics.median(values)),
        "p50": _percentile(ordered, 50),
        "p90": _percentile(ordered, 90),
        "p95": _percentile(ordered, 95),
        "p99": _percentile(ordered, 99),
        "stdev": float(statistics.pstdev(values)) if len(values) > 1 else 0.0,
    }


def _histogram(values: list[int], *, bins: list[int]) -> dict[str, int]:
    counts = {f"le_{b}": 0 for b in bins}
    counts[f"gt_{bins[-1]}"] = 0
    for v in values:
        placed = False
        for b in bins:
            if v <= b:
                counts[f"le_{b}"] += 1
                placed = True
                break
        if not placed:
            counts[f"gt_{bins[-1]}"] += 1
    return counts


def load_huginn_tokenizer(
    *,
    cache_dir: Path | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Fetch pinned ``tokenizer.json`` only (no model weights)."""
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    pins = load_huginn_pins()
    dest = cache_dir or (Path.home() / ".cache" / "routerinterp" / "tokenizer")
    dest.mkdir(parents=True, exist_ok=True)
    path = hf_hub_download(
        repo_id=pins.hub_id,
        filename="tokenizer/tokenizer.json",
        revision=pins.hub_revision,
        local_dir=str(dest / pins.hub_revision),
    )
    tok = Tokenizer.from_file(str(path))
    meta = {
        "hub_id": pins.hub_id,
        "hub_revision": pins.hub_revision,
        "tokenizer_path": str(path),
        "weight_download": False,
        "source": "huggingface_hub tokenizer/tokenizer.json only",
    }
    return tok, meta


class _HFTokenizerAdapter:
    """Adapt HuggingFace ``tokenizers.Tokenizer`` to EncodeTokenizer protocol."""

    def __init__(self, tokenizer: Any) -> None:
        self._tok = tokenizer

    def encode(
        self,
        text: str,
        *,
        bos: bool = False,
        eos: bool = False,
        **kwargs: Any,
    ) -> list[int]:
        _ = kwargs
        ids = list(self._tok.encode(text).ids)
        # Huginn Part I prepends BOS when requested; tokenizer.json may already
        # include specials — keep explicit opt-in markers for protocol fidelity.
        if bos:
            bos_id = self._tok.token_to_id("<s>")
            if bos_id is None:
                bos_id = self._tok.token_to_id("<|begin_of_text|>")
            if bos_id is not None and (not ids or ids[0] != bos_id):
                ids = [int(bos_id)] + ids
        if eos:
            eos_id = self._tok.token_to_id("</s>")
            if eos_id is None:
                eos_id = self._tok.token_to_id("<|end_of_text|>")
            if eos_id is not None and (not ids or ids[-1] != eos_id):
                ids = ids + [int(eos_id)]
        return ids


def compute_hellaswag_distributions(
    *,
    rows: list[dict[str, Any]] | None = None,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    if rows is None:
        meta = acquire_hellaswag()
        rows = load_normalized_jsonl(meta["normalized_jsonl"])
    if len(rows) != HELLASWAG_N_FULL:
        raise RuntimeError(f"HellaSwag rows {len(rows)} != {HELLASWAG_N_FULL}")
    tok_meta: dict[str, Any]
    if tokenizer is None:
        raw_tok, tok_meta = load_huginn_tokenizer()
        adapter = _HFTokenizerAdapter(raw_tok)
    else:
        adapter = tokenizer
        tok_meta = {"provided": True}

    choice_counts: list[int] = []
    context_lens: list[int] = []
    full_choice_lens: list[int] = []
    for row in rows:
        choices = hellaswag_choices(row)
        choice_counts.append(len(choices))
        ctx = hellaswag_context(row)
        context_lens.append(len(adapter.encode(ctx, bos=True, eos=False)))
        for ending in choices:
            full = ctx + " " + ending
            full_choice_lens.append(len(adapter.encode(full, bos=True, eos=False)))

    return {
        "benchmark": "hellaswag",
        "split": "validation",
        "n_examples": len(rows),
        "n_expected": HELLASWAG_N_FULL,
        "coverage_ok": len(rows) == HELLASWAG_N_FULL,
        "n_unique_hub_inds": len({str(r["item_id"]) for r in rows}),
        "n_unique_dataset_indices": len({int(r["index"]) for r in rows}),
        "hub_ind_unique": len({str(r["item_id"]) for r in rows}) == len(rows),
        "dataset_index_unique": len({int(r["index"]) for r in rows}) == len(rows),
        "resume_key": "index",
        "preserves_original_hub_ind_as_item_id": True,
        "answer_choice_counts": {
            "per_example": _summary(choice_counts),
            "value_counts": {
                str(k): choice_counts.count(k) for k in sorted(set(choice_counts))
            },
            "expected_fixed": 4,
            "all_equal_four": all(c == 4 for c in choice_counts),
        },
        "token_lengths": {
            "context_with_bos": _summary(context_lens),
            "context_histogram": _histogram(
                context_lens, bins=[64, 128, 192, 256, 384, 512]
            ),
            "full_choice_with_bos": _summary(full_choice_lens),
            "full_choice_histogram": _histogram(
                full_choice_lens, bins=[64, 128, 192, 256, 384, 512]
            ),
            "max_text_len_protocol": 256,
            "fraction_full_choice_gt_256": (
                sum(1 for x in full_choice_lens if x > 256) / len(full_choice_lens)
            ),
        },
        "tokenizer": tok_meta,
        "ok": (
            len(rows) == HELLASWAG_N_FULL
            and all(c == 4 for c in choice_counts)
            and len({int(r["index"]) for r in rows}) == len(rows)
        ),
    }


def compute_arc_easy_distributions(
    *,
    rows: list[dict[str, Any]] | None = None,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    if rows is None:
        meta = acquire_arc_easy()
        rows = load_normalized_jsonl(meta["normalized_jsonl"])
    if len(rows) != ARC_EASY_N_FULL:
        raise RuntimeError(f"ARC-Easy rows {len(rows)} != {ARC_EASY_N_FULL}")
    tok_meta: dict[str, Any]
    if tokenizer is None:
        raw_tok, tok_meta = load_huginn_tokenizer()
        adapter = _HFTokenizerAdapter(raw_tok)
    else:
        adapter = tokenizer
        tok_meta = {"provided": True}

    choice_counts: list[int] = []
    context_lens: list[int] = []
    full_choice_lens: list[int] = []
    for row in rows:
        keys = order_arc_choice_keys(list(row["choices"].keys()))
        choice_counts.append(len(keys))
        ctx = arc_easy_context(row)
        context_lens.append(len(adapter.encode(ctx, bos=True, eos=False)))
        for key in keys:
            full = ctx + " " + str(row["choices"][key])
            full_choice_lens.append(len(adapter.encode(full, bos=True, eos=False)))

    mean_choices = float(sum(choice_counts) / len(choice_counts))
    return {
        "benchmark": "arc_easy",
        "split": "test",
        "n_examples": len(rows),
        "n_expected": ARC_EASY_N_FULL,
        "coverage_ok": len(rows) == ARC_EASY_N_FULL,
        "unique_item_ids": len({str(r["item_id"]) for r in rows}) == len(rows),
        "answer_choice_counts": {
            "per_example": _summary(choice_counts),
            "value_counts": {
                str(k): choice_counts.count(k) for k in sorted(set(choice_counts))
            },
            "mean_choices_per_example": mean_choices,
        },
        "token_lengths": {
            "context_with_bos": _summary(context_lens),
            "context_histogram": _histogram(
                context_lens, bins=[64, 128, 256, 384, 512, 768]
            ),
            "full_choice_with_bos": _summary(full_choice_lens),
            "full_choice_histogram": _histogram(
                full_choice_lens, bins=[64, 128, 256, 384, 512, 768]
            ),
            "max_text_len_protocol": 512,
            "fraction_full_choice_gt_512": (
                sum(1 for x in full_choice_lens if x > 512) / len(full_choice_lens)
            ),
        },
        "tokenizer": tok_meta,
        "ok": (
            len(rows) == ARC_EASY_N_FULL
            and len({str(r["item_id"]) for r in rows}) == len(rows)
            and mean_choices >= 1.0
        ),
    }


def compute_benchmark_distributions() -> dict[str, Any]:
    """Full HS + ARC distributions with one tokenizer load."""
    raw_tok, tok_meta = load_huginn_tokenizer()
    adapter = _HFTokenizerAdapter(raw_tok)
    hs = compute_hellaswag_distributions(tokenizer=adapter)
    arc = compute_arc_easy_distributions(tokenizer=adapter)
    hs["tokenizer"] = tok_meta
    arc["tokenizer"] = tok_meta
    return {
        "task_id": "T005-S2-H-DISTRIBUTIONS",
        "hellaswag": hs,
        "arc_easy": arc,
        "tokenizer": tok_meta,
        "ok": bool(hs.get("ok") and arc.get("ok")),
    }
