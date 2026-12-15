"""ITR-01-F5 CPU-only ARC-Easy normalization analysis.

Reconstruct per-choice token/character counts with the pinned tokenizer and
exact evaluation formatting; recompute natural/frozen accuracy and paired Δ
under raw, token-normalized, and character-normalized NLL.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from routerinterp.execution.budget_types import repo_root
from routerinterp.fidelity.datasets import acquire_arc_easy
from routerinterp.fidelity.frozen_expert import (
    ARC_EASY_MAX_TEXT_LEN,
    arc_easy_choices,
    arc_easy_context,
    parse_arc_easy_row,
)
from routerinterp.fidelity.hellaswag import tokenize_choice
from routerinterp.fidelity.reporting import paired_intervention_effects
from routerinterp.fidelity.scoring import IGNORE_INDEX
from routerinterp.runtime.tokenizer import CheckpointTokenizer


def _default_tokenizer() -> CheckpointTokenizer:
    candidates = [
        Path("/tmp/itr01_tokenizer/tokenizer"),
        repo_root() / "execution_records" / "itr01_r1" / "tokenizer",
    ]
    for path in candidates:
        if (path / "tokenizer.json").is_file():
            return CheckpointTokenizer(path)
    raise FileNotFoundError(
        "pinned Huginn tokenizer not found locally; pull "
        "routerinterp-models:moe_huginn/500b/tokenizer"
    )


def _load_archived_arc_rows() -> list[dict[str, Any]]:
    path = (
        repo_root()
        / "execution_records"
        / "t005s2j"
        / "arc_easy_paired"
        / "item_results.jsonl"
    )
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _choice_token_char_counts(
    *,
    example: Any,
    tokenizer: CheckpointTokenizer,
) -> list[dict[str, Any]]:
    """Exact evaluation formatting → continuation token + character counts."""
    context = arc_easy_context(example)
    choices = arc_easy_choices(example)
    out: list[dict[str, Any]] = []
    for i, choice in enumerate(choices):
        tokens = tokenize_choice(
            tokenizer,
            f"{context} {choice}",
            choice,
            max_text_len=ARC_EASY_MAX_TEXT_LEN,
        )
        n_tok = sum(1 for t in tokens.target_ids if t != IGNORE_INDEX)
        n_char = len(choice)
        out.append(
            {
                "choice_index": i,
                "n_token": int(n_tok),
                "n_char": int(n_char),
                "choice_text_len": len(choice),
            }
        )
    return out


def _pick_pred(nlls: list[float]) -> int:
    return int(min(range(len(nlls)), key=lambda i: nlls[i]))


def _normalize_nll(
    nlls: list[float],
    counts: list[int],
    *,
    mode: str,
) -> list[float]:
    if mode == "raw":
        return list(nlls)
    if mode in {"token", "char"}:
        return [
            (nll / c if c > 0 else float("inf"))
            for nll, c in zip(nlls, counts, strict=True)
        ]
    raise ValueError(mode)


def recompute_arc_normalization(
    *,
    tokenizer: CheckpointTokenizer | None = None,
) -> dict[str, Any]:
    tok = tokenizer or _default_tokenizer()
    archived = _load_archived_arc_rows()
    meta = acquire_arc_easy()
    dataset_rows = [
        json.loads(line)
        for line in Path(meta["normalized_jsonl"]).read_text().splitlines()
        if line.strip()
    ]
    by_id = {
        str(parse_arc_easy_row(row, index=i).item_id): parse_arc_easy_row(row, index=i)
        for i, row in enumerate(dataset_rows)
    }

    modes = ("raw", "token", "char")
    details: dict[str, list[dict[str, Any]]] = {
        f"{side}_{mode}": [] for side in ("baseline", "frozen") for mode in modes
    }
    count_rows: list[dict[str, Any]] = []
    n_matched = 0
    for arc in archived:
        item_id = str(arc["item_id"])
        if item_id not in by_id:
            continue
        ex = by_id[item_id]
        counts = _choice_token_char_counts(example=ex, tokenizer=tok)
        n_choices = int(arc["n_choices"])
        if len(counts) != n_choices:
            raise RuntimeError(
                f"choice count mismatch for {item_id}: "
                f"tokenizer={len(counts)} archived={n_choices}"
            )
        tok_counts = [c["n_token"] for c in counts]
        char_counts = [c["n_char"] for c in counts]
        count_rows.append(
            {
                "item_id": item_id,
                "index": int(arc["index"]),
                "n_choices": n_choices,
                "choices": counts,
            }
        )
        for side, nll_key, pred_key in (
            ("baseline", "baseline_nll", "baseline_pred"),
            ("frozen", "frozen_nll", "frozen_pred"),
        ):
            nlls = [float(x) for x in arc[nll_key]]
            if len(nlls) != n_choices:
                raise RuntimeError(f"nll length mismatch {item_id}")
            if _pick_pred(nlls) != int(arc[pred_key]):
                raise RuntimeError(f"archived pred mismatch {item_id} {side}")
            for mode in modes:
                counts_for_mode = (
                    [1] * n_choices
                    if mode == "raw"
                    else (tok_counts if mode == "token" else char_counts)
                )
                normed = _normalize_nll(nlls, counts_for_mode, mode=mode)
                pred = _pick_pred(normed)
                correct = pred == int(arc["label"])
                details[f"{side}_{mode}"].append(
                    {
                        "item_id": item_id,
                        "index": int(arc["index"]),
                        "acc": 100.0 if correct else 0.0,
                        "pred": pred,
                        "label": int(arc["label"]),
                    }
                )
        n_matched += 1

    if n_matched != len(archived):
        raise RuntimeError(f"matched {n_matched} of {len(archived)} archived ARC items")

    summary: dict[str, Any] = {}
    for mode in modes:
        b = details[f"baseline_{mode}"]
        f = details[f"frozen_{mode}"]
        paired = paired_intervention_effects(b, f)
        paired_slim = {k: v for k, v in paired.items() if k != "item_deltas_pp"}
        summary[mode] = {
            "n": paired["n"],
            "baseline_acc_pp": paired["baseline_acc_pp"],
            "frozen_acc_pp": paired["treatment_acc_pp"],
            "delta_pp": paired["delta_pp"],
            "paired": paired_slim,
            "within_published_pm_1_5": abs(paired["delta_pp"] - (-9.6)) <= 1.5,
        }

    return {
        "task_id": "ITR-01-R1-F5",
        "paid_execution": False,
        "tokenizer_dir": str(tok.tokenizer_dir),
        "n_items": n_matched,
        "dataset_sha256": meta["normalized_sha256"],
        "metrics": summary,
        "distinction": {
            "robustness_to_normalization": {
                "all_deltas_within_pm_1_5_of_published": all(
                    summary[m]["within_published_pm_1_5"] for m in modes
                ),
                "note": (
                    "Sign-stable Δ across raw/token/char supports mechanism "
                    "robustness; it does not by itself identify which metric "
                    "Appendix C used."
                ),
            },
            "identification_of_published_metric": {
                "resolved": False,
                "reason": (
                    "Appendix C does not state Acc vs acc_token vs acc_char. "
                    "Absolute natural accuracy under each metric must be "
                    "compared to the published 80.4 only as an informal hint."
                ),
            },
        },
        "choice_count_sample": count_rows[:3],
        "n_choice_count_rows": len(count_rows),
        "choice_counts": count_rows,
        "ok": n_matched == 2376
        and all(math.isfinite(summary[m]["delta_pp"]) for m in modes),
    }


def write_choice_counts_jsonl(
    out_path: Path,
    choice_counts: list[dict[str, Any]],
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for row in choice_counts:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
