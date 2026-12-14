"""ARC-Easy baseline + Appendix C frozen-expert evaluation (T005-S2-B).

Iteration 0 (paper iteration 1): natural top-2 identities.
Iterations 1..T-1 (paper iterations 2–8): fixed identities with current-state
sigmoid scores recomputed and renormalized.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from routerinterp.fidelity.hellaswag import (
    ChoiceTokens,
    EncodeTokenizer,
    tokenize_choice,
)
from routerinterp.fidelity.scoring import (
    accuracy_from_choice_nll,
    aggregate_accuracy,
    continuation_token_nll,
)
from routerinterp.fidelity.targets import (
    ARC_EASY_FROZEN_DELTA_PP,
    ARC_EASY_FROZEN_SOURCE,
)
from routerinterp.models.pins import load_huginn_pins
from routerinterp.models.schedule import build_huginn_execution_schedule

XLLM_COMMIT = "755c7b3a91081fe0f83500eabd53bd2490b8b745"
PAPER_APPENDIX = "Appendix C (arXiv 2610.23036)"
HUGINN_LOOP_TIMES = 8
HUGINN_RECURRENT_PHYSICAL_LAYERS: tuple[int, ...] = tuple(range(8, 20))
ARC_EASY_MAX_TEXT_LEN = 512
ARC_EASY_CHOICE_KEYS: tuple[str, ...] = ("A", "B", "C", "D")
ARC_EASY_LABEL_MAP = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}


def order_arc_choice_keys(keys: list[str] | tuple[str, ...]) -> list[str]:
    """Stable choice-key order: A–E letter keys, else numeric 1..N, else sorted."""
    key_list = [str(k) for k in keys]
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    if all(k in letters for k in key_list):
        return sorted(key_list, key=lambda k: letters.index(k))
    if all(k.isdigit() for k in key_list):
        return sorted(key_list, key=lambda k: int(k))
    return sorted(key_list)


MC_SUITE: tuple[str, ...] = (
    "arc_easy",
    "arc_challenge",
    "boolq",
    "copa",
    "piqa",
    "mmlu",
)


@dataclass(frozen=True)
class ARCEasyExample:
    question: str
    choices: tuple[str, ...]
    label: int
    index: int
    item_id: str | int | None = None


def arc_easy_context(example: ARCEasyExample | dict[str, Any]) -> str:
    """Match Part I ``ARCTask.get_context``."""
    question = (
        example.question if isinstance(example, ARCEasyExample) else example["question"]
    )
    question = str(question).strip()
    if question.endswith("?"):
        return f"Question: {question}\nAnswer:"
    return question


def arc_easy_choices(example: ARCEasyExample | dict[str, Any]) -> list[str]:
    """Return choice texts without dropping variable-count / numeric-key items."""
    if isinstance(example, ARCEasyExample):
        return list(example.choices)
    raw = example["choices"]
    if isinstance(raw, dict):
        keys = order_arc_choice_keys(list(raw.keys()))
        return [str(raw[k]) for k in keys]
    if isinstance(raw, list):
        return [str(c) for c in raw]
    raise TypeError("choices must be a dict or list")


def arc_easy_label(example: ARCEasyExample | dict[str, Any]) -> int:
    """Map answer key (A–E or 1–N) onto the ordered choice index."""
    if isinstance(example, ARCEasyExample):
        return int(example.label)
    label = example.get("label", example.get("answerKey"))
    raw = example.get("choices")
    if isinstance(raw, dict):
        keys = order_arc_choice_keys(list(raw.keys()))
        key = str(label)
        if key in keys:
            return keys.index(key)
        # Numeric labels sometimes stored as ints while keys are strings.
        if str(int(label)) in keys if _is_int_like(label) else False:
            return keys.index(str(int(label)))
        raise KeyError(
            f"ARC label {label!r} not in choice keys {keys} (item index/id may vary)"
        )
    if isinstance(label, str):
        if label in ARC_EASY_LABEL_MAP:
            return ARC_EASY_LABEL_MAP[label]
        if label.isdigit():
            return int(label) - 1  # 1-indexed numeric → 0-indexed
        raise KeyError(f"unsupported ARC label {label!r}")
    return int(label)


def _is_int_like(value: Any) -> bool:
    try:
        int(value)
        return True
    except (TypeError, ValueError):
        return False


def parse_arc_easy_row(row: dict[str, Any], *, index: int) -> ARCEasyExample:
    choices = arc_easy_choices(row)
    if len(choices) < 2:
        raise ValueError(f"row {index}: need at least 2 choices")
    label_idx = arc_easy_label(row)
    if label_idx < 0 or label_idx >= len(choices):
        raise ValueError(
            f"row {index}: label index {label_idx} out of range for "
            f"{len(choices)} choices"
        )
    raw_id = row.get("item_id", row.get("id", index))
    item_id: str | int
    if isinstance(raw_id, (str, int)):
        item_id = raw_id
    else:
        item_id = str(raw_id)
    return ARCEasyExample(
        question=str(row["question"]),
        choices=tuple(choices),
        label=label_idx,
        index=index,
        item_id=item_id,
    )


def load_arc_easy_jsonl(
    path: str | Path,
    *,
    limit: int | None = None,
) -> list[ARCEasyExample]:
    rows: list[ARCEasyExample] = []
    with Path(path).open(encoding="utf-8") as handle:
        for i, line in enumerate(handle):
            if limit is not None and i >= limit:
                break
            line = line.strip()
            if not line:
                continue
            rows.append(parse_arc_easy_row(json.loads(line), index=i))
    return rows


def render_arc_easy_example(
    example: ARCEasyExample | dict[str, Any],
    tokenizer: EncodeTokenizer,
    *,
    max_text_len: int = ARC_EASY_MAX_TEXT_LEN,
) -> tuple[list[ChoiceTokens], int]:
    context = arc_easy_context(example)
    choices = arc_easy_choices(example)
    label = arc_easy_label(example)
    rendered = [
        tokenize_choice(
            tokenizer,
            f"{context} {choice}",
            choice,
            max_text_len=max_text_len,
        )
        for choice in choices
    ]
    return rendered, label


@torch.inference_mode()
def _score_choices(
    model: nn.Module,
    choices: Sequence[ChoiceTokens],
    *,
    freeze_expert_identities: bool,
    device: torch.device | str | None = None,
) -> list[float]:
    nlls: list[float] = []
    for choice in choices:
        tokens = torch.tensor([choice.input_ids], dtype=torch.long)
        targets = torch.tensor([choice.target_ids], dtype=torch.long)
        if device is not None:
            tokens = tokens.to(device)
            targets = targets.to(device)
        kwargs: dict[str, Any] = {}
        if freeze_expert_identities:
            kwargs["freeze_expert_identities_after_first_iteration"] = True
        out = model(tokens, **kwargs)
        logits = out["logits"] if isinstance(out, dict) else out
        nll, _ = continuation_token_nll(logits, targets)
        nlls.append(float(nll[0].item()))
    return nlls


@torch.inference_mode()
def evaluate_arc_easy_example(
    model: nn.Module,
    example: ARCEasyExample | dict[str, Any],
    tokenizer: EncodeTokenizer,
    *,
    freeze_expert_identities: bool = False,
    max_text_len: int = ARC_EASY_MAX_TEXT_LEN,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    choices, label = render_arc_easy_example(
        example, tokenizer, max_text_len=max_text_len
    )
    nlls = _score_choices(
        model,
        choices,
        freeze_expert_identities=freeze_expert_identities,
        device=device,
    )
    acc = accuracy_from_choice_nll(nlls, label)
    if isinstance(example, ARCEasyExample):
        item_id = example.item_id if example.item_id is not None else example.index
        index = example.index
    else:
        item_id = example.get("item_id", example.get("id", example.get("index")))
        index = int(example.get("index", -1))
    return {
        "item_id": item_id,
        "index": index,
        "label": label,
        "pred": int(min(range(len(nlls)), key=lambda i: nlls[i])),
        "nll": nlls,
        "acc": acc,
        "n_choices": len(choices),
        "frozen": freeze_expert_identities,
    }


@torch.inference_mode()
def evaluate_arc_easy(
    model: nn.Module,
    examples: Sequence[ARCEasyExample | dict[str, Any]],
    tokenizer: EncodeTokenizer,
    *,
    freeze_expert_identities: bool = False,
    max_text_len: int = ARC_EASY_MAX_TEXT_LEN,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    sample_acc: list[float] = []
    details: list[dict[str, Any]] = []
    n_forwards = 0
    for ex in examples:
        result = evaluate_arc_easy_example(
            model,
            ex,
            tokenizer,
            freeze_expert_identities=freeze_expert_identities,
            max_text_len=max_text_len,
            device=device,
        )
        sample_acc.append(float(result["acc"]))
        details.append(result)
        n_forwards += int(result["n_choices"])
    agg = aggregate_accuracy(sample_acc)
    return {
        "metric": "acc",
        "acc": agg["acc"],
        "n": int(agg["n"]),
        "frozen": freeze_expert_identities,
        "n_full_forwards": n_forwards,
        "details": details,
    }


@torch.inference_mode()
def evaluate_arc_easy_frozen_delta(
    model: nn.Module,
    examples: Sequence[ARCEasyExample | dict[str, Any]],
    tokenizer: EncodeTokenizer,
    *,
    max_text_len: int = ARC_EASY_MAX_TEXT_LEN,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Baseline vs frozen-identity Acc; delta = frozen - baseline (pp)."""
    baseline = evaluate_arc_easy(
        model,
        examples,
        tokenizer,
        freeze_expert_identities=False,
        max_text_len=max_text_len,
        device=device,
    )
    frozen = evaluate_arc_easy(
        model,
        examples,
        tokenizer,
        freeze_expert_identities=True,
        max_text_len=max_text_len,
        device=device,
    )
    delta = float(frozen["acc"]) - float(baseline["acc"])
    b_details = list(baseline.get("details") or [])
    f_details = list(frozen.get("details") or [])
    paired_ok = len(b_details) == len(f_details) and all(
        b.get("item_id") == f.get("item_id") and b.get("index") == f.get("index")
        for b, f in zip(b_details, f_details, strict=True)
    )
    return {
        "baseline": baseline,
        "frozen": frozen,
        "delta_pp": delta,
        "published_delta_pp": ARC_EASY_FROZEN_DELTA_PP,
        "paired_item_alignment_ok": paired_ok,
        "n_full_forwards": (
            int(baseline["n_full_forwards"]) + int(frozen["n_full_forwards"])
        ),
        "mean_choices_per_example": (
            float(baseline["n_full_forwards"]) / max(int(baseline["n"]), 1)
        ),
    }


def frozen_expert_arc_easy_protocol() -> dict[str, Any]:
    """Frozen-identity expert intervention protocol (executable)."""
    pins = load_huginn_pins()
    schedule = build_huginn_execution_schedule(loop_times=HUGINN_LOOP_TIMES)
    recurrent = list(HUGINN_RECURRENT_PHYSICAL_LAYERS)
    return {
        "task_id": "T005-S2-B-B2",
        "protocol": "appendix_c_frozen_expert_identities",
        "paper_reference": PAPER_APPENDIX,
        "xllm_commit": XLLM_COMMIT,
        "primary_benchmark": "arc_easy",
        "mc_suite": list(MC_SUITE),
        "loop_times": HUGINN_LOOP_TIMES,
        "schedule_length": len(schedule),
        "recurrent_physical_layers": recurrent,
        "max_text_len": ARC_EASY_MAX_TEXT_LEN,
        "intervention": {
            "iteration_1": (
                "Run natural top-2 routing; record expert *identities* "
                "(indices) per recurrent layer application"
            ),
            "iterations_2_through_8": (
                "Reuse iteration-1 expert identities; recompute sigmoid "
                "scores from the *current* hidden state for those fixed "
                "indices; renormalize the top-2 scores"
            ),
            "runtime_flag": "freeze_expert_identities_after_first_iteration",
            "do_not": [
                "Freeze scores from iteration 1",
                "Resample identities each iteration",
                "Change tokenizer / template",
            ],
        },
        "comparison": {
            "baseline": "natural top-2 each iteration (no freeze)",
            "treatment": "frozen identities + recomputed/renormalized scores",
            "metric": "accuracy",
            "delta_definition": "frozen_acc_pp - baseline_acc_pp",
            "published_delta_pp": ARC_EASY_FROZEN_DELTA_PP,
            "published_source": ARC_EASY_FROZEN_SOURCE,
            "absolute_tolerance_pp": 1.5,
            "acceptance": (
                "Reproduce published Appendix C ARC-Easy delta within "
                "±1.5 pp absolute with matching sign"
            ),
        },
        "probe_diagnostics": {
            "optional": True,
            "n_inputs": 48,
            "note": "Probe set optional; primary gate is ARC-Easy accuracy delta",
        },
        "model_pins": {
            "hub_id": pins.hub_id,
            "hub_revision": pins.hub_revision,
            "manifest_sha256": pins.manifest_sha256,
        },
        "executable_api": {
            "baseline_and_frozen": (
                "routerinterp.fidelity.frozen_expert.evaluate_arc_easy_frozen_delta"
            ),
        },
        "gpu": "L40S",
        "dtype": "bfloat16",
        "batch_size": 1,
        "stages": ["protocol_lock", "subset_smoke", "full_arc_easy"],
        "executed": False,
        "dataset_downloaded": False,
        "sealed_test_access": False,
    }
