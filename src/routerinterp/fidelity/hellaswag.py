"""Executable HellaSwag evaluation pipeline (T005-S2-B).

Pinned against xLLM-Loop Part I ``paper_part1/tasks/hellaswag.py`` +
``eval_protocol.py`` (commit ``755c7b3…`` / main-equivalent task body):
preprocess, native tokenization with continuation masking, raw Acc scoring.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import torch
from torch import Tensor, nn

from routerinterp.fidelity.scoring import (
    IGNORE_INDEX,
    accuracy_from_choice_nll,
    aggregate_accuracy,
    continuation_token_nll,
)
from routerinterp.fidelity.targets import (
    HELLASWAG_PUBLISHED_ACC_PP,
    HELLASWAG_SOURCE,
)
from routerinterp.models.pins import load_huginn_pins

HELLASWAG_SPLIT = "validation"
HELLASWAG_SHOTS = 0
HELLASWAG_MAX_TEXT_LEN = 256
HELLASWAG_N_FULL = 10042
HELLASWAG_METRIC = "acc"
HELLASWAG_N_CHOICES = 4
HELLASWAG_SCORING = "part1_native_continuation_likelihood"
XLLM_TASK_PATH = "paper_part1/tasks/hellaswag.py"
XLLM_PROTOCOL_PATH = "paper_part1/eval_protocol.py"
XLLM_COMMIT = "755c7b3a91081fe0f83500eabd53bd2490b8b745"
HELLASWAG_STAGES: tuple[int, ...] = (100, 1000, HELLASWAG_N_FULL)
HELLASWAG_DATASET_REVISION = "218ec52e09a7e7462a5400043bb9a69a41d06b76"


class EncodeTokenizer(Protocol):
    """Minimal encode surface matching Part I ``Tokenizer.encode``."""

    def encode(
        self,
        text: str,
        *,
        bos: bool = False,
        eos: bool = False,
        **kwargs: Any,
    ) -> list[int]: ...


@dataclass(frozen=True)
class ChoiceTokens:
    """One context+ending candidate with continuation mask targets."""

    input_ids: list[int]
    target_ids: list[int]
    completion: str
    full_text: str


@dataclass(frozen=True)
class HellaSwagExample:
    activity_label: str
    ctx_a: str
    ctx_b: str
    endings: tuple[str, ...]
    label: int
    index: int
    item_id: str | int | None = None
    # ITR-01-F10: ``ind`` alone is not unique; bind identity to the triple.
    ind: str | int | None = None
    source_id: str | int | None = None


def hellaswag_identity(
    example: HellaSwagExample | dict[str, Any],
) -> dict[str, Any]:
    """Canonical HellaSwag identity: (index, ind, source_id).

    ``item_id`` historically aliased ``ind`` and is not unique across the
    validation split (ITR-01-F10). Prefer this triple for archival joins.
    """
    if isinstance(example, HellaSwagExample):
        index = example.index
        ind = example.ind if example.ind is not None else example.item_id
        source_id = example.source_id
    else:
        index = int(example.get("index", -1))
        ind = example.get("ind", example.get("item_id"))
        source_id = example.get("source_id")
    return {
        "index": index,
        "ind": ind,
        "source_id": source_id,
        "identity_key": (index, ind, source_id),
        "binding": ("index", "ind", "source_id"),
        "note": (
            "ITR-01-F10: do not use ind/item_id alone; bind (index, ind, source_id)."
        ),
    }


def hellaswag_preprocess(text: str) -> str:
    """EleutherAI lm-eval HellaSwag preprocess (upstream task copy)."""
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    text = text.replace("  ", " ")
    return text


def hellaswag_context(example: HellaSwagExample | dict[str, Any]) -> str:
    """Build query with lm-eval context normalization."""
    if isinstance(example, HellaSwagExample):
        activity = example.activity_label
        ctx_a = example.ctx_a
        ctx_b = example.ctx_b
    else:
        activity = str(example["activity_label"])
        ctx_a = str(example["ctx_a"])
        ctx_b = str(example["ctx_b"])
    ctx = ctx_a + " " + ctx_b.capitalize()
    return hellaswag_preprocess(f"{activity}: {ctx}")


def hellaswag_choices(example: HellaSwagExample | dict[str, Any]) -> list[str]:
    endings = (
        example.endings if isinstance(example, HellaSwagExample) else example["endings"]
    )
    return [hellaswag_preprocess(str(e)) for e in endings]


def get_input_output_tokens(
    tokenizer: EncodeTokenizer,
    text: str,
    completion: str,
) -> tuple[list[int], list[int]]:
    """Encode a causal context/continuation pair like Part I HellaSwagTask."""
    if not completion or not text.endswith(completion):
        raise ValueError("Completion must be a non-empty suffix of the scored text")

    context = text[: -len(completion)]
    trailing_whitespace = len(context) - len(context.rstrip())
    if trailing_whitespace:
        completion = context[-trailing_whitespace:] + completion
        context = context[:-trailing_whitespace]

    x = _encode(tokenizer, context + completion, bos=True, eos=False)
    context_tokens = _encode(tokenizer, context, bos=True, eos=False)
    y = [
        IGNORE_INDEX if k < len(context_tokens) else token for k, token in enumerate(x)
    ]
    return x[:-1], y[1:]


def _encode(
    tokenizer: EncodeTokenizer,
    text: str,
    *,
    bos: bool,
    eos: bool,
) -> list[int]:
    # Support both Part I (bos=/eos=) and CheckpointTokenizer (add_bos=/add_eos=).
    try:
        return list(tokenizer.encode(text, bos=bos, eos=eos))
    except TypeError as exc:
        if "bos" not in str(exc) and "eos" not in str(exc):
            raise
        return list(
            tokenizer.encode(  # type: ignore[call-arg]
                text,
                add_special_tokens=False,
                add_bos=bos,
                add_eos=eos,
            )
        )


def truncate_pre(
    input_ids: list[int],
    target_ids: list[int],
    max_text_len: int,
) -> tuple[list[int], list[int]]:
    """Left-truncate to ``max_text_len`` (Part I ``pad(..., truncating='pre')``)."""
    if max_text_len < 1:
        raise ValueError("max_text_len must be positive")
    if len(input_ids) != len(target_ids):
        raise ValueError("input/target length mismatch")
    if len(input_ids) <= max_text_len:
        return input_ids, target_ids
    return input_ids[-max_text_len:], target_ids[-max_text_len:]


def tokenize_choice(
    tokenizer: EncodeTokenizer,
    full_text: str,
    completion: str,
    *,
    max_text_len: int = HELLASWAG_MAX_TEXT_LEN,
) -> ChoiceTokens:
    input_ids, target_ids = get_input_output_tokens(tokenizer, full_text, completion)
    input_ids, target_ids = truncate_pre(input_ids, target_ids, max_text_len)
    return ChoiceTokens(
        input_ids=input_ids,
        target_ids=target_ids,
        completion=completion,
        full_text=full_text,
    )


def render_hellaswag_example(
    example: HellaSwagExample | dict[str, Any],
    tokenizer: EncodeTokenizer,
    *,
    max_text_len: int = HELLASWAG_MAX_TEXT_LEN,
) -> tuple[list[ChoiceTokens], int]:
    """Tokenize all endings for one example; return (choices, label)."""
    context = hellaswag_context(example)
    choices = hellaswag_choices(example)
    if len(choices) != HELLASWAG_N_CHOICES:
        raise ValueError(
            f"HellaSwag expects {HELLASWAG_N_CHOICES} endings, got {len(choices)}"
        )
    label = (
        int(example.label)
        if isinstance(example, HellaSwagExample)
        else int(example["label"])
    )
    rendered = [
        tokenize_choice(
            tokenizer,
            f"{context} {ending}",
            ending,
            max_text_len=max_text_len,
        )
        for ending in choices
    ]
    return rendered, label


def parse_hellaswag_row(row: dict[str, Any], *, index: int) -> HellaSwagExample:
    endings = row.get("endings")
    if not isinstance(endings, list) or len(endings) != HELLASWAG_N_CHOICES:
        raise ValueError(f"row {index}: endings must be length {HELLASWAG_N_CHOICES}")
    raw_ind = row.get("ind", row.get("item_id", index))
    ind: str | int
    if isinstance(raw_ind, (str, int)):
        ind = raw_ind
    else:
        ind = str(raw_ind)
    raw_source = row.get("source_id")
    source_id: str | int | None
    if raw_source is None:
        source_id = None
    elif isinstance(raw_source, (str, int)):
        source_id = raw_source
    else:
        source_id = str(raw_source)
    # Preserve historical item_id alias (= ind) while documenting the F10 triple.
    item_id = ind
    return HellaSwagExample(
        activity_label=str(row["activity_label"]),
        ctx_a=str(row["ctx_a"]),
        ctx_b=str(row["ctx_b"]),
        endings=tuple(str(e) for e in endings),
        label=int(row["label"]),
        index=index,
        item_id=item_id,
        ind=ind,
        source_id=source_id,
    )


def load_hellaswag_jsonl(
    path: str | Path,
    *,
    limit: int | None = None,
) -> list[HellaSwagExample]:
    """Load validation JSONL (does not download)."""
    rows: list[HellaSwagExample] = []
    with Path(path).open(encoding="utf-8") as handle:
        for i, line in enumerate(handle):
            if limit is not None and i >= limit:
                break
            line = line.strip()
            if not line:
                continue
            rows.append(parse_hellaswag_row(json.loads(line), index=i))
    return rows


@torch.inference_mode()
def score_choice_tokens(
    model: nn.Module,
    choice: ChoiceTokens,
    *,
    device: torch.device | str | None = None,
) -> tuple[float, float]:
    """Return (sum_nll, n_continuation_tokens) for one choice."""
    tokens = torch.tensor([choice.input_ids], dtype=torch.long)
    targets = torch.tensor([choice.target_ids], dtype=torch.long)
    if device is not None:
        tokens = tokens.to(device)
        targets = targets.to(device)
        model_device = next(model.parameters()).device
        if tokens.device != model_device:
            tokens = tokens.to(model_device)
            targets = targets.to(model_device)
    out = model(tokens)
    logits = out["logits"] if isinstance(out, dict) else out
    nll, n_tok = continuation_token_nll(logits, targets)
    return float(nll[0].item()), float(n_tok[0].item())


@torch.inference_mode()
def evaluate_hellaswag_example(
    model: nn.Module,
    example: HellaSwagExample | dict[str, Any],
    tokenizer: EncodeTokenizer,
    *,
    max_text_len: int = HELLASWAG_MAX_TEXT_LEN,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Score one example; return Acc (0/100) under raw continuation NLL."""
    choices, label = render_hellaswag_example(
        example, tokenizer, max_text_len=max_text_len
    )
    nlls: list[float] = []
    n_toks: list[float] = []
    for choice in choices:
        nll, n_tok = score_choice_tokens(model, choice, device=device)
        nlls.append(nll)
        n_toks.append(n_tok)
    acc = accuracy_from_choice_nll(nlls, label)
    identity = hellaswag_identity(example)
    if isinstance(example, HellaSwagExample):
        item_id = example.item_id if example.item_id is not None else example.index
        index = example.index
    else:
        item_id = example.get("item_id", example.get("ind", example.get("index")))
        index = int(example.get("index", -1))
    return {
        "item_id": item_id,
        "index": index,
        "ind": identity["ind"],
        "source_id": identity["source_id"],
        "identity": {
            "index": identity["index"],
            "ind": identity["ind"],
            "source_id": identity["source_id"],
        },
        "label": label,
        "pred": int(min(range(len(nlls)), key=lambda i: nlls[i])),
        "nll": nlls,
        "n_token": n_toks,
        "acc": acc,
        "n_choices": len(choices),
    }


@torch.inference_mode()
def evaluate_hellaswag(
    model: nn.Module,
    examples: Sequence[HellaSwagExample | dict[str, Any]],
    tokenizer: EncodeTokenizer,
    *,
    max_text_len: int = HELLASWAG_MAX_TEXT_LEN,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Aggregate Acc over examples (Part I reported metric)."""
    sample_acc: list[float] = []
    details: list[dict[str, Any]] = []
    for ex in examples:
        result = evaluate_hellaswag_example(
            model,
            ex,
            tokenizer,
            max_text_len=max_text_len,
            device=device,
        )
        sample_acc.append(float(result["acc"]))
        details.append(result)
    agg = aggregate_accuracy(sample_acc)
    return {
        "metric": HELLASWAG_METRIC,
        "acc": agg["acc"],
        "n": int(agg["n"]),
        "max_text_len": max_text_len,
        "n_choices_per_example": HELLASWAG_N_CHOICES,
        "n_full_forwards": int(agg["n"]) * HELLASWAG_N_CHOICES,
        "details": details,
    }


def pad_batch(
    sequences: Sequence[list[int]],
    *,
    pad_value: int,
    max_length: int | None = None,
) -> Tensor:
    """Right-pad (after optional left-truncate) to a rectangular tensor."""
    if not sequences:
        raise ValueError("empty sequences")
    lengths = [len(s) for s in sequences]
    target_len = max(lengths) if max_length is None else max_length
    rows = []
    for seq in sequences:
        if len(seq) > target_len:
            seq = seq[-target_len:]
        rows.append(seq + [pad_value] * (target_len - len(seq)))
    return torch.tensor(rows, dtype=torch.long)


def hellaswag_native_protocol() -> dict[str, Any]:
    """Locked HellaSwag protocol description (executable path wired)."""
    pins = load_huginn_pins()
    return {
        "task_id": "T005-S2-B-B1",
        "benchmark": "HellaSwag",
        "split": HELLASWAG_SPLIT,
        "shots": HELLASWAG_SHOTS,
        "metric": HELLASWAG_METRIC,
        "scoring": HELLASWAG_SCORING,
        "max_text_len": HELLASWAG_MAX_TEXT_LEN,
        "n_full": HELLASWAG_N_FULL,
        "n_choices": HELLASWAG_N_CHOICES,
        "stages": list(HELLASWAG_STAGES),
        "batch_size": 1,
        "dtype": "bfloat16",
        "gpu": "L40S",
        "tokenizer": "checkpoint_native",
        "chat_template": None,
        "dataset_revision": HELLASWAG_DATASET_REVISION,
        "xllm_pin": {
            "code_commit": XLLM_COMMIT,
            "task_module": XLLM_TASK_PATH,
            "eval_protocol": XLLM_PROTOCOL_PATH,
        },
        "model_pins": {
            "hub_id": pins.hub_id,
            "hub_revision": pins.hub_revision,
            "manifest_sha256": pins.manifest_sha256,
        },
        "published_target": {
            "source": HELLASWAG_SOURCE,
            "value": HELLASWAG_PUBLISHED_ACC_PP,
            "value_status": "locked_from_primary_source",
            "absolute_tolerance_pp": 1.0,
        },
        "executable_api": {
            "preprocess": "routerinterp.fidelity.hellaswag.hellaswag_preprocess",
            "tokenize": "routerinterp.fidelity.hellaswag.render_hellaswag_example",
            "score": "routerinterp.fidelity.hellaswag.evaluate_hellaswag",
        },
        "prohibitions": [
            "Do not use a different tokenizer or chat template",
            "Do not silently truncate below max_text_len protocol",
            "Do not treat published score alone as numerical fidelity",
            "Do not launch paid Modal scoring under proposed authorization",
        ],
        "executed": False,
        "dataset_downloaded": False,
        "local_hub_acquire_allowed_under_prepare": True,
    }
