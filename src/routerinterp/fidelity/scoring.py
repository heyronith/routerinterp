"""Shared choice-task scoring (Part I native NLL aggregation)."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

IGNORE_INDEX = -100


def continuation_token_nll(
    logits: Tensor,
    targets: Tensor,
) -> tuple[Tensor, Tensor]:
    """Sum token NLL over non-ignore positions.

    ``logits`` and ``targets`` are aligned (B×L×V and B×L). Positions with
    ``targets == IGNORE_INDEX`` are excluded. Returns ``(nll_sum[B], n_tok[B])``.
    """
    if logits.ndim != 3 or targets.ndim != 2:
        raise ValueError("logits must be B×L×V and targets B×L")
    if logits.shape[:2] != targets.shape:
        raise ValueError(
            f"shape mismatch: logits {tuple(logits.shape)} vs "
            f"targets {tuple(targets.shape)}"
        )
    log_probs = F.log_softmax(logits.float(), dim=-1)
    flat_lp = log_probs.reshape(-1, log_probs.size(-1))
    flat_t = targets.reshape(-1)
    gather_idx = flat_t.clamp(min=0)
    token_lp = flat_lp.gather(1, gather_idx.unsqueeze(1)).squeeze(1)
    mask = flat_t != IGNORE_INDEX
    token_nll = torch.where(mask, -token_lp, torch.zeros_like(token_lp))
    token_nll = token_nll.view_as(targets)
    mask_f = mask.view_as(targets).to(dtype=token_nll.dtype)
    nll_sum = token_nll.sum(dim=-1)
    n_tok = mask_f.sum(dim=-1)
    return nll_sum, n_tok


def accuracy_from_choice_nll(
    choice_nll: Sequence[float] | Tensor,
    label: int,
) -> float:
    """Raw Acc: predict the choice with minimum sum continuation NLL."""
    if isinstance(choice_nll, Tensor):
        pred = int(choice_nll.argmin().item())
    else:
        pred = int(min(range(len(choice_nll)), key=lambda i: choice_nll[i]))
    return 100.0 if pred == int(label) else 0.0


def aggregate_accuracy(sample_acc_pp: Sequence[float]) -> dict[str, float]:
    """Mean Acc over samples (each sample is 0 or 100)."""
    if not sample_acc_pp:
        raise ValueError("empty accuracy list")
    n = len(sample_acc_pp)
    mean = float(sum(sample_acc_pp) / n)
    return {"acc": mean, "n": float(n)}
