"""Representative natural-text token tensors at fixed lengths (T006)."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from routerinterp.fidelity.tokenizer_prompts import ensure_pinned_tokenizer
from routerinterp.runtime.tokenizer import CheckpointTokenizer

# Public-domain style prose (repeated/truncated to exact tokenizer lengths).
_NATURAL_PROSE = (
    "The morning light crossed the quiet valley as researchers reviewed notes "
    "on recurrent routing, expert selection, and state retention in looped "
    "models. They compared retained and injected contributions without claiming "
    "that a linear diagnostic predicts the full nonlinear trajectory. "
    "Natural language examples help validate prefix caches at fixed lengths. "
)


def build_natural_token_ids(
    tokenizer: CheckpointTokenizer,
    seq_len: int,
    *,
    add_bos: bool = True,
) -> list[int]:
    """Return exactly ``seq_len`` token ids from repeated natural prose."""
    if seq_len < 1:
        raise ValueError("seq_len must be positive")
    chunks: list[str] = []
    text = ""
    # Grow text until tokenization reaches seq_len.
    while True:
        chunks.append(_NATURAL_PROSE)
        text = " ".join(chunks)
        ids = tokenizer.encode(text, add_bos=add_bos, add_eos=False)
        if len(ids) >= seq_len:
            return list(ids[:seq_len])
        if len(chunks) > 64:
            raise RuntimeError(f"unable to reach seq_len={seq_len}")


def natural_tokens_by_length(
    lengths: tuple[int, ...] = (32, 128, 256),
    *,
    tokenizer: CheckpointTokenizer | None = None,
    device: torch.device | str | None = None,
) -> dict[int, Tensor]:
    tok = tokenizer or ensure_pinned_tokenizer()
    out: dict[int, Tensor] = {}
    for L in lengths:
        ids = build_natural_token_ids(tok, L)
        t = torch.tensor([ids], dtype=torch.long)
        if device is not None:
            t = t.to(device)
        out[L] = t
    return out


def natural_tokens_report(
    tokens_by_length: dict[int, Tensor],
) -> dict[str, Any]:
    return {
        "sequence_lengths": sorted(tokens_by_length),
        "batch_size": 1,
        "source": "repeated_natural_prose_pinned_tokenizer",
        "shapes": {str(k): list(v.shape) for k, v in tokens_by_length.items()},
    }
