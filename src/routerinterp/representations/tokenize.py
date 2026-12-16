"""Tokenization without silent truncation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from routerinterp.representations.errors import (
    ExtractionError,
    SilentTruncationError,
)


class TokenizerLike(Protocol):
    def encode(self, text: str, **kwargs: Any) -> list[int]: ...


@dataclass(frozen=True)
class FixtureCharTokenizer:
    """Deterministic CPU-fixture tokenizer. Does not truncate."""

    vocab_size: int = 128

    def encode(self, text: str, **kwargs: Any) -> list[int]:
        del kwargs
        if text is None:
            raise ExtractionError("tokenizer received null text")
        if not isinstance(text, str) or text == "":
            raise ExtractionError("tokenizer received empty text")
        return [1 + (ord(ch) % (self.vocab_size - 1)) for ch in text]


@dataclass(frozen=True)
class TokenizedNarrative:
    token_ids: tuple[int, ...]
    n_tokens: int
    last_token_index: int
    max_positions: int
    truncated: bool
    tokenizer_id: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "token_ids": list(self.token_ids),
            "n_tokens": self.n_tokens,
            "last_token_index": self.last_token_index,
            "max_positions": self.max_positions,
            "truncated": self.truncated,
            "tokenizer_id": self.tokenizer_id,
            "silent_truncation": False,
        }


def tokenize_narrative(
    text: str,
    tokenizer: TokenizerLike,
    *,
    max_positions: int,
    tokenizer_id: str,
    add_special_tokens: bool = True,
) -> TokenizedNarrative:
    """Encode the full narrative. Refuse overflow; never silently truncate."""
    if max_positions < 1:
        raise ExtractionError("max_positions must be positive")
    ids = list(tokenizer.encode(text, add_special_tokens=add_special_tokens))
    if not ids:
        raise ExtractionError("tokenizer produced an empty token sequence")
    n_tokens = len(ids)
    if n_tokens > max_positions:
        raise SilentTruncationError(
            f"token length {n_tokens} exceeds max_positions {max_positions}; "
            "silent truncation is forbidden"
        )
    return TokenizedNarrative(
        token_ids=tuple(int(i) for i in ids),
        n_tokens=n_tokens,
        last_token_index=n_tokens - 1,
        max_positions=int(max_positions),
        truncated=False,
        tokenizer_id=tokenizer_id,
    )
