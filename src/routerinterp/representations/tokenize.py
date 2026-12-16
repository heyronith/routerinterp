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
    special_token_policy: str
    add_bos: bool
    add_eos: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "token_ids": list(self.token_ids),
            "n_tokens": self.n_tokens,
            "last_token_index": self.last_token_index,
            "max_positions": self.max_positions,
            "truncated": self.truncated,
            "tokenizer_id": self.tokenizer_id,
            "silent_truncation": False,
            "special_token_policy": self.special_token_policy,
            "add_bos": self.add_bos,
            "add_eos": self.add_eos,
        }


def tokenize_narrative(
    text: str,
    tokenizer: TokenizerLike,
    *,
    max_positions: int,
    tokenizer_id: str,
    add_special_tokens: bool = True,
    add_bos: bool | None = None,
    add_eos: bool | None = None,
    special_token_policy: str = "bos_no_eos",
) -> TokenizedNarrative:
    """Encode the full narrative. Refuse overflow; never silently truncate."""
    if max_positions < 1:
        raise ExtractionError("max_positions must be positive")
    if special_token_policy == "bos_no_eos":
        add_bos = True if add_bos is None else add_bos
        add_eos = False if add_eos is None else add_eos
        if add_bos is not True or add_eos is not False:
            raise ExtractionError("special-token policy requires BOS and forbids EOS")
    encode_kwargs: dict[str, Any] = {"add_special_tokens": add_special_tokens}
    if add_bos is not None:
        encode_kwargs["add_bos"] = add_bos
    if add_eos is not None:
        encode_kwargs["add_eos"] = add_eos
    ids = list(tokenizer.encode(text, **encode_kwargs))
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
        special_token_policy=special_token_policy,
        add_bos=bool(add_bos) if add_bos is not None else False,
        add_eos=bool(add_eos) if add_eos is not None else False,
    )
