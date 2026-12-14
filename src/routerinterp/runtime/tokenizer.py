"""Pinned checkpoint tokenizer interface (HF ``tokenizer/`` layout)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class TokenizerError(ValueError):
    """Tokenizer load or encode/decode failure."""


class CheckpointTokenizer:
    """Load the Hugging Face ``tokenizers`` model from an artifact ``tokenizer/``.

    Matches the Part I checkpoint layout (``tokenizer/tokenizer.json`` plus
    optional ``tokenizer_config.json`` / ``special_tokens_map.json``).
    Does not download remote files.
    """

    def __init__(self, tokenizer_dir: str | Path) -> None:
        from tokenizers import Tokenizer

        root = Path(tokenizer_dir)
        if root.is_file() and root.name == "tokenizer.json":
            root = root.parent
        tok_path = root / "tokenizer.json"
        if not tok_path.is_file():
            raise TokenizerError(f"missing tokenizer.json under {root}")
        self.tokenizer_dir = root
        self._tok = Tokenizer.from_file(str(tok_path))
        self.config = self._load_json_optional(root / "tokenizer_config.json")
        self.special_tokens_map = self._load_json_optional(
            root / "special_tokens_map.json"
        )

    @staticmethod
    def _load_json_optional(path: Path) -> dict[str, Any]:
        if not path.is_file():
            return {}
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise TokenizerError(f"{path.name} must be a JSON object")
        return data

    @property
    def vocab_size(self) -> int:
        return int(self._tok.get_vocab_size())

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        encoding = self._tok.encode(text, add_special_tokens=add_special_tokens)
        return list(encoding.ids)

    def decode(self, ids: list[int], *, skip_special_tokens: bool = True) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)

    def encode_batch(
        self, texts: list[str], *, add_special_tokens: bool = True
    ) -> list[list[int]]:
        encs = self._tok.encode_batch(texts, add_special_tokens=add_special_tokens)
        return [list(e.ids) for e in encs]


def load_checkpoint_tokenizer(artifact_dir: str | Path) -> CheckpointTokenizer:
    """Load tokenizer from ``<artifact>/tokenizer``."""
    root = Path(artifact_dir)
    return CheckpointTokenizer(root / "tokenizer")
