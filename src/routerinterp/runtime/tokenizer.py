"""Pinned checkpoint tokenizer interface (HF ``tokenizer/`` layout)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from routerinterp.runtime.native_metadata import (
    PINNED_BOS_TOKEN,
    PINNED_BOS_TOKEN_ID,
    PINNED_EOS_TOKEN,
    PINNED_EOS_TOKEN_ID,
)


class TokenizerError(ValueError):
    """Tokenizer load or encode/decode failure."""


def _token_string(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and "content" in value:
        return str(value["content"])
    return str(value)


class CheckpointTokenizer:
    """Load the Hugging Face ``tokenizers`` model from an artifact ``tokenizer/``.

    Matches Part I checkpoint layout and upstream BOS/EOS semantics:
    ``bos_token='<|begin_of_text|>'`` (id 0), ``eos_token='<|endoftext|>'`` (id 1).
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
        self.bos_token = (
            _token_string(self.special_tokens_map.get("bos_token"))
            or _token_string(self.config.get("bos_token"))
            or PINNED_BOS_TOKEN
        )
        self.eos_token = (
            _token_string(self.special_tokens_map.get("eos_token"))
            or _token_string(self.config.get("eos_token"))
            or PINNED_EOS_TOKEN
        )
        self.bos_token_id = self._resolve_special_id(
            self.bos_token, default=PINNED_BOS_TOKEN_ID
        )
        self.eos_token_id = self._resolve_special_id(
            self.eos_token, default=PINNED_EOS_TOKEN_ID
        )

    def _resolve_special_id(self, token: str, *, default: int) -> int:
        dec = self.config.get("added_tokens_decoder")
        if isinstance(dec, dict):
            for tid, info in dec.items():
                if isinstance(info, dict) and info.get("content") == token:
                    return int(tid)
        # Fall back to tokenizer model id lookup.
        tid = self._tok.token_to_id(token)
        if tid is not None:
            return int(tid)
        return default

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

    def encode(
        self,
        text: str,
        *,
        add_special_tokens: bool = True,
        add_bos: bool | None = None,
        add_eos: bool | None = None,
    ) -> list[int]:
        """Encode text.

        When ``add_special_tokens`` is true, defer to the tokenizer post-processor.
        ``add_bos`` / ``add_eos`` force explicit prepending/appending of the pinned
        special ids when set (upstream BOS/EOS semantics).
        """
        encoding = self._tok.encode(text, add_special_tokens=add_special_tokens)
        ids = list(encoding.ids)
        force_bos = add_bos if add_bos is not None else False
        force_eos = add_eos if add_eos is not None else False
        if force_bos and (not ids or ids[0] != self.bos_token_id):
            ids = [self.bos_token_id] + ids
        if force_eos and (not ids or ids[-1] != self.eos_token_id):
            ids = ids + [self.eos_token_id]
        return ids

    def decode(self, ids: list[int], *, skip_special_tokens: bool = True) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)

    def encode_batch(
        self,
        texts: list[str],
        *,
        add_special_tokens: bool = True,
        add_bos: bool | None = None,
        add_eos: bool | None = None,
    ) -> list[list[int]]:
        return [
            self.encode(
                t,
                add_special_tokens=add_special_tokens,
                add_bos=add_bos,
                add_eos=add_eos,
            )
            for t in texts
        ]

    def assert_pinned_specials(self) -> None:
        bos_ok = (
            self.bos_token == PINNED_BOS_TOKEN
            and self.bos_token_id == PINNED_BOS_TOKEN_ID
        )
        eos_ok = (
            self.eos_token == PINNED_EOS_TOKEN
            and self.eos_token_id == PINNED_EOS_TOKEN_ID
        )
        if not bos_ok:
            raise TokenizerError(
                f"BOS mismatch: {self.bos_token!r}/{self.bos_token_id} "
                f"!= {PINNED_BOS_TOKEN!r}/{PINNED_BOS_TOKEN_ID}"
            )
        if not eos_ok:
            raise TokenizerError(
                f"EOS mismatch: {self.eos_token!r}/{self.eos_token_id} "
                f"!= {PINNED_EOS_TOKEN!r}/{PINNED_EOS_TOKEN_ID}"
            )


def load_checkpoint_tokenizer(artifact_dir: str | Path) -> CheckpointTokenizer:
    """Load tokenizer from ``<artifact>/tokenizer``."""
    root = Path(artifact_dir)
    return CheckpointTokenizer(root / "tokenizer")


def load_special_token_metadata(tokenizer_dir: str | Path) -> dict[str, Any]:
    """Read BOS/EOS metadata without loading the full ``tokenizer.json`` model."""
    root = Path(tokenizer_dir)
    if root.name != "tokenizer" and (root / "tokenizer").is_dir():
        root = root / "tokenizer"
    cfg_path = root / "tokenizer_config.json"
    stm_path = root / "special_tokens_map.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    stm = json.loads(stm_path.read_text(encoding="utf-8")) if stm_path.is_file() else {}
    bos = _token_string(stm.get("bos_token")) or _token_string(cfg.get("bos_token"))
    eos = _token_string(stm.get("eos_token")) or _token_string(cfg.get("eos_token"))
    bos_id = PINNED_BOS_TOKEN_ID
    eos_id = PINNED_EOS_TOKEN_ID
    dec = cfg.get("added_tokens_decoder")
    if isinstance(dec, dict):
        for tid, info in dec.items():
            if isinstance(info, dict) and info.get("content") == bos:
                bos_id = int(tid)
            if isinstance(info, dict) and info.get("content") == eos:
                eos_id = int(tid)
    return {
        "bos_token": bos,
        "eos_token": eos,
        "bos_token_id": bos_id,
        "eos_token_id": eos_id,
        "pinned_bos_token": PINNED_BOS_TOKEN,
        "pinned_eos_token": PINNED_EOS_TOKEN,
    }
