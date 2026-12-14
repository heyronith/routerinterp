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
    PINNED_MODEL_ARCHITECTURE,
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


def _require_special_id(
    token: str,
    *,
    config: dict[str, Any],
    tokenizer: Any | None = None,
) -> int:
    """Resolve special-token id; never silently substitute a default."""
    dec = config.get("added_tokens_decoder")
    if isinstance(dec, dict):
        for tid, info in dec.items():
            if isinstance(info, dict) and info.get("content") == token:
                return int(tid)
    if tokenizer is not None:
        tid = tokenizer.token_to_id(token)
        if tid is not None:
            return int(tid)
    raise TokenizerError(
        f"special token {token!r} has no resolvable id "
        "(refusing silent default substitution)"
    )


class CheckpointTokenizer:
    """Load the Hugging Face ``tokenizers`` model from an artifact ``tokenizer/``.

    Matches Part I checkpoint layout and upstream BOS/EOS semantics:
    ``bos_token='<|begin_of_text|>'`` (id 0), ``eos_token='<|endoftext|>'`` (id 1).
    Does not download remote files. Missing special-token IDs raise — no silent
    defaults.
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
        self.config = self._load_json_required(root / "tokenizer_config.json")
        self.special_tokens_map = self._load_json_required(
            root / "special_tokens_map.json"
        )
        bos = _token_string(self.special_tokens_map.get("bos_token")) or _token_string(
            self.config.get("bos_token")
        )
        eos = _token_string(self.special_tokens_map.get("eos_token")) or _token_string(
            self.config.get("eos_token")
        )
        if bos is None or eos is None:
            raise TokenizerError("bos_token/eos_token missing from tokenizer metadata")
        self.bos_token = bos
        self.eos_token = eos
        self.bos_token_id = _require_special_id(
            bos, config=self.config, tokenizer=self._tok
        )
        self.eos_token_id = _require_special_id(
            eos, config=self.config, tokenizer=self._tok
        )

    @staticmethod
    def _load_json_required(path: Path) -> dict[str, Any]:
        if not path.is_file():
            raise TokenizerError(f"missing required tokenizer file: {path.name}")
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
        """Encode text with optional explicit BOS/EOS.

        ``add_bos`` / ``add_eos`` force prepending/appending the resolved special
        ids (upstream semantics). They do not invent IDs.
        """
        encoding = self._tok.encode(text, add_special_tokens=add_special_tokens)
        ids = list(encoding.ids)
        if add_bos is True and (not ids or ids[0] != self.bos_token_id):
            ids = [self.bos_token_id] + ids
        if add_eos is True and (not ids or ids[-1] != self.eos_token_id):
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

    def assert_vocab_matches_pinned(self, *, expected: int | None = None) -> None:
        exp = (
            expected
            if expected is not None
            else int(PINNED_MODEL_ARCHITECTURE["vocab_size"])
        )
        got = self.vocab_size
        if got != exp:
            raise TokenizerError(f"vocab_size {got} != pinned/expected {exp}")


def load_checkpoint_tokenizer(artifact_dir: str | Path) -> CheckpointTokenizer:
    """Load tokenizer from ``<artifact>/tokenizer``."""
    root = Path(artifact_dir)
    return CheckpointTokenizer(root / "tokenizer")


def load_special_token_metadata(tokenizer_dir: str | Path) -> dict[str, Any]:
    """Read BOS/EOS metadata without loading the full ``tokenizer.json`` model.

    Requires resolvable IDs in ``added_tokens_decoder`` — no silent defaults.
    """
    root = Path(tokenizer_dir)
    if root.name != "tokenizer" and (root / "tokenizer").is_dir():
        root = root / "tokenizer"
    cfg_path = root / "tokenizer_config.json"
    stm_path = root / "special_tokens_map.json"
    if not cfg_path.is_file() or not stm_path.is_file():
        raise TokenizerError(
            "tokenizer_config.json and special_tokens_map.json required"
        )
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    stm = json.loads(stm_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or not isinstance(stm, dict):
        raise TokenizerError("tokenizer metadata must be JSON objects")
    bos = _token_string(stm.get("bos_token")) or _token_string(cfg.get("bos_token"))
    eos = _token_string(stm.get("eos_token")) or _token_string(cfg.get("eos_token"))
    if bos is None or eos is None:
        raise TokenizerError("bos_token/eos_token missing from tokenizer metadata")
    bos_id = _require_special_id(bos, config=cfg, tokenizer=None)
    eos_id = _require_special_id(eos, config=cfg, tokenizer=None)
    return {
        "bos_token": bos,
        "eos_token": eos,
        "bos_token_id": bos_id,
        "eos_token_id": eos_id,
        "matches_pinned_bos": bos == PINNED_BOS_TOKEN and bos_id == PINNED_BOS_TOKEN_ID,
        "matches_pinned_eos": eos == PINNED_EOS_TOKEN and eos_id == PINNED_EOS_TOKEN_ID,
        "pinned_vocab_size": int(PINNED_MODEL_ARCHITECTURE["vocab_size"]),
    }
