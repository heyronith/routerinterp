"""Deterministic text normalization and hashing for T009 QC."""

from __future__ import annotations

import hashlib
import re
import unicodedata

_WS = re.compile(r"\s+")


def collapse_whitespace(text: str) -> str:
    return _WS.sub(" ", text).strip()


def normalize_for_qc(text: str) -> str:
    """NFKC, casefold, whitespace collapse. Used for hashes and near-dup."""
    return collapse_whitespace(unicodedata.normalize("NFKC", text).casefold())


def word_count(text: str) -> int:
    collapsed = collapse_whitespace(unicodedata.normalize("NFKC", text))
    if not collapsed:
        return 0
    return len(collapsed.split(" "))


def sha256_utf8(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalized_text_hash(text: str) -> str:
    return sha256_utf8(normalize_for_qc(text))


def original_story_hash(story: str) -> str:
    return sha256_utf8(story)


def is_printable_narrative(text: str) -> bool:
    if not text or not text.strip():
        return False
    for ch in text:
        if ch in "\n\r\t":
            continue
        cat = unicodedata.category(ch)
        if cat.startswith("C"):
            return False
    return True


def char_ngrams(text: str, n: int = 5) -> frozenset[str]:
    if len(text) < n:
        return frozenset({text} if text else ())
    return frozenset(text[i : i + n] for i in range(len(text) - n + 1))


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0
