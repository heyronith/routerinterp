"""Committed F-N2 methodology-lock digest pin (AC3.6).

The digest is written by ``execute_prep`` into ``methodology_lock_expected_sha256.txt``
beside this module and loaded at import. A missing or placeholder pin refuses
production analysis.
"""

from __future__ import annotations

from pathlib import Path

_PIN_FILE = Path(__file__).with_name("methodology_lock_expected_sha256.txt")
PLACEHOLDER = "unset"


def load_methodology_lock_expected_sha256() -> str | None:
    if not _PIN_FILE.is_file():
        return None
    text = _PIN_FILE.read_text(encoding="utf-8").strip()
    if not text or text == PLACEHOLDER or len(text) != 64:
        return None
    return text


def write_methodology_lock_expected_sha256(digest: str) -> Path:
    if len(digest) != 64 or digest == PLACEHOLDER:
        raise ValueError(f"refusing invalid methodology lock digest: {digest!r}")
    _PIN_FILE.write_text(digest + "\n", encoding="utf-8")
    return _PIN_FILE


METHODOLOGY_LOCK_EXPECTED_SHA256: str | None = load_methodology_lock_expected_sha256()
