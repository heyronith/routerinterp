"""Independent committed digest pin for the methodology amendment."""

from __future__ import annotations

from pathlib import Path

_PIN_FILE = Path(__file__).with_name("methodology_amendment_expected_sha256.txt")


def load_methodology_amendment_expected_sha256() -> str:
    if not _PIN_FILE.is_file():
        raise FileNotFoundError(f"methodology amendment pin missing: {_PIN_FILE}")
    digest = _PIN_FILE.read_text(encoding="utf-8").strip()
    if len(digest) != 64:
        raise ValueError("methodology amendment pin is not a SHA-256 digest")
    return digest
