"""Narrative-level lexical, stylistic, and NRC VAD covariates."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

from routerinterp.datasets.normalize import word_count
from routerinterp.datasets.qc import QCEngine
from routerinterp.datasets.vad import (
    EXPECTED_LEXICON_SHA256,
    extracted_root,
    map_narrative_words,
    parse_lexicon,
    tokenize_words,
    verify_local_lexicon,
)
from routerinterp.representations.errors import ExtractionError

MISSING_LEXICON_REASON = "nrc_vad_lexicon_absent_or_unverified"
EMPTY_WORD_REASON = "no_word_tokens"


def _lexicon_path() -> Path:
    override = os.environ.get("ROUTERINTERP_VAD_LEXICON")
    if override:
        return Path(override)
    return extracted_root() / "NRC-VAD-Lexicon-v2.1.txt"


def load_verified_lexicon_or_none() -> dict[str, tuple[float, float, float]] | None:
    """Load the local lexicon only after checksum verification. Never download."""
    path = _lexicon_path()
    if not path.is_file():
        return None
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != EXPECTED_LEXICON_SHA256:
        raise ExtractionError("NRC VAD lexicon SHA-256 does not match the pin")
    override = os.environ.get("ROUTERINTERP_VAD_LEXICON")
    if override:
        return parse_lexicon(path)
    report = verify_local_lexicon(download=False)
    if not report.get("ok"):
        raise ExtractionError("NRC VAD lexicon checksum verification failed")
    checksums = report.get("checksums") or {}
    if checksums.get("lexicon_sha256") != EXPECTED_LEXICON_SHA256:
        raise ExtractionError("NRC VAD lexicon SHA-256 does not match the pin")
    verified = extracted_root() / "NRC-VAD-Lexicon-v2.1.txt"
    if path.resolve() != verified.resolve():
        raise ExtractionError("NRC VAD lexicon path is not the verified artifact")
    return parse_lexicon(path)


def load_local_lexicon_or_none() -> dict[str, tuple[float, float, float]] | None:
    """Compatibility wrapper that now requires checksum verification."""
    return load_verified_lexicon_or_none()


def resolve_extraction_lexicon(
    *,
    allow_cpu_fixture: bool,
    lexicon: dict[str, tuple[float, float, float]] | None,
) -> tuple[dict[str, tuple[float, float, float]] | None, dict[str, str]]:
    """Load VAD scores with pretrained caller-lexicon refusal."""
    from routerinterp.representations.identity import vad_provenance

    if not allow_cpu_fixture:
        if lexicon is not None:
            raise ExtractionError(
                "pretrained extraction refuses caller-supplied lexicons; "
                "load the verified NRC VAD artifact"
            )
        loaded = load_verified_lexicon_or_none()
        return loaded, vad_provenance(
            allow_cpu_fixture=False,
            caller_lexicon=None,
            loaded_lexicon=loaded,
        )
    if lexicon is not None:
        return lexicon, vad_provenance(
            allow_cpu_fixture=True,
            caller_lexicon=lexicon,
            loaded_lexicon=None,
        )
    loaded = load_verified_lexicon_or_none()
    return loaded, vad_provenance(
        allow_cpu_fixture=True,
        caller_lexicon=None,
        loaded_lexicon=loaded,
    )


def _mean_word_length(words: list[str]) -> float | None:
    if not words:
        return None
    return sum(len(w) for w in words) / len(words)


def lexical_covariates(text: str, *, engine: QCEngine | None = None) -> dict[str, Any]:
    qc = engine or QCEngine()
    words = tokenize_words(text)
    n_words = word_count(text)
    types = {w.casefold() for w in words}
    ttr = (len(types) / len(words)) if words else None
    normalized = text.casefold()
    leak_hits = {
        category: qc.leak_hits(category, normalized)
        for category in (
            "desperation",
            "calmness",
            "fear",
            "frustration",
            "anxiety",
            "relaxation",
            "neutral",
        )
    }
    missing: dict[str, Any] = {}
    if ttr is None:
        missing["type_token_ratio"] = EMPTY_WORD_REASON
    mean_len = _mean_word_length(words)
    if mean_len is None:
        missing["mean_word_length"] = EMPTY_WORD_REASON
    return {
        "n_words": n_words,
        "n_chars": len(text),
        "n_vad_word_tokens": len(words),
        "type_token_ratio": ttr,
        "mean_word_length": mean_len,
        "leak_hits": leak_hits,
        "n_leak_hits": sum(len(v) for v in leak_hits.values()),
        "missing": missing,
    }


def stylistic_covariates(
    text: str, *, engine: QCEngine | None = None
) -> dict[str, Any]:
    qc = engine or QCEngine()
    return {
        "perspective": qc.perspective(text),
        "has_dialogue": qc.has_dialogue(text),
        "missing": {},
    }


def vad_covariates(
    text: str,
    lexicon: dict[str, tuple[float, float, float]] | None,
) -> dict[str, Any]:
    if lexicon is None:
        return {
            "mean_valence": None,
            "mean_arousal": None,
            "mean_dominance": None,
            "coverage": None,
            "n_words": len(tokenize_words(text)),
            "n_covered_words": None,
            "vad_missing": True,
            "missing_reason": MISSING_LEXICON_REASON,
            "imputed": False,
        }
    mapped = map_narrative_words(text, lexicon)
    missing_reason = None
    vad_missing = False
    if mapped["n_words"] == 0:
        vad_missing = True
        missing_reason = EMPTY_WORD_REASON
    elif mapped["n_scored"] == 0:
        vad_missing = True
        missing_reason = "no_lexicon_coverage"
    return {
        "mean_valence": mapped["mean_valence"],
        "mean_arousal": mapped["mean_arousal"],
        "mean_dominance": mapped["mean_dominance"],
        "coverage": mapped["coverage"],
        "span_coverage": mapped["span_coverage"],
        "n_words": mapped["n_words"],
        "n_covered_words": mapped["n_covered_words"],
        "n_scored": mapped["n_scored"],
        "mapping": mapped["mapping"],
        "score_range": mapped["score_range"],
        "rescaled_to_unit_interval": False,
        "vad_missing": vad_missing,
        "missing_reason": missing_reason,
        "imputed": False,
    }


def narrative_covariates(
    text: str,
    *,
    lexicon: dict[str, tuple[float, float, float]] | None = None,
    engine: QCEngine | None = None,
) -> dict[str, Any]:
    qc = engine or QCEngine()
    lex = lexical_covariates(text, engine=qc)
    style = stylistic_covariates(text, engine=qc)
    vad = vad_covariates(text, lexicon)
    missing = {
        **{f"lexical.{k}": v for k, v in lex["missing"].items()},
        **{f"stylistic.{k}": v for k, v in style["missing"].items()},
    }
    if vad["vad_missing"]:
        missing["vad"] = vad["missing_reason"]
    return {
        "lexical": lex,
        "stylistic": style,
        "vad": vad,
        "missing": missing,
        "imputed": False,
    }
