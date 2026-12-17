"""Discovery-fold bag-of-words and TF-IDF features."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

from routerinterp.datasets.vad import tokenize_words
from routerinterp.representations.t011.spec import TFIDF_MIN_DF


def _doc_counts(text: str) -> Counter[str]:
    return Counter(token.casefold() for token in tokenize_words(text))


def fit_vocabulary(texts: list[str], *, min_df: int = TFIDF_MIN_DF) -> list[str]:
    df: Counter[str] = Counter()
    for text in texts:
        df.update(set(_doc_counts(text)))
    vocab = [term for term, count in sorted(df.items()) if count >= min_df]
    if not vocab:
        vocab = [term for term, _count in sorted(df.items())]
    return vocab


def transform_bow(texts: list[str], vocabulary: list[str]) -> np.ndarray:
    index = {term: i for i, term in enumerate(vocabulary)}
    matrix = np.zeros((len(texts), len(vocabulary)), dtype=float)
    for row, text in enumerate(texts):
        for term in _doc_counts(text):
            col = index.get(term)
            if col is not None:
                matrix[row, col] = 1.0
    return matrix


def transform_tfidf(
    texts: list[str],
    vocabulary: list[str],
    *,
    idf: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    bow_counts = np.zeros((len(texts), len(vocabulary)), dtype=float)
    index = {term: i for i, term in enumerate(vocabulary)}
    for row, text in enumerate(texts):
        counts = _doc_counts(text)
        for term, value in counts.items():
            col = index.get(term)
            if col is not None:
                bow_counts[row, col] = float(value)
    if idf is None:
        df = np.sum(bow_counts > 0, axis=0)
        idf = np.log((1.0 + len(texts)) / (1.0 + df)) + 1.0
    tf = np.where(bow_counts > 0, 1.0 + np.log(bow_counts), 0.0)
    matrix = tf * idf
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    return matrix / norms, np.asarray(idf, dtype=float)


def stylistic_matrix(rows: list[dict[str, Any]]) -> np.ndarray:
    out = np.zeros((len(rows), 6), dtype=float)
    for i, row in enumerate(rows):
        lexical = (row.get("covariates") or {}).get("lexical") or {}
        stylistic = (row.get("covariates") or {}).get("stylistic") or {}
        perspective = str(
            row.get("perspective") or stylistic.get("perspective") or ""
        )
        n_words = row.get("n_words")
        if n_words is None:
            n_words = lexical.get("n_words")
        n_chars = row.get("n_chars")
        if n_chars is None:
            n_chars = lexical.get("n_chars")
        has_dialogue = row.get("has_dialogue")
        if has_dialogue is None:
            has_dialogue = stylistic.get("has_dialogue")
        out[i, 0] = float(n_words or 0)
        out[i, 1] = float(row.get("n_tokens") or 0)
        out[i, 2] = float(n_chars or 0)
        out[i, 3] = 1.0 if perspective == "first" else 0.0
        out[i, 4] = 1.0 if perspective == "mixed" else 0.0
        out[i, 5] = 1.0 if bool(has_dialogue) else 0.0
    return out


def vad_matrix(rows: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    values = np.zeros((len(rows), 4), dtype=float)
    missing = np.zeros(len(rows), dtype=bool)
    for i, row in enumerate(rows):
        vad = (row.get("covariates") or {}).get("vad") or {}
        if vad.get("vad_missing"):
            missing[i] = True
            continue
        values[i, 0] = float(vad["mean_valence"])
        values[i, 1] = float(vad["mean_arousal"])
        values[i, 2] = float(vad["mean_dominance"])
        values[i, 3] = float(vad["coverage"])
    return values, missing
