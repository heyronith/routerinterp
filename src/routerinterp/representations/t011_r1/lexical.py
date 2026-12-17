"""Fold-local bag-of-words and TF-IDF features for T011-R1."""

from __future__ import annotations

from collections import Counter

import numpy as np

from routerinterp.datasets.vad import tokenize_words
from routerinterp.representations.t011.lexical import (
    fit_vocabulary,
    stylistic_matrix,
    transform_bow,
    vad_matrix,
)
from routerinterp.representations.t011.spec import TFIDF_MIN_DF

__all__ = [
    "fit_vocabulary",
    "stylistic_matrix",
    "transform_bow",
    "transform_tfidf",
    "vad_matrix",
]


def _doc_counts(text: str) -> Counter[str]:
    return Counter(token.casefold() for token in tokenize_words(text))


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
    safe_counts = np.maximum(bow_counts, 1.0)
    tf = np.where(bow_counts > 0, 1.0 + np.log(safe_counts), 0.0)
    matrix = tf * idf
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    return matrix / norms, np.asarray(idf, dtype=float)


def fit_lexical_matrices(
    train_texts: list[str],
    test_texts: list[str],
    *,
    kind: str,
    min_df: int = TFIDF_MIN_DF,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    vocab = fit_vocabulary(train_texts, min_df=min_df)
    if kind == "bag_of_words":
        return (
            transform_bow(train_texts, vocab),
            transform_bow(test_texts, vocab),
            {"vocab_size": len(vocab), "idf": None},
        )
    if kind == "tfidf":
        x_train, idf = transform_tfidf(train_texts, vocab)
        x_test, _ = transform_tfidf(test_texts, vocab, idf=idf)
        return x_train, x_test, {"vocab_size": len(vocab), "idf": idf.tolist()}
    raise ValueError(f"unknown lexical baseline {kind}")
