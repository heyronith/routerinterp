"""Equivalent reuse of label-independent and iteration-independent lexical matrices."""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np

from routerinterp.representations.t011_r1 import lexical, nested, residual

_ORIGINAL = lexical.fit_lexical_matrices


def _key(
    train_texts: list[str],
    test_texts: list[str],
    kind: str,
    min_df: int,
) -> str:
    body = {
        "train": list(train_texts),
        "test": list(test_texts),
        "kind": kind,
        "min_df": int(min_df),
    }
    return hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _copy_result(result: tuple[Any, Any, dict[str, object]]) -> tuple[Any, Any, Any]:
    train, test, meta = result
    return (
        np.array(train, copy=True),
        np.array(test, copy=True),
        copy.deepcopy(meta),
    )


class LexicalMatrixCache:
    """Memoize fold-local lexical matrices, which depend on texts and folds only."""

    def __init__(self) -> None:
        self._store: dict[str, tuple[Any, Any, dict[str, object]]] = {}
        self.hits = 0
        self.misses = 0

    def fit(
        self,
        train_texts: list[str],
        test_texts: list[str],
        *,
        kind: str,
        min_df: int = lexical.TFIDF_MIN_DF,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
        key = _key(train_texts, test_texts, kind, min_df)
        cached = self._store.get(key)
        if cached is None:
            self.misses += 1
            cached = _ORIGINAL(train_texts, test_texts, kind=kind, min_df=min_df)
            self._store[key] = _copy_result(cached)
            return cached
        self.hits += 1
        return _copy_result(cached)  # type: ignore[return-value]

    def snapshot(self) -> dict[str, tuple[Any, Any, dict[str, object]]]:
        return {key: _copy_result(value) for key, value in self._store.items()}

    def load(self, snapshot: dict[str, tuple[Any, Any, dict[str, object]]]) -> None:
        self._store = {key: _copy_result(value) for key, value in snapshot.items()}


@contextmanager
def lexical_matrix_cache(
    cache: LexicalMatrixCache | None = None,
) -> Iterator[LexicalMatrixCache]:
    active = cache or LexicalMatrixCache()
    targets = (lexical, nested, residual)
    previous = [module.fit_lexical_matrices for module in targets]
    try:
        for module in targets:
            module.fit_lexical_matrices = active.fit
        yield active
    finally:
        for module, original in zip(targets, previous, strict=True):
            module.fit_lexical_matrices = original
