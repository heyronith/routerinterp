"""Contrast-masked sample construction for T012-D (F1)."""

from __future__ import annotations

from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.t011_r2.contrasts import contrast_mask_and_labels
from routerinterp.representations.t012.spec_d import (
    EXPECTED_N_RECORDS,
    N_SOURCE_TRANSITIONS,
    N_TOPICS_REQUIRED,
    VALID_T_RANGE,
)


def assert_contrast_sample(
    *,
    contrast: str,
    categories: list[str],
    topics: list[str],
    record_ids: list[str],
    enforce_expected_n: bool = True,
) -> dict[str, Any]:
    """Apply canonical mask and assert expected n / topics / transitions."""
    if len(categories) != len(topics) or len(categories) != len(record_ids):
        raise PreflightError("categories/topics/record_ids length mismatch")
    mask, labels = contrast_mask_and_labels(categories, contrast)
    n = int(np.sum(mask))
    expected = int(EXPECTED_N_RECORDS[contrast])
    if enforce_expected_n and n != expected:
        raise PreflightError(
            f"{contrast}: expected {expected} masked records, got {n}"
        )
    topics_m = [topics[i] for i, m in enumerate(mask) if m]
    n_topics = len(set(topics_m))
    if enforce_expected_n and n_topics != N_TOPICS_REQUIRED:
        raise PreflightError(
            f"{contrast}: expected {N_TOPICS_REQUIRED} topics, got {n_topics}"
        )
    if n < 4:
        raise PreflightError(f"{contrast}: masked sample too small ({n})")
    if N_SOURCE_TRANSITIONS != len(VALID_T_RANGE):
        raise PreflightError("N_SOURCE_TRANSITIONS pin mismatch")
    return {
        "ok": True,
        "contrast": contrast,
        "mask": mask.astype(bool),
        "labels": labels.astype(int),
        "n_records": n,
        "n_topics": n_topics,
        "n_source_transitions": N_SOURCE_TRANSITIONS,
        "record_ids": [record_ids[i] for i, m in enumerate(mask) if m],
        "topics": topics_m,
        "categories": [categories[i] for i, m in enumerate(mask) if m],
    }


def expand_pairs_index(
    n_records_masked: int,
    *,
    n_transitions: int = N_SOURCE_TRANSITIONS,
) -> dict[str, np.ndarray]:
    """Pair-row indices: record_idx × source iteration t."""
    rec = np.repeat(np.arange(n_records_masked), n_transitions)
    t_index = np.tile(np.asarray(VALID_T_RANGE, dtype=np.int64), n_records_masked)
    return {"record_idx": rec, "t_index": t_index, "n_pairs": int(rec.size)}
