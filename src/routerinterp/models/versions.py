"""Exact approved dependency identity checks (reject unapproved pre/post releases)."""

from __future__ import annotations

from packaging.version import InvalidVersion, Version


def version_matches_approved(actual: str, expected: str) -> bool:
    """Return True only when ``actual`` matches the approved PEP 440 identity.

    Rules:
    - Base versions must be equal.
    - Local labels must match exactly when the expected value specifies one
      (e.g. ``2.11.0+cu128``).
    - If the expected identity has no pre-release or post-release segment,
      actual pre-releases (``a``/``b``/``rc``) and post-releases (``.postN``)
      are rejected even when the base version matches.
    """
    try:
        actual_v = Version(actual)
        expected_v = Version(expected)
    except InvalidVersion:
        return False
    if actual_v.base_version != expected_v.base_version:
        return False
    if (actual_v.local or "") != (expected_v.local or ""):
        return False
    if expected_v.pre is None and actual_v.pre is not None:
        return False
    if expected_v.post is None and actual_v.post is not None:
        return False
    if expected_v.dev is None and actual_v.dev is not None:
        return False
    return True


def require_approved_version(actual: str, expected: str, *, label: str) -> str:
    if not version_matches_approved(actual, expected):
        raise ValueError(
            f"{label} version {actual!r} does not match approved {expected!r} "
            "(exact identity; unapproved pre/post/dev releases rejected)"
        )
    return actual
