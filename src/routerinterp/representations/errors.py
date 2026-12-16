"""Fail-closed extraction errors."""

from __future__ import annotations


class ExtractionError(ValueError):
    """Invalid extraction input, geometry, or artifact."""


class ExtractionTerminated(RuntimeError):
    """Extraction stopped by an explicit termination control."""


class SilentTruncationError(ExtractionError):
    """Token length exceeds the allowed window; truncation is forbidden."""


class PartitionIsolationError(ExtractionError):
    """A sealed, validation, or mixed-pool record was requested."""
