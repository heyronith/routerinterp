"""IPR-03-R3 acceptance suite — SUPERSEDED by IPR-03-R4.

The historical weakened R3 suite body is archived with the R3 evidence tree.
Active CI gate: ``tests/test_ipr03_r4_acceptance.py``.
Correspondence: ``execution_records/ipr_03_r4/ACCEPTANCE_SUITE_CORRESPONDENCE.md``.
Supersession: ``execution_records/ipr_03_r4/SUPERSESSION_NOTICE.md``.
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.skip(
    reason="Superseded by tests/test_ipr03_r4_acceptance.py (IPR-03-R4)"
)


def test_r3_suite_superseded_placeholder() -> None:
    """Placeholder so collection remains valid while the suite is skipped."""
    assert False, "should be skipped"
