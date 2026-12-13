"""Shared test helpers for synthetic approvals and isolated ledgers."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from routerinterp.execution.approvals import write_approvals
from tests.helpers import write_default_approvals


@pytest.fixture
def isolated_auth(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    approvals = tmp_path / "authorizations.toml"
    ledger = tmp_path / "ledger.json"
    monkeypatch.setenv("ROUTERINTERP_APPROVALS", str(approvals))
    monkeypatch.setenv("ROUTERINTERP_LEDGER", str(ledger))
    write_approvals(approvals, [])
    return approvals


@pytest.fixture
def approved_default(isolated_auth: Path) -> Path:
    write_default_approvals(isolated_auth)
    return isolated_auth


@pytest.fixture
def no_remote_hooks() -> Iterator[None]:
    from routerinterp.execution.budget import clear_remote_contact_hooks

    clear_remote_contact_hooks()
    yield
    clear_remote_contact_hooks()
