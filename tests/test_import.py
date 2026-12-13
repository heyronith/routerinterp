"""Minimal smoke test that the package installs and imports."""

import routerinterp


def test_package_import() -> None:
    assert routerinterp.__version__ == "0.1.0"
