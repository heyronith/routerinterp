"""Minimal Modal app definition (CPU inert smoke).

Importing this module does not run jobs, deploy apps, or create volumes.
Do not execute `modal run` or `modal deploy` during T003 / T005-A.

Function resources are derived from `configs/compute.toml` so they cannot
drift from the local compute policy. Per-run increases require an explicit
approval record and must be launched through `submit_smoke_test` /
`guarded_remote`.

Huginn download + H100 smoke preparation lives in
`modal_jobs/huginn_integration.py` (T005-A; remote execution is T005-B only).
"""

from __future__ import annotations

from typing import Any

from routerinterp.execution.budget import (
    Authorization,
    ResourceSpec,
    default_resource_spec,
    function_kwargs_from_spec,
    guarded_remote,
)

APP_NAME = "routerinterp"
PINNED_MODAL_SDK = "1.7.0"

# Captured at construction. Do not reload compute.toml for application_spec checks.
CONSTRUCTED_SPEC: ResourceSpec = default_resource_spec()
FUNCTION_KWARGS: dict[str, Any] = function_kwargs_from_spec(CONSTRUCTED_SPEC)

try:
    import modal
except ImportError:  # pragma: no cover - CI still installs modal via [dev]
    modal = None  # type: ignore[assignment]
    app = None
    smoke_test = None
else:
    image = modal.Image.debian_slim(python_version="3.12")
    app = modal.App(name=APP_NAME, image=image)

    @app.function(**FUNCTION_KWARGS)
    def smoke_test() -> dict[str, str]:
        """Inert function. Must not be invoked remotely during T003-R1."""
        return {"status": "ok", "note": "inert smoke test; no model load"}


def resource_spec_from_app() -> ResourceSpec:
    return CONSTRUCTED_SPEC


def submit_smoke_test(
    authorization: Authorization,
    spec: ResourceSpec | None = None,
    **kwargs: Any,
) -> Any:
    """Supported remote launch path. Preflight and ledger consume first."""
    if smoke_test is None:
        raise RuntimeError("modal SDK is not installed")
    requested = spec or CONSTRUCTED_SPEC
    return guarded_remote(
        smoke_test.remote,
        authorization,
        requested,
        application_spec=CONSTRUCTED_SPEC,
        **kwargs,
    )
