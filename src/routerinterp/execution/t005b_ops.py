"""Executable local entrypoint for authorized T005-B operations.

Does not contact Modal unless an authorized operation is invoked and
approvals/ledger allow it.

Exact invocations (from the repository root, with the project venv active):

  # Local SDK construction only — no auth, no remote contact:
  python -m routerinterp.execution.t005b_ops construct-local

  # Authorized operations (require configs/authorizations.toml entries for
  # T005-B-total plus the matching per-operation run_id):
  python -m routerinterp.execution.t005b_ops volume-create
  python -m routerinterp.execution.t005b_ops image-build --which gpu
  python -m routerinterp.execution.t005b_ops image-build --which gpu \\
      --run-id T005-B-image-build-R1
  python -m routerinterp.execution.t005b_ops checkpoint-download
  python -m routerinterp.execution.t005b_ops gpu-smoke

  # Planning / dry-run (never contacts Modal):
  python -m routerinterp.execution.t005b_ops plan
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from routerinterp.execution.budget import Authorization, PreflightError
from routerinterp.execution.lifecycle import (
    CAMPAIGN_RUN_ID,
    OPERATION_RETRY_RUN_IDS,
    OPERATION_RUN_IDS,
    OperationName,
    allowed_run_ids,
    operation_estimate,
)
from routerinterp.models.estimate import t005b_cost_plan


def _authorization(run_id: str) -> Authorization:
    return Authorization(
        task_id="T005-B",
        run_id=run_id,
        authorized_budget_usd=None,
        remaining_budget_usd=None,
        gpu_authorized=run_id.endswith("gpu-smoke") or "smoke" in run_id,
    )


def _resolve_run_id(operation: OperationName, run_id: str | None) -> str:
    """Use the primary run id unless an explicitly allowed retry is requested."""
    if run_id is None:
        return OPERATION_RUN_IDS[operation]
    allowed = allowed_run_ids(operation)
    if run_id not in allowed:
        raise PreflightError(
            f"run_id {run_id!r} is not allowed for {operation!r}; "
            f"allowed={sorted(allowed)!r}"
        )
    return run_id


def cmd_construct_local() -> dict[str, Any]:
    import modal_jobs.huginn_integration as huginn_job

    return huginn_job.construct_runtimes_locally()


def cmd_plan() -> dict[str, Any]:
    return {
        "campaign_run_id": CAMPAIGN_RUN_ID,
        "operation_run_ids": dict(OPERATION_RUN_IDS),
        "operation_retry_run_ids": {
            k: sorted(v) for k, v in OPERATION_RETRY_RUN_IDS.items()
        },
        "cost_plan": t005b_cost_plan(),
        "estimates": {
            name: operation_estimate(name)  # type: ignore[arg-type]
            for name in OPERATION_RUN_IDS
        },
        "invocations": {
            "construct-local": (
                "python -m routerinterp.execution.t005b_ops construct-local"
            ),
            "volume-create": (
                "python -m routerinterp.execution.t005b_ops volume-create"
            ),
            "image-build": (
                "python -m routerinterp.execution.t005b_ops "
                "image-build --which gpu"
            ),
            "image-build-R1": (
                "python -m routerinterp.execution.t005b_ops "
                "image-build --which gpu --run-id T005-B-image-build-R1"
            ),
            "image-build-R2": (
                "python -m routerinterp.execution.t005b_ops "
                "image-build --which gpu --run-id T005-B-image-build-R2"
            ),
            "image-build-R3": (
                "python -m routerinterp.execution.t005b_ops "
                "image-build --which gpu --run-id T005-B-image-build-R3"
            ),
            "checkpoint-download": (
                "python -m routerinterp.execution.t005b_ops checkpoint-download"
            ),
            "gpu-smoke": "python -m routerinterp.execution.t005b_ops gpu-smoke",
        },
        "would_contact_modal": False,
    }


def cmd_volume_create() -> dict[str, Any]:
    import modal_jobs.huginn_integration as huginn_job

    return huginn_job.execute_volume_create(
        _authorization(OPERATION_RUN_IDS["volume_create"])
    )


def cmd_image_build(which: str, run_id: str | None = None) -> dict[str, Any]:
    import modal_jobs.huginn_integration as huginn_job

    resolved = _resolve_run_id("image_build", run_id)
    return huginn_job.execute_image_build(
        _authorization(resolved),
        which=which,
    )


def cmd_checkpoint_download() -> dict[str, Any]:
    import modal_jobs.huginn_integration as huginn_job

    return huginn_job.execute_download(
        _authorization(OPERATION_RUN_IDS["checkpoint_download"])
    )


def cmd_gpu_smoke() -> dict[str, Any]:
    import modal_jobs.huginn_integration as huginn_job

    return huginn_job.execute_smoke(_authorization(OPERATION_RUN_IDS["gpu_smoke"]))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m routerinterp.execution.t005b_ops",
        description="Authorized T005-B operations (fail closed without approvals).",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("construct-local", help="Real-SDK local runtime construction")
    sub.add_parser("plan", help="Print cost plan and exact invocations")
    sub.add_parser("volume-create", help="Authorized volume create+verify")
    img = sub.add_parser("image-build", help="Authorized Modal image build")
    img.add_argument("--which", choices=("gpu", "download"), default="gpu")
    img.add_argument(
        "--run-id",
        default=None,
        help=(
            "Primary or explicitly authorized retry run id "
            "(e.g. T005-B-image-build-R1)"
        ),
    )
    sub.add_parser("checkpoint-download", help="Authorized CPU checkpoint download")
    sub.add_parser("gpu-smoke", help="Authorized H100 FA3 smoke")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "construct-local":
            result = cmd_construct_local()
        elif args.command == "plan":
            result = cmd_plan()
        elif args.command == "volume-create":
            result = cmd_volume_create()
        elif args.command == "image-build":
            result = cmd_image_build(args.which, run_id=args.run_id)
        elif args.command == "checkpoint-download":
            result = cmd_checkpoint_download()
        elif args.command == "gpu-smoke":
            result = cmd_gpu_smoke()
        else:  # pragma: no cover
            parser.error(f"unknown command {args.command}")
            return 2
    except PreflightError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, indent=2), file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 — surface remote/build failures as JSON
        print(
            json.dumps(
                {
                    "ok": False,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
                indent=2,
            ),
            file=sys.stderr,
        )
        return 2
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
