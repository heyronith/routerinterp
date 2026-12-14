"""T005-S0 prepare-only operations (pretrained execution preparation).

Does **not** activate authorizations, download weights, create volumes, or
launch Modal jobs. Provides inventory, cost plan, cancellation procedures,
and exact commands for a future authorized launch after independent audit.

Exact invocations (from the repository root, with the project venv active):

  # Local SDK construction only — no auth consume, no remote job launch:
  python -m routerinterp.execution.t005s0_ops construct-local

  # Planning / inventory (never contacts Modal for billable work):
  python -m routerinterp.execution.t005s0_ops plan
  python -m routerinterp.execution.t005s0_ops inventory
  python -m routerinterp.execution.t005s0_ops cancel-procedures

  # Proposed launch commands (blocked until status=active; do not run in S0):
  python -m routerinterp.execution.t005s0_ops volume-create
  python -m routerinterp.execution.t005s0_ops image-create
  python -m routerinterp.execution.t005s0_ops checkpoint-download
  python -m routerinterp.execution.t005s0_ops l40s-smoke

  # Independent CLI cancellation fallback (exact app id; contacts Modal):
  python -m routerinterp.execution.t005s0_ops cancel-app --app-id ap-...
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from routerinterp.execution.approvals import (
    approval_to_dict,
    is_activatable,
    load_approvals,
)
from routerinterp.execution.budget import Authorization, PreflightError
from routerinterp.models.s0_estimate import CAMPAIGN_CAP_USD, t005s0_cost_plan

TASK_ID = "T005-S0"
WORKSPACE_ID = "ronithworks"

OPERATION_RUN_IDS = {
    "volume_create": "T005-S0-volume-create",
    "image_create": "T005-S0-image-create",
    "checkpoint_download": "T005-S0-checkpoint-download",
    "l40s_smoke": "T005-S0-l40s-smoke",
    "total": "T005-S0-total",
}


def _authorization(run_id: str) -> Authorization:
    return Authorization(
        task_id=TASK_ID,
        run_id=run_id,
        authorized_budget_usd=None,
        remaining_budget_usd=None,
        gpu_authorized="l40s" in run_id.lower() or "smoke" in run_id.lower(),
    )


def cmd_construct_local() -> dict[str, Any]:
    import modal_jobs.pytorch_runtime as pipeline

    return pipeline.construct_pipeline_locally()


def cmd_inventory() -> dict[str, Any]:
    import modal_jobs.pytorch_runtime as pipeline

    return pipeline.pipeline_inventory()


def _proposed_authorizations() -> list[dict[str, Any]]:
    rows = [
        r for r in load_approvals() if r.task_id == TASK_ID
    ]
    return [
        {
            **approval_to_dict(r),
            "is_activatable": is_activatable(r),
        }
        for r in rows
    ]


def _disabled_fa3_authorizations() -> list[dict[str, Any]]:
    rows = [
        r
        for r in load_approvals()
        if r.task_id == "T005-B"
        and (
            "image-build" in r.run_id
            or r.run_id == "T005-B-gpu-smoke"
        )
    ]
    return [
        {
            "run_id": r.run_id,
            "status": r.status,
            "disabled": r.disabled,
            "is_activatable": is_activatable(r),
            "max_budget_usd": r.max_budget_usd,
        }
        for r in rows
    ]


def cmd_plan() -> dict[str, Any]:
    cost = t005s0_cost_plan()
    s0_rows = [r for r in load_approvals() if r.task_id == TASK_ID]
    activated = bool(s0_rows) and all(is_activatable(r) for r in s0_rows)
    return {
        "task_id": TASK_ID,
        "workspace_id": WORKSPACE_ID,
        "campaign_cap_usd": CAMPAIGN_CAP_USD,
        "operation_run_ids": dict(OPERATION_RUN_IDS),
        "cost_plan": cost,
        "proposed_authorizations": _proposed_authorizations(),
        "disabled_fa3_authorizations": _disabled_fa3_authorizations(),
        "authorizations_activated": activated,
        "any_s0_activatable": any(is_activatable(r) for r in s0_rows),
        "invocations": {
            "construct-local": (
                "python -m routerinterp.execution.t005s0_ops construct-local"
            ),
            "plan": "python -m routerinterp.execution.t005s0_ops plan",
            "inventory": "python -m routerinterp.execution.t005s0_ops inventory",
            "cancel-procedures": (
                "python -m routerinterp.execution.t005s0_ops cancel-procedures"
            ),
            "readiness": (
                "python -m routerinterp.execution.t005s0_ops readiness"
            ),
            "volume-create": (
                "python -m routerinterp.execution.t005s0_ops volume-create"
            ),
            "image-create": (
                "python -m routerinterp.execution.t005s0_ops image-create"
            ),
            "checkpoint-download": (
                "python -m routerinterp.execution.t005s0_ops checkpoint-download"
            ),
            "l40s-smoke": (
                "python -m routerinterp.execution.t005s0_ops l40s-smoke"
            ),
            "cancel-app": (
                "python -m routerinterp.execution.t005s0_ops "
                "cancel-app --app-id <ap-...>"
            ),
        },
        "proposed_launch_sequence": sequential_launch_plan()["commands"],
        "sequential_launch": sequential_launch_plan(),
        "would_contact_modal": False,
        "stop_for_independent_audit": True,
        "notes": [
            "T005-S1 executed the sequential pretrained campaign under the "
            "user-approved $5 ronithworks authorization.",
            "No automatic retries; no custom CUDA / FA3 compilation.",
            "Do not begin pretrained fidelity experiments or T006 without a "
            "new authorized task.",
            "Launch order is independently monitored: image → volume → "
            "checkpoint → L40S smoke.",
        ],
    }


def sequential_launch_plan() -> dict[str, Any]:
    """Independently monitored sequential launch commands."""
    s0_rows = [r for r in load_approvals() if r.task_id == TASK_ID]
    activated = bool(s0_rows) and all(is_activatable(r) for r in s0_rows)
    return {
        "independently_monitored": True,
        "apps": {
            "image_create": "routerinterp-pytorch-image",
            "volume_create": "(Volume.objects.create; no long-lived app)",
            "checkpoint_download": "routerinterp-pytorch-download",
            "l40s_smoke": "routerinterp-pytorch-l40s-smoke",
        },
        "order": [
            "image_create",
            "volume_create",
            "checkpoint_download",
            "l40s_smoke",
        ],
        "commands": [
            "python -m routerinterp.execution.t005s0_ops image-create",
            "python -m routerinterp.execution.t005s0_ops volume-create",
            "python -m routerinterp.execution.t005s0_ops checkpoint-download",
            "python -m routerinterp.execution.t005s0_ops l40s-smoke",
        ],
        "monitoring": {
            "per_operation_watchdog": True,
            "exact_app_id_cancellation": True,
            "intermediate_records": (
                "ROUTERINTERP_S0_RUNTIME_DIR (outside working tree)"
            ),
            "promote_on_conclusion": (
                "ROUTERINTERP_S0_FINAL_RECORDS_DIR (outside working tree)"
            ),
        },
        "activated": activated,
        "authorizations_status": "active" if activated else "proposed",
    }


def cmd_readiness() -> dict[str, Any]:
    """Local launch-readiness report (no remote spend).

    Dependency resolution uses genuine network index + pip dry-run for the
    complete image package set. Mocked metadata is not substituted.
    """
    from routerinterp.execution.s0_deps import verify_s0_dependency_resolution
    from routerinterp.execution.s0_lifecycle import (
        aggregate_watchdog_seconds,
        assert_no_conflicting_credential_overrides,
        credential_profile_overrides,
    )
    from routerinterp.execution.s0_records import (
        CHECKPOINT_SUCCESS_RECORD,
        campaign_record_dirs,
        load_checkpoint_success_record,
    )
    from routerinterp.models.s0_estimate import (
        checkpoint_download_spec,
        image_create_spec,
        l40s_smoke_spec,
        t005s0_cost_plan,
        volume_create_spec,
    )

    cost = t005s0_cost_plan()
    # Reject incomplete/conflicting credential overrides even for readiness.
    try:
        assert_no_conflicting_credential_overrides()
        credential_ok = True
        credential_error = None
    except PreflightError as exc:
        credential_ok = False
        credential_error = str(exc)
    deps_resolved = verify_s0_dependency_resolution(
        allow_network=True,
        index_opener=None,
        skip_pip_dry_run=False,
    )
    if deps_resolved.get("mocked"):
        raise PreflightError(
            "readiness dependency resolution must not use mocked metadata"
        )
    record_dirs = campaign_record_dirs()
    s0_rows = [r for r in load_approvals() if r.task_id == TASK_ID]
    activated = bool(s0_rows) and all(is_activatable(r) for r in s0_rows)
    return {
        "ok": bool(deps_resolved.get("ok")) and credential_ok,
        "workspace_id": WORKSPACE_ID,
        "authorizations_activated": activated,
        "credential_overrides": credential_profile_overrides(),
        "credential_overrides_ok": credential_ok,
        "credential_overrides_error": credential_error,
        "cost_plan": cost,
        "watchdog_reconciled": cost["watchdog_reconciled_with_estimates"],
        "watchdog_seconds": {
            "image_create": aggregate_watchdog_seconds(image_create_spec()),
            "volume_create": aggregate_watchdog_seconds(volume_create_spec()),
            "checkpoint_download": aggregate_watchdog_seconds(
                checkpoint_download_spec()
            ),
            "l40s_smoke": aggregate_watchdog_seconds(l40s_smoke_spec()),
        },
        "dependency_resolution": deps_resolved,
        "dependency_resolution_mocked": False,
        "checkpoint_success_record": load_checkpoint_success_record(),
        "checkpoint_success_record_name": CHECKPOINT_SUCCESS_RECORD,
        "record_dirs": record_dirs,
        "runtime_records_dir": record_dirs["runtime_records_dir"],
        "final_records_dir": record_dirs["final_records_dir"],
        "sequential_launch": sequential_launch_plan(),
        "stop_for_independent_audit": True,
        "launched": False,
    }


def cmd_cancel_procedures() -> dict[str, Any]:
    """Document cancellation without requiring a live app id."""
    import modal

    from routerinterp.execution.modal_cancel import (
        MODAL_SDK_CANCEL_INTERFACES,
        cli_info_command,
        cli_stop_command,
        verify_modal_sdk_cancel_interfaces,
    )

    sdk = verify_modal_sdk_cancel_interfaces(modal)
    example_id = "ap-T005S0ExampleId0001"
    return {
        "ok": True,
        "workspace_id": WORKSPACE_ID,
        "independent_app_lifecycles": True,
        "apps": {
            "download": "routerinterp-pytorch-download",
            "smoke": "routerinterp-pytorch-l40s-smoke",
            "image": "routerinterp-pytorch-image",
        },
        "modal_sdk_cancel_interfaces": sdk,
        "modal_sdk_cancel_interface_catalog": MODAL_SDK_CANCEL_INTERFACES,
        "procedures": [
            {
                "name": "cli_stop_exact_app_id",
                "command": " ".join(cli_stop_command(example_id)),
                "verify": " ".join(cli_info_command(example_id)),
                "note": "Replace with the live ephemeral app id; exact id match",
            },
            {
                "name": "ops_cancel_app",
                "command": (
                    "python -m routerinterp.execution.t005s0_ops "
                    f"cancel-app --app-id {example_id}"
                ),
            },
            {
                "name": "aggregate_watchdog",
                "note": (
                    "Future launches should arm AggregateWatchdog before "
                    "app.run(); stop_fn uses App.stop / App.lookup by ap- id"
                ),
            },
        ],
        "launched": False,
    }


def cmd_cancel_app(app_id: str, *, prefer_cli: bool = True) -> dict[str, Any]:
    """Cancel a Modal app by exact ID (SDK and/or CLI). Contacts Modal."""
    from routerinterp.execution.modal_cancel import cancel_with_sdk_or_cli

    return cancel_with_sdk_or_cli(app_id, prefer_cli=prefer_cli)


def cmd_volume_create() -> dict[str, Any]:
    import modal_jobs.pytorch_runtime as pipeline

    return pipeline.execute_volume_create(
        _authorization(OPERATION_RUN_IDS["volume_create"])
    )


def cmd_image_create() -> dict[str, Any]:
    import modal_jobs.pytorch_runtime as pipeline

    return pipeline.execute_image_create(
        _authorization(OPERATION_RUN_IDS["image_create"])
    )


def cmd_checkpoint_download() -> dict[str, Any]:
    import modal_jobs.pytorch_runtime as pipeline

    return pipeline.execute_checkpoint_download(
        _authorization(OPERATION_RUN_IDS["checkpoint_download"])
    )


def cmd_l40s_smoke() -> dict[str, Any]:
    import modal_jobs.pytorch_runtime as pipeline

    return pipeline.execute_l40s_smoke(
        _authorization(OPERATION_RUN_IDS["l40s_smoke"])
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m routerinterp.execution.t005s0_ops",
        description=(
            "T005-S0 prepare-only ops (fail closed while authorizations "
            "remain proposed)."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("construct-local", help="Real-SDK local pipeline construction")
    sub.add_parser("plan", help="Cost plan, proposed auths, exact invocations")
    sub.add_parser("inventory", help="Pipeline inventory (no remote)")
    sub.add_parser(
        "readiness",
        help="Final launch-readiness report (local; no spend)",
    )
    sub.add_parser(
        "cancel-procedures",
        help="Cancellation procedures (local; no live cancel)",
    )
    sub.add_parser(
        "volume-create",
        help="Guarded volume create (blocked while proposed)",
    )
    sub.add_parser(
        "image-create",
        help="Guarded image create (blocked while proposed)",
    )
    sub.add_parser(
        "checkpoint-download",
        help="Guarded checkpoint download (blocked while proposed)",
    )
    sub.add_parser(
        "l40s-smoke",
        help="Guarded L40S smoke (blocked while proposed)",
    )
    cancel = sub.add_parser(
        "cancel-app",
        help="Cancel Modal app by exact app id (SDK/CLI; contacts Modal)",
    )
    cancel.add_argument("--app-id", required=True, help="Modal app id (ap-...)")
    cancel.add_argument(
        "--prefer-sdk",
        action="store_true",
        help="Try App.lookup+stop+info before CLI fallback (default: CLI first)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "construct-local":
            result = cmd_construct_local()
        elif args.command == "plan":
            result = cmd_plan()
        elif args.command == "inventory":
            result = cmd_inventory()
        elif args.command == "readiness":
            result = cmd_readiness()
        elif args.command == "cancel-procedures":
            result = cmd_cancel_procedures()
        elif args.command == "cancel-app":
            prefer_cli = not bool(getattr(args, "prefer_sdk", False))
            result = cmd_cancel_app(args.app_id, prefer_cli=prefer_cli)
        elif args.command == "volume-create":
            result = cmd_volume_create()
        elif args.command == "image-create":
            result = cmd_image_create()
        elif args.command == "checkpoint-download":
            result = cmd_checkpoint_download()
        elif args.command == "l40s-smoke":
            result = cmd_l40s_smoke()
        else:  # pragma: no cover
            parser.error(f"unknown command {args.command}")
            return 2
    except PreflightError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, indent=2), file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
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
