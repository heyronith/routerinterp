"""CLI entrypoints for T012-B gates and authorized Modal execution."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from routerinterp.datasets.paths import repo_root
from routerinterp.representations.t012.execute_modal import (
    gpu_watchdog_seconds,
    launch_cpu_analysis_live,
    launch_gpu_extraction_live,
    load_launch_state,
    monitor_until_termination,
)
from routerinterp.representations.t012.execute_production import (
    archive_protocol_before_analysis,
    build_production_gates_report,
    preflight_paid_execution,
    production_evidence_dir,
)
from routerinterp.representations.t012.spec import (
    ANALYSIS_CPU_WATCHDOG_SECONDS,
    CPU_ANALYSIS_EXECUTE_ENV,
    PAID_EXECUTE_ENV,
    PROJECTED_ANALYSIS_CPU_ENVELOPE_USD,
    PROJECTED_EXTRACTION_ENVELOPE_USD,
    TASK_ID,
)


def _print(payload: Any) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True, default=str))


def cmd_gates(_: argparse.Namespace) -> int:
    report = build_production_gates_report()
    _print({"ok": report["ok"], "task": TASK_ID, "gates": report})
    return 0 if report["ok"] else 1


def cmd_archive_protocol(_: argparse.Namespace) -> int:
    out = production_evidence_dir() / "protocol"
    protocol = archive_protocol_before_analysis(out)
    _print({"ok": True, "protocol": protocol})
    return 0


def cmd_preflight(_: argparse.Namespace) -> int:
    result = preflight_paid_execution()
    _print(result)
    return 0 if result["ok"] else 1


def cmd_launch_gpu(_: argparse.Namespace) -> int:
    os.environ[PAID_EXECUTE_ENV] = "1"
    result = launch_gpu_extraction_live()
    _print(result)
    return 0 if result.get("ok") else 1


def cmd_monitor_gpu(args: argparse.Namespace) -> int:
    root = repo_root()
    state_path = Path(
        args.state
        or (
            production_evidence_dir(root)
            / "routing_extraction"
            / "launch_state.json"
        )
    )
    state = load_launch_state(state_path)
    result = monitor_until_termination(
        app_id=str(state["app_id"]),
        function_call_id=str(state["function_call_id"]),
        projected_envelope_usd=float(
            state.get("projected_envelope_usd") or PROJECTED_EXTRACTION_ENVELOPE_USD
        ),
        already_spent_usd=float(state.get("already_spent_usd") or 0.0),
        watchdog_seconds=gpu_watchdog_seconds(),
    )
    out = state_path.parent / "monitor_retrieve_billing.json"
    out.write_text(
        json.dumps(result, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    _print({"ok": result["ok"], "wrote": str(out), "billing": result.get("billing")})
    return 0 if result.get("ok") else 1


def cmd_launch_cpu(_: argparse.Namespace) -> int:
    os.environ[CPU_ANALYSIS_EXECUTE_ENV] = "1"
    result = launch_cpu_analysis_live()
    _print(result)
    return 0 if result.get("ok") else 1


def cmd_monitor_cpu(args: argparse.Namespace) -> int:
    root = repo_root()
    state_path = Path(
        args.state
        or (
            production_evidence_dir(root)
            / "routing_analysis"
            / "launch_state.json"
        )
    )
    state = load_launch_state(state_path)
    result = monitor_until_termination(
        app_id=str(state["app_id"]),
        function_call_id=str(state["function_call_id"]),
        projected_envelope_usd=float(
            state.get("projected_envelope_usd")
            or PROJECTED_ANALYSIS_CPU_ENVELOPE_USD
        ),
        already_spent_usd=float(state.get("already_spent_usd") or 0.0),
        watchdog_seconds=float(
            state.get("watchdog_seconds") or ANALYSIS_CPU_WATCHDOG_SECONDS
        ),
    )
    out = state_path.parent / "monitor_retrieve_billing.json"
    out.write_text(
        json.dumps(result, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    _print({"ok": result["ok"], "wrote": str(out), "billing": result.get("billing")})
    return 0 if result.get("ok") else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="t012-b")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("gates").set_defaults(func=cmd_gates)
    sub.add_parser("archive-protocol").set_defaults(func=cmd_archive_protocol)
    sub.add_parser("preflight").set_defaults(func=cmd_preflight)
    sub.add_parser("launch-gpu").set_defaults(func=cmd_launch_gpu)
    p_mg = sub.add_parser("monitor-gpu")
    p_mg.add_argument("--state", default=None)
    p_mg.set_defaults(func=cmd_monitor_gpu)
    sub.add_parser("launch-cpu").set_defaults(func=cmd_launch_cpu)
    p_mc = sub.add_parser("monitor-cpu")
    p_mc.add_argument("--state", default=None)
    p_mc.set_defaults(func=cmd_monitor_cpu)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
