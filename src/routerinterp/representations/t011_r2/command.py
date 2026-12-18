"""T011-R2 launch / monitor / retrieve / analysis / closeout command surface.

Paid GPU launch remains fail-closed until post-audit authorization. This module
wires expenditure watchdog, cancellation, retrieval, scientific analysis, and
closeout against the production seams.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from routerinterp.datasets.paths import repo_root
from routerinterp.execution.budget import PreflightError
from routerinterp.execution.provenance import require_verified_git_sha
from routerinterp.execution.watchdog import AggregateWatchdog
from routerinterp.representations.t011.io import refuse_test_path_open
from routerinterp.representations.t011_r2.analysis import run_reproducibility_analysis
from routerinterp.representations.t011_r2.execute_modal import (
    expected_runtime_identity,
    launch_modal_extraction,
    picklable_mock_extract_factory,
    preflight_modal_extraction,
    run_paired_sessions,
)
from routerinterp.representations.t011_r2.execute_production import (
    verify_identical_ids_and_texts,
)
from routerinterp.representations.t011_r2.frozen_directions import (
    load_frozen_full_directions,
)
from routerinterp.representations.t011_r2.historical_loader import (
    load_historical_pilot_activations,
)
from routerinterp.representations.t011_r2.pilot_catalog import (
    load_pilot_extraction_rows,
)
from routerinterp.representations.t011_r2.safeguards import (
    CancelToken,
    ExpenditureWatchdog,
    estimate_pilot_expenditure,
)
from routerinterp.representations.t011_r2.spec import (
    AGGREGATE_WATCHDOG_SECONDS,
    PILOT_PLANNING_CEILING_USD,
    PROPOSED_SESSION_A,
    PROPOSED_SESSION_B,
    SAMPLE_SEED,
    TASK_ID,
)


def cmd_preflight(root: Path) -> dict[str, Any]:
    refuse_test_path_open()
    expenditure = estimate_pilot_expenditure()
    return preflight_modal_extraction(
        projected_usd=0.0,
        runtime_identity=expected_runtime_identity(),
        git_commit_sha="preflight-local",
        working_tree="clean",
        already_spent_usd=0.0,
    ) | {"expenditure_estimate": expenditure}


def cmd_launch(root: Path, *, already_spent_usd: float = 0.0) -> dict[str, Any]:
    """Attempt authorized launch; refuses under $0 / unauthorized flags."""
    refuse_test_path_open()
    expenditure = estimate_pilot_expenditure()
    cancel = CancelToken()
    watchdog = ExpenditureWatchdog(
        ceiling_usd=PILOT_PLANNING_CEILING_USD,
        already_spent_usd=already_spent_usd,
        projected_envelope_usd=float(expenditure["paired_sessions_envelope_usd"]),
        cancel_token=cancel,
    )
    watchdog.record(0.0, stage="pre_launch")

    def _stop() -> dict[str, Any]:
        cancel.cancel("aggregate_watchdog_timeout")
        return {"cancelled": True, "reason": cancel.reason}

    agg = AggregateWatchdog(
        limit_seconds=AGGREGATE_WATCHDOG_SECONDS,
        stop_fn=_stop,
    )
    agg.start()
    agg.mark_stage("launch_attempt")
    try:
        result = launch_modal_extraction(
            root=root,
            projected_usd=expenditure["paired_sessions_envelope_usd"],
            already_spent_usd=already_spent_usd,
        )
        agg.mark_stage("launch_spawned")
        return {
            "ok": True,
            "launch": result,
            "watchdog_events": watchdog.events,
            "aggregate_watchdog_stages": agg.stages,
        }
    except PreflightError as exc:
        agg.mark_stage("launch_refused")
        return {
            "ok": False,
            "refused": True,
            "error": str(exc),
            "watchdog_events": watchdog.events,
            "aggregate_watchdog_stages": agg.stages,
            "ceiling_usd": PILOT_PLANNING_CEILING_USD,
        }


def cmd_monitor(
    *,
    app_id: str | None = None,
    state_path: Path | None = None,
) -> dict[str, Any]:
    """Monitor a launched app (or archived state). No Modal contact when mocked."""
    if state_path is not None and state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        return {"ok": True, "source": "state_path", "state": state}
    if not app_id:
        return {
            "ok": False,
            "error": "monitor requires app_id or state_path",
            "note": "GPU launch not authorized under this $0 gate",
        }
    from modal_jobs.t011_r2_runtime import cancel_app

    # Read-only status probe via cancel helper's app id validation path is
    # intentionally not invoked for spend. Report pending monitor contract.
    return {
        "ok": True,
        "app_id": app_id,
        "status": "pending_authorized_execution",
        "cancel_helper": cancel_app.__name__,
        "aggregate_watchdog_seconds": AGGREGATE_WATCHDOG_SECONDS,
    }


def cmd_retrieve(*, output_root: Path) -> dict[str, Any]:
    """Retrieve session checkpoints / activation artifacts from a local root."""
    sessions: dict[str, Any] = {}
    for session_id in (PROPOSED_SESSION_A, PROPOSED_SESSION_B):
        directory = output_root / session_id
        ckpt = directory / "checkpoint.json"
        npy = list(directory.glob("*.npy")) if directory.is_dir() else []
        sessions[session_id] = {
            "checkpoint_present": ckpt.is_file(),
            "checkpoint": (
                json.loads(ckpt.read_text(encoding="utf-8")) if ckpt.is_file() else None
            ),
            "n_activation_files": len(npy),
        }
    return {"ok": True, "sessions": sessions, "output_root": str(output_root)}


def cmd_analyze(
    root: Path,
    *,
    output_root: Path | None = None,
    n_bootstrap: int = 32,
    use_mock_sessions: bool = True,
) -> dict[str, Any]:
    """Scientific analysis over historical + A/B (mock A/B unless retrieved)."""
    refuse_test_path_open()
    rows = load_pilot_extraction_rows(root)
    historical = load_historical_pilot_activations(root)
    if use_mock_sessions:
        if output_root is None:
            raise PreflightError("analyze with mocks requires output_root")
        paired = run_paired_sessions(
            records=rows,
            extract_factory=picklable_mock_extract_factory,
            runtime_identity=expected_runtime_identity(),
            output_root=output_root,
            require_independent_processes=True,
            execution_sha="analyze-mock",
        )
        activations = {
            "historical": historical["activations"],
            "session_a": paired["sessions"][PROPOSED_SESSION_A]["activations"],
            "session_b": paired["sessions"][PROPOSED_SESSION_B]["activations"],
        }
    else:
        raise PreflightError(
            "non-mock analyze requires retrieved session activations "
            "(post-GPU); not available under $0 gate"
        )
    identity_gate = verify_identical_ids_and_texts(rows, activations)
    frozen = None
    try:
        frozen = load_frozen_full_directions(root)
    except (FileNotFoundError, KeyError, ValueError):
        frozen = None
    analysis = run_reproducibility_analysis(
        record_ids=[str(r["record_id"]) for r in rows],
        topics=[
            str(r.get("pilot_topic") or r.get("topic_or_scenario_family"))
            for r in rows
        ],
        categories=[str(r["research_category"]) for r in rows],
        original_sessions=[
            str(r.get("pilot_original_session") or "unknown") for r in rows
        ],
        activations=activations,
        seed=SAMPLE_SEED,
        frozen_full_discovery=frozen,
        n_bootstrap=n_bootstrap,
    )
    return {
        "ok": True,
        "identity_gate": identity_gate,
        "unified_decision": analysis["unified_decision"],
        "component_decisions": analysis["component_decisions"],
        "analysis": analysis,
    }


def cmd_closeout(
    *,
    launch: dict[str, Any] | None = None,
    analyze: dict[str, Any] | None = None,
    retrieve: dict[str, Any] | None = None,
) -> dict[str, Any]:
    sha, tree = require_verified_git_sha(allow_dirty=True)
    return {
        "ok": True,
        "task": TASK_ID,
        "git_commit_sha": sha,
        "working_tree": tree,
        "gpu_jobs_executed": False,
        "launch_refused": bool(launch and launch.get("refused")),
        "unified_decision": (analyze or {}).get("unified_decision"),
        "retrieve_ok": bool(retrieve and retrieve.get("ok")),
        "ceiling_usd": PILOT_PLANNING_CEILING_USD,
        "recorded_at_unix": time.time(),
        "stop_for_independent_audit": True,
    }


def run_full_command_path(
    root: Path,
    *,
    tmp_output: Path,
    n_bootstrap: int = 16,
) -> dict[str, Any]:
    """Exercise launch→monitor→retrieve→analyze→closeout under $0 mocks."""
    preflight = cmd_preflight(root)
    launch = cmd_launch(root)
    monitor = cmd_monitor(app_id=None)
    # Local mock paired extraction fills retrieve/analyze.
    paired = run_paired_sessions(
        records=load_pilot_extraction_rows(root),
        extract_factory=picklable_mock_extract_factory,
        runtime_identity=expected_runtime_identity(),
        output_root=tmp_output,
        require_independent_processes=True,
        execution_sha="command-path-mock",
    )
    retrieve = cmd_retrieve(output_root=tmp_output)
    analyze = cmd_analyze(
        root, output_root=tmp_output / "analyze", n_bootstrap=n_bootstrap
    )
    closeout = cmd_closeout(launch=launch, analyze=analyze, retrieve=retrieve)
    return {
        "preflight": {
            "ok": preflight.get("ok"),
            "ceiling_usd": PILOT_PLANNING_CEILING_USD,
            "envelope_usd": preflight["expenditure_estimate"][
                "paired_sessions_envelope_usd"
            ],
        },
        "launch": launch,
        "monitor": monitor,
        "paired_mock": {
            "ok": paired["ok"],
            "independent_processes": paired["independent_processes"],
        },
        "retrieve": retrieve,
        "analyze": {
            "ok": analyze["ok"],
            "unified_decision": analyze["unified_decision"],
            "component_decisions": analyze["component_decisions"],
        },
        "closeout": closeout,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="t011_r2.command")
    parser.add_argument(
        "action",
        choices=("preflight", "launch", "monitor", "retrieve", "analyze", "closeout"),
    )
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--app-id", default=None)
    parser.add_argument("--state-path", type=Path, default=None)
    args = parser.parse_args(argv)
    root = repo_root()
    if args.action == "preflight":
        payload = cmd_preflight(root)
    elif args.action == "launch":
        payload = cmd_launch(root)
    elif args.action == "monitor":
        payload = cmd_monitor(app_id=args.app_id, state_path=args.state_path)
    elif args.action == "retrieve":
        if args.output_root is None:
            raise SystemExit("--output-root required for retrieve")
        payload = cmd_retrieve(output_root=args.output_root)
    elif args.action == "analyze":
        if args.output_root is None:
            raise SystemExit("--output-root required for analyze")
        payload = cmd_analyze(root, output_root=args.output_root)
    else:
        payload = cmd_closeout()
    print(json.dumps(payload, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
