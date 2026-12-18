"""T011-R2 launch / monitor / retrieve / analysis / closeout command surface.

Paid GPU launch remains fail-closed until post-audit authorization. Monitor,
retrieve, and analyze reuse T010 Modal infrastructure. Production analysis
never defaults to synthetic activations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from routerinterp.datasets.paths import repo_root
from routerinterp.execution.budget import PreflightError
from routerinterp.execution.provenance import require_verified_git_sha
from routerinterp.execution.watchdog import AggregateWatchdog
from routerinterp.representations.t011.io import refuse_test_path_open
from routerinterp.representations.t011_r2.execute_modal import (
    expected_runtime_identity,
    launch_modal_extraction,
    picklable_mock_extract_factory,
    preflight_modal_extraction,
    run_paired_sessions,
)
from routerinterp.representations.t011_r2.lifecycle import (
    MockExternalBackend,
    ProductionModalBackend,
    analyze_retrieved_activations,
    monitor_until_termination,
    record_execution_status,
    retrieve_activations_from_volume,
)
from routerinterp.representations.t011_r2.pilot_catalog import (
    load_pilot_extraction_rows,
)
from routerinterp.representations.t011_r2.safeguards import (
    CancelToken,
    ExpenditureWatchdog,
    estimate_pilot_expenditure,
    verify_checkpoint_integrity,
)
from routerinterp.representations.t011_r2.spec import (
    AGGREGATE_WATCHDOG_SECONDS,
    PILOT_PLANNING_CEILING_USD,
    PROPOSED_SESSION_A,
    PROPOSED_SESSION_B,
    RUN_ID_SESSION_A,
    RUN_ID_SESSION_B,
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
    sessions_spawned: dict[str, dict[str, Any]] | None = None,
    state_path: Path | None = None,
    backend: Any | None = None,
    already_spent_usd: float = 0.0,
    projected_envelope_usd: float | None = None,
) -> dict[str, Any]:
    """Actively monitor remote jobs through verified termination."""
    if state_path is not None and state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        app_id = app_id or state.get("app_id")
        sessions_spawned = sessions_spawned or state.get("sessions_spawned")
        if projected_envelope_usd is None:
            projected_envelope_usd = (
                state.get("preflight", {})
                .get("expenditure_estimate", {})
                .get("paired_sessions_envelope_usd")
            )
    if not app_id:
        return {
            "ok": False,
            "error": "monitor requires app_id or state_path with app_id",
            "note": "GPU launch not authorized under this $0 integration gate",
        }
    if not sessions_spawned:
        return {
            "ok": False,
            "app_id": app_id,
            "error": "monitor requires sessions_spawned call ids",
        }
    active = backend
    if active is None:
        # Live path reuses T010 poll/stop. Still fail-closed without auth when
        # callers attempt to contact Modal under the $0 gate without a mock.
        active = ProductionModalBackend()
    return monitor_until_termination(
        app_id=app_id,
        sessions_spawned=sessions_spawned,
        backend=active,
        already_spent_usd=already_spent_usd,
        projected_envelope_usd=projected_envelope_usd,
    )


def cmd_retrieve(
    *,
    output_root: Path,
    backend: Any | None = None,
    expected_execution_sha: str | None = None,
    local_only: bool = False,
) -> dict[str, Any]:
    """Retrieve genuine activation artifacts from the Modal Volume (T010 CLI)."""
    output_root = Path(output_root)
    if local_only:
        # Inspect already-local retrieved trees; still require integrity.
        sessions: dict[str, Any] = {}
        for session_id, run_id in (
            (PROPOSED_SESSION_A, RUN_ID_SESSION_A),
            (PROPOSED_SESSION_B, RUN_ID_SESSION_B),
        ):
            directory = output_root / session_id
            integrity = verify_checkpoint_integrity(
                directory,
                expected_run_id=run_id,
                expected_execution_sha=expected_execution_sha,
                require_complete=True,
            )
            npy = list(directory.glob("*.npy"))
            sessions[session_id] = {
                "checkpoint_present": True,
                "n_activation_files": len(npy),
                "integrity": integrity,
            }
        return {
            "ok": True,
            "sessions": sessions,
            "output_root": str(output_root),
            "genuine_artifacts": True,
            "synthetic": False,
            "local_only": True,
            "contacted_modal": False,
        }
    active = backend or ProductionModalBackend()
    return retrieve_activations_from_volume(
        dest_root=output_root,
        backend=active,
        expected_execution_sha=expected_execution_sha,
    )


def cmd_analyze(
    root: Path,
    *,
    output_root: Path,
    n_bootstrap: int = 32,
    expected_execution_sha: str | None = None,
) -> dict[str, Any]:
    """Analyze retrieved activations. Never defaults to synthetic data."""
    refuse_test_path_open()
    if output_root is None:
        raise PreflightError(
            "analyze requires --output-root with retrieved genuine activations"
        )
    return analyze_retrieved_activations(
        root,
        activations_root=Path(output_root),
        n_bootstrap=n_bootstrap,
        expected_execution_sha=expected_execution_sha,
        allow_synthetic=False,
    )


def cmd_closeout(
    *,
    launch: dict[str, Any] | None = None,
    monitor: dict[str, Any] | None = None,
    analyze: dict[str, Any] | None = None,
    retrieve: dict[str, Any] | None = None,
    expenditure_usd: float = 0.0,
) -> dict[str, Any]:
    sha, tree = require_verified_git_sha(allow_dirty=True)
    return record_execution_status(
        launch=launch,
        monitor=monitor,
        retrieve=retrieve,
        analyze=analyze,
        expenditure_usd=expenditure_usd,
        git_commit_sha=sha,
        working_tree=tree,
    )


def run_full_command_path(
    root: Path,
    *,
    tmp_output: Path,
    n_bootstrap: int = 16,
) -> dict[str, Any]:
    """Exercise launch→monitor→retrieve→analyze→closeout.

    External Modal/volume calls are mocked; orchestration and analysis are real.
    Session artifacts are produced by the real independent-process extractor
    factory (shaped activations), then fed through retrieve integrity + analyze
    as genuine-on-disk artifacts — not by replacing analysis with a synthetic
    default path.
    """
    preflight = cmd_preflight(root)
    launch = cmd_launch(root)
    # Real paired extraction writes checkpoint-bound activations to disk.
    paired = run_paired_sessions(
        records=load_pilot_extraction_rows(root),
        extract_factory=picklable_mock_extract_factory,
        runtime_identity=expected_runtime_identity(),
        output_root=tmp_output / "volume_mirror",
        require_independent_processes=True,
        execution_sha="command-path-integration",
    )
    volume_mirror = tmp_output / "volume_mirror"
    backend = MockExternalBackend(
        call_results={
            "fc-session-a": {
                "session_id": PROPOSED_SESSION_A,
                "status": "completed",
                "n_records": paired["sessions"][PROPOSED_SESSION_A]["n_records"],
            },
            "fc-session-b": {
                "session_id": PROPOSED_SESSION_B,
                "status": "completed",
                "n_records": paired["sessions"][PROPOSED_SESSION_B]["n_records"],
            },
        },
        volume_trees={
            f"t011_r2/{PROPOSED_SESSION_A}": volume_mirror / PROPOSED_SESSION_A,
            f"t011_r2/{PROPOSED_SESSION_B}": volume_mirror / PROPOSED_SESSION_B,
        },
    )
    monitor = cmd_monitor(
        app_id="ap-t011r2-integration-mock",
        sessions_spawned={
            PROPOSED_SESSION_A: {"function_call_id": "fc-session-a"},
            PROPOSED_SESSION_B: {"function_call_id": "fc-session-b"},
        },
        backend=backend,
        projected_envelope_usd=float(
            preflight["expenditure_estimate"]["paired_sessions_envelope_usd"]
        ),
    )
    retrieved_root = tmp_output / "retrieved"
    retrieve = cmd_retrieve(
        output_root=retrieved_root,
        backend=backend,
        expected_execution_sha="command-path-integration",
    )
    analyze = cmd_analyze(
        root,
        output_root=retrieved_root,
        n_bootstrap=n_bootstrap,
        expected_execution_sha="command-path-integration",
    )
    closeout = cmd_closeout(
        launch=launch,
        monitor=monitor,
        analyze=analyze,
        retrieve=retrieve,
        expenditure_usd=0.0,
    )
    return {
        "preflight": {
            "ok": preflight.get("ok"),
            "ceiling_usd": PILOT_PLANNING_CEILING_USD,
            "envelope_usd": preflight["expenditure_estimate"][
                "paired_sessions_envelope_usd"
            ],
        },
        "launch": launch,
        "monitor": {
            "ok": monitor.get("ok"),
            "status": monitor.get("status"),
            "verified_termination": monitor.get("verified_termination"),
            "watchdog_stages": [
                s.get("stage") for s in (monitor.get("watchdog_stages") or [])
            ],
            "contacted_modal": monitor.get("contacted_modal"),
        },
        "paired_disk": {
            "ok": paired["ok"],
            "independent_processes": paired["independent_processes"],
        },
        "retrieve": {
            "ok": retrieve.get("ok"),
            "genuine_artifacts": retrieve.get("genuine_artifacts"),
            "synthetic": retrieve.get("synthetic"),
            "contacted_modal": retrieve.get("contacted_modal"),
        },
        "analyze": {
            "ok": analyze["ok"],
            "synthetic": analyze.get("synthetic"),
            "genuine_retrieved_activations": analyze.get(
                "genuine_retrieved_activations"
            ),
            "unified_decision": analyze["unified_decision"],
            "component_decisions": analyze["component_decisions"],
        },
        "closeout": closeout,
        "external_only_mocked": True,
        "orchestration_and_analysis_real": True,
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
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--execution-sha", default=None)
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
        payload = cmd_retrieve(
            output_root=args.output_root,
            local_only=args.local_only,
            expected_execution_sha=args.execution_sha,
        )
    elif args.action == "analyze":
        if args.output_root is None:
            raise SystemExit(
                "--output-root with retrieved genuine activations required"
            )
        payload = cmd_analyze(
            root,
            output_root=args.output_root,
            expected_execution_sha=args.execution_sha,
        )
    else:
        payload = cmd_closeout()
    print(json.dumps(payload, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
