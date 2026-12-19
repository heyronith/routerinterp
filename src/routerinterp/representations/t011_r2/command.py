"""T011-R2 launch / monitor / retrieve / analysis / closeout command surface.

Paid GPU launch remains fail-closed until post-audit authorization. Monitor,
retrieve, and analyze reuse T010 Modal infrastructure. Production analysis
never defaults to synthetic activations and always uses frozen N_BOOTSTRAP.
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
from routerinterp.representations.t011_r2.execute_modal import (
    expected_runtime_identity,
    launch_modal_extraction,
    picklable_mock_extract_factory,
    preflight_modal_extraction,
    run_paired_sessions,
)
from routerinterp.representations.t011_r2.expenditure import (
    assert_dual_budget_gates,
    load_archived_billing_unique,
)
from routerinterp.representations.t011_r2.lifecycle import (
    MockExternalBackend,
    ProductionModalBackend,
    analyze_retrieved_activations,
    monitor_until_termination,
    normalize_launch_state,
    persist_launch_state,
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
    N_BOOTSTRAP,
    PILOT_PLANNING_CEILING_USD,
    PROJECT_CUMULATIVE_CEILING_USD,
    PROPOSED_SESSION_A,
    PROPOSED_SESSION_B,
)


def _resolve_dual_gate_spend(
    *,
    already_spent_usd: float | None,
    envelope: float,
) -> dict[str, Any]:
    """Resolve already_spent for dual ceilings.

    Explicit ``already_spent_usd`` (tests / overrides) applies only to the
    T011-R2 $15 gate. Production defaults load unique Modal billing and
    enforce both $15 and $30 independently.
    """
    if already_spent_usd is not None:
        spent = float(already_spent_usd)
        if spent + envelope > PILOT_PLANNING_CEILING_USD + 1e-12:
            raise PreflightError(
                f"cumulative spend ${spent + envelope:.4f} exceeds ceiling "
                f"${PILOT_PLANNING_CEILING_USD:.2f} (IER-01-F4)"
            )
        return {
            "t011_r2_already_spent_usd": spent,
            "project_already_spent_usd": None,
            "dual_gates": None,
            "billing_source": "explicit_override",
        }
    billing_unique = load_archived_billing_unique()
    dual = assert_dual_budget_gates(
        projected_usd=envelope, billing_unique=billing_unique
    )
    return {
        "t011_r2_already_spent_usd": float(dual["t011_r2"]["already_spent_usd"]),
        "project_already_spent_usd": float(
            dual["project_current_ceiling"]["already_spent_usd"]
        ),
        "dual_gates": dual,
        "billing_source": "archived_modal_billing_unique",
        "ceilings": {
            "t011_r2_usd": PILOT_PLANNING_CEILING_USD,
            "project_usd": PROJECT_CUMULATIVE_CEILING_USD,
        },
    }


def cmd_preflight(
    root: Path, *, already_spent_usd: float | None = None
) -> dict[str, Any]:
    refuse_test_path_open()
    sha, tree = require_verified_git_sha(allow_dirty=True)
    expenditure = estimate_pilot_expenditure()
    envelope = float(expenditure["paired_sessions_envelope_usd"])
    resolved: dict[str, Any] = {
        "t011_r2_already_spent_usd": already_spent_usd,
        "dual_gates": None,
        "billing_source": "unset",
    }
    already: float | None = already_spent_usd
    try:
        resolved = _resolve_dual_gate_spend(
            already_spent_usd=already_spent_usd, envelope=envelope
        )
        already = float(resolved["t011_r2_already_spent_usd"])
        body = preflight_modal_extraction(
            projected_usd=0.0,
            runtime_identity=expected_runtime_identity(),
            git_commit_sha=sha,
            working_tree=tree,
            already_spent_usd=already,
        )
    except PreflightError as exc:
        body = {
            "ok": False,
            "error": str(exc),
            "git_commit_sha": sha,
            "working_tree": tree,
        }
    return body | {
        "expenditure_estimate": expenditure,
        "already_spent_usd": already,
        "dual_budget": resolved,
        "git_commit_sha": sha,
        "working_tree": tree,
        "note": (
            "preflight reports the verified git SHA and working-tree state; "
            "dirty trees are refused at launch (IER-01-F12). Production "
            "already_spent uses unique Modal billing dual ceilings, not "
            "authorization envelope sums."
        ),
    }


def cmd_launch(
    root: Path,
    *,
    already_spent_usd: float | None = None,
    state_path: Path | None = None,
) -> dict[str, Any]:
    """Attempt authorized launch; refuses under $0 / unauthorized flags."""
    refuse_test_path_open()
    expenditure = estimate_pilot_expenditure()
    envelope = float(expenditure["paired_sessions_envelope_usd"])
    try:
        resolved = _resolve_dual_gate_spend(
            already_spent_usd=already_spent_usd, envelope=envelope
        )
    except PreflightError as exc:
        return {
            "ok": False,
            "refused": True,
            "error": str(exc),
            "ceiling_usd": PILOT_PLANNING_CEILING_USD,
            "project_ceiling_usd": PROJECT_CUMULATIVE_CEILING_USD,
            "already_spent_usd": already_spent_usd,
            "projected_envelope_usd": envelope,
        }
    spent = float(resolved["t011_r2_already_spent_usd"])
    cancel = CancelToken()
    app_id_box: dict[str, str | None] = {"app_id": None}

    def _stop() -> dict[str, Any]:
        cancel.cancel("aggregate_watchdog_timeout")
        app_id = app_id_box["app_id"]
        if app_id:
            from modal_jobs.t011_r2_runtime import cancel_app

            return cancel_app(app_id)
        return {"cancelled": True, "reason": cancel.reason, "verified": False}

    watchdog = ExpenditureWatchdog(
        ceiling_usd=PILOT_PLANNING_CEILING_USD,
        already_spent_usd=spent,
        projected_envelope_usd=envelope,
        cancel_token=cancel,
        on_trip=lambda _reason: _stop(),
    )
    watchdog.record(0.0, stage="pre_launch")
    agg = AggregateWatchdog(
        limit_seconds=AGGREGATE_WATCHDOG_SECONDS,
        stop_fn=_stop,
    )
    agg.start()
    poller = agg.start_background_poller(interval_seconds=1.0)
    agg.mark_stage("launch_attempt")
    try:
        result = launch_modal_extraction(
            root=root,
            projected_usd=envelope,
            already_spent_usd=spent,
        )
        app_id_box["app_id"] = result.get("app_id")
        result["launched_at_unix"] = time.time()
        result["launch_id"] = result.get("launch_id") or result.get("app_id")
        agg.mark_stage("launch_spawned")
        payload = {
            "ok": True,
            "launch": result,
            "app_id": result.get("app_id"),
            "sessions_spawned": result.get("sessions_spawned"),
            "launched_at_unix": result["launched_at_unix"],
            "watchdog_events": watchdog.events,
            "aggregate_watchdog_stages": agg.stages,
            "already_spent_usd": spent,
            "dual_budget": resolved,
            "projected_envelope_usd": envelope,
        }
        if state_path is not None:
            persist_launch_state(state_path, payload)
            payload["state_path"] = str(state_path)
        return payload
    except PreflightError as exc:
        agg.mark_stage("launch_refused")
        return {
            "ok": False,
            "refused": True,
            "error": str(exc),
            "watchdog_events": watchdog.events,
            "aggregate_watchdog_stages": agg.stages,
            "ceiling_usd": PILOT_PLANNING_CEILING_USD,
            "project_ceiling_usd": PROJECT_CUMULATIVE_CEILING_USD,
            "already_spent_usd": spent,
            "dual_budget": resolved,
        }
    finally:
        agg.stop_background_poller(poller)


def cmd_monitor(
    *,
    app_id: str | None = None,
    sessions_spawned: dict[str, dict[str, Any]] | None = None,
    state_path: Path | None = None,
    backend: Any | None = None,
    already_spent_usd: float | None = None,
    projected_envelope_usd: float | None = None,
) -> dict[str, Any]:
    """Actively monitor remote jobs through verified termination."""
    launched_at = None
    if state_path is not None and state_path.is_file():
        raw = json.loads(state_path.read_text(encoding="utf-8"))
        state = normalize_launch_state(raw)
        app_id = app_id or state.get("app_id")
        sessions_spawned = sessions_spawned or state.get("sessions_spawned")
        launched_at = state.get("launched_at_unix")
        if projected_envelope_usd is None:
            projected_envelope_usd = state.get("projected_envelope_usd")
    if not app_id:
        return {
            "ok": False,
            "error": "monitor requires app_id or state_path with app_id",
            "note": "GPU launch not authorized under this $0 remediation gate",
        }
    if not sessions_spawned:
        return {
            "ok": False,
            "app_id": app_id,
            "error": "monitor requires sessions_spawned call ids",
        }
    if already_spent_usd is not None:
        spent = float(already_spent_usd)
    else:
        envelope = float(
            projected_envelope_usd
            if projected_envelope_usd is not None
            else estimate_pilot_expenditure()["paired_sessions_envelope_usd"]
        )
        spent = float(
            _resolve_dual_gate_spend(
                already_spent_usd=None, envelope=envelope
            )["t011_r2_already_spent_usd"]
        )
    active = backend or ProductionModalBackend()
    return monitor_until_termination(
        app_id=app_id,
        sessions_spawned=sessions_spawned,
        backend=active,
        already_spent_usd=spent,
        projected_envelope_usd=projected_envelope_usd,
        launched_at_unix=launched_at,
    )


def cmd_retrieve(
    *,
    output_root: Path,
    backend: Any | None = None,
    expected_execution_sha: str | None = None,
    local_only: bool = False,
    allow_mock_artifacts: bool = False,
    state_path: Path | None = None,
    launch_id: str | None = None,
    sessions_spawned: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Retrieve genuine activation artifacts from the Modal Volume (T010 CLI)."""
    if not expected_execution_sha:
        raise PreflightError(
            "retrieve requires --execution-sha (IER-01-F5)"
        )
    output_root = Path(output_root)
    if state_path is not None and state_path.is_file():
        state = normalize_launch_state(
            json.loads(state_path.read_text(encoding="utf-8"))
        )
        launch_id = launch_id or state.get("app_id") or state.get("launch_id")
        sessions_spawned = sessions_spawned or state.get("sessions_spawned")
        launch = state.get("launch") or {}
        if not expected_execution_sha:
            expected_execution_sha = launch.get("git_commit_sha")
    if local_only:
        from routerinterp.representations.t011_r2.spec import (
            RUN_ID_SESSION_A,
            RUN_ID_SESSION_B,
        )

        sessions: dict[str, Any] = {}
        for session_id, run_id in (
            (PROPOSED_SESSION_A, RUN_ID_SESSION_A),
            (PROPOSED_SESSION_B, RUN_ID_SESSION_B),
        ):
            directory = output_root / session_id
            expected_run = None if allow_mock_artifacts else run_id
            integrity = verify_checkpoint_integrity(
                directory,
                expected_run_id=expected_run,
                expected_execution_sha=expected_execution_sha,
                require_complete=True,
            )
            ckpt = json.loads(
                (directory / "checkpoint.json").read_text(encoding="utf-8")
            )
            binding = ckpt.get("binding") or {}
            integrity["binding"] = binding
            npy = list(directory.glob("*.npy"))
            sessions[session_id] = {
                "checkpoint_present": True,
                "n_activation_files": len(npy),
                "integrity": integrity,
                "dest": str(directory),
            }
        from routerinterp.representations.t011_r2.lifecycle import (
            _assert_production_extractor_bindings,
        )

        provenance = _assert_production_extractor_bindings(
            sessions, allow_mock_artifacts=allow_mock_artifacts
        )
        return {
            "ok": True,
            "sessions": sessions,
            "output_root": str(output_root),
            "genuine_artifacts": provenance["genuine_artifacts"],
            "synthetic": provenance["synthetic"],
            "extractor_provenance": provenance,
            "local_only": True,
            "contacted_modal": False,
        }
    active = backend or ProductionModalBackend()
    return retrieve_activations_from_volume(
        dest_root=output_root,
        backend=active,
        expected_execution_sha=expected_execution_sha,
        allow_mock_artifacts=allow_mock_artifacts,
        launch_id=launch_id,
        sessions_spawned=sessions_spawned,
    )


def cmd_analyze(
    root: Path,
    *,
    output_root: Path,
    n_bootstrap: int = N_BOOTSTRAP,
    expected_execution_sha: str | None = None,
    allow_mock_artifacts: bool = False,
    allow_test_bootstrap: bool = False,
) -> dict[str, Any]:
    """Analyze retrieved activations. Never defaults to synthetic data."""
    refuse_test_path_open()
    if output_root is None:
        raise PreflightError(
            "analyze requires --output-root with retrieved genuine activations"
        )
    if not expected_execution_sha:
        raise PreflightError("analyze requires --execution-sha (IER-01-F5)")
    return analyze_retrieved_activations(
        root,
        activations_root=Path(output_root),
        n_bootstrap=n_bootstrap,
        expected_execution_sha=expected_execution_sha,
        allow_synthetic=False,
        allow_mock_artifacts=allow_mock_artifacts,
        allow_test_bootstrap=allow_test_bootstrap,
    )


def cmd_closeout(
    *,
    launch: dict[str, Any] | None = None,
    monitor: dict[str, Any] | None = None,
    analyze: dict[str, Any] | None = None,
    retrieve: dict[str, Any] | None = None,
    expenditure_usd: float = 0.0,
    artifact_dir: Path | None = None,
    billing: dict[str, Any] | None = None,
    require_artifacts: bool = True,
    append_ledger: bool = True,
    require_committed_extraction_seal: bool = False,
) -> dict[str, Any]:
    sha, tree = require_verified_git_sha(allow_dirty=False)
    return record_execution_status(
        launch=launch,
        monitor=monitor,
        retrieve=retrieve,
        analyze=analyze,
        expenditure_usd=expenditure_usd,
        git_commit_sha=sha,
        working_tree=tree,
        artifact_dir=artifact_dir,
        billing=billing,
        require_artifacts=require_artifacts,
        require_clean_tree=True,
        append_ledger=append_ledger,
        require_committed_extraction_seal=require_committed_extraction_seal,
    )


def run_full_command_path(
    root: Path,
    *,
    tmp_output: Path,
    n_bootstrap: int = 16,
) -> dict[str, Any]:
    """Exercise launch→monitor→retrieve→analyze→closeout under external mocks.

    Uses mock-shaped activations only to validate orchestration. Production
    analyze of those trees is expected to refuse (F5); the path records that
    refusal. Scientific bootstrap defaults remain N_BOOTSTRAP unless the
    test-only flag is set for the orchestration smoke.
    """
    preflight = cmd_preflight(root, already_spent_usd=0.0)
    # $0 verification: do not inherit a polluted local ledger into smoke paths.
    launch = cmd_launch(
        root,
        state_path=tmp_output / "launch_state.json",
        already_spent_usd=0.0,
    )
    paired = run_paired_sessions(
        records=load_pilot_extraction_rows(root),
        extract_factory=picklable_mock_extract_factory,
        runtime_identity=expected_runtime_identity(),
        output_root=tmp_output / "volume_mirror",
        require_independent_processes=True,
        execution_sha="command-path-integration",
    )
    volume_mirror = tmp_output / "volume_mirror"
    # Completed session payloads satisfying F3 gates.
    ckpt_a = json.loads(
        (volume_mirror / PROPOSED_SESSION_A / "checkpoint.json").read_text()
    )
    ckpt_b = json.loads(
        (volume_mirror / PROPOSED_SESSION_B / "checkpoint.json").read_text()
    )
    backend = MockExternalBackend(
        call_results={
            "fc-session-a": {
                "session_id": PROPOSED_SESSION_A,
                "status": "completed",
                "n_records": paired["sessions"][PROPOSED_SESSION_A]["n_records"],
                "checkpoint_integrity": {"ok": True},
                "observed_runtime": {"ok": True},
            },
            "fc-session-b": {
                "session_id": PROPOSED_SESSION_B,
                "status": "completed",
                "n_records": paired["sessions"][PROPOSED_SESSION_B]["n_records"],
                "checkpoint_integrity": {"ok": True},
                "observed_runtime": {"ok": True},
            },
        },
        volume_trees={
            f"t011_r2/{PROPOSED_SESSION_A}": volume_mirror / PROPOSED_SESSION_A,
            f"t011_r2/{PROPOSED_SESSION_B}": volume_mirror / PROPOSED_SESSION_B,
        },
    )
    monitor = cmd_monitor(
        state_path=tmp_output / "launch_state.json"
        if (tmp_output / "launch_state.json").is_file()
        else None,
        app_id="ap-t011r2-integration-mock",
        sessions_spawned={
            PROPOSED_SESSION_A: {"function_call_id": "fc-session-a"},
            PROPOSED_SESSION_B: {"function_call_id": "fc-session-b"},
        },
        backend=backend,
        projected_envelope_usd=float(
            preflight["expenditure_estimate"]["paired_sessions_envelope_usd"]
        ),
        already_spent_usd=0.0,
    )
    # Persist a synthetic launch state for handoff tests when launch refused.
    if not (tmp_output / "launch_state.json").is_file():
        persist_launch_state(
            tmp_output / "launch_state.json",
            {
                "ok": True,
                "launch": {
                    "app_id": "ap-t011r2-integration-mock",
                    "sessions_spawned": {
                        PROPOSED_SESSION_A: {"function_call_id": "fc-session-a"},
                        PROPOSED_SESSION_B: {"function_call_id": "fc-session-b"},
                    },
                    "preflight": preflight,
                    "launched_at_unix": time.time(),
                },
            },
        )
        monitor = cmd_monitor(
            state_path=tmp_output / "launch_state.json",
            backend=backend,
            projected_envelope_usd=float(
                preflight["expenditure_estimate"]["paired_sessions_envelope_usd"]
            ),
            already_spent_usd=0.0,
        )
    mock_refused = False
    mock_error = None
    try:
        cmd_retrieve(
            output_root=volume_mirror,
            local_only=True,
            expected_execution_sha="command-path-integration",
            allow_mock_artifacts=False,
        )
    except PreflightError as exc:
        mock_refused = True
        mock_error = str(exc)
    # Orchestration-only retrieve/analyze with explicit test flags.
    retrieve = cmd_retrieve(
        output_root=volume_mirror,
        local_only=True,
        expected_execution_sha="command-path-integration",
        allow_mock_artifacts=True,
    )
    analyze = cmd_analyze(
        root,
        output_root=volume_mirror,
        n_bootstrap=n_bootstrap,
        expected_execution_sha="command-path-integration",
        allow_mock_artifacts=True,
        allow_test_bootstrap=True,
    )
    artifacts = tmp_output / "closeout_artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    from routerinterp.representations.t011_r2.closeout import write_stage_artifact

    for stage, payload in (
        ("launch", launch),
        ("monitor", monitor),
        ("retrieve", retrieve),
        ("analyze", analyze),
    ):
        write_stage_artifact(artifacts, stage, payload)
    # Production cmd_closeout refuses dirty trees (F4). The orchestration smoke
    # records status under the current SHA without requiring a clean tree so
    # remediation worktrees can still exercise the artifact-bound path.
    sha, tree = require_verified_git_sha(allow_dirty=True)
    closeout = record_execution_status(
        launch=launch,
        monitor=monitor,
        analyze=analyze,
        retrieve=retrieve,
        expenditure_usd=0.0,
        git_commit_sha=sha,
        working_tree=tree,
        artifact_dir=artifacts,
        billing={"measured_usd": 0.0, "source": "no_gpu_under_zero_budget"},
        require_artifacts=True,
        require_clean_tree=False,
        append_ledger=False,
    )
    closeout["closeout_smoke_note"] = (
        "smoke used allow_dirty for record_execution_status; production "
        "cmd_closeout still requires a clean tree"
    )
    return {
        "preflight": {
            "ok": preflight.get("ok"),
            "ceiling_usd": PILOT_PLANNING_CEILING_USD,
            "envelope_usd": preflight["expenditure_estimate"][
                "paired_sessions_envelope_usd"
            ],
            "n_bootstrap_frozen": N_BOOTSTRAP,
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
            "extractor_kinds": [
                ckpt_a.get("binding", {}).get("extractor_kind"),
                ckpt_b.get("binding", {}).get("extractor_kind"),
            ],
        },
        "mock_production_refused": {
            "ok": mock_refused,
            "error": mock_error,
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
            "n_bootstrap": analyze.get("n_bootstrap"),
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
    parser.add_argument("--artifact-dir", type=Path, default=None)
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--execution-sha", default=None)
    parser.add_argument("--n-bootstrap", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--allow-mock-artifacts", action="store_true")
    parser.add_argument("--allow-test-bootstrap", action="store_true")
    parser.add_argument(
        "--billing-json",
        type=Path,
        default=None,
        help=(
            "Path to billing JSON with source + measured_usd "
            "(required for GPU closeout)"
        ),
    )
    args = parser.parse_args(argv)
    root = repo_root()
    if args.action == "preflight":
        payload = cmd_preflight(root)
    elif args.action == "launch":
        payload = cmd_launch(root, state_path=args.state_path)
    elif args.action == "monitor":
        payload = cmd_monitor(app_id=args.app_id, state_path=args.state_path)
    elif args.action == "retrieve":
        if args.output_root is None:
            raise SystemExit("--output-root required for retrieve")
        payload = cmd_retrieve(
            output_root=args.output_root,
            local_only=args.local_only,
            expected_execution_sha=args.execution_sha,
            allow_mock_artifacts=args.allow_mock_artifacts,
            state_path=args.state_path,
        )
    elif args.action == "analyze":
        if args.output_root is None:
            raise SystemExit(
                "--output-root with retrieved genuine activations required"
            )
        payload = cmd_analyze(
            root,
            output_root=args.output_root,
            n_bootstrap=args.n_bootstrap,
            expected_execution_sha=args.execution_sha,
            allow_mock_artifacts=args.allow_mock_artifacts,
            allow_test_bootstrap=args.allow_test_bootstrap,
        )
        # R2-F2: seal analyze output at execution time when --artifact-dir is set.
        if args.artifact_dir is not None:
            from routerinterp.representations.t011_r2.closeout import (
                write_stage_artifact,
            )

            seal = write_stage_artifact(Path(args.artifact_dir), "analyze", payload)
            payload = dict(payload)
            payload["stage_seal"] = {
                "stage": "analyze",
                "sha256": seal["sha256"],
                "path": seal["path"],
            }
    else:
        if args.artifact_dir is None:
            raise SystemExit(
                "closeout requires --artifact-dir with launch/monitor/"
                "retrieve/analyze JSON artifacts and stage_hashes.json (IER-01-F4)"
            )
        artifact_dir = Path(args.artifact_dir)
        billing = None
        if args.billing_json is not None:
            billing = json.loads(Path(args.billing_json).read_text(encoding="utf-8"))
        # Payloads are loaded inside record_execution_status from sealed files.
        payload = cmd_closeout(
            artifact_dir=artifact_dir,
            billing=billing,
            require_artifacts=True,
        )
    print(json.dumps(payload, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
