"""Post-remediation reproduction of IER-01 demos D1–D5 ($0). Expect corrected behaviour."""
from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path


def main() -> None:
    out: dict = {}
    from routerinterp.representations.t011_r2 import command as C
    from routerinterp.representations.t011_r2 import execute_modal as M
    from routerinterp.representations.t011_r2 import lifecycle as L
    from routerinterp.representations.t011_r2.pilot_catalog import load_pilot_extraction_rows
    from routerinterp.representations.t011_r2.spec import (
        N_BOOTSTRAP,
        PROPOSED_SESSION_A as SA,
        PROPOSED_SESSION_B as SB,
    )

    # D3: closeout without artifacts must fail
    try:
        C.main(["closeout"])
        out["D3_cli_closeout"] = {"raised": False}
    except SystemExit as exc:
        out["D3_cli_closeout"] = {
            "raised": True,
            "system_exit": True,
            "code": exc.code,
            "expected": "requires --artifact-dir",
        }

    # D5: launch-shaped state is consumable by monitor --state-path
    tmp = Path(tempfile.mkdtemp())
    state = {
        "ok": True,
        "launch": {
            "app_id": "ap-AAAAAAAAAAAAAAAAAAAAAA",
            "sessions_spawned": {
                SA: {"function_call_id": "fc-a"},
                SB: {"function_call_id": "fc-b"},
            },
            "launched_at_unix": time.time(),
            "preflight": {
                "expenditure_estimate": {"paired_sessions_envelope_usd": 1.0}
            },
        },
    }
    (tmp / "state.json").write_text(json.dumps(state))
    backend = L.MockExternalBackend(
        call_results={
            "fc-a": {
                "status": "completed",
                "n_records": 120,
                "checkpoint_integrity": {"ok": True},
                "observed_runtime": {"ok": True},
            },
            "fc-b": {
                "status": "completed",
                "n_records": 120,
                "checkpoint_integrity": {"ok": True},
                "observed_runtime": {"ok": True},
            },
        }
    )
    out["D5_monitor_from_launch_stdout"] = C.cmd_monitor(
        state_path=tmp / "state.json",
        backend=backend,
        already_spent_usd=0.0,
    )

    # D2: failed sessions / unverified stop → ok false
    class Backend(L.MockExternalBackend):
        pass

    b = Backend(
        call_results={
            "fc-a": {"status": "failed", "n_records": 3},
            "fc-b": {"status": "failed", "n_records": 0},
        }
    )
    b._stop = {
        "ok": False,
        "verified": False,
        "error": "termination not verified within poll budget",
        "app_id": "ap-x",
    }
    r = L.monitor_until_termination(
        app_id="ap-x",
        sessions_spawned={
            SA: {"function_call_id": "fc-a"},
            SB: {"function_call_id": "fc-b"},
        },
        backend=b,
        projected_envelope_usd=1.0,
        already_spent_usd=0.0,
    )
    out["D2a_failed_sessions_unverified_stop"] = {
        k: r[k] for k in ("ok", "status", "verified_termination")
    }
    b2 = Backend(
        call_results={
            "fc-a": {
                "status": "completed",
                "n_records": 120,
                "checkpoint_integrity": {"ok": True},
                "observed_runtime": {"ok": True},
            },
            "fc-b": {
                "status": "completed",
                "n_records": 120,
                "checkpoint_integrity": {"ok": True},
                "observed_runtime": {"ok": True},
            },
        }
    )
    b2._stop = {"stopped": True, "verified": False, "app_id": "ap-x"}
    r = L.monitor_until_termination(
        app_id="ap-x",
        sessions_spawned={
            SA: {"function_call_id": "fc-a"},
            SB: {"function_call_id": "fc-b"},
        },
        backend=b2,
        projected_envelope_usd=1.0,
        already_spent_usd=0.0,
    )
    out["D2b_stopped_without_verified"] = {
        k: r[k] for k in ("ok", "status", "verified_termination")
    }

    # D4: mock on disk refused as genuine
    mirror = tmp / "mirror"
    t0 = time.time()
    M.run_paired_sessions(
        records=load_pilot_extraction_rows(Path(".").resolve()),
        extract_factory=M.picklable_mock_extract_factory,
        runtime_identity=M.expected_runtime_identity(),
        output_root=mirror,
        require_independent_processes=True,
        execution_sha="command-path-integration",
    )
    try:
        C.cmd_retrieve(
            output_root=mirror,
            local_only=True,
            expected_execution_sha="command-path-integration",
            allow_mock_artifacts=False,
        )
        ret_err = None
    except Exception as exc:  # noqa: BLE001
        ret_err = f"{type(exc).__name__}: {exc}"
    ckpt = json.loads((mirror / SA / "checkpoint.json").read_text())
    try:
        C.cmd_analyze(
            Path(".").resolve(),
            output_root=mirror,
            expected_execution_sha="command-path-integration",
            allow_mock_artifacts=False,
        )
        ana_err = None
    except Exception as exc:  # noqa: BLE001
        ana_err = f"{type(exc).__name__}: {exc}"
    out["D4_mock_on_disk"] = {
        "retrieve_refused": ret_err is not None,
        "retrieve_error": ret_err,
        "analyze_refused": ana_err is not None,
        "analyze_error": ana_err,
        "binding_keys": sorted(ckpt["binding"].keys()),
        "binding_run_id": ckpt["binding"]["run_id"],
        "binding_extractor_kind": ckpt["binding"]["extractor_kind"],
        "seconds": round(time.time() - t0, 1),
    }

    # D1: production analyze default is 2000; test path records n_bootstrap
    ana = C.cmd_analyze(
        Path(".").resolve(),
        output_root=mirror,
        n_bootstrap=16,
        expected_execution_sha="command-path-integration",
        allow_mock_artifacts=True,
        allow_test_bootstrap=True,
    )
    nb = set()

    def walk(x):
        if isinstance(x, dict):
            if "n_bootstrap" in x and isinstance(x["n_bootstrap"], int):
                nb.add(x["n_bootstrap"])
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(ana["analysis"])
    out["D1_cli_analyze_bootstrap_counts"] = {
        "frozen_n_bootstrap": N_BOOTSTRAP,
        "test_override_counts": sorted(nb),
        "analyze_n_bootstrap": ana["n_bootstrap"],
        "production_default_is_2000": N_BOOTSTRAP == 2000,
    }
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
