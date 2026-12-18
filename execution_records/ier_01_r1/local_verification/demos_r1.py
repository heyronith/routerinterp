"""IER-01-R1 independent re-run of IER-01 demonstrations plus new probes ($0, CPU, mocks only)."""
import json, tempfile, time
from pathlib import Path


def attempt(fn):
    try:
        return {"raised": False, "result": fn()}
    except BaseException as exc:  # noqa: BLE001
        return {"raised": True, "error": f"{type(exc).__name__}: {str(exc)[:240]}"}


def main():
    from routerinterp.representations.t011_r2 import command as C, lifecycle as L, execute_modal as M
    from routerinterp.representations.t011_r2.pilot_catalog import load_pilot_extraction_rows
    from routerinterp.representations.t011_r2.safeguards import production_resource_spec
    from routerinterp.execution.budget import function_kwargs_from_spec
    from routerinterp.representations.t011_r2.spec import PROPOSED_SESSION_A as SA, PROPOSED_SESSION_B as SB
    root = Path('.').resolve(); out = {}; tmp = Path(tempfile.mkdtemp())
    ok_payload = {"status": "completed", "n_records": 120, "checkpoint_integrity": {"ok": True}, "observed_runtime": {"ok": True}}
    spawned = {SA: {"function_call_id": "fc-a"}, SB: {"function_call_id": "fc-b"}}

    # F1: production kwargs
    kw = function_kwargs_from_spec(production_resource_spec())
    out["F1_function_kwargs"] = {k: kw.get(k) for k in ("single_use_containers", "max_inputs", "max_containers", "retries", "timeout")}

    # D2 (F3): failed sessions + unverified stop; stopped-only stop
    class B(L.MockExternalBackend):
        def stop_app(self, app_id):
            return dict(self._stop)
    b = B(call_results={"fc-a": {"status": "failed", "n_records": 3}, "fc-b": {"status": "failed", "n_records": 0}})
    b._stop = {"ok": False, "verified": False, "app_id": "ap-x"}
    r = attempt(lambda: L.monitor_until_termination(app_id="ap-x", sessions_spawned=spawned, backend=b, projected_envelope_usd=1.0, already_spent_usd=0.0))
    out["D2a_failed_sessions_unverified_stop"] = {k: r["result"].get(k) for k in ("ok", "status", "verified_termination")} if not r["raised"] else r
    b2 = B(call_results={"fc-a": ok_payload, "fc-b": ok_payload}); b2._stop = {"stopped": True, "verified": False, "app_id": "ap-x"}
    r = attempt(lambda: L.monitor_until_termination(app_id="ap-x", sessions_spawned=spawned, backend=b2, projected_envelope_usd=1.0, already_spent_usd=0.0))
    out["D2b_stopped_without_verified"] = {k: r["result"].get(k) for k in ("ok", "status", "verified_termination")} if not r["raised"] else r

    # D5 (F6): launch stdout (nested) consumed by monitor --state-path
    st = {"ok": True, "launch": {"app_id": "ap-AAAAAAAAAAAAAAAAAAAAAA", "sessions_spawned": spawned, "launched_at_unix": time.time(),
                                 "preflight": {"expenditure_estimate": {"paired_sessions_envelope_usd": 1.0}}}}
    (tmp / "state.json").write_text(json.dumps(st))
    b3 = B(call_results={"fc-a": ok_payload, "fc-b": ok_payload}); b3._stop = {"ok": True, "verified": True, "app_id": "ap-AAAAAAAAAAAAAAAAAAAAAA"}
    r = attempt(lambda: C.cmd_monitor(state_path=tmp / "state.json", backend=b3, already_spent_usd=0.0))
    out["D5_monitor_from_launch_stdout"] = {k: r["result"].get(k) for k in ("ok", "status", "verified_termination")} if not r["raised"] else r
    # D5b: launch older than the aggregate limit must trip immediately
    st["launch"]["launched_at_unix"] = time.time() - 5000
    (tmp / "state_old.json").write_text(json.dumps(st))
    r = attempt(lambda: C.cmd_monitor(state_path=tmp / "state_old.json", backend=b3, already_spent_usd=0.0))
    out["D5b_monitor_launch_5000s_ago"] = {k: r["result"].get(k) for k in ("ok", "status", "error")} if not r["raised"] else r

    # D3 (F4): closeout without artifacts; then with mutually inconsistent artifacts and no billing
    out["D3a_cli_closeout_no_artifacts"] = attempt(lambda: C.main(["closeout"]))
    art = tmp / "artifacts"; art.mkdir()
    (art / "launch.json").write_text(json.dumps({"ok": True, "launch": {"app_id": "ap-LAUNCHAAAAAAAAAAAAAAAA"}}))
    (art / "monitor.json").write_text(json.dumps({"ok": False, "app_id": "ap-OTHERBBBBBBBBBBBBBBBBB", "status": "failed", "verified_termination": False}))
    (art / "retrieve.json").write_text(json.dumps({"ok": True, "genuine_artifacts": False, "synthetic": True}))
    (art / "analyze.json").write_text(json.dumps({"ok": True, "synthetic": True, "n_bootstrap": 32, "unified_decision": "pass"}))
    import io, contextlib
    buf = io.StringIO()
    def _closeout():
        with contextlib.redirect_stdout(buf):
            C.main(["closeout", "--artifact-dir", str(art)])
    r = attempt(_closeout)
    rec = json.loads(buf.getvalue()) if buf.getvalue().strip().startswith("{") else None
    out["D3b_cli_closeout_inconsistent_artifacts_no_billing"] = r if rec is None else {
        "raised": r["raised"], **{k: rec.get(k) for k in ("gpu_jobs_executed", "monitor_ok", "verified_termination", "retrieve_genuine",
                                                          "analyze_synthetic", "n_bootstrap", "unified_decision", "expenditure_usd", "billing")}}

    # D4 (F5) and D1 (F2): mock tree on disk
    mirror = tmp / "mirror"
    M.run_paired_sessions(records=load_pilot_extraction_rows(root), extract_factory=M.picklable_mock_extract_factory,
                          runtime_identity=M.expected_runtime_identity(), output_root=mirror, require_independent_processes=True,
                          execution_sha="command-path-integration")
    out["D4a_retrieve_no_sha"] = attempt(lambda: C.cmd_retrieve(output_root=mirror, local_only=True))
    out["D4b_retrieve_with_sha"] = attempt(lambda: C.cmd_retrieve(output_root=mirror, local_only=True, expected_execution_sha="command-path-integration"))
    out["D4c_analyze_with_sha"] = attempt(lambda: C.cmd_analyze(root, output_root=mirror, expected_execution_sha="command-path-integration"))
    out["D1a_analyze_n32_without_test_flag"] = attempt(lambda: C.cmd_analyze(root, output_root=mirror, expected_execution_sha="command-path-integration",
                                                                              allow_mock_artifacts=True, n_bootstrap=32))
    t0 = time.time()
    r = attempt(lambda: C.cmd_analyze(root, output_root=mirror, expected_execution_sha="command-path-integration", allow_mock_artifacts=True))
    nb = set()
    def walk(x):
        if isinstance(x, dict):
            if isinstance(x.get("n_bootstrap"), int): nb.add(x["n_bootstrap"])
            for v in x.values(): walk(v)
        elif isinstance(x, list):
            for v in x: walk(v)
    if not r["raised"]:
        walk(r["result"])
        out["D1b_analyze_default_mock_allowed"] = {"n_bootstrap_values": sorted(nb), "synthetic": r["result"].get("synthetic"),
                                                  "genuine_retrieved_activations": r["result"].get("genuine_retrieved_activations"),
                                                  "seconds": round(time.time() - t0, 1)}
    else:
        out["D1b_analyze_default_mock_allowed"] = r

    # F7: second extraction into the same session directory must not silently reuse activations
    rows = load_pilot_extraction_rows(root)
    r = attempt(lambda: M.run_session_extraction(session_id=SA, records=rows, runtime_identity=M.expected_runtime_identity(),
                extract_fn=M.picklable_mock_extract_factory(),
                lifecycle_meta={"process_isolation": "separate_os_process_required", "model_initialization": "cold_load_from_pinned_checkpoint",
                                "model_init_id": "init-relaunch"},
                output_dir=mirror / SA, execution_sha="command-path-integration"))
    out["F7_relaunch_into_existing_dir"] = r if r["raised"] else {"raised": False, "status": r["result"]["status"], "n_records": r["result"]["n_records"]}
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
