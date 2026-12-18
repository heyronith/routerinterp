"""IER-01 local CPU demonstrations ($0, no Modal contact). Run from a clean clone at 8aa5508."""
import json, tempfile, time, io, contextlib
from pathlib import Path
import numpy as np
def main():
    root = Path('.').resolve()
    out = {}
    from routerinterp.representations.t011_r2 import command as C, lifecycle as L, execute_modal as M
    from routerinterp.representations.t011_r2.pilot_catalog import load_pilot_extraction_rows
    from routerinterp.representations.t011_r2.spec import PROPOSED_SESSION_A as SA, PROPOSED_SESSION_B as SB

    # D3: CLI closeout ignores all prior artifacts
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        C.main(["closeout"])
    rec = json.loads(buf.getvalue())
    out["D3_cli_closeout"] = {k: rec.get(k) for k in ("gpu_jobs_executed","monitor_ok","retrieve_ok","analyze_ok","unified_decision","expenditure_usd","working_tree")}

    # D5: launch stdout cannot be consumed by monitor --state-path
    tmp = Path(tempfile.mkdtemp())
    launch_stdout = {"ok": True, "launch": {"app_id": "ap-AAAAAAAAAAAAAAAAAAAAAA", "sessions_spawned": {SA: {"function_call_id": "fc-a"}, SB: {"function_call_id": "fc-b"}}, "preflight": {"expenditure_estimate": {"paired_sessions_envelope_usd": 1.0}}}}
    (tmp / "state.json").write_text(json.dumps(launch_stdout))
    out["D5_monitor_from_launch_stdout"] = C.cmd_monitor(state_path=tmp / "state.json", backend=L.MockExternalBackend())

    # D2: monitor reports ok/completed with failed sessions and unverified stop
    class Backend(L.MockExternalBackend):
        def stop_app(self, app_id):
            return self._stop
    b = Backend(call_results={"fc-a": {"status": "failed", "n_records": 3}, "fc-b": {"status": "failed", "n_records": 0}})
    b._stop = {"ok": False, "verified": False, "error": "termination not verified within poll budget"}
    r = L.monitor_until_termination(app_id="ap-x", sessions_spawned={SA: {"function_call_id": "fc-a"}, SB: {"function_call_id": "fc-b"}}, backend=b, projected_envelope_usd=1.0)
    out["D2a_failed_sessions_unverified_stop"] = {k: r[k] for k in ("ok", "status", "verified_termination")}
    b._stop = {"stopped": True, "verified": False}
    r = L.monitor_until_termination(app_id="ap-x", sessions_spawned={SA: {"function_call_id": "fc-a"}, SB: {"function_call_id": "fc-b"}}, backend=b, projected_envelope_usd=1.0)
    out["D2b_stopped_without_verified"] = {k: r[k] for k in ("ok", "status", "verified_termination")}

    # D4: mock activations on disk pass retrieve + analyze as genuine
    mirror = tmp / "mirror"
    t0 = time.time()
    paired = M.run_paired_sessions(records=load_pilot_extraction_rows(root), extract_factory=M.picklable_mock_extract_factory,
        runtime_identity=M.expected_runtime_identity(), output_root=mirror, require_independent_processes=True,
        execution_sha="command-path-integration")
    ret = C.cmd_retrieve(output_root=mirror, local_only=True)
    ckpt = json.loads((mirror / SA / "checkpoint.json").read_text())
    ana = C.cmd_analyze(root, output_root=mirror)
    out["D4_mock_on_disk"] = {
      "retrieve_local_only": {"ok": ret["ok"], "genuine_artifacts": ret["genuine_artifacts"], "synthetic": ret["synthetic"]},
      "binding_keys": sorted(ckpt["binding"].keys()), "binding_run_id": ckpt["binding"]["run_id"], "binding_execution_sha": ckpt["binding"]["execution_sha"],
      "analyze": {"ok": ana["ok"], "synthetic": ana["synthetic"], "genuine_retrieved_activations": ana["genuine_retrieved_activations"], "unified_decision": ana["unified_decision"]},
      "seconds": round(time.time() - t0, 1)}
    # D1: bootstrap replicate count actually used by CLI analyze
    nb = set()
    def walk(x):
        if isinstance(x, dict):
            if "n_bootstrap" in x and isinstance(x["n_bootstrap"], int): nb.add(x["n_bootstrap"])
            for v in x.values(): walk(v)
        elif isinstance(x, list):
            for v in x: walk(v)
    walk(ana["analysis"])
    out["D1_cli_analyze_bootstrap_counts"] = sorted(nb)
    print(json.dumps(out, indent=1, default=str))

if __name__ == '__main__':
    main()
