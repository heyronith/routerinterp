"""IER-01-R2 adversarial closeout CLI tests (F4) and archived-artifact sealing check.

Synthetic artifacts only, except section D, which reads byte copies of the archived
launch/monitor/retrieve JSON (identifiers and hashes only; no analyze output exists or is read).
Every run uses a temporary ledger (ROUTERINTERP_LEDGER) and temporary directories. $0, CPU, no Modal.
"""
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(sys.argv[1])            # clean test clone at the reviewed HEAD
ARCHIVE = Path(sys.argv[2])         # read-only checkout holding execution_records/t011_r2/paired_extraction
PY = sys.executable
E = "e0dce79d2adc358718cf2c64917d5ea9e448811c"
OTHER = "f" * 40
A, B = "t011_r2_session_a_controlled", "t011_r2_session_b_controlled"

sys.path.insert(0, str(REPO / "src"))
from routerinterp.representations.t011_r2.closeout import write_stage_artifact  # noqa: E402


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def base(tmp):
    acts = str(tmp / "acts")
    sess = lambda s: {"dest": f"{acts}/{s}", "integrity": {"execution_sha": E, "binding": {"execution_sha": E, "launch_id": "ap-SYNTH"}}}  # noqa: E731
    return {
        "launch": {"ok": True, "app_id": "ap-SYNTH", "run_id": "SYNTH-closeout",
                   "launch": {"git_commit_sha": E, "preflight": {"git_commit_sha": E}}},
        "monitor": {"ok": True, "app_id": "ap-SYNTH", "status": "completed", "verified_termination": True,
                    "stop_evidence": {"app_id": "ap-SYNTH", "state": "STOPPED", "verified": True}},
        "retrieve": {"ok": True, "genuine_artifacts": True, "synthetic": False, "dest_root": acts,
                     "sessions": {A: sess(A), B: sess(B)}},
        # Shaped like production analyze output: no execution_sha / code SHA fields.
        "analyze": {"ok": True, "synthetic": False, "genuine_retrieved_activations": True, "n_bootstrap": 2000,
                    "activations_root": acts, "unified_decision": "SYNTHETIC_PLACEHOLDER"},
        "billing": {"source": "synthetic billing export", "measured_usd": 0.1, "app_id": "ap-SYNTH"},
    }


def run_closeout(tmp, arts, billing, ledger_seed=None, seal=True, raw_files=None):
    d = tmp / "artifacts"
    d.mkdir(parents=True, exist_ok=True)
    if raw_files:
        for name, src in raw_files.items():
            shutil.copyfile(src, d / name)
    for stage in ("launch", "monitor", "retrieve", "analyze"):
        if stage in arts:
            if seal:
                write_stage_artifact(d, stage, arts[stage])
            else:
                (d / f"{stage}.json").write_text(json.dumps(arts[stage]))
    ledger = tmp / "ledger.json"
    ledger.write_text(json.dumps({"reserved": {}, "consumed": ledger_seed or {}}))
    cmd = [PY, "-m", "routerinterp.representations.t011_r2.command", "closeout", "--artifact-dir", str(d)]
    if billing is not None:
        bp = tmp / "billing.json"
        bp.write_text(json.dumps(billing))
        cmd += ["--billing-json", str(bp)]
    env = dict(os.environ, ROUTERINTERP_LEDGER=str(ledger), PYTHONPATH=str(REPO / "src"), PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=300)
    res = {"accepted": p.returncode == 0}
    if p.returncode == 0:
        o = json.loads(p.stdout)
        res.update({k: o.get(k) for k in ("gpu_jobs_executed", "analyze_synthetic", "retrieve_ok", "retrieve_genuine",
                                          "analyze_ok", "n_bootstrap", "expenditure_usd")})
        res["billing_required"] = (o.get("billing_gate") or {}).get("required")
        res["consistency_checked"] = o.get("consistency") is not None
        res["ledger_after"] = json.loads(ledger.read_text())["consumed"]
    else:
        res["refusal"] = (p.stderr.strip().splitlines() or ["?"])[-1][:260]
    return res, d


def case(name, mutate=None, billing_mut=None, expect="refuse", post=None):
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        arts = base(tmp)
        if mutate:
            mutate(arts)
        billing = arts.pop("billing")
        if billing_mut is not None:
            billing = billing_mut(billing)
        if post is None:
            res, _ = run_closeout(tmp, arts, billing)
        else:
            res = post(tmp, arts, billing)
    res["expected"] = expect
    res["defect"] = (expect == "refuse") == res["accepted"]
    return name, res


def tamper_after_seal(tmp, arts, billing):
    res, d = run_closeout(tmp, {k: v for k, v in arts.items() if k != "analyze"}, billing)  # seal 3 stages
    write_stage_artifact(d, "analyze", arts["analyze"])
    p = d / "analyze.json"
    p.write_text(p.read_text().replace("SYNTHETIC_PLACEHOLDER", "TAMPERED"))
    return run_closeout(tmp, {}, billing)[0]


def tamper_and_reseal(tmp, arts, billing):
    arts["analyze"]["unified_decision"] = "TAMPERED_AND_RESEALED"
    return run_closeout(tmp, arts, billing)[0]


def drop(path):
    def f(a):
        obj = a
        for k in path[:-1]:
            obj = obj[k]
        obj.pop(path[-1], None)
    return f


def setv(path, value):
    def f(a):
        obj = a
        for k in path[:-1]:
            obj = obj[k]
        obj[path[-1]] = value
    return f


def chain(*fs):
    def f(a):
        for g in fs:
            g(a)
    return f


results = dict([
    case("C00_control_valid", expect="accept"),
    case("C01_analyze_tampered_after_seal", post=tamper_after_seal),
    case("C02_analyze_tampered_and_stage_hashes_resealed_in_same_dir", post=tamper_and_reseal, expect="accept (advisory: in-directory seal)"),
    case("C03_launch_app_id_only_as_nested_launch_id", chain(drop(["launch", "app_id"]), setv(["launch", "launch", "launch_id"], "ap-SYNTH"))),
    case("C04_launch_ok_false_but_app_id_present", setv(["launch", "ok"], False)),
    case("C05_launch_missing_execution_sha", chain(drop(["launch", "launch", "git_commit_sha"]), drop(["launch", "launch", "preflight"]))),
    case("C06_retrieve_missing_execution_sha", chain(*[drop(["retrieve", "sessions", s, "integrity", k]) for s in (A, B) for k in ("execution_sha",)],
                                                     *[drop(["retrieve", "sessions", s, "integrity", "binding", "execution_sha"]) for s in (A, B)])),
    case("C07_retrieve_sessions_inconsistent_execution_sha", chain(setv(["retrieve", "sessions", B, "integrity", "execution_sha"], OTHER),
                                                                   setv(["retrieve", "sessions", B, "integrity", "binding", "execution_sha"], OTHER))),
    case("C08_retrieve_ok_false", setv(["retrieve", "ok"], False)),
    case("C09_retrieve_not_genuine", chain(setv(["retrieve", "genuine_artifacts"], False), setv(["retrieve", "synthetic"], True))),
    case("C10_analyze_synthetic", chain(setv(["analyze", "synthetic"], True), setv(["analyze", "genuine_retrieved_activations"], False))),
    case("C11_analyze_ok_false", setv(["analyze", "ok"], False)),
    case("C12_analyze_missing_n_bootstrap", drop(["analyze", "n_bootstrap"])),
    case("C13_analyze_n_bootstrap_16", setv(["analyze", "n_bootstrap"], 16)),
    case("C14_analyze_execution_sha_mismatch", setv(["analyze", "execution_sha"], OTHER)),
    case("C15_monitor_and_stop_evidence_missing_app_id", chain(drop(["monitor", "app_id"]), drop(["monitor", "stop_evidence", "app_id"]))),
    case("C16_monitor_app_id_mismatch", setv(["monitor", "app_id"], "ap-OTHER")),
    case("C17_monitor_not_verified_terminated", setv(["monitor", "verified_termination"], False)),
    case("C18_retrieve_launch_id_mismatch", setv(["retrieve", "sessions", A, "integrity", "binding", "launch_id"], "ap-OTHER")),
    case("C19_analyze_activations_root_mismatch", setv(["analyze", "activations_root"], "/elsewhere")),
    case("C20_analyze_activations_root_missing", drop(["analyze", "activations_root"])),
    case("C21_billing_missing", billing_mut=lambda b: None),
    case("C22_billing_source_empty", billing_mut=lambda b: dict(b, source="")),
    case("C23_billing_negative", billing_mut=lambda b: dict(b, measured_usd=-1)),
    case("C24_billing_infinite", billing_mut=lambda b: dict(b, measured_usd="inf")),
    case("C25_billing_boolean", billing_mut=lambda b: dict(b, measured_usd=True)),
    case("C26_billing_for_different_app", billing_mut=lambda b: dict(b, app_id="ap-OTHER")),
])

with tempfile.TemporaryDirectory() as t:
    tmp = Path(t)
    arts = base(tmp)
    billing = arts.pop("billing")
    d = tmp / "artifacts"
    d.mkdir()
    for s in ("launch", "monitor", "retrieve", "analyze"):
        (d / f"{s}.json").write_text(json.dumps(arts[s]))
    ledger = tmp / "l.json"
    ledger.write_text('{"reserved":{},"consumed":{}}')
    env = dict(os.environ, ROUTERINTERP_LEDGER=str(ledger), PYTHONPATH=str(REPO / "src"), PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run([PY, "-m", "routerinterp.representations.t011_r2.command", "closeout", "--artifact-dir", str(d)],
                       cwd=REPO, env=env, capture_output=True, text=True)
    results["C27_no_stage_hashes"] = {"accepted": p.returncode == 0, "expected": "refuse", "defect": p.returncode == 0,
                                      "refusal": (p.stderr.strip().splitlines() or ["?"])[-1][:200]}

# Production CLI: does any stage command write stage_hashes.json?
src = (REPO / "src/routerinterp/representations/t011_r2/command.py").read_text()
main_body = src[src.index("def main("):]
results["P1_production_cli_seals_stages"] = {"write_stage_artifact_in_main": "write_stage_artifact" in main_body,
                                             "stage_commands_only_print_json": "print(json.dumps(payload" in main_body}

# D. Archived extraction artifacts (byte copies; history untouched).
pe = ARCHIVE / "execution_records/t011_r2/paired_extraction"
sealed = json.loads((pe / "artifact_hashes.json").read_text())
D = {"archived_hashes_match_530dab1_seal": {n: sha(pe / n) == sealed[n]["sha256"] for n in ("launch.json", "monitor.json", "retrieve.json")},
     "stage_hashes_json_present_in_archive": (pe / "stage_hashes.json").exists(),
     "analyze_json_present_in_archive": (pe / "analyze.json").exists()}
real_billing = json.loads((pe / "billing_post_run.json").read_text())
D["archived_billing_has_source_field"] = "source" in real_billing
with tempfile.TemporaryDirectory() as t:
    tmp = Path(t)
    raw = {n: pe / n for n in ("launch.json", "monitor.json", "retrieve.json")}
    retrieve = json.loads((pe / "retrieve.json").read_text())
    synth_analyze = {"ok": True, "synthetic": True, "genuine_retrieved_activations": False, "n_bootstrap": 2000,
                     "activations_root": retrieve["dest_root"], "unified_decision": "SYNTHETIC_PLACEHOLDER"}
    d = tmp / "artifacts"
    d.mkdir()
    for n, s in raw.items():
        shutil.copyfile(s, d / n)
    write_stage_artifact(d, "analyze", synth_analyze)
    hashes = json.loads((d / "stage_hashes.json").read_text())
    for n in raw:                                     # post-hoc "seal" = hashing the files now (the F4 tautology)
        hashes[n] = {"sha256": sha(d / n), "stage": n[:-5]}
    (d / "stage_hashes.json").write_text(json.dumps(hashes))
    ledger = tmp / "l.json"
    ledger.write_text(json.dumps({"reserved": {}, "consumed": {"T011-R2-B-paired-path-c-extraction": 0.238578}}))
    env = dict(os.environ, ROUTERINTERP_LEDGER=str(ledger), PYTHONPATH=str(REPO / "src"), PYTHONDONTWRITEBYTECODE="1")
    for label, bill in (("with_archived_billing_record", real_billing),
                        ("with_archived_billing_plus_source", dict(real_billing, source="billing_post_run.json"))):
        bp = tmp / "b.json"
        bp.write_text(json.dumps(bill))
        p = subprocess.run([PY, "-m", "routerinterp.representations.t011_r2.command", "closeout", "--artifact-dir", str(d),
                            "--billing-json", str(bp)], cwd=ARCHIVE if False else REPO, env=env, capture_output=True, text=True)
        o = json.loads(p.stdout) if p.returncode == 0 else {}
        D[f"posthoc_sealed_genuine_extraction_plus_SYNTHETIC_analyze__{label}"] = {
            "accepted": p.returncode == 0,
            "analyze_synthetic_recorded": o.get("analyze_synthetic"),
            "refusal": None if p.returncode == 0 else (p.stderr.strip().splitlines() or ["?"])[-1][:200]}
results["D_archived_artifacts"] = D

summary = {k: v.get("defect") for k, v in results.items() if isinstance(v, dict) and "defect" in v}
results["summary_defects"] = sorted(k for k, v in summary.items() if v)
json.dump(results, sys.stdout, indent=1, default=str)
print()
